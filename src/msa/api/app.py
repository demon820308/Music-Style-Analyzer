from __future__ import annotations

import json
import queue
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from msa.api.schemas import AnalysisReport, HardwareResponse
from msa.core.audio_io import compute_sha256, load_audio_bundle
from msa.core.config import (
    USER_SETTINGS_SCHEMA_VERSION,
    MirrorSource,
    list_available_profiles,
    load_profile_config,
    load_runtime_config,
    load_user_settings,
    save_user_settings,
    user_settings_path,
)
from msa.core.hardware_probe import probe_hardware
from msa.core.logging_setup import configure_logging
from msa.core.pipeline import AnalysisCancelledError, StageRunner
from msa.core.platform_paths import resolve_binary, resolve_default_data_dir, resolve_platform_paths
from msa.exporters.ace_music_prompt import apply_bpm_override
from msa.exporters.json_export import delete_report, list_reports, load_report, save_report
from msa.models.inventory import get_model_inventory
from msa.models.manager import VALID_MODEL_IDS, delete_model, download_model
from msa.models.mirror_manager import ModelDownloadCancelledError

configure_logging()

app = FastAPI(title="Music Style Analyzer", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://tauri.localhost",
        "https://tauri.localhost",
        "tauri://localhost",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# Shared job cancellation registry guarded by _ACTIVE_JOBS_LOCK.
_ACTIVE_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: dict[str, threading.Event] = {}


class BpmOverrideRequest(BaseModel):
    multiplier: float = Field(..., ge=0.25, le=4.0)


class SettingsPatchRequest(BaseModel):
    data_dir: str | None = None
    mirror_order: list[MirrorSource] | None = None
    default_profile: str | None = None
    ffmpeg_path: str | None = None
    roformer_model_dir: str | None = None
    qwen_model_path: str | None = None
    http_proxy: str | None = None
    https_proxy: str | None = None


def _build_settings_response() -> dict[str, object]:
    user_cfg = load_user_settings()
    effective_cfg = load_runtime_config()
    ffmpeg_resolved = resolve_binary("ffmpeg", configured_path=effective_cfg.paths.ffmpeg_path)
    ffprobe_resolved = resolve_binary("ffprobe", configured_path=effective_cfg.paths.ffmpeg_path)
    return {
        "schema_version": USER_SETTINGS_SCHEMA_VERSION,
        "config_file": str(user_settings_path()),
        "logs_dir": str(resolve_platform_paths().logs_dir),
        "available_profiles": list_available_profiles(),
        "defaults": {
            "data_dir": str(resolve_default_data_dir()),
            "mirror_order": ["modelscope", "huggingface"],
            "default_profile": "balanced",
        },
        "overrides": user_cfg.model_dump(mode="json", exclude={"schema_version"}),
        "effective": {
            "data_dir": str(effective_cfg.resolved_data_dir),
            "ffmpeg_path": str(ffmpeg_resolved) if ffmpeg_resolved else None,
            "ffprobe_path": str(ffprobe_resolved) if ffprobe_resolved else None,
            "mirror_order": list(effective_cfg.mirror.order),
            "default_profile": effective_cfg.runtime.default_profile,
            "roformer_model_dir": str(effective_cfg.resolved_roformer_dir),
            "qwen_model_path": effective_cfg.models.qwen2_5_omni_cuda,
            "http_proxy": user_cfg.http_proxy,
            "https_proxy": user_cfg.https_proxy,
        },
    }


@app.get("/api/v1/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/system/hardware", response_model=HardwareResponse)
def get_system_hardware() -> HardwareResponse:
    cfg = load_runtime_config()
    return HardwareResponse.model_validate(probe_hardware(ffmpeg_path=cfg.paths.ffmpeg_path))


@app.get("/api/v1/settings")
def get_settings() -> dict[str, object]:
    return _build_settings_response()


@app.patch("/api/v1/settings")
def patch_settings(body: SettingsPatchRequest) -> dict[str, object]:
    patch_data = body.model_dump(exclude_unset=True)
    if "mirror_order" in patch_data and patch_data["mirror_order"] is not None:
        order = patch_data["mirror_order"]
        if not order or len(order) != len(set(order)):
            raise HTTPException(
                status_code=400,
                detail="mirror_order must be a non-empty list of unique sources",
            )
    if "default_profile" in patch_data and patch_data["default_profile"]:
        profiles = list_available_profiles()
        if patch_data["default_profile"] not in profiles:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown profile: {patch_data['default_profile']}",
            )

    current = load_user_settings()
    updates: dict[str, object] = {}
    for key, val in patch_data.items():
        if isinstance(val, str):
            cleaned = val.strip()
            updates[key] = cleaned if cleaned else None
        else:
            updates[key] = val

    updated = current.model_copy(update=updates)
    save_user_settings(updated)
    return _build_settings_response()


_STAGE_LABELS: dict[str, str] = {
    "dsp_metrics": "响度 / 动态 / 频段分析",
    "key_tonality": "调性分析",
    "rhythm_beat": "节拍与 BPM 分析",
    "tagger_discogs_onnx": "Discogs 曲风与人声检测",
    "structure_allin1": "段落结构识别 (all-in-one)",
    "tagger_muq_mulan": "MuQ-MuLan 双语风格标签",
    "separator_roformer": "人声/伴奏分轨 (BS-RoFormer)",
    "captioner_llm": "音频切片自然语言描述 (Qwen2.5-Omni)",
}


def _save_upload_temp(file: UploadFile, max_upload_mb: int) -> Path:
    suffix = Path(file.filename or "audio.bin").suffix
    max_bytes = max_upload_mb * 1024 * 1024
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tmp_path = Path(tf.name)
        written = 0
        try:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds max_upload_mb ({max_upload_mb} MB)",
                    )
                tf.write(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return tmp_path


@app.post("/api/v1/analyze/stream")
def analyze_upload_stream(
    file: UploadFile = File(...),
    profile: str = Form("fast_mvp"),
    force_refresh: bool = Form(False),
    qwen_only: bool = Form(False),
) -> StreamingResponse:
    cfg = load_runtime_config()
    try:
        prof = load_profile_config(profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown profile: {profile}") from exc

    tmp_path = _save_upload_temp(file, cfg.runtime.max_upload_mb)
    filename = file.filename or tmp_path.name
    try:
        file.file.close()
    except Exception:
        pass

    job_id = uuid.uuid4().hex
    cancel_event = threading.Event()
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = cancel_event

    events: queue.Queue[dict[str, object] | None] = queue.Queue()
    events.put({"type": "job", "job_id": job_id})

    def _worker() -> None:
        try:
            events.put({"type": "status", "stage": "hash", "percent": 3, "message": "计算文件指纹并检查缓存..."})
            sha256 = compute_sha256(tmp_path)
            if cancel_event.is_set():
                raise AnalysisCancelledError("分析已取消")
            cached = load_report(cfg.resolved_data_dir, sha256, profile=prof.name)
            if not force_refresh and not qwen_only and cached is not None:
                events.put(
                    {
                        "type": "report",
                        "percent": 100,
                        "cached": True,
                        "report": cached.model_dump(mode="json"),
                    }
                )
                return

            if cancel_event.is_set():
                raise AnalysisCancelledError("分析已取消")
            events.put({"type": "status", "stage": "decode", "percent": 8, "message": "正在解码音频..."})
            bundle = load_audio_bundle(tmp_path, filename=filename, sha256=sha256)

            def _on_progress(ev: dict[str, object]) -> None:
                stage = str(ev.get("stage") or "")
                label = _STAGE_LABELS.get(stage, stage)
                if ev.get("type") == "download":
                    fname = str(ev.get("filename") or "模型文件")
                    events.put({**ev, "message": f"正在下载：{fname}"})
                    return
                raw_pct = int(ev.get("percent") or 0)
                # Scale pipeline stages into 10..95 so upload/decode/save stay monotonic.
                scaled = 10 + round(raw_pct * 0.85)
                status = str(ev.get("status") or "running")
                idx = ev.get("index")
                total = ev.get("total")
                if status == "running":
                    msg = f"正在运行：{label} ({idx}/{total})"
                elif status == "error":
                    msg = f"阶段异常（已跳过）：{label}"
                else:
                    msg = f"已完成：{label} ({idx}/{total})"
                events.put({**ev, "percent": scaled, "message": msg})

            runner = StageRunner(cfg, prof)
            if qwen_only and cached is not None and prof.stages.get("captioner_llm"):
                report = runner.rerun_captioner(
                    bundle,
                    cached,
                    on_progress=_on_progress,
                    cancel_event=cancel_event,
                )
            else:
                report = runner.run(
                    bundle,
                    on_progress=_on_progress,
                    cancel_event=cancel_event,
                )
            if cancel_event.is_set():
                raise AnalysisCancelledError("分析已取消")
            events.put({"type": "status", "stage": "save", "percent": 97, "message": "正在保存分析报告..."})
            save_report(cfg.resolved_data_dir, report)
            events.put(
                {
                    "type": "report",
                    "percent": 100,
                    "cached": False,
                    "report": report.model_dump(mode="json"),
                }
            )
        except AnalysisCancelledError:
            events.put({"type": "cancelled", "job_id": job_id, "message": "分析已取消"})
        except Exception as exc:
            events.put({"type": "error", "message": str(exc)})
        finally:
            with _ACTIVE_JOBS_LOCK:
                _ACTIVE_JOBS.pop(job_id, None)
            tmp_path.unlink(missing_ok=True)
            events.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _gen():
        while True:
            item = events.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(
        _gen(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/analyze", response_model=AnalysisReport)
def analyze_upload(
    file: UploadFile = File(...),
    profile: str = Form("fast_mvp"),
    force_refresh: bool = Form(False),
) -> AnalysisReport:
    cfg = load_runtime_config()
    try:
        prof = load_profile_config(profile)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=f"Unknown profile: {profile}") from exc

    suffix = Path(file.filename or "audio.bin").suffix
    max_bytes = cfg.runtime.max_upload_mb * 1024 * 1024
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tmp_path = Path(tf.name)
        written = 0
        try:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds max_upload_mb ({cfg.runtime.max_upload_mb} MB)",
                    )
                tf.write(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    try:
        sha256 = compute_sha256(tmp_path)
        if not force_refresh:
            cached = load_report(cfg.resolved_data_dir, sha256, profile=prof.name)
            if cached is not None:
                return cached

        bundle = load_audio_bundle(tmp_path, filename=file.filename or tmp_path.name, sha256=sha256)
        report = StageRunner(cfg, prof).run(bundle)
        save_report(cfg.resolved_data_dir, report)
        return report
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        tmp_path.unlink(missing_ok=True)
        try:
            file.file.close()
        except Exception:
            pass


@app.post("/api/v1/analyze/{job_id}/cancel")
def cancel_analyze_job(job_id: str) -> dict[str, object]:
    with _ACTIVE_JOBS_LOCK:
        ev = _ACTIVE_JOBS.get(job_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Job not found or already finished")
    ev.set()
    return {"job_id": job_id, "cancelled": True}


@app.get("/api/v1/models/status")
def get_models_status() -> dict[str, object]:
    return get_model_inventory(load_runtime_config())


@app.post("/api/v1/models/{model_id}/download")
def download_model_stream(model_id: str) -> StreamingResponse:
    if model_id not in VALID_MODEL_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")

    cfg = load_runtime_config()
    job_id = uuid.uuid4().hex
    cancel_event = threading.Event()
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS[job_id] = cancel_event

    events: queue.Queue[dict[str, object] | None] = queue.Queue()
    events.put({"type": "job", "job_id": job_id, "model_id": model_id})

    def _worker() -> None:
        try:
            inventory = download_model(
                model_id,
                cfg,
                on_progress=lambda ev: events.put(ev),
                cancel_event=cancel_event,
            )
            events.put({"type": "done", "model_id": model_id, "inventory": inventory})
        except ModelDownloadCancelledError as exc:
            events.put({"type": "cancelled", "model_id": model_id, "message": str(exc)})
        except Exception as exc:
            events.put({"type": "error", "model_id": model_id, "message": str(exc)})
        finally:
            with _ACTIVE_JOBS_LOCK:
                _ACTIVE_JOBS.pop(job_id, None)
            events.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _iter_ndjson():
        while True:
            item = events.get()
            if item is None:
                break
            yield json.dumps(item, ensure_ascii=False) + "\n"

    return StreamingResponse(
        _iter_ndjson(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/v1/models/downloads/{job_id}/cancel")
def cancel_model_download(job_id: str) -> dict[str, object]:
    with _ACTIVE_JOBS_LOCK:
        ev = _ACTIVE_JOBS.get(job_id)
    if ev is None:
        raise HTTPException(status_code=404, detail="Download job not found or already finished")
    ev.set()
    return {"job_id": job_id, "cancelled": True}


@app.delete("/api/v1/models/{model_id}")
def remove_model(model_id: str) -> dict[str, object]:
    cfg = load_runtime_config()
    try:
        return delete_model(model_id, cfg)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/reports")
def get_reports_list(limit: int = Query(100, ge=1, le=500)) -> dict[str, object]:
    cfg = load_runtime_config()
    return {"items": list_reports(cfg.resolved_data_dir, limit=limit)}


@app.get("/api/v1/reports/{sha256}", response_model=AnalysisReport)
def get_report(sha256: str, profile: str | None = None) -> AnalysisReport:
    cfg = load_runtime_config()
    try:
        report = load_report(cfg.resolved_data_dir, sha256, profile=profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@app.delete("/api/v1/reports/{sha256}")
def remove_report(sha256: str, profile: str | None = None) -> dict[str, int]:
    cfg = load_runtime_config()
    try:
        deleted = delete_report(cfg.resolved_data_dir, sha256, profile=profile)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if deleted == 0:
        raise HTTPException(status_code=404, detail="Report not found")
    return {"deleted": deleted}


@app.patch("/api/v1/reports/{sha256}/bpm-override", response_model=AnalysisReport)
def patch_bpm_override(sha256: str, body: BpmOverrideRequest) -> AnalysisReport:
    cfg = load_runtime_config()
    try:
        existing = load_report(cfg.resolved_data_dir, sha256)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if existing is None:
        raise HTTPException(status_code=404, detail="Report not found")
    updated_data = apply_bpm_override(existing.model_dump(mode="json"), body.multiplier)
    updated = AnalysisReport.model_validate(updated_data)
    save_report(cfg.resolved_data_dir, updated)
    return updated
