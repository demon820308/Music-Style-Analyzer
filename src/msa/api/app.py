from __future__ import annotations

import json
import queue
import tempfile
import threading
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from msa.api.schemas import AnalysisReport, HardwareResponse
from msa.core.audio_io import compute_sha256, load_audio_bundle
from msa.core.config import load_profile_config, load_runtime_config
from msa.core.hardware_probe import probe_hardware
from msa.core.pipeline import StageRunner
from msa.exporters.ace_music_prompt import apply_bpm_override
from msa.exporters.json_export import load_report, save_report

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
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["*"],
)


class BpmOverrideRequest(BaseModel):
    multiplier: float = Field(..., ge=0.25, le=4.0)


@app.get("/api/v1/health")
def get_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/v1/system/hardware", response_model=HardwareResponse)
def get_system_hardware() -> HardwareResponse:
    return HardwareResponse.model_validate(probe_hardware())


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

    events: queue.Queue[dict[str, object] | None] = queue.Queue()

    def _worker() -> None:
        try:
            events.put({"type": "status", "stage": "hash", "percent": 3, "message": "计算文件指纹并检查缓存..."})
            sha256 = compute_sha256(tmp_path)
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
                report = runner.rerun_captioner(bundle, cached, on_progress=_on_progress)
            else:
                report = runner.run(bundle, on_progress=_on_progress)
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
        except Exception as exc:
            events.put({"type": "error", "message": str(exc)})
        finally:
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


@app.get("/api/v1/reports/{sha256}", response_model=AnalysisReport)
def get_report(sha256: str) -> AnalysisReport:
    cfg = load_runtime_config()
    report = load_report(cfg.resolved_data_dir, sha256)
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found")
    return report


@app.patch("/api/v1/reports/{sha256}/bpm-override", response_model=AnalysisReport)
def patch_bpm_override(sha256: str, body: BpmOverrideRequest) -> AnalysisReport:
    cfg = load_runtime_config()
    existing = load_report(cfg.resolved_data_dir, sha256)
    if existing is None:
        raise HTTPException(status_code=404, detail="Report not found")
    updated_data = apply_bpm_override(existing.model_dump(mode="json"), body.multiplier)
    updated = AnalysisReport.model_validate(updated_data)
    save_report(cfg.resolved_data_dir, updated)
    return updated
