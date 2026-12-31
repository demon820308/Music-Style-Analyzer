"""StageRunner pipeline with strict error isolation and post-stage VRAM cleanup."""

from __future__ import annotations

import gc
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from msa.analyzers.base import AnalysisContext, AnalyzerProtocol
from msa.analyzers.captioner_llm import QwenOmniCaptioner
from msa.analyzers.dsp_metrics import DspMetricsAnalyzer
from msa.analyzers.key_tonality import KeyTonalityAnalyzer
from msa.analyzers.rhythm_beat import RhythmBeatAnalyzer
from msa.analyzers.separator_roformer import RoformerSeparatorAnalyzer
from msa.analyzers.structure_allin1 import StructureAllin1Analyzer
from msa.analyzers.tagger_discogs_onnx import DiscogsOnnxTagger
from msa.analyzers.tagger_muq_mulan import MuqMulanTagger
from msa.api.schemas import AnalysisReport, EngineError, RuntimeMeta, TrackInfo
from msa.core.audio_io import AudioBundle, load_audio_bundle
from msa.core.config import ProfileConfig, RuntimeConfig, load_profile_config, load_runtime_config
from msa.core.fusion import fuse_loudness, fuse_rhythm_and_key, fuse_structure, fuse_tags
from msa.core.hardware_probe import probe_hardware
from msa.exporters.ace_music_prompt import build_ace_music_prompt
from msa.exporters.json_export import save_report
from msa.models.mirror_manager import configure_torch_home, download_progress_scope


class AnalysisCancelledError(RuntimeError):
    """Raised when an active analysis job is cancelled between stages."""


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelledError("分析已取消")


def _release_device_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available() and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        pass


def build_default_analyzers(config: RuntimeConfig, profile: ProfileConfig) -> list[AnalyzerProtocol]:
    stages = profile.stages
    analyzers: list[AnalyzerProtocol] = []
    if stages.get("dsp_metrics"):
        analyzers.append(DspMetricsAnalyzer())
    if stages.get("key_tonality"):
        analyzers.append(KeyTonalityAnalyzer())
    if stages.get("rhythm_beat"):
        analyzers.append(RhythmBeatAnalyzer(checkpoint=config.models.beat_this))
    if stages.get("tagger_discogs_onnx"):
        analyzers.append(
            DiscogsOnnxTagger(
                effnet_filename=config.models.discogs_effnet_onnx,
                voice_inst_filename=config.models.voice_instrumental_onnx,
                patch_frames=config.windowing.discogs_patch_frames,
            )
        )
    if stages.get("structure_allin1"):
        analyzers.append(StructureAllin1Analyzer())
    if stages.get("tagger_muq_mulan"):
        analyzers.append(
            MuqMulanTagger(
                repo_id=config.models.muq_mulan,
                window_sec=config.windowing.muq_window_sec,
                hop_sec=config.windowing.muq_hop_sec,
                batch_size=config.windowing.muq_batch_size,
                max_windows=config.windowing.muq_max_windows,
                mirror_cfg=config.mirror,
            )
        )
    if stages.get("separator_roformer"):
        analyzers.append(
            RoformerSeparatorAnalyzer(
                model_dir=str(config.resolved_roformer_dir),
                model_name=config.models.roformer_model_name,
            )
        )
    if stages.get("captioner_llm"):
        analyzers.append(
            QwenOmniCaptioner(
                repo_id=profile.models.get("qwen2_5_omni_cuda") or config.models.qwen2_5_omni_cuda,
                max_slices=config.windowing.llm_max_slices,
                slice_max_sec=config.windowing.llm_slice_max_sec,
                mirror_cfg=config.mirror,
            )
        )
    return analyzers


class StageRunner:
    def __init__(self, config: RuntimeConfig, profile: ProfileConfig) -> None:
        self.config = config
        self.profile = profile

    def run(
        self,
        bundle: AudioBundle,
        *,
        analyzers: list[AnalyzerProtocol] | None = None,
        hw: dict[str, Any] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AnalysisReport:
        t0 = time.perf_counter()
        hw_info = hw or probe_hardware()
        configure_torch_home(self.config.resolved_data_dir)
        model_dir = self.config.resolved_data_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        ctx = AnalysisContext(config=self.config)
        errors: list[EngineError] = []
        model_versions: dict[str, str] = {}

        stage_list = analyzers if analyzers is not None else build_default_analyzers(self.config, self.profile)
        device_map = hw_info.get("modules") or {}
        total_stages = len(stage_list)

        def _emit(payload: dict[str, Any]) -> None:
            if on_progress is not None:
                try:
                    on_progress(payload)
                except Exception:
                    pass

        for idx, analyzer in enumerate(stage_list):
            _check_cancelled(cancel_event)
            stage_name = analyzer.name
            dev = str((device_map.get(stage_name) or {}).get("device") or "cpu")
            stage_t0 = time.perf_counter()
            _emit(
                {
                    "type": "progress",
                    "stage": stage_name,
                    "status": "running",
                    "index": idx + 1,
                    "total": total_stages,
                    "percent": round(idx / max(total_stages, 1) * 100),
                    "device": dev,
                }
            )
            stage_err: str | None = None
            try:
                with download_progress_scope(lambda dl: _emit({**dl, "stage": stage_name})):
                    analyzer.load(dev, model_dir)
                    result = analyzer.run(bundle, ctx)
                ctx.results[stage_name] = result.payload
                if result.model_version:
                    model_versions[stage_name] = result.model_version
            except Exception as exc:
                stage_err = f"{type(exc).__name__}: {exc}"
                ctx.results[stage_name] = None
                errors.append(
                    EngineError(
                        stage=stage_name,
                        error_type=type(exc).__name__,
                        message=str(exc),
                    )
                )
            finally:
                try:
                    analyzer.unload()
                except Exception:
                    pass
                if self.config.runtime.unload_after_stage:
                    _release_device_memory()
                _emit(
                    {
                        "type": "progress",
                        "stage": stage_name,
                        "status": "error" if stage_err else "done",
                        "index": idx + 1,
                        "total": total_stages,
                        "percent": round((idx + 1) / max(total_stages, 1) * 100),
                        "elapsed_sec": round(time.perf_counter() - stage_t0, 2),
                        **({"error": stage_err} if stage_err else {}),
                    }
                )

        _check_cancelled(cancel_event)
        rhythm_and_key = fuse_rhythm_and_key(ctx.results.get("rhythm_beat"), ctx.results.get("key_tonality"))
        loudness = fuse_loudness(ctx.results.get("dsp_metrics"))
        structure = fuse_structure(ctx.results.get("structure_allin1"), ctx.results.get("tagger_discogs_onnx"))
        tags = fuse_tags(ctx.results.get("tagger_discogs_onnx"), ctx.results.get("tagger_muq_mulan"))
        prompt = build_ace_music_prompt(
            rhythm_and_key,
            loudness,
            tags,
            llm_caption=ctx.results.get("captioner_llm"),
        )

        primary_device = "cuda:0" if hw_info.get("cuda_available") else ("mps" if hw_info.get("mps_available") else "cpu")
        return AnalysisReport(
            track=TrackInfo(
                sha256=bundle.sha256,
                filename=bundle.filename,
                duration_sec=bundle.duration_sec,
                sample_rate_hz=bundle.sample_rate,
                channels=bundle.channels,
                codec=bundle.codec,
            ),
            rhythm_and_key=rhythm_and_key,
            loudness_and_dynamics=loudness,
            structure=structure,
            tags=tags,
            stems=ctx.results.get("separator_roformer"),
            llm_caption=ctx.results.get("captioner_llm"),
            ace_music_prompt=prompt,
            engine_errors=errors,
            runtime_meta=RuntimeMeta(
                profile=self.profile.name,
                device=primary_device,
                elapsed_sec=round(time.perf_counter() - t0, 3),
                model_versions=model_versions,
            ),
        )

    def rerun_captioner(
        self,
        bundle: AudioBundle,
        existing: AnalysisReport,
        *,
        captioner: AnalyzerProtocol | None = None,
        hw: dict[str, Any] | None = None,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> AnalysisReport:
        """Re-run only captioner_llm and rebuild ace_music_prompt on an existing report."""
        _check_cancelled(cancel_event)
        t0 = time.perf_counter()
        hw_info = hw or probe_hardware()
        configure_torch_home(self.config.resolved_data_dir)
        model_dir = self.config.resolved_data_dir / "models"
        model_dir.mkdir(parents=True, exist_ok=True)

        analyzer: AnalyzerProtocol = captioner or QwenOmniCaptioner(
            repo_id=self.profile.models.get("qwen2_5_omni_cuda") or self.config.models.qwen2_5_omni_cuda,
            max_slices=self.config.windowing.llm_max_slices,
            slice_max_sec=self.config.windowing.llm_slice_max_sec,
            mirror_cfg=self.config.mirror,
        )
        dev = str(((hw_info.get("modules") or {}).get("captioner_llm") or {}).get("device") or "cpu")
        ctx = AnalysisContext(
            config=self.config,
            results={"structure_allin1": existing.structure.model_dump() if existing.structure else None},
        )

        def _emit(payload: dict[str, Any]) -> None:
            if on_progress is not None:
                try:
                    on_progress(payload)
                except Exception:
                    pass

        _emit({"type": "progress", "stage": "captioner_llm", "status": "running", "index": 1, "total": 1, "percent": 0, "device": dev})
        stage_err: str | None = None
        new_caption: Any = existing.llm_caption
        model_version: str | None = None
        errors = [e for e in existing.engine_errors if e.stage != "captioner_llm"]
        try:
            with download_progress_scope(lambda dl: _emit({**dl, "stage": "captioner_llm"})):
                analyzer.load(dev, model_dir)
                result = analyzer.run(bundle, ctx)
            new_caption = result.payload
            model_version = result.model_version
        except Exception as exc:
            stage_err = f"{type(exc).__name__}: {exc}"
            errors.append(EngineError(stage="captioner_llm", error_type=type(exc).__name__, message=str(exc)))
        finally:
            try:
                analyzer.unload()
            except Exception:
                pass
            if self.config.runtime.unload_after_stage:
                _release_device_memory()
            _emit(
                {
                    "type": "progress",
                    "stage": "captioner_llm",
                    "status": "error" if stage_err else "done",
                    "index": 1,
                    "total": 1,
                    "percent": 100,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    **({"error": stage_err} if stage_err else {}),
                }
            )

        _check_cancelled(cancel_event)
        updated = existing.model_copy(deep=True)
        updated.llm_caption = new_caption
        updated.engine_errors = errors
        updated.ace_music_prompt = build_ace_music_prompt(
            updated.rhythm_and_key,
            updated.loudness_and_dynamics,
            updated.tags,
            llm_caption=new_caption if isinstance(new_caption, dict) else None,
        )
        if updated.runtime_meta is not None:
            updated.runtime_meta.elapsed_sec = round(time.perf_counter() - t0, 3)
            if model_version:
                updated.runtime_meta.model_versions["captioner_llm"] = model_version
        return updated


def analyze_file(
    audio_path: Path,
    *,
    profile_name: str | None = None,
    config: RuntimeConfig | None = None,
    persist: bool = True,
) -> AnalysisReport:
    cfg = config or load_runtime_config()
    prof_name = profile_name or "fast_mvp"
    prof = load_profile_config(prof_name)
    bundle = load_audio_bundle(audio_path)
    report = StageRunner(cfg, prof).run(bundle)
    if persist:
        save_report(cfg.resolved_data_dir, report)
    return report


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python -m msa.core.pipeline <audio_file> [profile]", file=sys.stderr)
        raise SystemExit(2)
    target = Path(sys.argv[1])
    prof = sys.argv[2] if len(sys.argv) >= 3 else "fast_mvp"
    rep = analyze_file(target, profile_name=prof)
    print(json.dumps(rep.model_dump(mode="json"), indent=2, ensure_ascii=False))
