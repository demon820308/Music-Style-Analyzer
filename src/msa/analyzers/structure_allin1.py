"""Musical structure analyzer backed by all-in-one-infer (intro/verse/chorus/bridge/outro)."""

from __future__ import annotations

import contextlib
import io
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle


def compute_segment_rms_db(audio_mono: np.ndarray, sr: int, start_sec: float, end_sec: float) -> float | None:
    s = max(0, int(round(start_sec * sr)))
    e = min(len(audio_mono), int(round(end_sec * sr)))
    if e <= s:
        return None
    seg = audio_mono[s:e]
    rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    if rms <= 1e-9:
        return -90.0
    return round(float(20.0 * np.log10(rms)), 2)


def _match_style_hint(
    start_sec: float,
    end_sec: float,
    patch_timeline: list[dict[str, Any]] | None,
) -> str | None:
    if not patch_timeline:
        return None
    counts: dict[str, float] = {}
    for p in patch_timeline:
        ps = float(p.get("start_sec", 0.0))
        pe = float(p.get("end_sec", 0.0))
        overlap = min(end_sec, pe) - max(start_sec, ps)
        if overlap > 0:
            tag = str(p.get("top_tag") or "").replace("---", " ").replace("_", " ").strip()
            if tag:
                counts[tag] = counts.get(tag, 0.0) + overlap * float(p.get("score", 1.0))
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


class StructureAllin1Analyzer:
    name = "structure_allin1"

    def __init__(self, *, model_name: str = "harmonix-all") -> None:
        self._model_name = model_name
        self._device = "cpu"
        self._allin1: Any = None

    def load(self, device: str, model_dir: Path) -> None:
        import allin1_infer

        self._allin1 = allin1_infer
        self._device = "cuda" if device.startswith("cuda") else "cpu"

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        if self._allin1 is None:
            raise RuntimeError("StructureAllin1Analyzer not loaded")
        t0 = time.perf_counter()

        # Pass a temporary WAV when needed so allin1_infer gets a clean readable file path.
        tmp_path: Path | None = None
        target_path = bundle.path
        # allin1_infer only decodes wav/flac via soundfile; other formats fail on torchaudio>=2.11 without torchcodec.
        if target_path is None or not target_path.is_file() or target_path.suffix.lower() not in {".wav", ".flac"}:
            fd_dir = Path(tempfile.mkdtemp(prefix="msa_struct_"))
            tmp_path = fd_dir / "input.wav"
            sf.write(str(tmp_path), bundle.waveform, bundle.sample_rate, subtype="FLOAT")
            target_path = tmp_path

        try:
            with tempfile.TemporaryDirectory(prefix="msa_allin1_") as work_dir:
                kwargs = {
                    "paths": target_path,
                    "model": self._model_name,
                    "device": self._device,
                    "demix_dir": str(Path(work_dir) / "demix"),
                    "spec_dir": str(Path(work_dir) / "spec"),
                    "keep_byproducts": False,
                    "multiprocess": False,
                }
                result = self._run_with_hf_fallback(kwargs)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
                tmp_path.parent.rmdir()

        raw_segments = getattr(result, "segments", None) or []
        audio_mono = bundle.get_audio(bundle.sample_rate, mono=True)
        discogs_payload = context.results.get("tagger_discogs_onnx") or {}
        patch_timeline = discogs_payload.get("patch_timeline")

        segments: list[dict[str, Any]] = []
        for seg in raw_segments:
            label = str(getattr(seg, "label", None) or (seg.get("label") if isinstance(seg, dict) else "section"))
            start_sec = round(float(getattr(seg, "start", None) if not isinstance(seg, dict) else seg.get("start", 0.0)), 2)
            end_sec = round(float(getattr(seg, "end", None) if not isinstance(seg, dict) else seg.get("end", 0.0)), 2)
            if end_sec <= start_sec:
                continue
            segments.append(
                {
                    "label": label,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "rms_db": compute_segment_rms_db(audio_mono, bundle.sample_rate, start_sec, end_sec),
                    "top_style_hint": _match_style_hint(start_sec, end_sec, patch_timeline),
                }
            )

        return AnalyzerResult(
            payload={
                "source_model": f"all-in-one-infer:{self._model_name}",
                "segments": segments,
            },
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=f"all-in-one-infer:{self._model_name}",
        )

    def _run_with_hf_fallback(self, kwargs: dict[str, Any]) -> Any:
        from huggingface_hub import constants as hf_constants
        from huggingface_hub.errors import FileMetadataError, LocalEntryNotFoundError
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()

        def _call_quiet() -> Any:
            # Silence print/tqdm output to avoid OSError(22) on piped Windows stderr under Tauri.
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                return self._allin1.analyze(**kwargs)

        try:
            return _call_quiet()
        except (LocalEntryNotFoundError, FileMetadataError):
            if hf_constants.ENDPOINT.rstrip("/") == "https://huggingface.co":
                raise
            import allin1_infer.models.loaders as loaders

            orig_download = loaders.hf_hub_download

            def _official_download(*args: Any, **dl_kwargs: Any) -> str:
                dl_kwargs.setdefault("endpoint", "https://huggingface.co")
                return orig_download(*args, **dl_kwargs)

            loaders.hf_hub_download = _official_download
            try:
                return _call_quiet()
            finally:
                loaders.hf_hub_download = orig_download

    def unload(self) -> None:
        self._allin1 = None
