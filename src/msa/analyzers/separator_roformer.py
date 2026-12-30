"""BS-RoFormer 2-stem (vocals / instrumental) separator reusing local weights."""

from __future__ import annotations

import contextlib
import io
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle


def _rms_db(path: Path) -> float | None:
    try:
        data, _ = sf.read(str(path), dtype="float32", always_2d=True)
        rms = float(np.sqrt(np.mean(np.square(data))))
        if rms <= 1e-9:
            return -90.0
        return round(20.0 * float(np.log10(rms)), 2)
    except Exception:
        return None


def _classify_stem(filename: str) -> str | None:
    low = filename.lower()
    if "vocal" in low:
        return "vocals"
    if "instrumental" in low or "no_vocal" in low or "accompaniment" in low:
        return "instrumental"
    return None


class RoformerSeparatorAnalyzer:
    name = "separator_roformer"

    def __init__(self, model_dir: str, model_name: str) -> None:
        self.model_dir = Path(model_dir)
        self.model_name = model_name
        self._sep: Any = None
        self._output_root: Path | None = None
        self._device = "cpu"

    def load(self, device: str, model_dir: Path) -> None:
        self._device = device
        self._output_root = model_dir.parent / "stems"
        ckpt_path = self.model_dir / self.model_name
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"BS-RoFormer checkpoint not found: {ckpt_path}")

        from audio_separator.separator import Separator

        self._sep_cls = Separator

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        t0 = time.perf_counter()
        if self._output_root is None:
            raise RuntimeError("RoformerSeparatorAnalyzer.load() must be called before run()")

        out_dir = self._output_root / bundle.sha256
        out_dir.mkdir(parents=True, exist_ok=True)

        src_path = bundle.path
        tmp_wav: Path | None = None
        if not src_path.is_file():
            tmp_wav = out_dir / "_input.wav"
            sf.write(str(tmp_wav), bundle.waveform, bundle.sample_rate)
            src_path = tmp_wav

        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sep = self._sep_cls(
                    model_file_dir=str(self.model_dir),
                    output_dir=str(out_dir),
                    output_format="WAV",
                    use_autocast=(self._device == "cuda"),
                )
                self._sep = sep
                sep.load_model(model_filename=self.model_name)
                outputs = sep.separate(str(src_path))
        finally:
            if tmp_wav is not None and tmp_wav.exists():
                tmp_wav.unlink(missing_ok=True)

        stems: dict[str, dict[str, Any]] = {}
        for rel_or_abs in outputs or []:
            p = Path(rel_or_abs)
            if not p.is_absolute():
                p = out_dir / p
            role = _classify_stem(p.name)
            if role is None:
                continue
            stems[role] = {
                "path": str(p),
                "filename": p.name,
                "rms_db": _rms_db(p),
            }

        vocal_ratio: float | None = None
        v_db = (stems.get("vocals") or {}).get("rms_db")
        i_db = (stems.get("instrumental") or {}).get("rms_db")
        if v_db is not None and i_db is not None:
            v_pow = 10.0 ** (v_db / 10.0)
            i_pow = 10.0 ** (i_db / 10.0)
            denom = v_pow + i_pow
            if denom > 0:
                vocal_ratio = round(v_pow / denom, 4)

        payload: dict[str, Any] = {
            "source_model": self.model_name,
            "stems": stems,
            "vocal_energy_ratio": vocal_ratio,
        }
        return AnalyzerResult(
            payload=payload,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=self.model_name,
        )

    def unload(self) -> None:
        self._sep = None
