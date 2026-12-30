from __future__ import annotations

from pathlib import Path

import numpy as np
import pyloudnorm as pyln

from msa.analyzers.base import AnalysisContext
from msa.analyzers.dsp_metrics import DspMetricsAnalyzer
from msa.core.audio_io import AudioBundle
from msa.core.config import RuntimeConfig


def _make_bundle(stereo: np.ndarray, sr: int = 48000) -> AudioBundle:
    return AudioBundle(
        sha256="0" * 64,
        filename="test.wav",
        path=Path("test.wav"),
        waveform=np.ascontiguousarray(stereo, dtype=np.float32),
        sample_rate=sr,
        channels=int(stereo.shape[1]),
        duration_sec=round(stereo.shape[0] / sr, 3),
        codec="pcm_f32le",
    )


def test_dsp_metrics_loudness_true_peak_and_stereo_width() -> None:
    sr = 48000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    sine = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    mono_stereo = np.stack([sine, sine], axis=1)

    meter = pyln.Meter(sr)
    normalized = pyln.normalize.loudness(mono_stereo, meter.integrated_loudness(mono_stereo), -14.0)

    analyzer = DspMetricsAnalyzer()
    ctx = AnalysisContext(config=RuntimeConfig())
    res = analyzer.run(_make_bundle(normalized, sr), ctx)
    assert res.payload is not None
    p = res.payload

    assert abs(p["integrated_lufs"] - (-14.0)) < 0.3
    assert p["true_peak_dbtp"] is not None and p["true_peak_dbtp"] < 0.0
    assert p["stereo_width"] == 0.0
    band_sum = sum(p["band_energy_ratio"].values())
    assert abs(band_sum - 1.0) < 0.02
    assert p["band_energy_ratio"]["mid_500_2000hz"] > 0.9

    # Out-of-phase L/R yields maximal stereo width ~1.0.
    wide = np.stack([sine, -sine], axis=1)
    res_wide = analyzer.run(_make_bundle(wide, sr), ctx)
    assert res_wide.payload is not None
    assert res_wide.payload["stereo_width"] > 0.99
