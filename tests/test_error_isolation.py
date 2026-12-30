from __future__ import annotations

from pathlib import Path

import numpy as np

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.analyzers.dsp_metrics import DspMetricsAnalyzer
from msa.core.audio_io import AudioBundle
from msa.core.config import ProfileConfig, RuntimeConfig
from msa.core.pipeline import StageRunner


class _BoomAnalyzer:
    name = "tagger_discogs_onnx"

    def load(self, device: str, model_dir: Path) -> None:
        return None

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        raise RuntimeError("simulated onnx failure")

    def unload(self) -> None:
        return None


def test_stage_runner_isolates_analyzer_failure(tmp_path: Path) -> None:
    sr = 44100
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    wave = np.stack([0.2 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1)
    bundle = AudioBundle(
        sha256="c" * 64,
        filename="iso.wav",
        path=tmp_path / "iso.wav",
        waveform=wave,
        sample_rate=sr,
        channels=2,
        duration_sec=1.5,
        codec="pcm_f32le",
    )
    cfg = RuntimeConfig()
    cfg.paths.data_dir = str(tmp_path)
    prof = ProfileConfig(name="fast_mvp", stages={"dsp_metrics": True, "tagger_discogs_onnx": True})
    events: list[dict] = []
    report = StageRunner(cfg, prof).run(
        bundle,
        analyzers=[DspMetricsAnalyzer(), _BoomAnalyzer()],
        hw={"cuda_available": False, "mps_available": False, "modules": {}},
        on_progress=events.append,
    )

    assert report.loudness_and_dynamics is not None
    assert report.tags is None
    assert len(report.engine_errors) == 1
    assert report.engine_errors[0].stage == "tagger_discogs_onnx"
    assert report.engine_errors[0].error_type == "RuntimeError"
    assert "simulated onnx failure" in report.engine_errors[0].message
    assert [(e["stage"], e["status"]) for e in events] == [
        ("dsp_metrics", "running"),
        ("dsp_metrics", "done"),
        ("tagger_discogs_onnx", "running"),
        ("tagger_discogs_onnx", "error"),
    ]
    assert events[-1]["percent"] == 100
