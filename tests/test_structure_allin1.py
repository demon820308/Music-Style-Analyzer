from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from msa.analyzers.base import AnalysisContext
from msa.analyzers.structure_allin1 import StructureAllin1Analyzer
from msa.core.audio_io import AudioBundle
from msa.core.config import RuntimeConfig


def _make_bundle(path: Path) -> AudioBundle:
    sr = 16000
    t = np.linspace(0.0, 0.25, int(sr * 0.25), endpoint=False, dtype=np.float32)
    wave = np.stack([0.1 * np.sin(2.0 * np.pi * 440.0 * t)] * 2, axis=1)
    return AudioBundle(
        sha256="a" * 64,
        filename=path.name,
        path=path,
        waveform=wave,
        sample_rate=sr,
        channels=2,
        duration_sec=0.25,
        codec=path.suffix.lstrip(".") or "pcm_f32le",
    )


def _run_with_stub(bundle: AudioBundle) -> tuple[Path, int]:
    seen: dict[str, object] = {}

    def fake_analyze(**kwargs):
        p = Path(kwargs["paths"])
        seen["path"] = p
        seen["sr"] = sf.info(str(p)).samplerate
        return SimpleNamespace(segments=[])

    analyzer = StructureAllin1Analyzer()
    analyzer._allin1 = SimpleNamespace(analyze=fake_analyze)
    analyzer.run(bundle, AnalysisContext(config=RuntimeConfig()))
    return seen["path"], seen["sr"]  # type: ignore[return-value]


def test_non_wav_uses_temp_wav_and_cleans_up(tmp_path: Path) -> None:
    src = tmp_path / "song.m4a"
    src.write_bytes(b"fake-m4a")
    passed_path, sr = _run_with_stub(_make_bundle(src))

    assert passed_path != src
    assert passed_path.suffix == ".wav"
    assert sr == 16000
    assert not passed_path.exists()
    assert not passed_path.parent.exists()


def test_wav_passes_path_directly(tmp_path: Path) -> None:
    src = tmp_path / "song.wav"
    bundle = _make_bundle(src)
    sf.write(str(src), bundle.waveform, bundle.sample_rate, subtype="FLOAT")
    passed_path, sr = _run_with_stub(bundle)

    assert passed_path == src
    assert sr == 16000
