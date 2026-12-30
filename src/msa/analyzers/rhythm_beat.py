"""Beat This! rhythm, BPM candidate, stability, and time-signature analyzer."""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle


def _pop_tempo_prior(bpm: float) -> float:
    """Soft prior favoring common 60-160 BPM musical tempo range."""
    if 60.0 <= bpm <= 160.0:
        return 1.0
    if 45.0 <= bpm < 60.0 or 160.0 < bpm <= 190.0:
        return 0.45
    return 0.15


def build_bpm_candidates(primary_bpm: float) -> list[dict[str, Any]]:
    raw = [
        ("primary", primary_bpm, 1.0 * _pop_tempo_prior(primary_bpm)),
        ("double_time", primary_bpm * 2.0, 0.35 * _pop_tempo_prior(primary_bpm * 2.0)),
        ("half_time", primary_bpm * 0.5, 0.35 * _pop_tempo_prior(primary_bpm * 0.5)),
    ]
    total = sum(w for _, _, w in raw) or 1.0
    return [
        {"value": round(float(v), 2), "confidence": round(float(w / total), 4), "label": lbl}
        for lbl, v, w in raw
    ]


def _infer_time_signature(beats: np.ndarray, downbeats: np.ndarray) -> str | None:
    if beats.size < 4 or downbeats.size < 2:
        return None
    counts: list[int] = []
    for d0, d1 in zip(downbeats[:-1], downbeats[1:]):
        n = int(np.sum((beats >= d0 - 0.05) & (beats < d1 - 0.05)))
        if 2 <= n <= 7:
            counts.append(n)
    if not counts:
        return None
    mode, freq = Counter(counts).most_common(1)[0]
    if freq / len(counts) < 0.45:
        return None
    if mode == 6:
        return "6/8"
    return f"{mode}/4"


class RhythmBeatAnalyzer:
    name = "rhythm_beat"

    def __init__(self, checkpoint: str = "final0") -> None:
        self._checkpoint = checkpoint
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, device: str, model_dir: Path) -> None:
        from beat_this.inference import Audio2Beats

        self._device = device
        self._model = Audio2Beats(checkpoint_path=self._checkpoint, device=device, dbn=False)

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        if self._model is None:
            raise RuntimeError("RhythmBeatAnalyzer not loaded")
        t0 = time.perf_counter()
        mono = bundle.get_audio(bundle.sample_rate, mono=True)
        beats_raw, downbeats_raw = self._model(mono, bundle.sample_rate)
        beats = np.asarray(beats_raw, dtype=np.float64)
        downbeats = np.asarray(downbeats_raw, dtype=np.float64)

        if beats.size < 2:
            return AnalyzerResult(
                payload={
                    "bpm": None,
                    "bpm_candidates": [],
                    "tempo_stability": None,
                    "time_signature": None,
                    "beats_sec": beats.tolist(),
                    "downbeats_sec": downbeats.tolist(),
                },
                warnings=["insufficient beats detected"],
                elapsed_sec=round(time.perf_counter() - t0, 3),
                model_version=f"beat_this:{self._checkpoint}",
            )

        ibis = np.diff(beats)
        ibis = ibis[(ibis > 0.1) & (ibis < 3.0)]
        if ibis.size == 0:
            raise RuntimeError("No valid inter-beat intervals detected")

        median_ibi = float(np.median(ibis))
        bpm = round(60.0 / median_ibi, 2)
        cv = float(np.std(ibis) / max(float(np.mean(ibis)), 1e-6))
        stability = round(float(np.clip(1.0 - cv, 0.0, 1.0)), 4)

        return AnalyzerResult(
            payload={
                "bpm": bpm,
                "bpm_candidates": build_bpm_candidates(bpm),
                "tempo_stability": stability,
                "time_signature": _infer_time_signature(beats, downbeats),
                "beats_sec": [round(float(x), 3) for x in beats],
                "downbeats_sec": [round(float(x), 3) for x in downbeats],
            },
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=f"beat_this:{self._checkpoint}",
        )

    def unload(self) -> None:
        self._model = None
