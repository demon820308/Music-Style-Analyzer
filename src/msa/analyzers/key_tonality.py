"""CQT chroma key estimation with Krumhansl-Schmuckler profiles and Camelot mapping."""

from __future__ import annotations

import time
from pathlib import Path

import librosa
import numpy as np

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle

_PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")

_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)

_CAMELOT_MAJOR = {
    "C": "8B", "C#": "3B", "D": "10B", "D#": "5B", "E": "12B", "F": "7B",
    "F#": "2B", "G": "9B", "G#": "4B", "A": "11B", "A#": "6B", "B": "1B",
}
_CAMELOT_MINOR = {
    "C": "5A", "C#": "12A", "D": "7A", "D#": "2A", "E": "9A", "F": "4A",
    "F#": "11A", "G": "6A", "G#": "1A", "A": "8A", "A#": "3A", "B": "10A",
}


class KeyTonalityAnalyzer:
    name = "key_tonality"

    def load(self, device: str, model_dir: Path) -> None:
        return None

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        t0 = time.perf_counter()
        sr = min(bundle.sample_rate, 22050)
        mono = bundle.get_audio(sr, mono=True)
        if mono.size < sr:
            return AnalyzerResult(
                payload={"key": None, "camelot": None, "key_confidence": None},
                warnings=["audio shorter than 1s; key estimation skipped"],
                elapsed_sec=round(time.perf_counter() - t0, 3),
                model_version="ks_cqt_v1",
            )

        chroma = librosa.feature.chroma_cqt(y=mono, sr=sr, hop_length=512)
        profile = np.mean(chroma, axis=1).astype(np.float64)
        if float(np.std(profile)) < 1e-8:
            return AnalyzerResult(
                payload={"key": None, "camelot": None, "key_confidence": None},
                warnings=["flat chroma; key estimation unavailable"],
                elapsed_sec=round(time.perf_counter() - t0, 3),
                model_version="ks_cqt_v1",
            )

        scores: list[tuple[float, str, str]] = []
        for idx, pc in enumerate(_PITCH_CLASSES):
            maj_corr = float(np.corrcoef(profile, np.roll(_MAJOR_PROFILE, idx))[0, 1])
            min_corr = float(np.corrcoef(profile, np.roll(_MINOR_PROFILE, idx))[0, 1])
            scores.append((maj_corr, f"{pc} major", _CAMELOT_MAJOR[pc]))
            scores.append((min_corr, f"{pc} minor", _CAMELOT_MINOR[pc]))

        scores.sort(key=lambda item: item[0], reverse=True)
        best_corr, best_key, best_camelot = scores[0]
        # Blend correlation magnitude and margin over runner-up into [0, 1].
        margin = max(0.0, best_corr - scores[1][0])
        confidence = round(float(np.clip(0.5 * max(0.0, best_corr) + 2.5 * margin, 0.0, 1.0)), 4)

        return AnalyzerResult(
            payload={"key": best_key, "camelot": best_camelot, "key_confidence": confidence},
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version="ks_cqt_v1",
        )

    def unload(self) -> None:
        return None
