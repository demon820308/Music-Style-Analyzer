"""Deterministic acoustic metrics on native sample-rate stereo audio."""

from __future__ import annotations

import math
import time
from pathlib import Path

import librosa
import numpy as np
import pyloudnorm as pyln
from scipy.signal import resample_poly

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle

_BAND_DEFS: tuple[tuple[str, float, float], ...] = (
    ("sub_20_60hz", 20.0, 60.0),
    ("bass_60_250hz", 60.0, 250.0),
    ("low_mid_250_500hz", 250.0, 500.0),
    ("mid_500_2000hz", 500.0, 2000.0),
    ("upper_mid_2000_4000hz", 2000.0, 4000.0),
    ("presence_4000_6000hz", 4000.0, 6000.0),
    ("brilliance_6000_20000hz", 6000.0, 20000.0),
)


def _compute_lra_lu(stereo: np.ndarray, sr: int) -> float | None:
    """Approximate EBU R128 Loudness Range (P95 - P10 of gated 3s short-term loudness)."""
    win = int(round(3.0 * sr))
    hop = int(round(1.0 * sr))
    if stereo.shape[0] < win:
        return None
    meter = pyln.Meter(sr, block_size=min(0.4, 3.0))
    blocks: list[float] = []
    for start in range(0, stereo.shape[0] - win + 1, hop):
        val = float(meter.integrated_loudness(stereo[start : start + win]))
        if math.isfinite(val) and val > -70.0:
            blocks.append(val)
    if len(blocks) < 2:
        return None
    arr = np.asarray(blocks, dtype=np.float64)
    # Relative gate: -20 LU below ungated average power.
    avg_db = 10.0 * math.log10(float(np.mean(10.0 ** (arr / 10.0))))
    gated = arr[arr >= avg_db - 20.0]
    if gated.size < 2:
        return None
    return round(max(0.0, float(np.percentile(gated, 95) - np.percentile(gated, 10))), 2)


def _compute_true_peak_dbtp(audio: np.ndarray) -> float | None:
    if audio.size == 0:
        return None
    # 4x oversampling peak detection per DETAILED_PLAN.md §2.1.
    upsampled = resample_poly(audio, 4, 1, axis=0)
    peak = float(np.max(np.abs(upsampled)))
    if peak <= 1e-9 or not math.isfinite(peak):
        return None
    return round(20.0 * math.log10(peak), 2)


def _compute_stereo_width(audio: np.ndarray) -> float:
    if audio.ndim < 2 or audio.shape[1] < 2:
        return 0.0
    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    e_mid = float(np.mean(mid * mid))
    e_side = float(np.mean(side * side))
    denom = e_mid + e_side + 1e-12
    return round(float(np.clip(e_side / denom, 0.0, 1.0)), 4)


def _compute_band_energy_ratio(mono: np.ndarray, sr: int) -> dict[str, float]:
    n_fft = min(4096, max(512, 1 << (mono.size - 1).bit_length())) if mono.size >= 512 else 512
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size))
    hop = max(256, n_fft // 4)
    stft_mag = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop))
    power_mean = np.mean(stft_mag * stft_mag, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    raw: dict[str, float] = {}
    for name, f_lo, f_hi in _BAND_DEFS:
        hi = min(f_hi, sr * 0.5)
        mask = (freqs >= f_lo) & (freqs < hi)
        raw[name] = float(np.sum(power_mean[mask])) if np.any(mask) else 0.0

    total = sum(raw.values())
    if total <= 1e-15:
        return {name: 0.0 for name, _, _ in _BAND_DEFS}
    return {name: round(val / total, 4) for name, val in raw.items()}


def _compute_dynamic_complexity(mono: np.ndarray, sr: int) -> float | None:
    if mono.size < sr:
        return None
    rms = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]
    active = rms[rms > 1e-5]
    if active.size < 4:
        return 0.0
    db = 20.0 * np.log10(active)
    # Map std of frame loudness (~0..15 dB) into [0, 1].
    return round(float(np.clip(np.std(db) / 15.0, 0.0, 1.0)), 4)


class DspMetricsAnalyzer:
    name = "dsp_metrics"

    def load(self, device: str, model_dir: Path) -> None:
        return None

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        t0 = time.perf_counter()
        warnings: list[str] = []
        audio = bundle.waveform
        sr = bundle.sample_rate
        mono = bundle.get_audio(sr, mono=True)

        # Integrated loudness (BS.1770-4) requires >= 0.4s default block size.
        integrated_lufs: float | None = None
        if audio.shape[0] >= int(round(0.4 * sr)):
            try:
                meter = pyln.Meter(sr)
                lufs = float(meter.integrated_loudness(audio))
                if math.isfinite(lufs):
                    integrated_lufs = round(lufs, 2)
                else:
                    warnings.append("integrated_lufs is non-finite (near-silent signal)")
            except Exception as exc:
                warnings.append(f"integrated_lufs failed: {exc}")
        else:
            warnings.append("audio shorter than 0.4s; integrated_lufs skipped")

        # shortcut: HPSS runs on 22.05kHz mono to keep memory/time bounded on 4-10 min 48kHz FLACs.
        hpss_sr = min(sr, 22050)
        mono_hpss = bundle.get_audio(hpss_sr, mono=True)
        harm, perc = librosa.effects.hpss(mono_hpss)
        rms_h = float(np.sqrt(np.mean(harm * harm) + 1e-12))
        rms_p = float(np.sqrt(np.mean(perc * perc) + 1e-12))
        hpss_ratio = round(rms_h / rms_p, 4) if rms_p > 1e-6 else None

        payload = {
            "integrated_lufs": integrated_lufs,
            "loudness_range_lu": _compute_lra_lu(audio, sr),
            "true_peak_dbtp": _compute_true_peak_dbtp(audio),
            "dynamic_complexity": _compute_dynamic_complexity(mono, sr),
            "stereo_width": _compute_stereo_width(audio),
            "harmonic_percussive_ratio": hpss_ratio,
            "band_energy_ratio": _compute_band_energy_ratio(mono, sr),
        }
        return AnalyzerResult(
            payload=payload,
            warnings=warnings,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version="dsp_v1",
        )

    def unload(self) -> None:
        return None
