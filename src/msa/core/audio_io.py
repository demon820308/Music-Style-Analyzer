"""Audio decoding, SHA-256 fingerprinting, ffprobe tag extraction, and lazy resampling."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from msa.core.config import load_runtime_config
from msa.core.platform_paths import resolve_binary


def compute_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_bpm(val: float) -> float | None:
    if not np.isfinite(val) or val <= 0:
        return None
    while val < 40.0:
        val *= 2.0
    while val > 240.0:
        val /= 2.0
    return round(float(val), 2)


def _resolve_tool(name: str, configured_path: str | None = None) -> str | None:
    cfg_path = configured_path
    if cfg_path is None:
        try:
            cfg_path = load_runtime_config().paths.ffmpeg_path
        except Exception:
            cfg_path = ""
    found = resolve_binary(name, configured_path=cfg_path)  # type: ignore[arg-type]
    return str(found) if found is not None else None


def probe_audio_metadata(audio_path: Path, *, ffprobe_path: str | None = None) -> dict[str, Any]:
    """Extract container/stream info and embedded tags via ffprobe (adapted from ACE-Music llm_assistant.py)."""
    ffprobe = _resolve_tool("ffprobe", ffprobe_path)
    if not ffprobe or not audio_path.is_file():
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                "-select_streams",
                "a:0",
                str(audio_path),
            ],
            capture_output=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return {}
        data = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
        fmt = data.get("format") or {}
        streams = data.get("streams") or []
        stream = streams[0] if streams else {}
        tags = {str(k).lower(): str(v).strip() for k, v in (fmt.get("tags") or {}).items() if str(v).strip()}
        for k, v in (stream.get("tags") or {}).items():
            lk = str(k).lower()
            if lk not in tags and str(v).strip():
                tags[lk] = str(v).strip()

        out: dict[str, Any] = {}
        if stream.get("codec_name"):
            out["codec"] = str(stream["codec_name"])
        if stream.get("sample_rate"):
            out["sample_rate_hz"] = int(stream["sample_rate"])
        if stream.get("channels"):
            out["channels"] = int(stream["channels"])
        if fmt.get("duration"):
            out["duration_sec"] = round(float(fmt["duration"]), 3)
        if tags.get("genre"):
            out["tag_genre"] = tags["genre"]
        bpm_raw = tags.get("bpm") or tags.get("tbpm")
        if bpm_raw:
            match = re.search(r"\d+(?:\.\d+)?", bpm_raw)
            if match:
                sanitized = _sanitize_bpm(float(match.group(0)))
                if sanitized is not None:
                    out["tag_bpm"] = sanitized
        lyrics = tags.get("lyrics") or tags.get("unsyncedlyrics")
        if lyrics:
            out["embedded_lyrics"] = lyrics[:4000]
        return out
    except Exception:
        return {}


def _decode_via_ffmpeg_f32(
    path: Path, sample_rate: int, channels: int, *, ffmpeg_path: str | None = None
) -> np.ndarray:
    """Decode audio to float32 PCM preserving native sample rate and channel count."""
    ffmpeg = _resolve_tool("ffmpeg", ffmpeg_path)
    if not ffmpeg:
        raise RuntimeError(f"无法解码音频且未找到 ffmpeg: {path.name}")
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(err or f"ffmpeg decode failed ({proc.returncode}) for {path.name}")
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    frames = raw.size // channels
    if frames <= 0:
        raise RuntimeError(f"ffmpeg decoded empty audio for {path.name}")
    return np.ascontiguousarray(raw[: frames * channels].reshape(frames, channels), dtype=np.float32)


@dataclass
class AudioBundle:
    """Immutable original-SR stereo/multichannel audio container with lazy resampled views."""

    sha256: str
    filename: str
    path: Path
    waveform: np.ndarray  # float32, shape [samples, channels], original sample rate
    sample_rate: int
    channels: int
    duration_sec: float
    codec: str
    tags: dict[str, Any] = field(default_factory=dict)
    _cache: dict[tuple[int, bool], np.ndarray] = field(default_factory=dict, repr=False)

    def get_audio(self, target_sr: int | None = None, *, mono: bool = False) -> np.ndarray:
        """Return float32 array at target_sr; shape [samples] if mono else [samples, channels]."""
        sr = int(target_sr or self.sample_rate)
        key = (sr, bool(mono))
        if key in self._cache:
            return self._cache[key]

        data = self.waveform
        if mono:
            arr = data.mean(axis=1) if data.ndim == 2 and data.shape[1] > 1 else data.reshape(-1)
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            if sr != self.sample_rate:
                arr = np.ascontiguousarray(soxr.resample(arr, self.sample_rate, sr, quality="HQ"), dtype=np.float32)
        else:
            if sr != self.sample_rate:
                arr = np.ascontiguousarray(soxr.resample(data, self.sample_rate, sr, quality="HQ"), dtype=np.float32)
            else:
                arr = data

        self._cache[key] = arr
        return arr


def load_audio_bundle(path: Path, *, filename: str | None = None, sha256: str | None = None) -> AudioBundle:
    """Load audio preserving native sample rate and channels (soundfile first, ffmpeg fallback)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {path}")

    digest = sha256 or compute_sha256(path)
    meta = probe_audio_metadata(path)
    codec = str(meta.get("codec") or path.suffix.lstrip(".").lower() or "unknown")

    waveform: np.ndarray | None = None
    sample_rate: int | None = None
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size > 0 and sr > 0:
            waveform = np.ascontiguousarray(data, dtype=np.float32)
            sample_rate = int(sr)
    except Exception:
        waveform = None

    if waveform is None or sample_rate is None:
        sr = int(meta.get("sample_rate_hz") or 44100)
        ch = max(1, int(meta.get("channels") or 2))
        waveform = _decode_via_ffmpeg_f32(path, sr, ch)
        sample_rate = sr

    if waveform.shape[0] == 0 or sample_rate <= 0:
        raise RuntimeError(f"Decoded empty audio from {path.name}")

    channels = int(waveform.shape[1])
    duration_sec = round(float(waveform.shape[0]) / float(sample_rate), 3)
    tags = {k: v for k, v in meta.items() if k in ("tag_genre", "tag_bpm", "embedded_lyrics")}

    return AudioBundle(
        sha256=digest,
        filename=filename or path.name,
        path=path,
        waveform=waveform,
        sample_rate=sample_rate,
        channels=channels,
        duration_sec=duration_sec,
        codec=codec,
        tags=tags,
    )
