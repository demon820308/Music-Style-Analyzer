"""Discogs-EffNet ONNX genre & voice/instrumental tagger (strict log10 mel preprocessing)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle
from msa.core.hardware_probe import prepare_onnx_cuda_dlls


def compute_discogs_mel(audio_16k: np.ndarray) -> np.ndarray:
    """Compute Discogs-EffNet log10 mel spectrogram [T, 96] per MTG/essentia #1471."""
    if audio_16k.ndim != 1:
        raise ValueError(f"Expected 1D mono 16kHz audio, got shape {audio_16k.shape}")
    l_mels = librosa.feature.melspectrogram(
        y=np.ascontiguousarray(audio_16k, dtype=np.float32),
        sr=16000,
        n_fft=512,
        hop_length=256,
        n_mels=96,
    )
    return np.log10(10000.0 * l_mels + 1.0).T.astype(np.float32)


def slice_nonoverlapping_patches(
    mel: np.ndarray,
    patch_frames: int = 128,
) -> np.ndarray:
    """Slice [T, 96] mel into [N, patch_frames, 96], dropping incomplete tail."""
    if mel.ndim != 2 or mel.shape[1] != 96:
        raise ValueError(f"Expected mel shape [T, 96], got {mel.shape}")
    n_patches = mel.shape[0] // patch_frames
    if n_patches <= 0:
        return np.empty((0, patch_frames, 96), dtype=np.float32)
    trimmed = mel[: n_patches * patch_frames]
    return np.ascontiguousarray(trimmed.reshape(n_patches, patch_frames, 96), dtype=np.float32)


class DiscogsOnnxTagger:
    name = "tagger_discogs_onnx"

    def __init__(
        self,
        *,
        effnet_filename: str = "discogs-effnet-bsdynamic-1.onnx",
        voice_inst_filename: str = "voice_instrumental-discogs-effnet-1.onnx",
        labels_filename: str = "discogs_400_labels.json",
        patch_frames: int = 128,
        top_k: int = 10,
    ) -> None:
        self._effnet_filename = effnet_filename
        self._voice_inst_filename = voice_inst_filename
        self._labels_filename = labels_filename
        self._patch_frames = patch_frames
        self._top_k = top_k

        self._effnet_sess: Any = None
        self._voice_sess: Any = None
        self._labels: list[str] = []
        self._active_provider: str | None = None
        self._warnings: list[str] = []

    def _resolve_model_file(self, model_dir: Path, filename: str) -> Path:
        for candidate in (model_dir / "discogs" / filename, model_dir / filename):
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Missing ONNX model/label asset '{filename}' under {model_dir} (run mirror download first)"
        )

    def load(self, device: str, model_dir: Path) -> None:
        self._warnings = prepare_onnx_cuda_dlls()
        import onnxruntime as ort

        effnet_path = self._resolve_model_file(model_dir, self._effnet_filename)
        labels_path = self._resolve_model_file(model_dir, self._labels_filename)
        raw_labels = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(raw_labels, dict):
            self._labels = list(raw_labels.get("classes") or raw_labels.get("labels") or [])
        else:
            self._labels = list(raw_labels)
        if not self._labels:
            raise ValueError(f"Empty label list in {labels_path}")

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self._effnet_sess = ort.InferenceSession(str(effnet_path), providers=providers)
        active = self._effnet_sess.get_providers()
        self._active_provider = active[0] if active else "unknown"
        if device.startswith("cuda") and "CUDAExecutionProvider" not in active:
            self._warnings.append(f"CUDAExecutionProvider unavailable; fell back to {active}")

        # Optional companion head for voice/instrumental probability.
        try:
            vi_path = self._resolve_model_file(model_dir, self._voice_inst_filename)
            self._voice_sess = ort.InferenceSession(str(vi_path), providers=providers)
        except FileNotFoundError:
            self._voice_sess = None
            self._warnings.append(f"optional head missing: {self._voice_inst_filename}")

    def _run_effnet(self, patches: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        input_name = self._effnet_sess.get_inputs()[0].name
        outputs = self._effnet_sess.run(None, {input_name: patches})
        out_names = [o.name.lower() for o in self._effnet_sess.get_outputs()]

        probs: np.ndarray | None = None
        embeddings: np.ndarray | None = None
        for name, arr in zip(out_names, outputs):
            if "embed" in name or arr.shape[-1] == 1280:
                embeddings = np.asarray(arr, dtype=np.float32)
            elif "activ" in name or arr.shape[-1] == len(self._labels):
                probs = np.asarray(arr, dtype=np.float32)
        if probs is None:
            probs = np.asarray(outputs[0], dtype=np.float32)
        if probs.shape[-1] != len(self._labels):
            raise ValueError(
                f"Model output dim {probs.shape[-1]} != labels length {len(self._labels)} (version mismatch)"
            )
        return probs, embeddings

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        if self._effnet_sess is None:
            raise RuntimeError("DiscogsOnnxTagger not loaded")
        t0 = time.perf_counter()
        audio_16k = bundle.get_audio(16000, mono=True)
        mel = compute_discogs_mel(audio_16k)
        patches = slice_nonoverlapping_patches(mel, self._patch_frames)
        if patches.shape[0] == 0:
            return AnalyzerResult(
                payload={"is_instrumental_prob": None, "discogs_top_k": [], "patch_timeline": []},
                warnings=[*self._warnings, "audio too short for one 96-frame patch (~1.5s)"],
                elapsed_sec=round(time.perf_counter() - t0, 3),
                model_version=f"{self._effnet_filename}:{self._active_provider}",
            )

        probs, embeddings = self._run_effnet(patches)

        # Energy weights per patch to avoid quiet intros skewing whole-track tags.
        patch_sec = self._patch_frames * 256 / 16000.0
        samples_per_patch = int(round(patch_sec * 16000))
        weights = np.array(
            [
                float(np.sqrt(np.mean(audio_16k[i * samples_per_patch : (i + 1) * samples_per_patch] ** 2) + 1e-12))
                for i in range(patches.shape[0])
            ],
            dtype=np.float64,
        )
        weights = weights / (float(np.sum(weights)) + 1e-12)
        mean_probs = np.sum(probs.astype(np.float64) * weights[:, None], axis=0)

        top_idx = np.argsort(mean_probs)[::-1][: self._top_k]
        top_k = [
            {"tag": self._labels[int(idx)], "score": round(float(mean_probs[int(idx)]), 4)}
            for idx in top_idx
        ]

        is_instrumental_prob: float | None = None
        if self._voice_sess is not None and embeddings is not None:
            vi_input = self._voice_sess.get_inputs()[0].name
            vi_out = np.asarray(self._voice_sess.run(None, {vi_input: embeddings})[0], dtype=np.float64)
            # Essentia voice_instrumental head outputs [instrumental, voice] probabilities.
            inst_per_patch = vi_out[:, 0] if vi_out.ndim == 2 and vi_out.shape[1] >= 1 else vi_out.reshape(-1)
            is_instrumental_prob = round(float(np.clip(np.sum(inst_per_patch * weights), 0.0, 1.0)), 4)

        timeline = [
            {
                "start_sec": round(i * patch_sec, 2),
                "end_sec": round((i + 1) * patch_sec, 2),
                "top_tag": self._labels[int(np.argmax(probs[i]))],
                "score": round(float(np.max(probs[i])), 4),
            }
            for i in range(patches.shape[0])
        ]

        return AnalyzerResult(
            payload={
                "is_instrumental_prob": is_instrumental_prob,
                "discogs_top_k": top_k,
                "patch_timeline": timeline,
            },
            warnings=list(self._warnings),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=f"{self._effnet_filename}:{self._active_provider}",
        )

    def unload(self) -> None:
        self._effnet_sess = None
        self._voice_sess = None
