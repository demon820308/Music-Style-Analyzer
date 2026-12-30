from __future__ import annotations

import librosa
import numpy as np

from msa.analyzers.tagger_discogs_onnx import compute_discogs_mel, slice_nonoverlapping_patches


def test_discogs_log10_mel_preprocess_matches_reference() -> None:
    sr = 16000
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False, dtype=np.float32)
    audio = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)

    mel = compute_discogs_mel(audio)
    ref_raw = librosa.feature.melspectrogram(y=audio, sr=sr, n_fft=512, hop_length=256, n_mels=96)
    ref = np.log10(10000.0 * ref_raw + 1.0).T.astype(np.float32)

    assert mel.ndim == 2 and mel.shape[1] == 96
    assert np.all(np.isfinite(mel))
    assert float(mel.min()) >= 0.0
    np.testing.assert_allclose(mel, ref, rtol=1e-3, atol=1e-3)

    patches = slice_nonoverlapping_patches(mel, patch_frames=128)
    assert patches.shape == (0, 128, 96)  # 2s @ 16kHz/hop 256 -> 126 frames < 128

    audio_3s = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.linspace(0.0, 3.0, sr * 3, endpoint=False, dtype=np.float32))
    mel_3s = compute_discogs_mel(audio_3s)
    patches_3s = slice_nonoverlapping_patches(mel_3s, patch_frames=128)
    assert patches_3s.shape == (1, 128, 96)  # 3s @ 16kHz/hop 256 -> 188 frames -> 1 full 128-frame patch


def test_discogs_preprocess_rejects_short_patch() -> None:
    mel = np.zeros((50, 96), dtype=np.float32)
    patches = slice_nonoverlapping_patches(mel, patch_frames=128)
    assert patches.shape == (0, 128, 96)
