from __future__ import annotations

import numpy as np
import pytest

from msa.analyzers.tagger_muq_mulan import (
    DIMENSIONS,
    aggregate_dimension_scores,
    build_audio_windows,
    load_bilingual_taxonomy,
)
from msa.api.schemas import (
    BandEnergyRatio,
    BilingualTag,
    DiscogsTag,
    LoudnessAndDynamics,
    MuqMulanBilingual,
    RhythmAndKey,
    TagsInfo,
)
from msa.core.fusion import fuse_structure, fuse_tags
from msa.exporters.ace_music_prompt import build_ace_music_prompt
from msa.models.mirror_manager import compute_file_sha256, ensure_file


def test_bilingual_taxonomy_count_and_dimensions() -> None:
    tax, digest = load_bilingual_taxonomy()
    assert len(digest) == 16
    assert tuple(tax.keys()) == DIMENSIONS
    total = sum(len(v) for v in tax.values())
    assert total >= 150, f"Expected >=150 terms, got {total}"
    for dim, items in tax.items():
        assert len(items) >= 10, f"Dimension {dim} too small: {len(items)}"
        for it in items:
            assert it["zh"] and it["en"] and it["prompt"]


def test_muq_windowing_and_nonfinite_guard() -> None:
    sr = 24000
    short = np.ones(sr * 3, dtype=np.float32) * 0.1
    wins_short = build_audio_windows(short, sr, window_sec=10.0, hop_sec=5.0, max_windows=60)
    assert len(wins_short) == 1 and wins_short[0].shape == (sr * 10,)

    long_audio = np.ones(sr * 400, dtype=np.float32) * 0.1
    wins_long = build_audio_windows(long_audio, sr, window_sec=10.0, hop_sec=5.0, max_windows=12)
    assert len(wins_long) == 12

    tax, _ = load_bilingual_taxonomy()
    total_terms = sum(len(v) for v in tax.values())
    bad = np.zeros(total_terms, dtype=np.float64)
    bad[0] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_dimension_scores(bad, tax)

    good = np.linspace(0.0, 1.0, total_terms, dtype=np.float64)
    res = aggregate_dimension_scores(good, tax, top_k_per_dim=3)
    assert all(len(res[d]) == 3 for d in DIMENSIONS)


def test_fusion_structure_and_prompt_override_rules() -> None:
    discogs_payload = {
        "is_instrumental_prob": 0.9,
        "discogs_top_k": [{"tag": "Pop", "score": 0.72}, {"tag": "Ballad", "score": 0.45}],
        "patch_timeline": [
            {"start_sec": 0.0, "end_sec": 1.5, "top_tag": "Folk---Chinese", "score": 0.8},
            {"start_sec": 1.5, "end_sec": 3.0, "top_tag": "Pop", "score": 0.6},
        ],
    }
    struct_payload = {
        "source_model": "all-in-one-infer:harmonix-all",
        "segments": [{"label": "intro", "start_sec": 0.0, "end_sec": 2.0, "rms_db": -18.5}],
    }
    struct = fuse_structure(struct_payload, discogs_payload)
    assert struct is not None
    assert struct.segments[0].top_style_hint == "Folk Chinese"

    muq_payload = {
        "muq_mulan_bilingual": {
            "genre": [{"zh": "国风", "en": "Guofeng", "score": 0.41}],
            "subgenre": [{"zh": "古风", "en": "Ancient Chinese Style", "score": 0.35}],
            "mood": [{"zh": "温暖", "en": "Warm", "score": 0.32}],
            "instrument": [{"zh": "古筝", "en": "Guzheng", "score": 0.44}],
            "vocal": [{"zh": "清澈女声", "en": "Clear Female Vocal", "score": 0.29}],
            "production": [{"zh": "宽广立体声", "en": "Wide Stereo", "score": 0.25}],
            "era": [{"zh": "现代当代", "en": "Modern Contemporary", "score": 0.20}],
        }
    }
    tags = fuse_tags(discogs_payload, muq_payload)
    assert tags is not None and tags.muq_mulan_bilingual is not None

    prompt = build_ace_music_prompt(RhythmAndKey(bpm=76.0, key="D minor"), None, tags)
    assert "Guofeng" in prompt.style_tags_en
    assert "Pop" not in [t.strip() for t in prompt.style_tags_en.split(",")]
    # Instrumental prob 0.9 > 0.75 must suppress vocal tags.
    assert "Clear Female Vocal" not in prompt.style_tags_en
    assert "instrumental" in prompt.style_tags_en
    assert "lead vocals" in prompt.negative_hints
    assert "heavy distortion" in prompt.negative_hints


def test_prompt_discogs_cleanup_translation_and_format() -> None:
    tags = TagsInfo(
        is_instrumental_prob=0.18,
        discogs_top_k=[
            DiscogsTag(tag="Pop---Ballad", score=0.1776),
            DiscogsTag(tag="Pop---Novelty", score=0.1371),
            DiscogsTag(tag="Rock---Pop Rock", score=0.0874),
            DiscogsTag(tag="Pop---Vocal", score=0.0742),
            DiscogsTag(tag="Pop---Parody", score=0.0672),
        ],
    )
    prompt = build_ace_music_prompt(RhythmAndKey(bpm=93.75, key="C major"), None, tags)
    assert "Rock Pop Rock" not in prompt.style_tags_en
    assert "Pop Rock" in prompt.style_tags_en
    assert "Novelty" not in prompt.style_tags_en
    assert "Parody" not in prompt.style_tags_en
    assert "Pop Vocal" not in prompt.style_tags_en
    assert "94 BPM" in prompt.style_tags_en
    assert "93.8 BPM" not in prompt.style_tags_en
    assert "流行抒情" in prompt.style_tags_zh
    assert "流行摇滚" in prompt.style_tags_zh
    assert "流行、流行" not in prompt.style_tags_zh
    assert "C 大调" in prompt.style_tags_zh
    assert "C 大调" in prompt.caption_zh
    assert "94 BPM" in prompt.caption_zh


def test_prompt_uses_dsp_descriptors_instead_of_lufs() -> None:
    loudness = LoudnessAndDynamics(
        integrated_lufs=-16.04,
        loudness_range_lu=7.19,
        stereo_width=0.0335,
        harmonic_percussive_ratio=2.0739,
        band_energy_ratio=BandEnergyRatio(
            sub_20_60hz=0.0447,
            bass_60_250hz=0.4007,
            low_mid_250_500hz=0.2931,
            mid_500_2000hz=0.2257,
            upper_mid_2000_4000hz=0.0165,
            presence_4000_6000hz=0.0096,
            brilliance_6000_20000hz=0.0098,
        ),
    )
    tags = TagsInfo(is_instrumental_prob=0.18, discogs_top_k=[DiscogsTag(tag="Pop---Ballad", score=0.2)])
    prompt = build_ace_music_prompt(RhythmAndKey(bpm=93.75, key="C major"), loudness, tags)
    assert "LUFS" not in prompt.caption_en
    assert "LUFS" not in prompt.caption_zh
    assert "melodic and harmonic-forward" in prompt.caption_en
    assert "warm low-mid tone" in prompt.caption_en
    assert "moderate dynamics" in prompt.caption_en
    assert "旋律和声主导" in prompt.caption_zh
    assert "中低频温暖" in prompt.caption_zh
    assert "动态起伏适中" in prompt.caption_zh


def test_mirror_manager_offline_and_sha256(tmp_path) -> None:
    asset = tmp_path / "dummy.bin"
    asset.write_bytes(b"hello-msa")
    digest = compute_file_sha256(asset)
    got = ensure_file(asset, [], expected_sha256=digest, offline=True)
    assert got == asset

    missing = tmp_path / "missing.bin"
    with pytest.raises(FileNotFoundError, match="Offline mode"):
        ensure_file(missing, ["https://example.invalid/x"], offline=True)
