from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from msa.api.app import app
from msa.api.schemas import (
    AnalysisReport,
    BpmCandidate,
    DiscogsTag,
    RhythmAndKey,
    RuntimeMeta,
    TagsInfo,
    TrackInfo,
)
from msa.exporters.ace_music_prompt import apply_bpm_override, build_ace_music_prompt
from msa.exporters.json_export import save_report


def _sample_report(sha: str = "a" * 64) -> AnalysisReport:
    rhythm = RhythmAndKey(
        bpm=140.0,
        bpm_candidates=[BpmCandidate(value=140.0, confidence=0.8, label="primary")],
        key="A minor",
        camelot="8A",
        key_confidence=0.75,
    )
    tags = TagsInfo(is_instrumental_prob=0.1, discogs_top_k=[DiscogsTag(tag="Pop---Ballad", score=0.6)])
    prompt = build_ace_music_prompt(rhythm, None, tags)
    return AnalysisReport(
        track=TrackInfo(
            sha256=sha,
            filename="sample.wav",
            duration_sec=120.0,
            sample_rate_hz=44100,
            channels=2,
            codec="pcm_s16le",
        ),
        rhythm_and_key=rhythm,
        tags=tags,
        ace_music_prompt=prompt,
        runtime_meta=RuntimeMeta(profile="fast_mvp", device="cpu", elapsed_sec=1.2),
    )


def test_apply_bpm_override_updates_prompt() -> None:
    report = _sample_report()
    assert "140 BPM" in report.ace_music_prompt.style_tags_en

    halved = apply_bpm_override(report.model_dump(mode="json"), 0.5)
    assert halved["rhythm_and_key"]["user_override_bpm_multiplier"] == 0.5
    assert "70 BPM" in halved["ace_music_prompt"]["style_tags_en"]
    assert "70 BPM" in halved["ace_music_prompt"]["caption_zh"]

    doubled = apply_bpm_override(report.model_dump(mode="json"), 2.0)
    assert doubled["rhythm_and_key"]["user_override_bpm_multiplier"] == 2.0
    assert "280 BPM" in doubled["ace_music_prompt"]["style_tags_en"]


def test_api_bpm_override_endpoint(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    sha = "b" * 64
    save_report(tmp_path, _sample_report(sha))

    client = TestClient(app)
    resp = client.patch(f"/api/v1/reports/{sha}/bpm-override", json={"multiplier": 0.5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["rhythm_and_key"]["user_override_bpm_multiplier"] == 0.5
    assert "70 BPM" in body["ace_music_prompt"]["style_tags_en"]
