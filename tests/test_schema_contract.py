from __future__ import annotations

from msa.api.schemas import (
    AceMusicPrompt,
    AnalysisReport,
    BandEnergyRatio,
    BilingualTag,
    BpmCandidate,
    DiscogsTag,
    LoudnessAndDynamics,
    MuqMulanBilingual,
    RhythmAndKey,
    RuntimeMeta,
    StructureInfo,
    StructureSegment,
    TagsInfo,
    TrackInfo,
)


def test_schema_v1_roundtrip_contract() -> None:
    report = AnalysisReport(
        schema_version="1.0.0",
        track=TrackInfo(
            sha256="f" * 64,
            filename="demo.flac",
            duration_sec=265.4,
            sample_rate_hz=48000,
            channels=2,
            codec="flac",
        ),
        rhythm_and_key=RhythmAndKey(
            bpm=92.0,
            bpm_candidates=[
                BpmCandidate(value=92.0, confidence=0.84, label="primary"),
                BpmCandidate(value=184.0, confidence=0.12, label="double_time"),
                BpmCandidate(value=46.0, confidence=0.04, label="half_time"),
            ],
            tempo_stability=0.96,
            time_signature="4/4",
            key="F# minor",
            camelot="11A",
            key_confidence=0.78,
        ),
        loudness_and_dynamics=LoudnessAndDynamics(
            integrated_lufs=-9.8,
            loudness_range_lu=6.4,
            true_peak_dbtp=-0.3,
            dynamic_complexity=0.42,
            stereo_width=0.68,
            harmonic_percussive_ratio=2.35,
            band_energy_ratio=BandEnergyRatio(
                sub_20_60hz=0.11,
                bass_60_250hz=0.24,
                low_mid_250_500hz=0.18,
                mid_500_2000hz=0.26,
                upper_mid_2000_4000hz=0.11,
                presence_4000_6000hz=0.06,
                brilliance_6000_20000hz=0.04,
            ),
        ),
        structure=StructureInfo(
            source_model="all-in-one-infer",
            segments=[
                StructureSegment(
                    label="intro",
                    start_sec=0.0,
                    end_sec=18.2,
                    rms_db=-16.4,
                    top_style_hint="Ambient Piano",
                )
            ],
        ),
        tags=TagsInfo(
            is_instrumental_prob=0.04,
            discogs_top_k=[DiscogsTag(tag="Pop---Ballad", score=0.62)],
            muq_mulan_bilingual=MuqMulanBilingual(
                genre=[BilingualTag(zh="华语抒情流行", en="Mandopop ballad", score=0.87)]
            ),
        ),
        ace_music_prompt=AceMusicPrompt(
            style_tags_en="Mandopop ballad, 92 BPM, F# minor",
            style_tags_zh="华语抒情流行、92 BPM、F# minor",
            caption_en="Soft ballad at 92 BPM in F# minor.",
            caption_zh="温柔抒情流行，92 BPM，F# minor。",
            negative_hints=["heavy distortion"],
            confidence=0.82,
            generated_by="fusion_template_v1",
        ),
        runtime_meta=RuntimeMeta(profile="balanced", device="cuda:0", elapsed_sec=6.4, model_versions={}),
    )

    dumped = report.model_dump(mode="json")
    assert dumped["schema_version"] == "1.0.0"
    validated = AnalysisReport.model_validate(dumped)
    assert validated == report
