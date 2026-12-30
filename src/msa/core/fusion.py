"""Evidence fusion assembling AnalysisReport sections from analyzer payloads."""

from __future__ import annotations

from typing import Any

from msa.api.schemas import (
    BandEnergyRatio,
    BpmCandidate,
    DiscogsTag,
    LoudnessAndDynamics,
    MuqMulanBilingual,
    RhythmAndKey,
    StructureInfo,
    StructureSegment,
    TagsInfo,
)


def fuse_rhythm_and_key(
    rhythm_payload: dict[str, Any] | None,
    key_payload: dict[str, Any] | None,
    *,
    multiplier: float = 1.0,
) -> RhythmAndKey | None:
    if rhythm_payload is None and key_payload is None:
        return None
    r = rhythm_payload or {}
    k = key_payload or {}
    candidates = [BpmCandidate.model_validate(c) for c in (r.get("bpm_candidates") or [])]
    return RhythmAndKey(
        bpm=r.get("bpm"),
        bpm_candidates=candidates,
        tempo_stability=r.get("tempo_stability"),
        time_signature=r.get("time_signature"),
        key=k.get("key"),
        camelot=k.get("camelot"),
        key_confidence=k.get("key_confidence"),
        user_override_bpm_multiplier=multiplier,
    )


def fuse_loudness(dsp_payload: dict[str, Any] | None) -> LoudnessAndDynamics | None:
    if dsp_payload is None:
        return None
    bands_raw = dsp_payload.get("band_energy_ratio")
    bands = BandEnergyRatio.model_validate(bands_raw) if isinstance(bands_raw, dict) else None
    return LoudnessAndDynamics(
        integrated_lufs=dsp_payload.get("integrated_lufs"),
        loudness_range_lu=dsp_payload.get("loudness_range_lu"),
        true_peak_dbtp=dsp_payload.get("true_peak_dbtp"),
        dynamic_complexity=dsp_payload.get("dynamic_complexity"),
        stereo_width=dsp_payload.get("stereo_width"),
        harmonic_percussive_ratio=dsp_payload.get("harmonic_percussive_ratio"),
        band_energy_ratio=bands,
    )


def _match_patch_hint(
    start_sec: float,
    end_sec: float,
    patch_timeline: list[dict[str, Any]] | None,
) -> str | None:
    if not patch_timeline:
        return None
    scores: dict[str, float] = {}
    for p in patch_timeline:
        ps = float(p.get("start_sec", 0.0))
        pe = float(p.get("end_sec", 0.0))
        overlap = min(end_sec, pe) - max(start_sec, ps)
        if overlap > 0:
            tag = str(p.get("top_tag") or "").replace("---", " ").replace("_", " ").strip()
            if tag:
                scores[tag] = scores.get(tag, 0.0) + overlap * float(p.get("score", 1.0))
    return max(scores.items(), key=lambda kv: kv[1])[0] if scores else None


def fuse_structure(
    structure_payload: dict[str, Any] | None,
    discogs_payload: dict[str, Any] | None = None,
) -> StructureInfo | None:
    if structure_payload is None:
        return None
    patch_timeline = (discogs_payload or {}).get("patch_timeline")
    segments: list[StructureSegment] = []
    for raw in structure_payload.get("segments") or []:
        seg = StructureSegment.model_validate(raw)
        if not seg.top_style_hint and patch_timeline:
            seg.top_style_hint = _match_patch_hint(seg.start_sec, seg.end_sec, patch_timeline)
        segments.append(seg)
    return StructureInfo(
        source_model=str(structure_payload.get("source_model") or "all-in-one-infer"),
        segments=segments,
    )


def fuse_tags(
    discogs_payload: dict[str, Any] | None,
    muq_payload: dict[str, Any] | None = None,
) -> TagsInfo | None:
    if discogs_payload is None and muq_payload is None:
        return None
    top_k = [DiscogsTag.model_validate(t) for t in ((discogs_payload or {}).get("discogs_top_k") or [])]
    bilingual = None
    if muq_payload is not None:
        bilingual_raw = muq_payload.get("muq_mulan_bilingual")
        if isinstance(bilingual_raw, dict):
            bilingual = MuqMulanBilingual.model_validate(bilingual_raw)
    return TagsInfo(
        is_instrumental_prob=(discogs_payload or {}).get("is_instrumental_prob"),
        discogs_top_k=top_k,
        muq_mulan_bilingual=bilingual,
    )
