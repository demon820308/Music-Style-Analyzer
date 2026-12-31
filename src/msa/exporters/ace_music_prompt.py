"""Deterministic ACE-Music-Studio prompt generator (no LLM hallucination)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re
from typing import Any

import yaml

from msa.api.schemas import AceMusicPrompt, LoudnessAndDynamics, RhythmAndKey, TagsInfo
from msa.core.platform_paths import resolve_resources_root

_DEFAULT_MAPPING_PATH = resolve_resources_root() / "taxonomies" / "ace_music_mapping.yaml"


@lru_cache(maxsize=4)
def _load_mapping(path: Path = _DEFAULT_MAPPING_PATH) -> dict[str, Any]:
    if not path.is_file():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _clean_discogs_tag(raw: str) -> str:
    parts = [p.replace("_", " ").strip() for p in raw.split("---") if p.strip()]
    if len(parts) >= 2 and parts[0].lower() in parts[1].lower():
        return " ".join(parts[1:])
    return " ".join(parts)


def _translate_tag(en_tag: str, zh_map: dict[str, str]) -> str:
    low = en_tag.lower().strip()
    lower_map = {k.lower().strip(): v for k, v in zh_map.items()}
    if low in lower_map:
        return lower_map[low]
    # Longest key first so "pop ballad" / "ballad" beats generic "pop".
    for key in sorted(lower_map, key=len, reverse=True):
        if key in low:
            return lower_map[key]
    return en_tag


def _translate_key_zh(key: str) -> str:
    parts = key.strip().split()
    if len(parts) == 2:
        mode = {"major": "大调", "minor": "小调"}.get(parts[1].lower())
        if mode:
            return f"{parts[0]} {mode}"
    return key


def _dsp_descriptors(loudness: LoudnessAndDynamics | None) -> tuple[list[str], list[str]]:
    """Map already-computed DSP metrics to prompt-friendly timbre/dynamics descriptors."""
    if loudness is None:
        return [], []
    en: list[str] = []
    zh: list[str] = []
    if loudness.harmonic_percussive_ratio is not None:
        if loudness.harmonic_percussive_ratio >= 1.8:
            en.append("melodic and harmonic-forward")
            zh.append("旋律和声主导")
        elif loudness.harmonic_percussive_ratio <= 0.7:
            en.append("percussive and rhythmic")
            zh.append("打击节奏主导")
    bands = loudness.band_energy_ratio
    if bands is not None:
        low_mid = bands.bass_60_250hz + bands.low_mid_250_500hz
        high = bands.upper_mid_2000_4000hz + bands.presence_4000_6000hz + bands.brilliance_6000_20000hz
        if low_mid >= 0.60 and high < 0.12:
            en.append("warm low-mid tone")
            zh.append("中低频温暖")
        elif high >= 0.25:
            en.append("bright crisp highs")
            zh.append("高频明亮通透")
        elif bands.sub_20_60hz >= 0.18:
            en.append("deep sub-bass")
            zh.append("低频下潜厚实")
    if loudness.loudness_range_lu is not None:
        if loudness.loudness_range_lu >= 10.0:
            en.append("wide dynamic range")
            zh.append("动态起伏较大")
        elif loudness.loudness_range_lu >= 5.0:
            en.append("moderate dynamics")
            zh.append("动态起伏适中")
        else:
            en.append("tight compressed dynamics")
            zh.append("动态紧凑饱满")
    if loudness.stereo_width is not None:
        if loudness.stereo_width >= 0.45:
            en.append("wide stereo field")
            zh.append("声场宽广")
        elif loudness.stereo_width <= 0.12:
            en.append("centered focused mix")
            zh.append("声场居中凝聚")
    return en, zh


def _effective_bpm(rhythm: RhythmAndKey | None) -> float | None:
    if rhythm is None or rhythm.bpm is None:
        return None
    return round(float(rhythm.bpm) * float(rhythm.user_override_bpm_multiplier or 1.0), 1)


def _negative_hints(tags_en: list[str], tags_zh: list[str], is_instrumental: bool, mapping: dict[str, Any]) -> list[str]:
    joined = " ".join([*tags_en, *tags_zh]).lower()
    hints: list[str] = []
    for rule in mapping.get("negative_rules") or []:
        keywords = [str(k).lower() for k in (rule.get("keywords") or [])]
        if any(k in joined for k in keywords):
            hints.extend(str(x) for x in (rule.get("exclude") or []))
    if is_instrumental:
        hints.extend(["lead vocals", "singing"])
    return list(dict.fromkeys(hints))


def _has_priority_override(tags: TagsInfo | None, mapping: dict[str, Any]) -> bool:
    if tags is None or tags.muq_mulan_bilingual is None:
        return False
    override_cfg = mapping.get("priority_override_terms") or {}
    min_score = float(override_cfg.get("override_min_score", 0.22))
    high_pri = {str(x).lower() for x in (override_cfg.get("high_priority_en") or [])}
    candidates = [*tags.muq_mulan_bilingual.genre, *tags.muq_mulan_bilingual.subgenre]
    return any(t.en.lower() in high_pri and float(t.score) >= min_score for t in candidates)


_REGION_GENRES = frozenset({"mandopop", "cantopop", "k-pop", "j-pop", "c-pop", "city pop"})
_BALLAD_ALIASES = frozenset({"ballad", "pop ballad"})
_VOCAL_KEYWORDS = ("vocal", "singing", "singer", "voice", "choir", "rap", "duet", "falsetto", "male", "female")


def _pick_llm_slice(llm_caption: dict[str, Any] | None, field: str = "summary_en", *, max_chars: int = 600) -> str:
    """Pick one clean LLM slice (prefer chorus) for the given field without [section] tags."""
    if not llm_caption:
        return ""
    chosen = ""
    if llm_caption.get("optimized"):
        top_text = str(llm_caption.get(field) or "").strip()
        if top_text:
            chosen = top_text
    slices = llm_caption.get("slices")
    if not chosen and isinstance(slices, list):
        for target_label in ("chorus", "verse"):
            for item in slices:
                if isinstance(item, dict) and str(item.get("label", "")).lower() == target_label:
                    text = str(item.get(field) or "").strip()
                    if text:
                        chosen = text
                        break
            if chosen:
                break
        if not chosen:
            for item in slices:
                if isinstance(item, dict):
                    text = str(item.get(field) or "").strip()
                    if text:
                        chosen = text
                        break
    if not chosen:
        chosen = str(llm_caption.get(field) or "").strip()
    cleaned = re.sub(r"\[[^\]]+\]\s*", "", chosen)
    cleaned = re.sub(r"\s+", " ", cleaned).strip().rstrip(".。")
    if len(cleaned) <= max_chars:
        return cleaned
    cut = cleaned[:max_chars]
    last_dot = max(cut.rfind("."), cut.rfind("。"))
    if last_dot >= max_chars // 2:
        return cut[:last_dot].strip()
    return cut.rsplit(" ", 1)[0].rstrip(" ,;:，；：") if " " in cut else cut.rstrip(" ,;:，；：")


def build_ace_music_prompt(
    rhythm: RhythmAndKey | None,
    loudness: LoudnessAndDynamics | None,
    tags: TagsInfo | None,
    llm_caption: dict[str, Any] | None = None,
) -> AceMusicPrompt:
    mapping = _load_mapping()
    zh_map: dict[str, str] = dict(mapping.get("discogs_zh_fallback") or {})
    override_cfg = mapping.get("priority_override_terms") or {}
    suppress_generic = {str(x).lower() for x in (override_cfg.get("generic_terms_to_suppress") or ["pop", "流行"])}

    eff_bpm = _effective_bpm(rhythm)
    key = rhythm.key if rhythm else None
    is_inst = (tags.is_instrumental_prob is not None and tags.is_instrumental_prob > 0.75) if tags else False
    suppress_pop = _has_priority_override(tags, mapping)

    en_parts: list[str] = []
    zh_parts: list[str] = []
    seen_en: set[str] = set()
    seen_zh: set[str] = set()
    seen_region = False
    seen_ballad = False

    def _add(en: str, zh: str, *, dedupe_group: bool = False) -> None:
        nonlocal seen_region, seen_ballad
        norm_en = en.strip().lower()
        if not norm_en or norm_en in seen_en:
            return
        if dedupe_group:
            if norm_en in _REGION_GENRES:
                if seen_region:
                    return
                seen_region = True
            if norm_en in _BALLAD_ALIASES:
                if seen_ballad:
                    return
                seen_ballad = True
        if is_inst and any(w in norm_en for w in ("vocal", "singing", "choir", "rap", "duet", "falsetto")):
            return
        seen_en.add(norm_en)
        en_parts.append(en.strip())
        zh_clean = zh.strip() or en.strip()
        norm_zh = zh_clean.lower()
        if norm_zh not in seen_zh:
            seen_zh.add(norm_zh)
            zh_parts.append(zh_clean)

    muq = tags.muq_mulan_bilingual if tags else None

    # Order per DETAILED_PLAN.md: [genre, subgenre, vocal, instruments(<=3), mood(<=2), production, BPM, key]
    if muq:
        for t in muq.genre[:2]:
            _add(t.en, t.zh, dedupe_group=True)
        for t in muq.subgenre[:1]:
            _add(t.en, t.zh, dedupe_group=True)

    min_discogs_score = float(mapping.get("discogs_min_score", 0.08))
    ignore_frags = [
        str(x).lower()
        for x in (mapping.get("discogs_ignore_fragments") or ["novelty", "parody", "comedy"])
    ]
    non_ignored = [
        (dt, float(t.score))
        for t in (tags.discogs_top_k if tags else [])
        for dt in [_clean_discogs_tag(t.tag)]
        if dt
        and not any(f in dt.lower() for f in ignore_frags)
        and not (suppress_pop and (dt.lower() in suppress_generic or dt.lower().endswith(" pop") or dt.lower() == "pop"))
    ]
    selected_discogs = [dt for dt, sc in non_ignored if sc >= min_discogs_score][:3]
    if not selected_discogs and non_ignored:
        selected_discogs = [non_ignored[0][0]]
    for dt in selected_discogs:
        _add(dt, _translate_tag(dt, zh_map), dedupe_group=True)

    if is_inst:
        _add("instrumental", "纯音乐")
    elif muq and muq.vocal:
        for t in muq.vocal[:1]:
            if t.en.lower() != "instrumental":
                _add(t.en, t.zh)
    elif tags and tags.is_instrumental_prob is not None and tags.is_instrumental_prob < 0.35:
        _add("vocal", "人声演唱")

    if muq:
        for t in muq.instrument[:3]:
            _add(t.en, t.zh)
        for t in muq.mood[:2]:
            _add(t.en, t.zh)
        for t in muq.production[:1]:
            _add(t.en, t.zh)
    elif loudness and loudness.stereo_width is not None:
        if loudness.stereo_width >= 0.45:
            _add("wide stereo mix", "宽广立体声混音")
        elif loudness.stereo_width <= 0.12:
            _add("focused centered mix", "居中凝聚混音")

    bpm_str = f"{round(eff_bpm)} BPM" if eff_bpm is not None else None
    key_zh = _translate_key_zh(key) if key else None
    if bpm_str:
        _add(bpm_str, bpm_str)
    if key and key_zh:
        _add(key, key_zh)

    llm_en = _pick_llm_slice(llm_caption, "summary_en")
    llm_zh = _pick_llm_slice(llm_caption, "summary_zh", max_chars=300)
    # Trust Qwen's vocal description over MuQ vocal tags everywhere (tags and caption).
    if any(w in llm_en.lower() for w in _VOCAL_KEYWORDS):
        vocal_en_tags = {t.en.strip().lower() for t in (muq.vocal if muq else [])} | {"vocal"}
        vocal_zh_tags = {t.zh.strip().lower() for t in (muq.vocal if muq else [])} | {"人声演唱"}
        en_parts = [p for p in en_parts if p.strip().lower() not in vocal_en_tags]
        zh_parts = [p for p in zh_parts if p.strip().lower() not in vocal_zh_tags]

    style_en = ", ".join(en_parts) if en_parts else "modern music"
    style_zh = "、".join(zh_parts) if zh_parts else "现代音乐"

    desc_en_bits: list[str] = []
    desc_zh_bits: list[str] = []
    style_lead_en = [p for p in en_parts if not p.endswith("BPM") and p != key][:12]
    style_lead_zh = [p for p in zh_parts if not p.endswith("BPM") and p != key_zh][:12]
    if style_lead_en:
        desc_en_bits.append(", ".join(style_lead_en))
    if style_lead_zh:
        desc_zh_bits.append("、".join(style_lead_zh))
    if is_inst:
        desc_en_bits.append("no vocals")
        desc_zh_bits.append("纯器乐无演唱")
    dsp_en, dsp_zh = _dsp_descriptors(loudness)
    desc_en_bits.extend(dsp_en)
    desc_zh_bits.extend(dsp_zh)
    if bpm_str:
        desc_en_bits.append(f"at {bpm_str}")
        desc_zh_bits.append(f"速度约 {bpm_str}")
    if key and key_zh:
        desc_en_bits.append(f"in {key}")
        desc_zh_bits.append(f"调性 {key_zh}")
    if llm_caption:
        if llm_en:
            desc_en_bits.append(llm_en)
        if llm_zh:
            desc_zh_bits.append(llm_zh)

    caption_en = (", ".join(desc_en_bits) + ".") if desc_en_bits else "Analyzed audio track."
    caption_zh = ("，".join(desc_zh_bits) + "。") if desc_zh_bits else "已完成基础声学分析。"

    conf_parts: list[float] = []
    if rhythm and rhythm.bpm_candidates:
        conf_parts.append(float(rhythm.bpm_candidates[0].confidence))
    if rhythm and rhythm.key_confidence is not None:
        conf_parts.append(float(rhythm.key_confidence))
    if tags and tags.discogs_top_k:
        conf_parts.append(min(1.0, float(tags.discogs_top_k[0].score) + 0.25))
    elif muq and muq.genre:
        conf_parts.append(min(1.0, float(muq.genre[0].score) + 0.35))
    confidence = round(sum(conf_parts) / len(conf_parts), 4) if conf_parts else 0.35

    return AceMusicPrompt(
        style_tags_en=style_en,
        style_tags_zh=style_zh,
        caption_en=caption_en,
        caption_zh=caption_zh,
        negative_hints=_negative_hints(en_parts, zh_parts, is_inst, mapping),
        confidence=max(0.0, min(1.0, confidence)),
        generated_by="fusion_template_v1",
    )


def apply_bpm_override(report_data: dict[str, Any], multiplier: float) -> dict[str, Any]:
    """Update user_override_bpm_multiplier and regenerate ace_music_prompt."""
    from msa.api.schemas import AnalysisReport

    if multiplier <= 0 or not (0.25 <= multiplier <= 4.0):
        raise ValueError("multiplier must be between 0.25 and 4.0")
    report = AnalysisReport.model_validate(report_data)
    if report.rhythm_and_key is None:
        report.rhythm_and_key = RhythmAndKey(user_override_bpm_multiplier=multiplier)
    else:
        report.rhythm_and_key.user_override_bpm_multiplier = float(multiplier)
    report.ace_music_prompt = build_ace_music_prompt(
        report.rhythm_and_key,
        report.loudness_and_dynamics,
        report.tags,
        llm_caption=report.llm_caption,
    )
    return report.model_dump(mode="json")
