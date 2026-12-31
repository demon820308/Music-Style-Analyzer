from __future__ import annotations

from msa.analyzers.captioner_llm import _clean_caption_text, _extract_json_block, select_slices
from msa.analyzers.separator_roformer import _classify_stem
from msa.api.schemas import (
    AnalysisReport,
    BilingualTag,
    DiscogsTag,
    MuqMulanBilingual,
    RhythmAndKey,
    RuntimeMeta,
    TagsInfo,
    TrackInfo,
)
import pytest

from msa.core.config import list_available_profiles, load_profile_config, load_runtime_config
from msa.exporters.ace_music_prompt import build_ace_music_prompt
from msa.exporters.json_export import load_report, save_report


def test_qwen_omni_profiles_and_config_defaults() -> None:
    cfg = load_runtime_config()
    profiles = list_available_profiles()
    assert "deep" not in profiles
    assert "Qwen2.5-Omni-3B" in profiles
    assert "Qwen2.5-Omni-7B" in profiles
    with pytest.raises(FileNotFoundError):
        load_profile_config("deep")

    prof_3b = load_profile_config("Qwen2.5-Omni-3B")
    assert prof_3b.stages["separator_roformer"] is True
    assert prof_3b.stages["captioner_llm"] is True
    assert prof_3b.models["qwen2_5_omni_cuda"] == "Qwen/Qwen2.5-Omni-3B"

    prof_7b = load_profile_config("Qwen2.5-Omni-7B")
    assert prof_7b.stages["separator_roformer"] is True
    assert prof_7b.stages["captioner_llm"] is True
    assert prof_7b.models["qwen2_5_omni_cuda"] == "Qwen/Qwen2.5-Omni-7B"

    assert "qwen2_5_omni_3b" in cfg.models.qwen2_5_omni_cuda.lower() or "qwen2.5-omni-3b" in cfg.models.qwen2_5_omni_cuda.lower()
    assert cfg.models.roformer_model_name.endswith(".ckpt")


def test_select_slices_prefers_structure_and_caps_duration() -> None:
    structure = {
        "segments": [
            {"label": "intro", "start_sec": 0.0, "end_sec": 12.0},
            {"label": "verse", "start_sec": 12.0, "end_sec": 55.0},
            {"label": "chorus", "start_sec": 55.0, "end_sec": 100.0},
        ]
    }
    slices = select_slices(120.0, structure, max_slices=3, slice_max_sec=30.0)
    assert len(slices) == 3
    assert [s["label"] for s in slices] == ["intro", "verse", "chorus"]
    assert all((s["end_sec"] - s["start_sec"]) <= 30.0 for s in slices)


def test_select_slices_fallback_without_structure() -> None:
    slices = select_slices(90.0, None, max_slices=3, slice_max_sec=30.0)
    assert len(slices) == 3
    assert slices[0]["start_sec"] == 0.0
    assert slices[-1]["end_sec"] == 90.0


def test_extract_json_block_and_stem_classification() -> None:
    parsed = _extract_json_block('```json\n{"summary_zh":"温柔女声","summary_en":"soft female vocal"}\n```')
    assert parsed == {"summary_zh": "温柔女声", "summary_en": "soft female vocal"}
    assert _extract_json_block("not json") is None
    assert _classify_stem("song_(Vocals)_model.wav") == "vocals"
    assert _classify_stem("song_(Instrumental)_model.wav") == "instrumental"
    assert _classify_stem("song_other.wav") is None
    # Ignore trailing continuation even if it contains extra braces.
    assert _extract_json_block('{"summary_en":"warm piano"} Human: {ignore me}') == {"summary_en": "warm piano"}


def test_clean_caption_text_strips_continuations_and_repeats() -> None:
    noisy = (
        "Soft breathy female vocal over warm piano comping and light brushed drums.\n"
        "Soft breathy female vocal over warm piano comping and light brushed drums.\n"
        "Human: Please describe the music excerpt in terms of its mood and atmosphere."
    )
    assert _clean_caption_text(noisy) == "Soft breathy female vocal over warm piano comping and light brushed drums."
    fenced = "```text\nClean modern mandopop ballad, tight bass.\nuser\nignore me\n```"
    assert _clean_caption_text(fenced) == "Clean modern mandopop ballad, tight bass."
    assert _clean_caption_text("Warm piano ballad.\nHuman\nHuman") == "Warm piano ballad."


def test_prompt_prefers_qwen_chorus_and_drops_conflicting_muq_vocal() -> None:
    tags = TagsInfo(
        is_instrumental_prob=0.1,
        muq_mulan_bilingual=MuqMulanBilingual(
            genre=[BilingualTag(zh="粤语流行", en="Cantopop", score=0.5)],
            vocal=[BilingualTag(zh="清亮男声", en="Bright Male Vocal", score=0.45)],
            instrument=[BilingualTag(zh="钢琴", en="Piano", score=0.4)],
        ),
    )
    llm = {
        "summary_en": "[intro] Sparse piano [chorus] Female vocalist in a pop ballad style with light strings.",
        "slices": [
            {"label": "intro", "summary_en": "Sparse piano"},
            {"label": "chorus", "summary_en": "[chorus] Female vocalist in a pop ballad style with light strings."},
        ],
    }
    prompt = build_ace_music_prompt(RhythmAndKey(bpm=73.0, key="G# major"), None, tags, llm_caption=llm)
    assert "[chorus]" not in prompt.caption_en
    assert "[intro]" not in prompt.caption_en
    assert "Female vocalist in a pop ballad style with light strings" in prompt.caption_en
    assert "Bright Male Vocal" not in prompt.caption_en
    assert "Sparse piano" not in prompt.caption_en


def test_parse_bilingual_caption_glued_label_and_signoff() -> None:
    from msa.analyzers.captioner_llm import _parse_bilingual_caption

    en, zh = _parse_bilingual_caption("EN: Soft pop ballad, shine through.ZH: 轻柔的流行情歌。如果你还有其他想法，随时跟我说哈。")
    assert en == "Soft pop ballad, shine through."
    assert zh == "轻柔的流行情歌。"


def test_parse_bilingual_caption_en_zh_and_fallback() -> None:
    from msa.analyzers.captioner_llm import _parse_bilingual_caption

    raw = (
        "EN: Warm Mandopop ballad with a clear female vocalist over acoustic piano and gentle strings.\n"
        "ZH：温暖的华语流行抒情曲，清澈女声搭配原声钢琴与柔和弦乐。\n"
        "Human: repeat"
    )
    en, zh = _parse_bilingual_caption(raw)
    assert en == "Warm Mandopop ballad with a clear female vocalist over acoustic piano and gentle strings."
    assert zh == "温暖的华语流行抒情曲，清澈女声搭配原声钢琴与柔和弦乐。"

    en_only, zh_empty = _parse_bilingual_caption("Upbeat synth-pop with punchy drums.")
    assert en_only == "Upbeat synth-pop with punchy drums."
    assert zh_empty == ""
    assert _parse_bilingual_caption("这 is a soft piano ballad.")[0] == "This is a soft piano ballad."
    assert _parse_bilingual_caption("EN: ThisVerse is slow. It has has a warm mix.")[0] == "This verse is slow. It has a warm mix."

    from msa.analyzers.captioner_llm import _fix_zh_section, _trim_to_sentence

    assert _trim_to_sentence("女声柔和演唱。和") == "女声柔和演唱。"
    assert _fix_zh_section("这段副歌很慢。", "verse") == "这段主歌很慢。"

    from msa.analyzers.captioner_llm import _is_mostly_chinese

    assert _is_mostly_chinese("轻柔的钢琴抒情曲，女声温柔。")
    assert not _is_mostly_chinese("这 is a soft, emotional piano piece with a female singer.")

    same_line_en, same_line_zh = _parse_bilingual_caption(
        "EN: Dreamy pop with female vocals and clean guitar. ZH: 梦幻流行，女声配干净电吉他。"
    )
    assert same_line_en == "Dreamy pop with female vocals and clean guitar."
    assert same_line_zh == "梦幻流行，女声配干净电吉他。"


def test_prompt_dedupes_regions_ballads_and_includes_llm_caption() -> None:
    tags = TagsInfo(
        is_instrumental_prob=0.1,
        muq_mulan_bilingual=MuqMulanBilingual(
            genre=[
                BilingualTag(zh="华语流行", en="Mandopop", score=0.5),
                BilingualTag(zh="粤语流行", en="Cantopop", score=0.4),
            ],
            subgenre=[BilingualTag(zh="抒情慢歌", en="Ballad", score=0.45)],
            vocal=[BilingualTag(zh="温柔女声", en="Soft Female Vocal", score=0.4)],
            instrument=[BilingualTag(zh="电钢琴", en="Electric Piano", score=0.35)],
            mood=[BilingualTag(zh="抒情", en="Lyrical", score=0.3)],
        ),
        discogs_top_k=[
            DiscogsTag(tag="Pop---Pop Ballad", score=0.25),
            DiscogsTag(tag="Pop---K-pop", score=0.22),
            DiscogsTag(tag="Pop---J-pop", score=0.20),
        ],
    )
    llm = {"summary_en": "airy piano with soft drums", "summary_zh": "空气感钢琴配合轻柔鼓组"}
    prompt = build_ace_music_prompt(RhythmAndKey(bpm=125.0, key="F# major"), None, tags, llm_caption=llm)
    assert "Mandopop" in prompt.style_tags_en
    assert "Cantopop" not in prompt.style_tags_en
    assert "K-pop" not in prompt.style_tags_en
    assert "J-pop" not in prompt.style_tags_en
    assert "Ballad" in prompt.style_tags_en
    assert "Pop Ballad" not in prompt.style_tags_en
    assert "Soft Female Vocal" in prompt.caption_en
    assert "Electric Piano" in prompt.caption_en
    assert "Lyrical" in prompt.caption_en
    assert "airy piano with soft drums" in prompt.caption_en
    assert "空气感钢琴配合轻柔鼓组" in prompt.caption_zh


def test_report_cache_is_scoped_by_profile(tmp_path) -> None:
    sha = "a" * 64
    for prof in ("fast_mvp", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"):
        report = AnalysisReport(
            track=TrackInfo(sha256=sha, filename="t.flac", duration_sec=10.0, sample_rate_hz=44100, channels=2, codec="flac"),
            runtime_meta=RuntimeMeta(profile=prof, device="cpu", elapsed_sec=1.0),
        )
        save_report(tmp_path, report)

    r_fast = load_report(tmp_path, sha, profile="fast_mvp")
    r_3b = load_report(tmp_path, sha, profile="Qwen2.5-Omni-3B")
    r_7b = load_report(tmp_path, sha, profile="Qwen2.5-Omni-7B")
    assert r_fast is not None and r_fast.runtime_meta.profile == "fast_mvp"
    assert r_3b is not None and r_3b.runtime_meta.profile == "Qwen2.5-Omni-3B"
    assert r_7b is not None and r_7b.runtime_meta.profile == "Qwen2.5-Omni-7B"
    assert load_report(tmp_path, sha, profile="balanced") is None


def test_stage_runner_rerun_captioner_preserves_other_stages(tmp_path) -> None:
    import numpy as np
    from msa.analyzers.base import AnalyzerResult
    from msa.core.audio_io import AudioBundle
    from msa.core.pipeline import StageRunner

    class _FakeCaptioner:
        name = "captioner_llm"

        def load(self, device, model_dir) -> None:
            del device, model_dir

        def run(self, bundle, context) -> AnalyzerResult:
            del bundle, context
            return AnalyzerResult(
                payload={
                    "source_model": "fake-qwen",
                    "summary_zh": "",
                    "summary_en": "[chorus] Warm female vocal over acoustic piano.",
                    "slices": [{"label": "chorus", "summary_en": "Warm female vocal over acoustic piano."}],
                },
                elapsed_sec=0.1,
                model_version="fake-qwen",
            )

        def unload(self) -> None:
            pass

    cfg = load_runtime_config()
    prof = load_profile_config("Qwen2.5-Omni-3B")
    existing = AnalysisReport(
        track=TrackInfo(sha256="b" * 64, filename="t.flac", duration_sec=10.0, sample_rate_hz=16000, channels=1, codec="flac"),
        rhythm_and_key=RhythmAndKey(bpm=92.0, key="C major"),
        tags=TagsInfo(
            is_instrumental_prob=0.1,
            muq_mulan_bilingual=MuqMulanBilingual(
                genre=[BilingualTag(zh="华语流行", en="Mandopop", score=0.5)],
                vocal=[BilingualTag(zh="男声", en="Male Vocal", score=0.4)],
            ),
        ),
        runtime_meta=RuntimeMeta(profile="Qwen2.5-Omni-3B", device="cpu", elapsed_sec=120.0, model_versions={"dsp_metrics": "v1"}),
    )
    bundle = AudioBundle(
        path=tmp_path / "t.flac",
        filename="t.flac",
        sha256="b" * 64,
        sample_rate=16000,
        channels=1,
        duration_sec=10.0,
        codec="flac",
        waveform=np.zeros((16000, 1), dtype=np.float32),
    )
    updated = StageRunner(cfg, prof).rerun_captioner(bundle, existing, captioner=_FakeCaptioner(), hw={"modules": {}})
    assert updated.rhythm_and_key is not None and updated.rhythm_and_key.bpm == 92.0
    assert updated.ace_music_prompt is not None
    assert "Warm female vocal over acoustic piano" in updated.ace_music_prompt.caption_en
    assert "Male Vocal" not in updated.ace_music_prompt.caption_en
    assert "Male Vocal" not in updated.ace_music_prompt.style_tags_en
    assert updated.runtime_meta is not None and updated.runtime_meta.model_versions["captioner_llm"] == "fake-qwen"
    assert updated.runtime_meta.model_versions["dsp_metrics"] == "v1"


def test_captioner_three_step_en_optimize_then_zh() -> None:
    import numpy as np
    from msa.analyzers.base import AnalysisContext
    from msa.analyzers.captioner_llm import QwenOmniCaptioner, _sanitize_ace_caption_en
    from msa.core.audio_io import AudioBundle

    # Structural ACE-Music cleanup strips tags, fixes hyphen spacing, and removes EN sign-offs
    # without corrupting grammar via blind mid-sentence word swaps.
    raw_dirty = (
        "[chorus] Warm pop ballad with a dry close - mic vocal. "
        "What do you think about this description? Do you have any other music excerpts you want me to describe?"
    )
    cleaned = _sanitize_ace_caption_en(raw_dirty)
    assert cleaned == "Warm pop ballad with a dry close-mic vocal."

    cap = QwenOmniCaptioner("fake-repo", max_slices=2)
    cap._model = object()
    cap._processor = object()
    raws = iter([
        "Sparse piano ballad intro with warm focused chords.",
        "Emotional pop chorus with clear female vocals and strings.",
    ])
    opt_calls: list[list[tuple[str, str]]] = []
    zh_calls: list[str] = []
    cap._describe_slice = lambda *args: next(raws)  # type: ignore[method-assign]
    cap._optimize_summary_en = lambda pairs: (  # type: ignore[method-assign]
        opt_calls.append(pairs) or "Emotional pop ballad opening on sparse piano and building to clear close-mic female vocals with strings."
    )
    cap._translate_to_zh = lambda en, **kw: (  # type: ignore[method-assign]
        zh_calls.append(en) or "情感丰富的流行抒情曲，以稀疏钢琴开场并推进至清澈近麦女声与弦乐。"
    )

    bundle = AudioBundle(
        path=None,  # type: ignore[arg-type]
        filename="t.flac",
        sha256="c" * 64,
        sample_rate=16000,
        channels=1,
        duration_sec=60.0,
        codec="flac",
        waveform=np.zeros((16000 * 60, 1), dtype=np.float32),
    )
    res = cap.run(bundle, AnalysisContext(config=load_runtime_config()))
    assert len(opt_calls) == 1
    assert [lbl for lbl, _ in opt_calls[0]] == ["excerpt_1", "excerpt_2"]
    assert zh_calls == [res.payload["summary_en"]]
    assert res.payload["optimized"] is True
    assert "[" not in res.payload["summary_en"]
    assert res.payload["summary_zh"] == "情感丰富的流行抒情曲，以稀疏钢琴开场并推进至清澈近麦女声与弦乐。"
    assert all("summary_zh" not in s for s in res.payload["slices"])

    # _optimize_summary_en enforces tight token budget and falls back to sanitized chorus slice.
    opt_gen_calls: list[dict[str, object]] = []
    fb_cap = QwenOmniCaptioner("fake-repo")
    fb_cap._generate_text = lambda conv, **kw: (  # type: ignore[method-assign]
        opt_gen_calls.append(kw) or "这是一段中文误输出"
    )
    fb = fb_cap._optimize_summary_en([
        ("intro", "Sparse piano intro."),
        ("chorus", "Pop ballad with dry close - mic female vocal and steady drums. Let me know if you need more!"),
    ])
    assert int(opt_gen_calls[0]["max_new_tokens"]) <= 160
    assert fb == "Pop ballad with dry close-mic female vocal and steady drums."

    # Optimized top-level summary takes precedence over raw slices in ace_music_prompt.
    prompt = build_ace_music_prompt(RhythmAndKey(bpm=76.0, key="C major"), None, None, llm_caption=res.payload)
    assert "Emotional pop ballad opening on sparse piano" in prompt.caption_en
    assert "情感丰富的流行抒情曲" in prompt.caption_zh

    # Text-only _translate_to_zh uses empty prefill, collapses CJK spaces, and strips labels & sign-offs.
    gen_calls: list[dict[str, object]] = []
    zh_cap = QwenOmniCaptioner("fake-repo")
    zh_cap._generate_text = lambda conv, **kw: (  # type: ignore[method-assign]
        gen_calls.append({"conv": conv, **kw}) or "这是中文：钢琴和 轻柔打击乐。如果还有其他想法，随时告诉我呀。"
    )
    zh_out = zh_cap._translate_to_zh("Piano and light percussion.")
    assert zh_out == "钢琴和轻柔打击乐。"
    assert gen_calls[0]["prefill"] == ""
    assert gen_calls[0]["audio"] is None
