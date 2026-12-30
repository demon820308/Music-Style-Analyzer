"""Slice-based audio captioner using Qwen2.5-Omni-3B Thinker (4-bit on CUDA)."""

from __future__ import annotations

import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle
from msa.models.mirror_manager import hf_official_endpoint

_TARGET_SR = 16000
_PREFERRED_LABELS = ("chorus", "verse", "bridge", "intro", "outro")
# Qwen2.5-Omni audio perception degrades to single-token "A" if the default system prompt is modified.
_OFFICIAL_SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


def select_slices(
    duration_sec: float,
    structure_payload: dict[str, Any] | None,
    *,
    max_slices: int = 3,
    slice_max_sec: float = 30.0,
) -> list[dict[str, Any]]:
    """Pick up to max_slices representative audio windows (<= slice_max_sec each)."""
    if duration_sec <= 0 or max_slices <= 0:
        return []

    segments = (structure_payload or {}).get("segments") or []
    picked: list[dict[str, Any]] = []
    used_ranges: list[tuple[float, float]] = []

    def _overlaps(s: float, e: float) -> bool:
        return any(min(e, ue) - max(s, us) > 3.0 for us, ue in used_ranges)

    if segments:
        for pref in _PREFERRED_LABELS:
            if len(picked) >= max_slices:
                break
            candidates = [seg for seg in segments if str(seg.get("label", "")).lower() == pref]
            candidates.sort(key=lambda seg: float(seg.get("end_sec", 0)) - float(seg.get("start_sec", 0)), reverse=True)
            for seg in candidates:
                start = max(0.0, float(seg.get("start_sec", 0.0)))
                end = min(duration_sec, float(seg.get("end_sec", start)))
                if end - start < 4.0:
                    continue
                if end - start > slice_max_sec:
                    end = start + slice_max_sec
                if _overlaps(start, end):
                    continue
                picked.append({"label": str(seg.get("label", "section")), "start_sec": round(start, 2), "end_sec": round(end, 2)})
                used_ranges.append((start, end))
                break

    if not picked:
        win = min(slice_max_sec, duration_sec)
        if duration_sec <= slice_max_sec:
            picked.append({"label": "full", "start_sec": 0.0, "end_sec": round(duration_sec, 2)})
        else:
            step = (duration_sec - win) / max(max_slices - 1, 1)
            for i in range(max_slices):
                start = round(i * step, 2)
                end = round(min(duration_sec, start + win), 2)
                picked.append({"label": f"excerpt_{i + 1}", "start_sec": start, "end_sec": end})

    picked.sort(key=lambda item: item["start_sec"])
    return picked[:max_slices]


def _extract_json_block(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    idx = cleaned.find("{")
    if idx < 0:
        return None
    try:
        parsed, _ = json.JSONDecoder().raw_decode(cleaned[idx:])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _strip_continuations(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    # Cut off hallucinated follow-up turns (e.g. "Human: ...", "\nuser\n...").
    cut = re.split(r"(?:\r?\n|\s+)(?:Human|User|Assistant|System)\s*:|\r?\n(?:user|assistant|system)\r?\n", cleaned, maxsplit=1)
    return cut[0].strip()


def _clean_caption_text(text: str) -> str:
    """Strip chat continuations, code fences, and blank/repeated lines."""
    cleaned = _strip_continuations(text)
    seen: set[str] = set()
    kept: list[str] = []
    for line in (ln.strip() for ln in cleaned.splitlines()):
        key = line.lower()
        if not line or key == "human" or key in seen:
            continue
        seen.add(key)
        kept.append(line)
    return " ".join(kept).strip()


def _is_mostly_chinese(text: str) -> bool:
    chars = [c for c in text if not c.isspace()]
    return bool(chars) and sum("\u4e00" <= c <= "\u9fff" for c in chars) / len(chars) >= 0.3


def _strip_zh_signoff(zh: str) -> str:
    # Drop Qwen's chatty sign-off ("如果你还有其他想法…随时跟我说哈。").
    return re.sub(r"(?:如果你?还有|有其他|随时).*$", "", zh).strip()


def _strip_en_signoff(en: str) -> str:
    # Drop Qwen's chatty English follow-ups ("What do you think... Do you have any other...").
    return re.sub(
        r"\s*(?:What do you think|Do you have any(?: other)?|Would you like|Let me know|Feel free to|Hope this helps|Is there anything|If you have any)\b.*$",
        "",
        en,
        flags=re.I | re.S,
    ).strip()


def _polish_en(en: str) -> str:
    # Fix 4-bit decoding glitches: doubled words ("has has"), glued "ThisVerse", and "close - mic".
    en = re.sub(r"\b(\w+) \1\b", r"\1", en, flags=re.I)
    en = re.sub(r"([A-Za-z])\s*-\s*([A-Za-z])", r"\1-\2", en)
    return re.sub(r"\bThis([A-Z][a-z]+)", lambda m: f"This {m.group(1).lower()}", en)


_ZH_SECTION = {"verse": ("副歌", "主歌"), "chorus": ("主歌", "副歌")}


def _fix_zh_section(zh: str, label: str) -> str:
    wrong, right = _ZH_SECTION.get(label.lower(), ("", ""))
    return zh.replace(wrong, right) if wrong else zh


def _trim_to_sentence(zh: str) -> str:
    # Drop a dangling half sentence ("…演唱。和") left by early stop.
    idx = max(zh.rfind(p) for p in "。！？")
    return zh[: idx + 1] if idx >= 0 else zh


def _parse_bilingual_caption(raw: str) -> tuple[str, str]:
    """Parse EN:/ZH: two-line output (or legacy JSON) into (summary_en, summary_zh)."""
    parsed = _extract_json_block(raw)
    if parsed and (parsed.get("summary_en") or parsed.get("summary_zh")):
        en = _clean_caption_text(str(parsed.get("summary_en") or ""))
        zh = _clean_caption_text(str(parsed.get("summary_zh") or ""))
        return en, zh

    stripped = _strip_continuations(raw)
    # Labels may be glued to the previous sentence ("through.ZH: ..."), so only require a non-letter before them.
    m_en = re.search(r"(?<![A-Za-z])EN\s*[:：]\s*(.+?)(?=(?<![A-Za-z])(?:ZH|CN)\s*[:：]|\Z)", stripped, re.I | re.S)
    m_zh = re.search(r"(?<![A-Za-z])(?:ZH|CN)\s*[:：]\s*(.+?)(?=(?<![A-Za-z])EN\s*[:：]|\Z)", stripped, re.I | re.S)
    if m_en or m_zh:
        en = _polish_en(_clean_caption_text(m_en.group(1))) if m_en else ""
        zh = _strip_zh_signoff(_clean_caption_text(m_zh.group(1))) if m_zh else ""
        return en, zh
    # Unlabeled output sometimes starts with a stray "这" in place of "This".
    return _polish_en(re.sub(r"^[\u4e00-\u9fff]+\s+(?=is\b)", "This ", _clean_caption_text(stripped))), ""


def _clean_en_caption(raw: str) -> str:
    """Extract a single clean English caption from raw model output."""
    en = _parse_bilingual_caption(raw)[0]
    en = re.sub(r"^(?:caption|style\s*prompt)\s*[:：]\s*", "", en, flags=re.I)
    en = re.sub(r"\[[^\]]+\]\s*", "", en)
    en = _strip_en_signoff(_polish_en(_clean_caption_text(en))).strip().strip('"\'“”‘’')
    return re.sub(r"\s+", " ", en).strip()


def _sanitize_ace_caption_en(text: str) -> str:
    """Structural cleanup for ACE-Music captions without corrupting grammar via word swaps."""
    cleaned = re.sub(r"\[[^\]]+\]\s*", "", text)
    cleaned = _strip_en_signoff(_polish_en(cleaned))
    return re.sub(r"\s+", " ", cleaned).strip()


class QwenOmniCaptioner:
    name = "captioner_llm"

    def __init__(self, repo_id: str, *, max_slices: int = 3, slice_max_sec: float = 30.0) -> None:
        self.repo_id = repo_id
        self.max_slices = max_slices
        self.slice_max_sec = slice_max_sec
        self._model: Any = None
        self._processor: Any = None
        self._device = "cpu"

    def load(self, device: str, model_dir: Path) -> None:
        del model_dir
        import torch
        from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        self._device = device
        local_dir = Path(self.repo_id)
        if local_dir.is_dir():
            self._processor = Qwen2_5OmniProcessor.from_pretrained(str(local_dir), local_files_only=True)
            load_target = str(local_dir)
            load_kwargs: dict[str, Any] = {"local_files_only": True}
            ctx: Any = contextlib.nullcontext()
        else:
            with hf_official_endpoint():
                self._processor = Qwen2_5OmniProcessor.from_pretrained(self.repo_id)
            load_target = self.repo_id
            load_kwargs = {}
            ctx = hf_official_endpoint()

        if device == "cuda" and torch.cuda.is_available():
            compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=False,
                # Keep audio encoder and output head unquantized to avoid 7B logit collapse.
                llm_int8_skip_modules=["audio_tower", "lm_head"],
            )
            with ctx:
                self._model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    load_target,
                    quantization_config=bnb_cfg,
                    torch_dtype=compute_dtype,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                    **load_kwargs,
                ).eval()
        else:
            with ctx:
                self._model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
                    load_target,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                    **load_kwargs,
                ).eval()

    def _generate_text(
        self,
        conversation: list[dict[str, Any]],
        *,
        audio: np.ndarray | None = None,
        prefill: str = "",
        max_new_tokens: int = 260,
        repetition_penalty: float = 1.08,
    ) -> str:
        import torch

        raw_text = self._processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        text = (raw_text[0] if isinstance(raw_text, list) else raw_text) + prefill
        proc_kwargs: dict[str, Any] = {"text": text, "return_tensors": "pt", "padding": True}
        if audio is not None:
            proc_kwargs["audio"] = [audio]
            proc_kwargs["sampling_rate"] = _TARGET_SR
        inputs = self._processor(**proc_kwargs)
        inputs = {k: (v.to(self._model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
        tok = self._processor.tokenizer
        eos_candidates = [
            tok.convert_tokens_to_ids("<|im_end|>"),
            tok.convert_tokens_to_ids("<|endoftext|>"),
            getattr(tok, "eos_token_id", None),
        ]
        eos_token_id = list(dict.fromkeys(tid for tid in eos_candidates if isinstance(tid, int) and tid >= 0)) or [151645, 151643]
        pad_token_id = tok.pad_token_id if isinstance(getattr(tok, "pad_token_id", None), int) and tok.pad_token_id >= 0 else 151643
        with torch.inference_mode():
            out_ids = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                eos_token_id=eos_token_id,
                pad_token_id=pad_token_id,
            )
        gen_ids = out_ids[:, inputs["input_ids"].shape[1] :]
        return self._processor.batch_decode(gen_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    @staticmethod
    def _slice_prompt(label: str, start_sec: float, end_sec: float) -> str:
        return (
            f"Describe only what is heard in this music excerpt ({label}, {start_sec:.1f}s-{end_sec:.1f}s). "
            "Output ONLY 1 concise factual English sentence (15-30 words). "
            "Name a concrete musical genre (e.g., pop ballad, Mandopop, acoustic pop, indie folk), "
            "vocal gender/register/delivery (or instrumental), key instruments, drums/bass, and mood/energy. "
            "No boilerplate openers or closers ('This is a...', 'The overall mood is...', 'The mix is...'), "
            "no JSON, no labels, no artist or song names, no follow-up questions, "
            "and avoid vague atmospheric words (dreamy, ethereal, airy, breathy, reverberant)."
        )

    def _describe_slice(self, audio_16k: np.ndarray, label: str, start_sec: float, end_sec: float) -> str:
        prompt = self._slice_prompt(label, start_sec, end_sec)
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": _OFFICIAL_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "audio", "audio": audio_16k}, {"type": "text", "text": prompt}]},
        ]
        return self._generate_text(conversation, audio=audio_16k, max_new_tokens=90)

    def _optimize_summary_en(self, slice_summaries: list[tuple[str, str]]) -> str:
        if not slice_summaries:
            return ""
        excerpts = "\n".join(f"{i}. {text}" for i, (_, text) in enumerate(slice_summaries, 1))
        prompt = (
            "You are a prompt engineer for ACE Music V1 Flash. "
            "Synthesize the following excerpts into ONE unified 3-sentence English style caption (50-80 words total):\n"
            "- Sentence 1 (Genre & Voice): Name a concrete musical genre (e.g., pop ballad, Mandopop, acoustic pop, indie folk) and vocal gender/register/delivery (or instrumental) ONCE.\n"
            "- Sentence 2 (Instruments & Progression): Describe the core instruments, drum groove, bass feel, and how the arrangement builds across the track in one flowing sentence. "
            "Do NOT retell section by section (no 'The verse is...', no 'The chorus is...', no [intro]/[verse]/[chorus] tags).\n"
            "- Sentence 3 (Mood & Production): State the overall mood/energy and include explicit dry close-mic vocal, tight low-mid clarity, and smooth natural sibilance mix cues "
            "(avoid dreamy, ethereal, airy, breathy, heavy reverb, or reverberant).\n"
            "Fix any typos or duplicated words. Output ONLY the 3-sentence English paragraph — no JSON, no labels, no artist or song names, no greetings, and NO follow-up questions.\n\n"
            f"Excerpts:\n{excerpts}"
        )
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": _OFFICIAL_SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ]
        raw = self._generate_text(conversation, max_new_tokens=140, repetition_penalty=1.08)
        optimized = _sanitize_ace_caption_en(_clean_en_caption(raw))
        if optimized and len(optimized) >= 30 and not _is_mostly_chinese(optimized):
            return optimized
        # Fallback to the best single slice (chorus -> verse -> first).
        chosen = ""
        for target_label in ("chorus", "verse"):
            for label, text in slice_summaries:
                if label.lower() == target_label and text.strip():
                    chosen = text
                    break
            if chosen:
                break
        if not chosen:
            chosen = slice_summaries[0][1]
        return _sanitize_ace_caption_en(_clean_en_caption(chosen))

    def _translate_to_zh(
        self,
        text_en: str,
        *,
        audio_16k: np.ndarray | None = None,
        label: str = "section",
        start_sec: float = 0.0,
        end_sec: float = 0.0,
    ) -> str:
        # Audio-grounded continuation keeps full context when called per slice;
        # final merged summary translation uses a dedicated text-only turn.
        if audio_16k is not None:
            user_content: list[dict[str, Any]] = [
                {"type": "audio", "audio": audio_16k},
                {"type": "text", "text": self._slice_prompt(label, start_sec, end_sec)},
            ]
            prefill = f"EN: {text_en}\nZH: "
            max_new_tokens = 300
        else:
            user_content = [
                {
                    "type": "text",
                    "text": (
                        "Translate every sentence of the following English music style prompt completely and faithfully "
                        "into natural, concise Chinese. Output ONLY the Chinese translation directly "
                        "(no prefix like '这是中文：' or '中文翻译：', no English repetition, no greetings or closing remarks):\n\n"
                        f"{text_en}"
                    ),
                }
            ]
            prefill = ""
            max_new_tokens = 260
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": _OFFICIAL_SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]
        out = self._generate_text(conversation, audio=audio_16k, prefill=prefill, max_new_tokens=max_new_tokens, repetition_penalty=1.05)
        zh = re.sub(r"^(?:这是中文|中文翻译|中文|译文|翻译)\s*[:：]\s*", "", _clean_caption_text(out))
        zh = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", zh)
        zh = _trim_to_sentence(_strip_zh_signoff(zh))
        return zh if _is_mostly_chinese(zh) else ""

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        t0 = time.perf_counter()
        if self._model is None or self._processor is None:
            raise RuntimeError("QwenOmniCaptioner.load() must be called before run()")

        slices = select_slices(
            bundle.duration_sec,
            context.results.get("structure_allin1"),
            max_slices=self.max_slices,
            slice_max_sec=self.slice_max_sec,
        )
        mono_16k = bundle.get_audio(target_sr=_TARGET_SR, mono=True)

        slice_outputs: list[dict[str, Any]] = []
        slice_en_pairs: list[tuple[str, str]] = []

        for item in slices:
            s_idx = max(0, int(item["start_sec"] * _TARGET_SR))
            e_idx = min(len(mono_16k), int(item["end_sec"] * _TARGET_SR))
            if e_idx <= s_idx:
                continue
            seg_16k = mono_16k[s_idx:e_idx]
            raw = self._describe_slice(seg_16k, item["label"], item["start_sec"], item["end_sec"])
            clean_en = _clean_en_caption(raw)
            entry: dict[str, Any] = {
                **item,
                "raw": raw,
            }
            if clean_en:
                entry["summary_en"] = clean_en
                slice_en_pairs.append((item["label"], clean_en))
            slice_outputs.append(entry)

        summary_en = self._optimize_summary_en(slice_en_pairs) if slice_en_pairs else ""
        summary_zh = self._translate_to_zh(summary_en) if summary_en else ""

        payload: dict[str, Any] = {
            "source_model": self.repo_id,
            "summary_zh": summary_zh,
            "summary_en": summary_en,
            "optimized": bool(summary_en),
            "slices": slice_outputs,
        }
        return AnalyzerResult(
            payload=payload,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=self.repo_id,
        )

    def unload(self) -> None:
        self._model = None
        self._processor = None
