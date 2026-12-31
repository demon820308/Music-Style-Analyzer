"""MuQ-MuLan bilingual zero-shot style tagger (strictly FP32 with cached text embeddings)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from msa.analyzers.base import AnalysisContext, AnalyzerResult
from msa.core.audio_io import AudioBundle
from msa.core.platform_paths import resolve_resources_root
from msa.models.mirror_manager import ensure_hf_or_ms_repo, hf_official_endpoint

DEFAULT_TAXONOMY_PATH = resolve_resources_root() / "taxonomies" / "bilingual_styles.yaml"
DIMENSIONS = ("genre", "subgenre", "mood", "instrument", "vocal", "production", "era")
MUQ_SAMPLE_RATE = 24000


def load_bilingual_taxonomy(path: Path = DEFAULT_TAXONOMY_PATH) -> tuple[dict[str, list[dict[str, str]]], str]:
    """Load 7-dimension bilingual style taxonomy and return (data, sha256_prefix)."""
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()[:16]
    parsed = yaml.safe_load(raw.decode("utf-8")) or {}
    out: dict[str, list[dict[str, str]]] = {}
    for dim in DIMENSIONS:
        items = parsed.get(dim) or []
        out[dim] = [
            {
                "zh": str(it["zh"]),
                "en": str(it["en"]),
                "prompt": str(it.get("prompt") or it["en"]),
            }
            for it in items
        ]
    return out, digest


def build_audio_windows(
    audio_mono: np.ndarray,
    sr: int,
    *,
    window_sec: float = 10.0,
    hop_sec: float = 5.0,
    max_windows: int = 60,
) -> list[np.ndarray]:
    """Slice mono audio into fixed-length windows, capping count uniformly for long tracks."""
    win_len = max(1, int(round(window_sec * sr)))
    hop_len = max(1, int(round(hop_sec * sr)))
    total = int(audio_mono.shape[0])
    if total <= win_len:
        padded = np.zeros(win_len, dtype=np.float32)
        padded[:total] = audio_mono.astype(np.float32)
        return [padded]

    starts = list(range(0, total - win_len + 1, hop_len))
    if not starts or starts[-1] + win_len < total:
        starts.append(max(0, total - win_len))

    if len(starts) > max_windows > 0:
        idx = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[int(i)] for i in idx]

    return [np.ascontiguousarray(audio_mono[s : s + win_len], dtype=np.float32) for s in starts]


def aggregate_dimension_scores(
    mean_scores: np.ndarray,
    taxonomy: dict[str, list[dict[str, str]]],
    *,
    top_k_per_dim: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Split flat similarity scores into the 7 bilingual dimensions, verifying finiteness."""
    if not np.all(np.isfinite(mean_scores)):
        raise ValueError("Non-finite (NaN/Inf) scores detected from MuQ-MuLan inference")
    out: dict[str, list[dict[str, Any]]] = {}
    offset = 0
    for dim in DIMENSIONS:
        items = taxonomy.get(dim) or []
        count = len(items)
        dim_scores = mean_scores[offset : offset + count]
        offset += count
        if count == 0:
            out[dim] = []
            continue
        order = np.argsort(dim_scores)[::-1][:top_k_per_dim]
        out[dim] = [
            {
                "zh": items[int(i)]["zh"],
                "en": items[int(i)]["en"],
                "score": round(float(dim_scores[int(i)]), 4),
            }
            for i in order
        ]
    return out


class MuqMulanTagger:
    name = "tagger_muq_mulan"

    def __init__(
        self,
        *,
        repo_id: str = "OpenMuQ/MuQ-MuLan-large",
        taxonomy_path: Path = DEFAULT_TAXONOMY_PATH,
        window_sec: float = 10.0,
        hop_sec: float = 5.0,
        batch_size: int = 4,
        max_windows: int = 60,
        top_k_per_dim: int = 5,
        mirror_cfg: Any = None,
    ) -> None:
        self._repo_id = repo_id
        self._taxonomy_path = taxonomy_path
        self._window_sec = window_sec
        self._hop_sec = hop_sec
        self._batch_size = batch_size
        self._max_windows = max_windows
        self._top_k_per_dim = top_k_per_dim
        self._mirror_cfg = mirror_cfg

        self._model: Any = None
        self._device = "cpu"
        self._model_dir: Path | None = None
        self._taxonomy: dict[str, list[dict[str, str]]] = {}
        self._taxonomy_hash = ""
        self._text_latents: Any = None

    def load(self, device: str, model_dir: Path) -> None:
        import torch
        from muq import MuQMuLan

        self._device = "cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        self._model_dir = model_dir / "muq_mulan"
        self._taxonomy, self._taxonomy_hash = load_bilingual_taxonomy(self._taxonomy_path)

        local_repo = ensure_hf_or_ms_repo(
            self._repo_id,
            self._model_dir / self._repo_id.replace("/", "__"),
            mirror_cfg=self._mirror_cfg,
        )
        # Lock strictly to float32 to prevent NaN scores under half precision.
        # PyTorchModelHubMixin._from_pretrained hardcodes model.safetensors for local dirs,
        # so load pytorch_model.bin directly when the repo only ships pickle weights.
        # Retry against the official HF endpoint because nested sub-models (MuQ, xlm-roberta)
        # fail with TypeError (missing config) when a broken mirror returns empty metadata.
        from huggingface_hub import constants as hf_constants
        from huggingface_hub.errors import FileMetadataError, LocalEntryNotFoundError
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()

        def _instantiate() -> Any:
            if (local_repo / "model.safetensors").is_file():
                return MuQMuLan.from_pretrained(str(local_repo))
            bin_path = local_repo / "pytorch_model.bin"
            cfg_path = local_repo / "config.json"
            if bin_path.is_file() and cfg_path.is_file():
                cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
                inst = MuQMuLan(config=cfg_data)
                state = torch.load(str(bin_path), map_location="cpu")
                inst.load_state_dict(state, strict=False)
                return inst
            return MuQMuLan.from_pretrained(str(local_repo))

        try:
            model = _instantiate()
        except (LocalEntryNotFoundError, FileMetadataError, TypeError, OSError):
            if hf_constants.ENDPOINT.rstrip("/") == "https://huggingface.co":
                raise
            with hf_official_endpoint():
                model = _instantiate()
        self._model = model.to(self._device).float().eval()
        self._text_latents = self._load_or_build_text_latents()

    def _load_or_build_text_latents(self) -> Any:
        import torch

        assert self._model_dir is not None
        cache_file = self._model_dir / f"text_latents_{self._taxonomy_hash}.npy"
        if cache_file.is_file():
            arr = np.load(cache_file)
            if np.all(np.isfinite(arr)):
                return torch.from_numpy(arr.astype(np.float32)).to(self._device)

        prompts = [it["prompt"] for dim in DIMENSIONS for it in (self._taxonomy.get(dim) or [])]
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(prompts), 32):
                emb = self._model(texts=prompts[i : i + 32]).float()
                arr = emb.detach().cpu().numpy().astype(np.float32)
                if not np.all(np.isfinite(arr)):
                    raise ValueError("Non-finite text embeddings produced by MuQ-MuLan")
                chunks.append(arr)
        full = np.concatenate(chunks, axis=0)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, full)
        return torch.from_numpy(full).to(self._device)

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult:
        if self._model is None or self._text_latents is None:
            raise RuntimeError("MuqMulanTagger not loaded")
        import torch

        t0 = time.perf_counter()
        audio_24k = bundle.get_audio(MUQ_SAMPLE_RATE, mono=True)
        windows = build_audio_windows(
            audio_24k,
            MUQ_SAMPLE_RATE,
            window_sec=self._window_sec,
            hop_sec=self._hop_sec,
            max_windows=self._max_windows,
        )
        eff_batch = max(1, self._batch_size if self._device == "cuda" else min(2, self._batch_size))

        weights: list[float] = []
        sim_rows: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(windows), eff_batch):
                batch_np = np.stack(windows[i : i + eff_batch], axis=0)
                batch_rms = np.sqrt(np.mean(batch_np.astype(np.float64) ** 2, axis=1) + 1e-12)
                weights.extend(float(x) for x in batch_rms)

                wav_t = torch.from_numpy(batch_np).to(self._device, dtype=torch.float32)
                audio_latents = self._model(wavs=wav_t).float()
                sims = self._model.calc_similarity(audio_latents, self._text_latents).float()
                sim_np = sims.detach().cpu().numpy().astype(np.float64)
                if not np.all(np.isfinite(sim_np)):
                    raise ValueError("Non-finite audio-text similarity detected from MuQ-MuLan")
                sim_rows.append(sim_np)

        all_sims = np.concatenate(sim_rows, axis=0)
        w = np.asarray(weights, dtype=np.float64)
        w = w / (float(np.sum(w)) + 1e-12)
        mean_scores = np.sum(all_sims * w[:, None], axis=0)

        bilingual = aggregate_dimension_scores(mean_scores, self._taxonomy, top_k_per_dim=self._top_k_per_dim)
        return AnalyzerResult(
            payload={"muq_mulan_bilingual": bilingual, "windows_used": len(windows)},
            elapsed_sec=round(time.perf_counter() - t0, 3),
            model_version=f"{self._repo_id}:fp32",
        )

    def unload(self) -> None:
        self._model = None
        self._text_latents = None
