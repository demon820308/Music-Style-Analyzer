"""Single source of truth for local model readiness and disk usage."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from msa.core.config import RuntimeConfig


def _size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 2)
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return round(total / (1024 * 1024), 2)


def _has_files(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(p.is_file() for p in path.rglob("*"))


def _is_repo_installed(path: Path) -> bool:
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    return any(path.rglob("*.safetensors")) or any(path.rglob("*.bin"))


def resolve_qwen_model_dir(
    cfg: RuntimeConfig,
    variant: Literal["3b", "7b"],
) -> tuple[Path, bool, bool]:
    """Return (path, installed, is_managed) for a Qwen2.5-Omni variant."""
    models_root = cfg.resolved_data_dir / "models"
    repo_name = "Qwen2.5-Omni-3B" if variant == "3b" else "Qwen2.5-Omni-7B"
    managed_dir = models_root / "qwen_omni" / repo_name
    if _is_repo_installed(managed_dir):
        return managed_dir, True, True

    qwen_ref = cfg.models.qwen2_5_omni_cuda.strip()
    if qwen_ref:
        local_ref = Path(qwen_ref).expanduser()
        if local_ref.is_dir() and variant in local_ref.name.lower() and _is_repo_installed(local_ref):
            return local_ref, True, False

    return managed_dir, False, True


def get_model_inventory(cfg: RuntimeConfig) -> dict[str, Any]:
    """Inspect local availability and size of all model groups configured for MSA."""
    data_dir = cfg.resolved_data_dir
    models_root = data_dir / "models"

    discogs_dir = models_root / "discogs"
    effnet_path = discogs_dir / cfg.models.discogs_effnet_onnx
    vi_path = discogs_dir / cfg.models.voice_instrumental_onnx
    discogs_installed = effnet_path.is_file() and vi_path.is_file()

    muq_dir = models_root / "muq_mulan"
    muq_installed = _has_files(muq_dir)

    torch_dir = models_root / "torch"
    torch_installed = _has_files(torch_dir)

    roformer_path = cfg.resolved_roformer_dir / cfg.models.roformer_model_name
    roformer_installed = roformer_path.is_file()

    qwen_3b_path, qwen_3b_installed, qwen_3b_managed = resolve_qwen_model_dir(cfg, "3b")
    qwen_7b_path, qwen_7b_installed, qwen_7b_managed = resolve_qwen_model_dir(cfg, "7b")

    items: list[dict[str, Any]] = [
        {
            "id": "discogs_effnet",
            "label": "Discogs-EffNet + 人声检测 (ONNX)",
            "installed": discogs_installed,
            "path": str(discogs_dir),
            "size_mb": _size_mb(discogs_dir),
            "profiles": ["fast_mvp", "balanced", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
            "vram_hint_gb": 0.5,
            "source": "Essentia / Discogs ONNX",
            "downloadable": True,
            "deletable": discogs_installed,
        },
        {
            "id": "torch_mir",
            "label": "Beat This! / All-In-One (节拍与曲式)",
            "installed": torch_installed,
            "path": str(torch_dir),
            "size_mb": _size_mb(torch_dir),
            "profiles": ["fast_mvp", "balanced", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
            "vram_hint_gb": 1.5,
            "source": f"beat_this:{cfg.models.beat_this} / harmonix-all",
            "downloadable": True,
            "deletable": torch_installed,
        },
        {
            "id": "muq_mulan",
            "label": "MuQ-MuLan 双语风格标签",
            "installed": muq_installed,
            "path": str(muq_dir),
            "size_mb": _size_mb(muq_dir),
            "profiles": ["balanced", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
            "vram_hint_gb": 2.0,
            "source": cfg.models.muq_mulan,
            "downloadable": True,
            "deletable": muq_installed,
        },
        {
            "id": "roformer_separator",
            "label": "BS-RoFormer 人声/伴奏分轨",
            "installed": roformer_installed,
            "path": str(roformer_path),
            "size_mb": _size_mb(roformer_path),
            "profiles": ["Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"],
            "vram_hint_gb": 2.0,
            "source": cfg.models.roformer_model_name,
            "downloadable": True,
            "deletable": roformer_installed,
        },
        {
            "id": "qwen_omni_3b",
            "label": "Qwen2.5-Omni-3B 音频切片描述",
            "installed": qwen_3b_installed,
            "path": str(qwen_3b_path),
            "size_mb": _size_mb(qwen_3b_path) if qwen_3b_installed else 0.0,
            "profiles": ["Qwen2.5-Omni-3B"],
            "vram_hint_gb": 4.5,
            "source": "Qwen/Qwen2.5-Omni-3B",
            "downloadable": True,
            "deletable": qwen_3b_installed and qwen_3b_managed,
        },
        {
            "id": "qwen_omni_7b",
            "label": "Qwen2.5-Omni-7B 音频切片描述",
            "installed": qwen_7b_installed,
            "path": str(qwen_7b_path),
            "size_mb": _size_mb(qwen_7b_path) if qwen_7b_installed else 0.0,
            "profiles": ["Qwen2.5-Omni-7B"],
            "vram_hint_gb": 7.5,
            "source": "Qwen/Qwen2.5-Omni-7B",
            "downloadable": True,
            "deletable": qwen_7b_installed and qwen_7b_managed,
        },
    ]

    return {
        "models_dir": str(models_root),
        "total_size_mb": round(sum(float(item["size_mb"]) for item in items), 2),
        "items": items,
    }
