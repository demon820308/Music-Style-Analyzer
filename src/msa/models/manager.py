"""Interactive model download and safe deletion manager."""

from __future__ import annotations

import json
import shutil
import threading
from pathlib import Path
from typing import Any, Callable

from msa.core.config import RuntimeConfig
from msa.core.platform_paths import atomic_write_json
from msa.models.inventory import get_model_inventory
from msa.models.mirror_manager import (
    ModelDownloadCancelledError,
    configure_torch_home,
    download_progress_scope,
    ensure_file,
    ensure_hf_or_ms_repo,
)

VALID_MODEL_IDS: tuple[str, ...] = (
    "discogs_effnet",
    "torch_mir",
    "muq_mulan",
    "roformer_separator",
    "qwen_omni_3b",
    "qwen_omni_7b",
)

_DISCOGS_ASSETS: tuple[tuple[str, str], ...] = (
    (
        "discogs-effnet-bsdynamic-1.onnx",
        "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.onnx",
    ),
    (
        "voice_instrumental-discogs-effnet-1.onnx",
        "https://essentia.upf.edu/models/classification-heads/voice_instrumental/voice_instrumental-discogs-effnet-1.onnx",
    ),
    (
        "discogs-effnet-bsdynamic-1.json",
        "https://essentia.upf.edu/models/feature-extractors/discogs-effnet/discogs-effnet-bsdynamic-1.json",
    ),
)


def _dir_size_mb(path: Path) -> float:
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


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def download_model(
    model_id: str,
    cfg: RuntimeConfig,
    *,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict[str, Any]:
    """Download a managed model group into local storage and return refreshed inventory."""
    if model_id not in VALID_MODEL_IDS:
        raise KeyError(f"Unknown model_id: {model_id}")

    models_root = cfg.resolved_data_dir / "models"
    models_root.mkdir(parents=True, exist_ok=True)

    def _emit(payload: dict[str, Any]) -> None:
        if on_progress is not None:
            try:
                on_progress(payload)
            except Exception:
                pass

    def _check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise ModelDownloadCancelledError("模型下载已取消")

    with download_progress_scope(lambda ev: _emit({**ev, "model_id": model_id}), cancel_event=cancel_event):
        _check_cancel()
        if model_id == "discogs_effnet":
            discogs_dir = models_root / "discogs"
            discogs_dir.mkdir(parents=True, exist_ok=True)
            for filename, url in _DISCOGS_ASSETS:
                _check_cancel()
                _emit({"type": "status", "model_id": model_id, "message": f"正在下载 {filename}..."})
                ensure_file(discogs_dir / filename, [url], mirror_cfg=cfg.mirror)
            meta_path = discogs_dir / "discogs-effnet-bsdynamic-1.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            classes = meta.get("classes")
            if isinstance(classes, list) and classes:
                atomic_write_json(discogs_dir / "discogs_400_labels.json", {"classes": classes})
        elif model_id == "muq_mulan":
            _emit({"type": "status", "model_id": model_id, "message": f"正在下载 {cfg.models.muq_mulan}..."})
            ensure_hf_or_ms_repo(cfg.models.muq_mulan, models_root / "muq_mulan", mirror_cfg=cfg.mirror)
        elif model_id == "qwen_omni_3b":
            _emit({"type": "status", "model_id": model_id, "message": "正在下载 Qwen/Qwen2.5-Omni-3B..."})
            ensure_hf_or_ms_repo(
                "Qwen/Qwen2.5-Omni-3B",
                models_root / "qwen_omni" / "Qwen2.5-Omni-3B",
                mirror_cfg=cfg.mirror,
            )
        elif model_id == "qwen_omni_7b":
            _emit({"type": "status", "model_id": model_id, "message": "正在下载 Qwen/Qwen2.5-Omni-7B..."})
            ensure_hf_or_ms_repo(
                "Qwen/Qwen2.5-Omni-7B",
                models_root / "qwen_omni" / "Qwen2.5-Omni-7B",
                mirror_cfg=cfg.mirror,
            )
        elif model_id == "torch_mir":
            configure_torch_home(cfg.resolved_data_dir)
            _emit({"type": "status", "model_id": model_id, "message": "正在下载 Beat This! 节拍模型..."})
            try:
                from beat_this.inference import load_checkpoint
            except ImportError as exc:
                raise RuntimeError("未安装 mir-deep 依赖组（缺少 beat_this），无法下载节拍与曲式模型") from exc
            load_checkpoint(cfg.models.beat_this)
            _check_cancel()
            _emit({"type": "status", "model_id": model_id, "message": "正在下载 All-In-One 曲式模型..."})
            try:
                from allin1.models import load_pretrained_model
            except ImportError as exc:
                raise RuntimeError("未安装 mir-deep 依赖组（缺少 allin1），无法下载曲式模型") from exc
            load_pretrained_model("harmonix-all")
        elif model_id == "roformer_separator":
            _emit({"type": "status", "model_id": model_id, "message": f"正在下载 {cfg.models.roformer_model_name}..."})
            try:
                from audio_separator.separator import Separator
            except ImportError as exc:
                raise RuntimeError("未安装 stems 依赖组（缺少 audio_separator），无法下载分轨模型") from exc
            sep = Separator(model_file_dir=str(cfg.resolved_roformer_dir))
            sep.load_model(model_filename=cfg.models.roformer_model_name)

    return get_model_inventory(cfg)


def delete_model(model_id: str, cfg: RuntimeConfig) -> dict[str, Any]:
    """Safely delete a managed model directory or checkpoint and return refreshed inventory."""
    if model_id not in VALID_MODEL_IDS:
        raise KeyError(f"Unknown model_id: {model_id}")

    inventory = get_model_inventory(cfg)
    item = next((entry for entry in inventory["items"] if entry["id"] == model_id), None)
    if item is None or not item.get("installed"):
        raise FileNotFoundError(f"Model not installed: {model_id}")
    if not item.get("deletable"):
        raise PermissionError("外部自定义路径模型不支持在此删除")

    target = Path(str(item["path"])).resolve()
    models_root = (cfg.resolved_data_dir / "models").resolve()
    allowed = _is_within(target, models_root)
    if not allowed and model_id == "roformer_separator":
        roformer_file = (cfg.resolved_roformer_dir / cfg.models.roformer_model_name).resolve()
        allowed = target == roformer_file
    if not allowed:
        raise PermissionError("外部自定义路径模型不支持在此删除")

    freed_mb = _dir_size_mb(target)
    if target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    else:
        raise FileNotFoundError(f"Model path not found: {target}")

    return {
        "model_id": model_id,
        "deleted": True,
        "freed_mb": freed_mb,
        "inventory": get_model_inventory(cfg),
    }
