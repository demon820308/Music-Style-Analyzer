from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "runtime.yaml"


class PathsConfig(BaseModel):
    data_dir: str = "./data"


class MirrorConfig(BaseModel):
    order: list[Literal["modelscope", "huggingface"]] = Field(
        default_factory=lambda: ["modelscope", "huggingface"]
    )
    timeout_sec: int = 30
    max_retries: int = 3


class RuntimeSection(BaseModel):
    default_profile: str = "balanced"
    host: str = "127.0.0.1"
    port: int = 8765
    max_upload_mb: int = 200
    unload_after_stage: bool = True


class WindowingConfig(BaseModel):
    discogs_patch_frames: int = 128
    muq_window_sec: float = 10.0
    muq_hop_sec: float = 5.0
    muq_batch_size: int = 4
    muq_max_windows: int = 60
    llm_max_slices: int = 3
    llm_slice_max_sec: float = 30.0


class ModelsConfig(BaseModel):
    discogs_effnet_onnx: str = "discogs-effnet-bsdynamic-1.onnx"
    voice_instrumental_onnx: str = "voice_instrumental-discogs-effnet-1.onnx"
    muq_mulan: str = "OpenMuQ/MuQ-MuLan-large"
    beat_this: str = "final0"
    qwen2_audio_cuda: str = "Qwen/Qwen2-Audio-7B-Instruct"
    qwen2_audio_mlx: str = "mlx-community/Qwen2-Audio-7B-Instruct-4bit"
    qwen2_5_omni_cuda: str = "Qwen/Qwen2.5-Omni-3B"
    roformer_model_dir: str = "F:/YoYo-RVC-Cover/models/separator"
    roformer_model_name: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


class RuntimeConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    mirror: MirrorConfig = Field(default_factory=MirrorConfig)
    runtime: RuntimeSection = Field(default_factory=RuntimeSection)
    windowing: WindowingConfig = Field(default_factory=WindowingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)

    @property
    def resolved_data_dir(self) -> Path:
        raw = Path(self.paths.data_dir)
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw).resolve()


class ProfileConfig(BaseModel):
    name: str
    description: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    stages: dict[str, bool] = Field(default_factory=dict)


def load_runtime_config(config_path: Path | None = None) -> RuntimeConfig:
    path = config_path or Path(os.environ.get("MSA_CONFIG_PATH") or DEFAULT_CONFIG_PATH)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = RuntimeConfig.model_validate(data)

    if env_data_dir := os.environ.get("MSA_DATA_DIR"):
        cfg.paths.data_dir = env_data_dir

    model_source = (os.environ.get("MSA_MODEL_SOURCE") or "auto").strip().lower()
    if model_source == "modelscope":
        cfg.mirror.order = ["modelscope", "huggingface"]
    elif model_source == "huggingface":
        cfg.mirror.order = ["huggingface", "modelscope"]
    elif model_source != "auto":
        raise ValueError(f"Unsupported MSA_MODEL_SOURCE: {model_source!r}")

    return cfg


def load_profile_config(profile_name: str, profiles_dir: Path | None = None) -> ProfileConfig:
    base = profiles_dir or (PROJECT_ROOT / "config" / "profiles")
    path = base / f"{profile_name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProfileConfig.model_validate(data)
