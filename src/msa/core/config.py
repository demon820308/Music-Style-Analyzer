from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

from msa.core.platform_paths import (
    PROJECT_ROOT,
    atomic_write_json,
    resolve_default_data_dir,
    resolve_platform_paths,
    resolve_resources_root,
)

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "runtime.yaml"
USER_SETTINGS_SCHEMA_VERSION = 1

MirrorSource = Literal["modelscope", "huggingface"]


class PathsConfig(BaseModel):
    data_dir: str = ""
    ffmpeg_path: str = ""


class MirrorConfig(BaseModel):
    order: list[MirrorSource] = Field(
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
    roformer_model_dir: str = ""
    roformer_model_name: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


class UserSettings(BaseModel):
    schema_version: int = USER_SETTINGS_SCHEMA_VERSION
    data_dir: str | None = None
    mirror_order: list[MirrorSource] | None = None
    default_profile: str | None = None
    ffmpeg_path: str | None = None
    roformer_model_dir: str | None = None
    qwen_model_path: str | None = None
    http_proxy: str | None = None
    https_proxy: str | None = None

    @field_validator("schema_version")
    @classmethod
    def _validate_schema_version(cls, value: int) -> int:
        if value != USER_SETTINGS_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported user_settings schema_version: {value} "
                f"(expected {USER_SETTINGS_SCHEMA_VERSION})"
            )
        return value


class RuntimeConfig(BaseModel):
    paths: PathsConfig = Field(default_factory=PathsConfig)
    mirror: MirrorConfig = Field(default_factory=MirrorConfig)
    runtime: RuntimeSection = Field(default_factory=RuntimeSection)
    windowing: WindowingConfig = Field(default_factory=WindowingConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)

    @property
    def resolved_data_dir(self) -> Path:
        raw_str = self.paths.data_dir.strip()
        if not raw_str:
            return resolve_default_data_dir()
        raw = Path(raw_str).expanduser()
        return raw.resolve() if raw.is_absolute() else (resolve_resources_root() / raw).resolve()

    @property
    def resolved_roformer_dir(self) -> Path:
        raw_str = self.models.roformer_model_dir.strip()
        if not raw_str:
            return self.resolved_data_dir / "models" / "separator"
        return Path(raw_str).expanduser().resolve()


class ProfileConfig(BaseModel):
    name: str
    description: str = ""
    models: dict[str, str] = Field(default_factory=dict)
    stages: dict[str, bool] = Field(default_factory=dict)


def user_settings_path() -> Path:
    """Return the active path for persisted user settings JSON."""
    env_override = (os.environ.get("MSA_USER_SETTINGS_PATH") or "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return resolve_platform_paths().config_dir / "user_settings.json"


def load_user_settings(path: Path | None = None) -> UserSettings:
    """Load persisted user settings, returning defaults when the file does not exist."""
    import json

    target = path if path is not None else user_settings_path()
    if not target.is_file():
        return UserSettings()
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Invalid user settings format in {target}: expected JSON object")
    return UserSettings.model_validate(data)


def save_user_settings(settings: UserSettings, path: Path | None = None) -> Path:
    """Atomically persist user settings to disk."""
    target = path if path is not None else user_settings_path()
    return atomic_write_json(target, settings.model_dump(mode="json", exclude_none=True))


def _default_profiles_dir() -> Path:
    return resolve_resources_root() / "config" / "profiles"


_PROFILE_ORDER = ("fast_mvp", "balanced", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B")


def list_available_profiles(profiles_dir: Path | None = None) -> list[str]:
    base = profiles_dir or _default_profiles_dir()
    if not base.is_dir():
        return []
    stems = {p.stem for p in base.glob("*.yaml") if p.is_file()}
    ordered = [name for name in _PROFILE_ORDER if name in stems]
    extras = sorted(stems - set(ordered))
    return ordered + extras


def load_runtime_config(
    config_path: Path | None = None,
    user_settings_file: Path | None = None,
) -> RuntimeConfig:
    """Merge config with precedence: env > user_settings.json > runtime.yaml > platform default."""
    default_cfg_path = resolve_resources_root() / "config" / "runtime.yaml"
    path = config_path or Path(os.environ.get("MSA_CONFIG_PATH") or default_cfg_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = RuntimeConfig.model_validate(data)

    # Apply persisted user overrides.
    user_cfg = load_user_settings(user_settings_file)
    if user_cfg.data_dir:
        cfg.paths.data_dir = user_cfg.data_dir
    if user_cfg.ffmpeg_path:
        cfg.paths.ffmpeg_path = user_cfg.ffmpeg_path
    if user_cfg.mirror_order:
        cfg.mirror.order = list(user_cfg.mirror_order)
    if user_cfg.default_profile and user_cfg.default_profile in list_available_profiles():
        cfg.runtime.default_profile = user_cfg.default_profile
    if user_cfg.roformer_model_dir:
        cfg.models.roformer_model_dir = user_cfg.roformer_model_dir
    if user_cfg.qwen_model_path:
        cfg.models.qwen2_5_omni_cuda = user_cfg.qwen_model_path

    # Apply highest-priority environment variable overrides.
    if env_data_dir := os.environ.get("MSA_DATA_DIR"):
        cfg.paths.data_dir = env_data_dir

    if env_ffmpeg := os.environ.get("MSA_FFMPEG_PATH"):
        cfg.paths.ffmpeg_path = env_ffmpeg

    model_source = (os.environ.get("MSA_MODEL_SOURCE") or "auto").strip().lower()
    if model_source == "modelscope":
        cfg.mirror.order = ["modelscope", "huggingface"]
    elif model_source == "huggingface":
        cfg.mirror.order = ["huggingface", "modelscope"]
    elif model_source != "auto":
        raise ValueError(f"Unsupported MSA_MODEL_SOURCE: {model_source!r}")

    return cfg


def load_profile_config(profile_name: str, profiles_dir: Path | None = None) -> ProfileConfig:
    base = profiles_dir or _default_profiles_dir()
    path = base / f"{profile_name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ProfileConfig.model_validate(data)
