"""Single platform abstraction layer: OS paths, atomic writes, and bundled binary lookup."""

from __future__ import annotations

import json
import os
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

APP_NAME = "MusicStyleAnalyzer"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class PlatformPaths:
    config_dir: Path
    data_dir: Path
    logs_dir: Path


def resolve_platform_paths(
    *,
    sys_platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> PlatformPaths:
    """Derive per-OS config, data, and log directories from injected environment facts."""
    plat = sys_platform if sys_platform is not None else sys.platform
    environ = env if env is not None else os.environ
    user_home = home if home is not None else Path.home()

    if plat == "win32":
        local_app = (environ.get("LOCALAPPDATA") or "").strip()
        base = Path(local_app) / APP_NAME if local_app else user_home / "AppData" / "Local" / APP_NAME
        return PlatformPaths(
            config_dir=base / "config",
            data_dir=base / "data",
            logs_dir=base / "logs",
        )

    if plat == "darwin":
        app_support = user_home / "Library" / "Application Support" / APP_NAME
        return PlatformPaths(
            config_dir=app_support / "config",
            data_dir=app_support / "data",
            logs_dir=user_home / "Library" / "Logs" / APP_NAME,
        )

    xdg_cfg = (environ.get("XDG_CONFIG_HOME") or "").strip()
    xdg_data = (environ.get("XDG_DATA_HOME") or "").strip()
    cfg_root = Path(xdg_cfg) if xdg_cfg else user_home / ".config"
    data_root = Path(xdg_data) if xdg_data else user_home / ".local" / "share"
    return PlatformPaths(
        config_dir=cfg_root / APP_NAME,
        data_dir=data_root / APP_NAME,
        logs_dir=data_root / APP_NAME / "logs",
    )


def resolve_resources_root(env: Mapping[str, str] | None = None) -> Path:
    """Return the root directory containing read-only resources (config/, taxonomies/, bin/)."""
    environ = env if env is not None else os.environ
    override = (environ.get("MSA_RESOURCES_DIR") or "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return PROJECT_ROOT


def resolve_default_data_dir(
    *,
    project_root: Path | None = None,
    sys_platform: str | None = None,
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> Path:
    """Use <repo>/data in dev checkouts when it exists; otherwise use the OS user data dir."""
    root = project_root if project_root is not None else resolve_resources_root(env)
    workspace_data = root / "data"
    if workspace_data.is_dir():
        return workspace_data.resolve()
    return resolve_platform_paths(sys_platform=sys_platform, env=env, home=home).data_dir


def atomic_write_text(path: Path, content: str, encoding: str = "utf-8") -> Path:
    """Write text to a sibling temp file, fsync it, and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding=encoding) as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write a JSON document encoded as UTF-8."""
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    return atomic_write_text(path, text, encoding="utf-8")


def _candidate_from_hint(
    hint: str,
    name: Literal["ffmpeg", "ffprobe"],
    exe_name: str,
) -> Path | None:
    cleaned = hint.strip()
    if not cleaned:
        return None
    p = Path(cleaned).expanduser()
    if p.is_file():
        if name == "ffprobe" and "ffmpeg" in p.stem.lower() and "ffprobe" not in p.stem.lower():
            sibling = p.with_name(exe_name)
            return sibling if sibling.is_file() else None
        return p
    if p.is_dir():
        candidate = p / exe_name
        if candidate.is_file():
            return candidate
    return None


def resolve_binary(
    name: Literal["ffmpeg", "ffprobe"],
    *,
    configured_path: str | None = None,
    env: Mapping[str, str] | None = None,
    resources_root: Path | None = None,
    sys_platform: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> Path | None:
    """Resolve ffmpeg/ffprobe with precedence: configured > env > bundled bin/ > PATH."""
    plat = sys_platform if sys_platform is not None else sys.platform
    environ = env if env is not None else os.environ
    exe_name = f"{name}.exe" if plat == "win32" else name

    # 1. Explicit user/runtime configuration.
    if configured_path:
        found = _candidate_from_hint(configured_path, name, exe_name)
        if found is not None:
            return found

    # 2. Environment variable override (and ffmpeg sibling fallback for ffprobe).
    env_hints = [environ.get(f"MSA_{name.upper()}_PATH") or ""]
    if name == "ffprobe":
        env_hints.append(environ.get("MSA_FFMPEG_PATH") or "")
    for hint in env_hints:
        found = _candidate_from_hint(hint, name, exe_name)
        if found is not None:
            return found

    # 3. Bundled binary shipped alongside resources.
    res_root = resources_root if resources_root is not None else resolve_resources_root(environ)
    bundled = res_root / "bin" / exe_name
    if bundled.is_file():
        return bundled

    # 4. System PATH fallback.
    which_found = which_fn(name)
    if which_found:
        return Path(which_found)

    return None
