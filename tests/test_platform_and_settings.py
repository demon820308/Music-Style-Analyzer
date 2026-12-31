from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from msa.api import app as api_module
from msa.core import config as cfg_module
from msa.core.config import (
    UserSettings,
    load_runtime_config,
    load_user_settings,
    save_user_settings,
)
from msa.core.platform_paths import (
    atomic_write_json,
    atomic_write_text,
    resolve_binary,
    resolve_default_data_dir,
    resolve_platform_paths,
)


def test_resolve_platform_paths_win_mac_linux(tmp_path: Path) -> None:
    home = tmp_path / "home"

    win = resolve_platform_paths(
        sys_platform="win32",
        env={"LOCALAPPDATA": str(tmp_path / "LocalAppData")},
        home=home,
    )
    assert win.config_dir == tmp_path / "LocalAppData" / "MusicStyleAnalyzer" / "config"
    assert win.data_dir == tmp_path / "LocalAppData" / "MusicStyleAnalyzer" / "data"
    assert win.logs_dir == tmp_path / "LocalAppData" / "MusicStyleAnalyzer" / "logs"

    mac = resolve_platform_paths(sys_platform="darwin", env={}, home=home)
    assert mac.config_dir == home / "Library" / "Application Support" / "MusicStyleAnalyzer" / "config"
    assert mac.data_dir == home / "Library" / "Application Support" / "MusicStyleAnalyzer" / "data"
    assert mac.logs_dir == home / "Library" / "Logs" / "MusicStyleAnalyzer"

    linux = resolve_platform_paths(
        sys_platform="linux",
        env={"XDG_CONFIG_HOME": str(tmp_path / "cfg"), "XDG_DATA_HOME": str(tmp_path / "dat")},
        home=home,
    )
    assert linux.config_dir == tmp_path / "cfg" / "MusicStyleAnalyzer"
    assert linux.data_dir == tmp_path / "dat" / "MusicStyleAnalyzer"
    assert linux.logs_dir == tmp_path / "dat" / "MusicStyleAnalyzer" / "logs"


def test_resolve_default_data_dir_workspace_vs_os(tmp_path: Path) -> None:
    fake_repo = tmp_path / "repo"
    fake_repo.mkdir()
    home = tmp_path / "home"

    os_dir = resolve_default_data_dir(
        project_root=fake_repo,
        sys_platform="darwin",
        env={},
        home=home,
    )
    assert os_dir == home / "Library" / "Application Support" / "MusicStyleAnalyzer" / "data"

    (fake_repo / "data").mkdir()
    ws_dir = resolve_default_data_dir(
        project_root=fake_repo,
        sys_platform="darwin",
        env={},
        home=home,
    )
    assert ws_dir == (fake_repo / "data").resolve()


def test_atomic_write_success_and_preserves_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "state.json"
    atomic_write_json(target, {"ok": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}

    def _boom(src, dst):
        raise OSError("simulated replace failure")

    monkeypatch.setattr("msa.core.platform_paths.os.replace", _boom)
    with pytest.raises(OSError, match="simulated replace failure"):
        atomic_write_text(target, '{"ok": 2}')

    assert json.loads(target.read_text(encoding="utf-8")) == {"ok": 1}
    assert list(tmp_path.glob("*.tmp")) == []


def test_resolve_binary_precedence(tmp_path: Path) -> None:
    res_root = tmp_path / "res"
    bundled_dir = res_root / "bin"
    bundled_dir.mkdir(parents=True)
    bundled_ff = bundled_dir / "ffmpeg.exe"
    bundled_ff.write_bytes(b"bundled")

    env_ff = tmp_path / "env_ffmpeg.exe"
    env_ff.write_bytes(b"env")

    cfg_ff = tmp_path / "cfg_ffmpeg.exe"
    cfg_ff.write_bytes(b"cfg")

    # 1. Configured beats everything.
    assert (
        resolve_binary(
            "ffmpeg",
            configured_path=str(cfg_ff),
            env={"MSA_FFMPEG_PATH": str(env_ff)},
            resources_root=res_root,
            sys_platform="win32",
            which_fn=lambda _: str(tmp_path / "path_ffmpeg.exe"),
        )
        == cfg_ff
    )
    # 2. Env beats bundled.
    assert (
        resolve_binary(
            "ffmpeg",
            env={"MSA_FFMPEG_PATH": str(env_ff)},
            resources_root=res_root,
            sys_platform="win32",
            which_fn=lambda _: None,
        )
        == env_ff
    )
    # 3. Bundled beats PATH.
    assert (
        resolve_binary(
            "ffmpeg",
            env={},
            resources_root=res_root,
            sys_platform="win32",
            which_fn=lambda _: str(tmp_path / "path_ffmpeg.exe"),
        )
        == bundled_ff
    )
    # 4. PATH fallback when nothing else exists.
    assert (
        resolve_binary(
            "ffprobe",
            env={},
            resources_root=tmp_path / "empty_res",
            sys_platform="win32",
            which_fn=lambda name: f"C:/tools/{name}.exe",
        )
        == Path("C:/tools/ffprobe.exe")
    )


def test_load_runtime_config_precedence_and_future_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_yaml = tmp_path / "runtime.yaml"
    cfg_yaml.write_text(
        yaml.safe_dump(
            {
                "paths": {"data_dir": "", "ffmpeg_path": ""},
                "mirror": {"order": ["modelscope", "huggingface"]},
                "runtime": {"default_profile": "balanced"},
            }
        ),
        encoding="utf-8",
    )
    settings_file = tmp_path / "user_settings.json"
    save_user_settings(
        UserSettings(
            data_dir=str(tmp_path / "user_data"),
            mirror_order=["huggingface", "modelscope"],
            default_profile="fast_mvp",
        ),
        path=settings_file,
    )
    loaded = load_runtime_config(config_path=cfg_yaml, user_settings_file=settings_file)
    assert loaded.resolved_data_dir == (tmp_path / "user_data").resolve()
    assert loaded.mirror.order == ["huggingface", "modelscope"]
    assert loaded.runtime.default_profile == "fast_mvp"

    # Env overrides user_settings.
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path / "env_data"))
    monkeypatch.setenv("MSA_MODEL_SOURCE", "modelscope")
    loaded_env = load_runtime_config(config_path=cfg_yaml, user_settings_file=settings_file)
    assert loaded_env.resolved_data_dir == (tmp_path / "env_data").resolve()
    assert loaded_env.mirror.order == ["modelscope", "huggingface"]

    # Reject unsupported future schema_version without overwriting.
    future_file = tmp_path / "future.json"
    future_file.write_text(json.dumps({"schema_version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported user_settings schema_version: 99"):
        load_user_settings(future_file)


def test_settings_api_get_patch_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_file = tmp_path / "user_settings.json"
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(settings_file))
    client = TestClient(api_module.app)

    r0 = client.get("/api/v1/settings")
    assert r0.status_code == 200
    body0 = r0.json()
    assert body0["schema_version"] == 1
    assert "balanced" in body0["available_profiles"]

    r1 = client.patch(
        "/api/v1/settings",
        json={"mirror_order": ["huggingface", "modelscope"], "default_profile": "fast_mvp"},
    )
    assert r1.status_code == 200
    body1 = r1.json()
    assert body1["overrides"]["mirror_order"] == ["huggingface", "modelscope"]
    assert body1["effective"]["default_profile"] == "fast_mvp"

    # Clearing override with empty string resets to default.
    r2 = client.patch("/api/v1/settings", json={"default_profile": ""})
    assert r2.status_code == 200
    assert r2.json()["overrides"]["default_profile"] is None

    # Invalid profile rejected at boundary.
    r3 = client.patch("/api/v1/settings", json={"default_profile": "does-not-exist"})
    assert r3.status_code == 400


def test_legacy_deep_default_profile_falls_back_to_balanced(tmp_path: Path) -> None:
    settings_file = tmp_path / "user_settings.json"
    save_user_settings(UserSettings(default_profile="deep"), path=settings_file)
    loaded = load_runtime_config(user_settings_file=settings_file)
    assert loaded.runtime.default_profile == "balanced"


def test_no_hardcoded_drive_paths_in_config_yaml() -> None:
    root = cfg_module.PROJECT_ROOT / "config"
    drive_re = re.compile(r"\b[A-Za-z]:[/\\]")
    offenders: list[str] = []
    for path in sorted(root.rglob("*.yaml")):
        text = path.read_text(encoding="utf-8")
        if drive_re.search(text):
            offenders.append(str(path.relative_to(cfg_module.PROJECT_ROOT)))
    assert offenders == [], f"Found hardcoded drive paths in config: {offenders}"
