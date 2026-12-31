from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bootstrap_runtime import plan_install_steps  # noqa: E402


def test_plan_install_steps_windows_cuda_and_cpu() -> None:
    cuda_core = plan_install_steps("win32", "AMD64", True, tier="core")
    assert any("cu124" in arg for arg in cuda_core[0])
    assert cuda_core[1] == [".[core,onnx-win]"]

    cpu_core = plan_install_steps("win32", "AMD64", False, tier="core")
    assert any("/cpu" in arg for arg in cpu_core[0])
    assert cpu_core[1] == [".[core,onnx-win]"]

    cuda_full = plan_install_steps("win32", "AMD64", True, tier="full", use_cn_mirror=True)
    assert "llm-win" in cuda_full[1][0]
    assert "mir-deep" in cuda_full[1][0]
    assert "--index-url" in cuda_full[0] and "-i" not in cuda_full[0]
    assert "-i" in cuda_full[1]


def test_plan_install_steps_macos_arm64_and_x86() -> None:
    mac_arm_full = plan_install_steps("darwin", "arm64", False, tier="full")
    assert mac_arm_full[0] == ["torch", "torchaudio"]
    assert "onnx-mac" in mac_arm_full[1][0]
    assert "llm-mac" in mac_arm_full[1][0]

    mac_intel_full = plan_install_steps("darwin", "x86_64", False, tier="full")
    assert "onnx-mac" in mac_intel_full[1][0]
    assert "llm-mac" not in mac_intel_full[1][0]


def test_plan_install_steps_rejects_unknown_tier() -> None:
    with pytest.raises(ValueError):
        plan_install_steps("win32", "AMD64", False, tier="invalid")


def test_bootstrap_cli_dry_run_outputs_valid_json() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "bootstrap_runtime.py"),
            "--resources-dir",
            str(ROOT),
            "--runtime-dir",
            str(ROOT / "data" / "_dry_run_unused"),
            "--tier",
            "core",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["tier"] == "core"
    assert isinstance(payload["steps"], list) and len(payload["steps"]) == 2


def test_single_version_source_consistency() -> None:
    pyproject_ver = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    cargo_ver = tomllib.loads((ROOT / "src-tauri" / "Cargo.toml").read_text(encoding="utf-8"))["package"]["version"]
    pkg_ver = json.loads((ROOT / "web" / "package.json").read_text(encoding="utf-8"))["version"]
    tauri_ver = json.loads((ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))["version"]

    app_py_text = (ROOT / "src" / "msa" / "api" / "app.py").read_text(encoding="utf-8")
    match = re.search(r'FastAPI\([^)]*version="([^"]+)"', app_py_text)
    assert match is not None
    fastapi_ver = match.group(1)

    assert len({pyproject_ver, cargo_ver, pkg_ver, tauri_ver, fastapi_ver}) == 1


def test_tauri_conf_security_and_resources() -> None:
    conf = json.loads((ROOT / "src-tauri" / "tauri.conf.json").read_text(encoding="utf-8"))
    csp = conf["app"]["security"]["csp"]
    assert isinstance(csp, str) and "default-src 'self'" in csp
    resources = conf["bundle"]["resources"]
    assert resources["../config"] == "config"
    assert resources["../taxonomies"] == "taxonomies"
    assert resources["../src/msa"] == "src/msa"
    assert resources["../pyproject.toml"] == "pyproject.toml"
    assert resources["../scripts/bootstrap_runtime.py"] == "scripts/bootstrap_runtime.py"
