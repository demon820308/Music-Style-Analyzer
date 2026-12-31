"""Cross-platform stdlib runtime bootstrapper for packaged Music Style Analyzer builds."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

Tier = Literal["core", "full"]

PYTORCH_CU124_INDEX = "https://download.pytorch.org/whl/cu124"
PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
TUNA_PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"


def plan_install_steps(
    sys_platform: str,
    machine: str,
    has_nvidia_gpu: bool,
    tier: str = "core",
    use_cn_mirror: bool = False,
) -> list[list[str]]:
    """Return ordered pip package argument lists for the target platform and tier."""
    if tier not in {"core", "full"}:
        raise ValueError(f"Unsupported tier: {tier!r} (expected 'core' or 'full')")

    arch = machine.lower()
    steps: list[list[str]] = []

    if sys_platform == "win32":
        index_url = PYTORCH_CU124_INDEX if has_nvidia_gpu else PYTORCH_CPU_INDEX
        steps.append(["torch", "torchaudio", "--index-url", index_url])
    elif sys_platform == "darwin":
        steps.append(["torch", "torchaudio"])
    else:
        index_url = PYTORCH_CU124_INDEX if has_nvidia_gpu else PYTORCH_CPU_INDEX
        steps.append(["torch", "torchaudio", "--index-url", index_url])

    extras: list[str] = ["core"]
    if sys_platform == "win32":
        extras.append("onnx-win")
    elif sys_platform == "darwin":
        extras.append("onnx-mac")

    if tier == "full":
        extras.extend(["mir-deep", "semantic", "stems"])
        if sys_platform == "win32" and has_nvidia_gpu:
            extras.append("llm-win")
        elif sys_platform == "darwin" and arch in {"arm64", "aarch64"}:
            extras.append("llm-mac")

    steps.append([f".[{','.join(extras)}]"])

    if use_cn_mirror:
        for cmd in steps:
            if "--index-url" not in cmd:
                cmd.extend(["-i", TUNA_PYPI_INDEX])

    return steps


def detect_nvidia_gpu() -> bool:
    """Best-effort probe for an NVIDIA GPU via nvidia-smi."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def venv_python_path(venv_dir: Path, sys_platform: str | None = None) -> Path:
    plat = sys_platform if sys_platform is not None else sys.platform
    if plat == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def log_step(msg: str) -> None:
    print(msg, flush=True)


def write_ready_marker(
    runtime_dir: Path,
    app_version: str,
    tier: str,
    python_path: Path,
) -> Path:
    """Atomically write runtime-ready.json once installation and import check succeed."""
    marker = runtime_dir / "runtime-ready.json"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "app_version": app_version,
        "tier": tier,
        "python": str(python_path),
        "platform": sys.platform,
        "machine": platform.machine(),
        "ready_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = marker.with_name(f".{marker.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, marker)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return marker


def find_installer_backend(venv_dir: Path) -> tuple[str, list[str], list[str]]:
    """Return (backend_name, create_venv_cmd, install_prefix_cmd). Prefer uv when available."""
    py_path = venv_python_path(venv_dir)
    uv_bin = shutil.which("uv")
    if uv_bin:
        return (
            "uv",
            [uv_bin, "venv", "--python", "3.11", str(venv_dir)],
            [uv_bin, "pip", "install", "--python", str(py_path)],
        )
    return (
        "pip",
        [sys.executable, "-m", "venv", str(venv_dir)],
        [str(py_path), "-m", "pip", "install"],
    )


def verify_runtime(py_path: Path) -> bool:
    if not py_path.is_file():
        return False
    proc = subprocess.run(
        [str(py_path), "-c", "import fastapi, uvicorn, msa"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    return proc.returncode == 0


def run_checked(cmd: list[str], cwd: Path | None = None) -> None:
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"命令执行失败 (exit {proc.returncode}): {' '.join(cmd)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Music Style Analyzer runtime bootstrapper")
    parser.add_argument("--resources-dir", required=True, help="Bundled resources root")
    parser.add_argument("--runtime-dir", required=True, help="Writable runtime directory")
    parser.add_argument("--app-version", default="0.1.0", help="App version string")
    parser.add_argument("--tier", choices=["core", "full"], default="core", help="Install tier")
    parser.add_argument("--cn-mirror", action="store_true", help="Use Tsinghua PyPI mirror")
    parser.add_argument("--dry-run", action="store_true", help="Print JSON plan and exit")
    parser.add_argument("--check", action="store_true", help="Verify existing runtime venv")
    args = parser.parse_args(argv)

    resources_dir = Path(args.resources_dir).expanduser().resolve()
    runtime_dir = Path(args.runtime_dir).expanduser().resolve()
    venv_dir = runtime_dir / "venv"
    py_path = venv_python_path(venv_dir)

    if args.check:
        ok = verify_runtime(py_path)
        log_step("运行环境检查通过" if ok else "运行环境未就绪或缺少依赖")
        return 0 if ok else 1

    has_nvidia = detect_nvidia_gpu()
    machine = platform.machine()
    steps = plan_install_steps(
        sys_platform=sys.platform,
        machine=machine,
        has_nvidia_gpu=has_nvidia,
        tier=args.tier,
        use_cn_mirror=args.cn_mirror,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "platform": sys.platform,
                    "machine": machine,
                    "has_nvidia_gpu": has_nvidia,
                    "tier": args.tier,
                    "cn_mirror": args.cn_mirror,
                    "resources_dir": str(resources_dir),
                    "runtime_dir": str(runtime_dir),
                    "steps": steps,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if not (resources_dir / "pyproject.toml").is_file():
        log_step(f"未找到打包资源清单: {resources_dir / 'pyproject.toml'}")
        return 2

    backend, create_cmd, install_prefix = find_installer_backend(venv_dir)
    log_step(f"使用 {backend} 初始化运行环境（档位: {args.tier}，GPU: {'NVIDIA' if has_nvidia else 'CPU/MPS'}）")

    runtime_dir.mkdir(parents=True, exist_ok=True)
    if not py_path.is_file():
        log_step("正在创建 Python 3.11 虚拟环境...")
        run_checked(create_cmd)

    total = len(steps)
    for idx, step_args in enumerate(steps, start=1):
        label = "PyTorch 与音频后端" if idx == 1 else f"分析依赖 ({args.tier})"
        log_step(f"正在安装 [{idx}/{total}]: {label}...")
        run_checked(install_prefix + step_args, cwd=resources_dir)

    log_step("正在验证核心模块导入...")
    if not verify_runtime(py_path):
        log_step("核心模块验证失败，请查看日志后重试")
        return 3

    write_ready_marker(runtime_dir, args.app_version, args.tier, py_path)
    log_step("运行环境初始化完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
