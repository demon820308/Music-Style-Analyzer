from __future__ import annotations

import ctypes
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from msa.core.platform_paths import resolve_binary

# Keep Windows add_dll_directory handles alive for the process lifetime.
_DLL_DIR_HANDLES: list[Any] = []
_ADDED_DLL_DIRS: set[str] = set()
_PRELOADED_ORT = False


def prepare_onnx_cuda_dlls() -> list[str]:
    """Expose torch/lib DLLs and call onnxruntime.preload_dlls() on Windows."""
    warnings: list[str] = []
    if sys.platform != "win32":
        return warnings

    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            torch_lib = Path(torch.__file__).resolve().parent / "lib"
            torch_lib_str = str(torch_lib)
            if torch_lib.is_dir() and torch_lib_str not in _ADDED_DLL_DIRS:
                if hasattr(os, "add_dll_directory"):
                    _DLL_DIR_HANDLES.append(os.add_dll_directory(torch_lib_str))
                path_env = os.environ.get("PATH", "")
                if torch_lib_str not in path_env.split(os.pathsep):
                    os.environ["PATH"] = torch_lib_str + os.pathsep + path_env
                _ADDED_DLL_DIRS.add(torch_lib_str)
        except Exception as exc:
            warnings.append(f"torch/lib DLL setup failed: {exc}")

    global _PRELOADED_ORT
    if not _PRELOADED_ORT and importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            _PRELOADED_ORT = True
        except Exception as exc:
            warnings.append(f"onnxruntime.preload_dlls failed: {exc}")

    return warnings


def _total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
            return None
        if sys.platform == "darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024**3), 2)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3), 2)
    except Exception:
        return None


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _probe_torch() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch_version": None,
        "cuda_available": False,
        "cuda_device_name": None,
        "vram_total_gb": None,
        "vram_free_gb": None,
        "mps_available": False,
    }
    if not _has_module("torch"):
        return info
    import torch

    info["torch_version"] = torch.__version__
    if torch.cuda.is_available():
        info["cuda_available"] = True
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info["vram_total_gb"] = round(total_bytes / (1024**3), 2)
        info["vram_free_gb"] = round(free_bytes / (1024**3), 2)
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        info["mps_available"] = True
    return info


def _probe_onnx() -> tuple[list[str], str | None, list[str]]:
    warnings = prepare_onnx_cuda_dlls()
    if not _has_module("onnxruntime"):
        return [], None, warnings
    import onnxruntime as ort

    return list(ort.get_available_providers()), ort.__version__, warnings


def probe_hardware(ffmpeg_path: str | None = None) -> dict[str, Any]:
    torch_info = _probe_torch()
    onnx_providers, onnx_version, warnings = _probe_onnx()
    cuda_ok = bool(torch_info["cuda_available"])
    mps_ok = bool(torch_info["mps_available"])
    onnx_cuda = "CUDAExecutionProvider" in onnx_providers

    accel = "cuda" if cuda_ok else ("mps" if mps_ok else "cpu")
    is_mac = sys.platform == "darwin"

    def _mod(available: bool, device: str, reason: str | None = None) -> dict[str, Any]:
        return {"available": available, "device": device, "reason": reason}

    modules = {
        "dsp_metrics": _mod(
            _has_module("librosa") and _has_module("pyloudnorm"),
            "cpu",
            None if (_has_module("librosa") and _has_module("pyloudnorm")) else "missing librosa/pyloudnorm",
        ),
        "key_tonality": _mod(
            _has_module("librosa"),
            "cpu",
            None if _has_module("librosa") else "missing librosa",
        ),
        "rhythm_beat": _mod(
            _has_module("beat_this"),
            accel,
            None if _has_module("beat_this") else "missing beat-this",
        ),
        "structure_allin1": _mod(
            _has_module("allin1_infer") or _has_module("allin1"),
            accel,
            None if (_has_module("allin1_infer") or _has_module("allin1")) else "missing all-in-one-infer",
        ),
        "tagger_discogs_onnx": _mod(
            bool(onnx_providers),
            "cuda" if onnx_cuda else "cpu",
            None if onnx_providers else "missing onnxruntime",
        ),
        "tagger_muq_mulan": _mod(
            _has_module("muq") and _has_module("transformers"),
            accel,
            None if (_has_module("muq") and _has_module("transformers")) else "semantic extra not installed",
        ),
        "separator_roformer": _mod(
            _has_module("audio_separator"),
            "cuda" if cuda_ok else "cpu",
            None if _has_module("audio_separator") else "stems extra not installed",
        ),
        "captioner_llm": _mod(
            _has_module("transformers") and (_has_module("mlx_audio") if is_mac else _has_module("bitsandbytes")),
            "mps" if (is_mac and mps_ok) else ("cuda" if cuda_ok else "cpu"),
            None
            if (_has_module("transformers") and (_has_module("mlx_audio") if is_mac else _has_module("bitsandbytes")))
            else ("llm-mac extra not installed" if is_mac else "llm-win extra not installed"),
        ),
    }

    return {
        "platform": f"{platform.system()}-{platform.machine()}",
        "python_version": platform.python_version(),
        "torch_version": torch_info["torch_version"],
        "cuda_available": cuda_ok,
        "cuda_device_name": torch_info["cuda_device_name"],
        "vram_total_gb": torch_info["vram_total_gb"],
        "vram_free_gb": torch_info["vram_free_gb"],
        "mps_available": mps_ok,
        "ram_total_gb": _total_ram_gb(),
        "cpu_count": os.cpu_count() or 1,
        "ffmpeg_available": resolve_binary("ffmpeg", configured_path=ffmpeg_path) is not None,
        "ffprobe_available": resolve_binary("ffprobe", configured_path=ffmpeg_path) is not None,
        "onnxruntime_version": onnx_version,
        "onnx_providers": onnx_providers,
        "warnings": warnings,
        "modules": modules,
    }
