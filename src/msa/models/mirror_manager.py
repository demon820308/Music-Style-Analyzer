"""Dual-mirror model asset downloader (ModelScope / Hugging Face) with SHA-256 & atomic writes."""

from __future__ import annotations

import contextlib
import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

import httpx

from msa.core.config import MirrorConfig

_download_callback: Callable[[dict[str, Any]], None] | None = None
_cancel_event: threading.Event | None = None


class ModelDownloadCancelledError(RuntimeError):
    """Raised when a model download is cancelled cooperatively."""


def _check_download_cancelled() -> None:
    if _cancel_event is not None and _cancel_event.is_set():
        raise ModelDownloadCancelledError("模型下载已取消")


class _ProgressTqdm:
    """Minimal silent tqdm replacement that reports byte-level download progress."""

    _lock = threading.Lock()

    def __init__(
        self,
        iterable: Any = None,
        desc: str | None = None,
        total: int | float | None = None,
        initial: int | float = 0,
        unit: str | None = None,
        **_: Any,
    ) -> None:
        self._iterable = iterable
        self.desc = str(desc or "").strip()
        self.total = float(total) if total else 0.0
        self.n = float(initial or 0)
        self._unit = str(unit or "")
        self._start = time.monotonic()
        self._last_emit = 0.0

    def __iter__(self) -> Iterator[Any]:
        if self._iterable is None:
            return iter(())
        for item in self._iterable:
            yield item
            self.update(1)

    def __enter__(self) -> "_ProgressTqdm":
        self._emit(force=True)
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def update(self, n: int | float = 1) -> None:
        _check_download_cancelled()
        self.n += float(n or 0)
        self._emit(force=False)

    def set_description(self, desc: str | None = None, refresh: bool = True) -> None:
        if desc is not None:
            self.desc = str(desc).strip()
        if refresh:
            self._emit(force=False)

    def refresh(self) -> None:
        self._emit(force=False)

    def close(self) -> None:
        self._emit(force=True)

    def _emit(self, *, force: bool) -> None:
        cb = _download_callback
        if cb is None or self._unit != "B" or self.total <= 0:
            return
        now = time.monotonic()
        if not force and (now - self._last_emit) < 0.25 and self.n < self.total:
            return
        self._last_emit = now
        elapsed = max(now - self._start, 1e-3)
        pct = max(0, min(100, round(self.n / self.total * 100)))
        speed_mbps = round((self.n / (1024 * 1024)) / elapsed, 2)
        payload = {
            "type": "download",
            "filename": self.desc or "模型文件",
            "downloaded_mb": round(self.n / (1024 * 1024), 1),
            "total_mb": round(self.total / (1024 * 1024), 1),
            "percent": pct,
            "speed_mbps": speed_mbps,
        }
        try:
            cb(payload)
        except Exception:
            pass

    @classmethod
    def get_lock(cls) -> threading.Lock:
        return cls._lock

    @classmethod
    def set_lock(cls, lock: threading.Lock) -> None:
        cls._lock = lock


@contextlib.contextmanager
def download_progress_scope(
    callback: Callable[[dict[str, Any]], None] | None,
    *,
    cancel_event: threading.Event | None = None,
) -> Iterator[None]:
    """Capture huggingface_hub/HTTP download progress and cancellation cooperatively."""
    global _download_callback, _cancel_event
    prev_cb = _download_callback
    prev_cancel = _cancel_event
    _download_callback = callback
    _cancel_event = cancel_event
    orig_fd_tqdm = None
    fd_mod = None
    if callback is not None or cancel_event is not None:
        try:
            from huggingface_hub import file_download as fd_mod  # type: ignore[no-redef]

            orig_fd_tqdm = fd_mod.tqdm
            fd_mod.tqdm = _ProgressTqdm
        except Exception:
            fd_mod = None
    try:
        yield
    finally:
        _download_callback = prev_cb
        _cancel_event = prev_cancel
        if fd_mod is not None and orig_fd_tqdm is not None:
            fd_mod.tqdm = orig_fd_tqdm


def configure_torch_home(data_dir: Path) -> Path:
    """Keep torch/hub checkpoints (e.g. Beat This!, allin1_infer) isolated under data/models/torch."""
    torch_home = (data_dir / "models" / "torch").resolve()
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    return torch_home


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> bool:
    return compute_file_sha256(path).lower() == expected_sha256.strip().lower()


def _download_http(url: str, dest: Path, *, timeout_sec: int, max_retries: int) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, max(1, max_retries) + 1):
        _check_download_cancelled()
        try:
            start = time.monotonic()
            last_emit = 0.0
            downloaded = 0
            with httpx.stream("GET", url, timeout=timeout_sec, follow_redirects=True) as resp:
                resp.raise_for_status()
                content_len = resp.headers.get("content-length")
                total_bytes = int(content_len) if content_len and content_len.isdigit() else 0
                with tmp_path.open("wb") as f:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        _check_download_cancelled()
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if _download_callback is not None:
                                now = time.monotonic()
                                if (now - last_emit) >= 0.25 or (total_bytes > 0 and downloaded >= total_bytes):
                                    last_emit = now
                                    elapsed = max(now - start, 1e-3)
                                    pct = max(0, min(100, round(downloaded / total_bytes * 100))) if total_bytes > 0 else 0
                                    try:
                                        _download_callback(
                                            {
                                                "type": "download",
                                                "filename": dest.name,
                                                "downloaded_mb": round(downloaded / (1024 * 1024), 1),
                                                "total_mb": round(total_bytes / (1024 * 1024), 1),
                                                "percent": pct,
                                                "speed_mbps": round((downloaded / (1024 * 1024)) / elapsed, 2),
                                            }
                                        )
                                    except Exception:
                                        pass
            os.replace(tmp_path, dest)
            return
        except ModelDownloadCancelledError:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            last_err = exc
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(min(2.0 * attempt, 5.0))
    raise RuntimeError(f"Failed to download {url} after {max_retries} attempts: {last_err}") from last_err


def ensure_file(
    dest: Path,
    urls: Iterable[str],
    *,
    mirror_cfg: MirrorConfig | None = None,
    expected_sha256: str | None = None,
    offline: bool = False,
) -> Path:
    """Return dest if valid local cache exists, otherwise try candidate URLs in order."""
    if dest.is_file() and dest.stat().st_size > 0:
        if expected_sha256 is None or verify_sha256(dest, expected_sha256):
            return dest
    if offline:
        raise FileNotFoundError(f"Offline mode: required model asset missing or hash mismatch: {dest}")

    cfg = mirror_cfg or MirrorConfig()
    errors: list[str] = []
    for url in urls:
        try:
            _download_http(url, dest, timeout_sec=cfg.timeout_sec, max_retries=cfg.max_retries)
            if expected_sha256 is not None and not verify_sha256(dest, expected_sha256):
                dest.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch for {dest.name} downloaded from {url}")
            return dest
        except Exception as exc:
            errors.append(f"{url}: {exc}")
    raise RuntimeError(f"All download sources failed for {dest.name}: " + " | ".join(errors))


def _resolve_repo_from_source(
    source: str,
    repo_id: str,
    local_dir: Path,
    timeout_sec: int,
) -> Path:
    if source == "modelscope":
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        downloaded = ms_snapshot_download(model_id=repo_id, local_dir=str(local_dir))
        return Path(downloaded)
    if source == "huggingface":
        from huggingface_hub import constants as hf_constants
        from huggingface_hub import snapshot_download as hf_snapshot_download
        from huggingface_hub.utils import disable_progress_bars

        # Avoid tqdm stderr OSError(22) when the backend runs under a piped Tauri process on Windows.
        disable_progress_bars()
        dl_kwargs: dict[str, Any] = {
            "repo_id": repo_id,
            "local_dir": str(local_dir),
            "etag_timeout": timeout_sec,
        }
        if _download_callback is not None:
            dl_kwargs["tqdm_class"] = _ProgressTqdm
        try:
            downloaded = hf_snapshot_download(**dl_kwargs)
        except Exception:
            if hf_constants.ENDPOINT.rstrip("/") == "https://huggingface.co":
                raise
            downloaded = hf_snapshot_download(**dl_kwargs, endpoint="https://huggingface.co")
        return Path(downloaded)
    raise ValueError(f"Unsupported mirror source: {source!r}")


@contextlib.contextmanager
def hf_official_endpoint() -> Iterator[None]:
    """Temporarily route huggingface_hub calls to the official endpoint (bypassing broken mirrors)."""
    from huggingface_hub import constants as hf_constants
    from huggingface_hub import file_download, hub_mixin

    orig_const = hf_constants.ENDPOINT
    orig_const_tpl = hf_constants.HUGGINGFACE_CO_URL_TEMPLATE
    orig_fd_tpl = getattr(file_download, "HUGGINGFACE_CO_URL_TEMPLATE", None)
    orig_env = os.environ.get("HF_ENDPOINT")
    orig_hub_dl = hub_mixin.hf_hub_download
    orig_file_dl = file_download.hf_hub_download
    official_tpl = "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"

    def _official_dl(dl_fn: Any) -> Any:
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("endpoint", "https://huggingface.co")
            return dl_fn(*args, **kwargs)

        return _wrapped

    hf_constants.ENDPOINT = "https://huggingface.co"
    hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = official_tpl
    if orig_fd_tpl is not None:
        file_download.HUGGINGFACE_CO_URL_TEMPLATE = official_tpl
    os.environ["HF_ENDPOINT"] = "https://huggingface.co"
    hub_mixin.hf_hub_download = _official_dl(orig_hub_dl)
    file_download.hf_hub_download = _official_dl(orig_file_dl)
    try:
        yield
    finally:
        hf_constants.ENDPOINT = orig_const
        hf_constants.HUGGINGFACE_CO_URL_TEMPLATE = orig_const_tpl
        if orig_fd_tpl is not None:
            file_download.HUGGINGFACE_CO_URL_TEMPLATE = orig_fd_tpl
        if orig_env is None:
            os.environ.pop("HF_ENDPOINT", None)
        else:
            os.environ["HF_ENDPOINT"] = orig_env
        hub_mixin.hf_hub_download = orig_hub_dl
        file_download.hf_hub_download = orig_file_dl


def ensure_hf_or_ms_repo(
    repo_id: str,
    local_dir: Path,
    *,
    mirror_cfg: MirrorConfig | None = None,
    offline: bool = False,
) -> Path:
    """Ensure a model repo directory exists locally using configured mirror order."""
    has_config = (local_dir / "config.json").is_file()
    if has_config and local_dir.is_dir() and any(p.is_file() for p in local_dir.rglob("*.safetensors")):
        return local_dir
    if has_config and local_dir.is_dir() and any(p.is_file() for p in local_dir.rglob("*.bin")):
        return local_dir
    if offline:
        raise FileNotFoundError(f"Offline mode: model repo missing at {local_dir}")

    cfg = mirror_cfg or MirrorConfig()
    local_dir.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for source in cfg.order:
        _check_download_cancelled()
        try:
            return _resolve_repo_from_source(source, repo_id, local_dir, cfg.timeout_sec)
        except ModelDownloadCancelledError:
            raise
        except Exception as exc:
            errors.append(f"{source}: {exc}")
    raise RuntimeError(f"Failed to download repo {repo_id}: " + " | ".join(errors))
