"""Unit tests for Hugging Face mirror fallback."""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import constants as hf_constants
from huggingface_hub import snapshot_download as _orig_snapshot  # noqa: F401
from msa.models import mirror_manager


def test_hf_mirror_falls_back_to_official_endpoint(monkeypatch, tmp_path: Path) -> None:
    calls: list[str | None] = []

    def fake_snapshot_download(*, repo_id: str, local_dir: str, etag_timeout: int, endpoint: str | None = None) -> str:
        calls.append(endpoint)
        if endpoint is None:
            raise OSError("mirror 308 missing metadata headers")
        return local_dir

    monkeypatch.setattr(hf_constants, "ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    out = mirror_manager._resolve_repo_from_source("huggingface", "OpenMuQ/MuQ-MuLan-large", tmp_path, 15)
    assert out == tmp_path
    assert calls == [None, "https://huggingface.co"]


def test_hf_official_endpoint_restores_state(monkeypatch) -> None:
    from huggingface_hub import file_download, hub_mixin

    orig_hub_dl = hub_mixin.hf_hub_download
    orig_file_dl = file_download.hf_hub_download
    orig_fd_tpl = file_download.HUGGINGFACE_CO_URL_TEMPLATE
    monkeypatch.setattr(hf_constants, "ENDPOINT", "https://hf-mirror.com")
    monkeypatch.setattr(hf_constants, "HUGGINGFACE_CO_URL_TEMPLATE", "https://hf-mirror.com/{repo_id}/resolve/{revision}/{filename}")
    monkeypatch.setattr(file_download, "HUGGINGFACE_CO_URL_TEMPLATE", "https://hf-mirror.com/{repo_id}/resolve/{revision}/{filename}")

    with mirror_manager.hf_official_endpoint():
        assert hf_constants.ENDPOINT == "https://huggingface.co"
        assert hf_constants.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://huggingface.co/")
        assert file_download.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://huggingface.co/")
        assert hub_mixin.hf_hub_download is not orig_hub_dl
        assert file_download.hf_hub_download is not orig_file_dl

    assert hf_constants.ENDPOINT == "https://hf-mirror.com"
    assert hf_constants.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://hf-mirror.com/")
    assert file_download.HUGGINGFACE_CO_URL_TEMPLATE.startswith("https://hf-mirror.com/")
    assert hub_mixin.hf_hub_download is orig_hub_dl
    assert file_download.hf_hub_download is orig_file_dl


def test_ensure_repo_requires_config_json(tmp_path: Path) -> None:
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    try:
        mirror_manager.ensure_hf_or_ms_repo("org/repo", tmp_path, offline=True)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError when config.json is missing")

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    assert mirror_manager.ensure_hf_or_ms_repo("org/repo", tmp_path, offline=True) == tmp_path


def test_progress_tqdm_emits_byte_stats_only() -> None:
    events: list[dict] = []
    with mirror_manager.download_progress_scope(events.append):
        with mirror_manager._ProgressTqdm(desc="pytorch_model.bin", total=10 * 1024 * 1024, unit="B") as bar:
            bar.update(5 * 1024 * 1024)
            bar.update(5 * 1024 * 1024)
        with mirror_manager._ProgressTqdm(desc="Fetching 3 files", total=3, unit="it") as file_bar:
            file_bar.update(3)

    assert events
    assert events[-1]["filename"] == "pytorch_model.bin"
    assert events[-1]["percent"] == 100
    assert events[-1]["total_mb"] == 10.0
    assert events[-1]["speed_mbps"] >= 0
    assert all(ev["filename"] != "Fetching 3 files" for ev in events)
