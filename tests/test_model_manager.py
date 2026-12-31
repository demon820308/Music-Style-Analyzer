from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from msa.api import app as api_module
from msa.core.config import load_runtime_config
from msa.models import manager as model_manager
from msa.models.inventory import get_model_inventory
from msa.models.mirror_manager import ModelDownloadCancelledError


def _parse_ndjson(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_inventory_splits_qwen_3b_and_7b_with_deletable_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(tmp_path / "settings.json"))

    q3b_dir = tmp_path / "models" / "qwen_omni" / "Qwen2.5-Omni-3B"
    q3b_dir.mkdir(parents=True)
    (q3b_dir / "config.json").write_text("{}", encoding="utf-8")
    (q3b_dir / "model.safetensors").write_bytes(b"x" * 1024)

    inv = get_model_inventory(load_runtime_config())
    by_id = {item["id"]: item for item in inv["items"]}

    assert "qwen_omni" not in by_id
    assert by_id["qwen_omni_3b"]["installed"] is True
    assert by_id["qwen_omni_3b"]["deletable"] is True
    assert by_id["qwen_omni_7b"]["installed"] is False
    assert by_id["qwen_omni_7b"]["deletable"] is False


def test_model_download_stream_and_unknown_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(tmp_path / "settings.json"))

    def _fake_download(model_id, cfg, *, on_progress=None, cancel_event=None):
        del cancel_event
        if on_progress:
            on_progress({"type": "status", "model_id": model_id, "message": "downloading"})
            on_progress(
                {
                    "type": "download",
                    "model_id": model_id,
                    "filename": "model.safetensors",
                    "downloaded_mb": 1.0,
                    "total_mb": 2.0,
                    "percent": 50,
                    "speed_mbps": 1.0,
                }
            )
        return get_model_inventory(cfg)

    monkeypatch.setattr(api_module, "download_model", _fake_download)
    client = TestClient(api_module.app)

    r_bad = client.post("/api/v1/models/not_a_real_model/download")
    assert r_bad.status_code == 404

    r_ok = client.post("/api/v1/models/muq_mulan/download")
    assert r_ok.status_code == 200
    events = _parse_ndjson(r_ok.text)
    types = [ev["type"] for ev in events]
    assert types[0] == "job"
    assert "status" in types
    assert "download" in types
    assert types[-1] == "done"
    assert "inventory" in events[-1]


def test_model_download_cancel_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(tmp_path / "settings.json"))

    started = threading.Event()
    captured_job: list[str] = []

    def _fake_download(model_id, cfg, *, on_progress=None, cancel_event=None):
        del model_id, cfg, on_progress
        started.set()
        assert cancel_event is not None
        cancel_event.wait(timeout=5.0)
        raise ModelDownloadCancelledError("模型下载已取消")

    monkeypatch.setattr(api_module, "download_model", _fake_download)
    client = TestClient(api_module.app)

    assert client.post("/api/v1/models/downloads/missing/cancel").status_code == 404

    def _trigger_cancel() -> None:
        started.wait(timeout=5.0)
        with api_module._ACTIVE_JOBS_LOCK:
            job_id = next(iter(api_module._ACTIVE_JOBS.keys()))
        captured_job.append(job_id)
        resp = client.post(f"/api/v1/models/downloads/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.json() == {"job_id": job_id, "cancelled": True}

    t = threading.Thread(target=_trigger_cancel, daemon=True)
    t.start()
    r = client.post("/api/v1/models/qwen_omni_3b/download")
    t.join(timeout=5.0)

    assert r.status_code == 200
    events = _parse_ndjson(r.text)
    assert events[-1]["type"] == "cancelled"
    assert len(captured_job) == 1


def test_delete_managed_model_and_reject_external_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    ext_dir = tmp_path / "external_qwen_7b"
    ext_dir.mkdir(parents=True)
    (ext_dir / "config.json").write_text("{}", encoding="utf-8")
    (ext_dir / "model.safetensors").write_bytes(b"z" * 2048)

    monkeypatch.setenv("MSA_DATA_DIR", str(data_dir))
    settings_path = tmp_path / "settings.json"
    settings_path.write_text(
        json.dumps({"schema_version": 1, "qwen_model_path": str(ext_dir)}),
        encoding="utf-8",
    )
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(settings_path))

    # Create managed muq_mulan directory.
    muq_dir = data_dir / "models" / "muq_mulan"
    muq_dir.mkdir(parents=True)
    (muq_dir / "weights.bin").write_bytes(b"a" * (1024 * 1024))

    client = TestClient(api_module.app)

    # External path cannot be deleted via API.
    r_ext = client.delete("/api/v1/models/qwen_omni_7b")
    assert r_ext.status_code == 400
    assert ext_dir.is_dir()

    # Managed directory is deleted cleanly.
    r_del = client.delete("/api/v1/models/muq_mulan")
    assert r_del.status_code == 200
    payload = r_del.json()
    assert payload["deleted"] is True
    assert payload["freed_mb"] >= 1.0
    assert not muq_dir.exists()

    # Deleting again returns 404.
    assert client.delete("/api/v1/models/muq_mulan").status_code == 404
    assert client.delete("/api/v1/models/unknown_id").status_code == 404

    # Direct guard test.
    with pytest.raises(PermissionError):
        model_manager.delete_model("qwen_omni_7b", load_runtime_config())
