from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from msa.analyzers.base import AnalyzerResult
from msa.api import app as api_module
from msa.api.schemas import AnalysisReport, RuntimeMeta, TrackInfo
from msa.core.audio_io import AudioBundle
from msa.core.config import ProfileConfig, RuntimeConfig
from msa.core.pipeline import AnalysisCancelledError, StageRunner
from msa.exporters.json_export import delete_report, list_reports, report_path_for, save_report


def _sample_report(sha: str, filename: str, profile: str = "fast_mvp") -> AnalysisReport:
    return AnalysisReport(
        track=TrackInfo(
            sha256=sha,
            filename=filename,
            duration_sec=12.5,
            sample_rate_hz=44100,
            channels=2,
            codec="wav",
        ),
        runtime_meta=RuntimeMeta(profile=profile, device="cpu", elapsed_sec=0.5),
    )


def _dummy_bundle(tmp_path: Path) -> AudioBundle:
    audio_path = tmp_path / "tone.wav"
    audio_path.write_bytes(b"RIFF")
    return AudioBundle(
        sha256="a" * 64,
        filename="tone.wav",
        path=audio_path,
        waveform=np.zeros((4410, 2), dtype=np.float32),
        sample_rate=44100,
        channels=2,
        duration_sec=0.1,
        codec="wav",
    )


def test_stage_runner_cooperative_cancel_unloads_and_skips(tmp_path: Path) -> None:
    calls: list[str] = []
    cancel_event = threading.Event()

    class _FakeAnalyzer:
        def __init__(self, name: str, cancel_on_run: bool = False) -> None:
            self.name = name
            self._cancel_on_run = cancel_on_run

        def load(self, device: str, model_dir: Path) -> None:
            calls.append(f"load:{self.name}")

        def run(self, bundle: AudioBundle, ctx) -> AnalyzerResult:
            calls.append(f"run:{self.name}")
            if self._cancel_on_run:
                cancel_event.set()
            return AnalyzerResult(payload={"ok": True}, model_version="v1")

        def unload(self) -> None:
            calls.append(f"unload:{self.name}")

    cfg = RuntimeConfig()
    cfg.paths.data_dir = str(tmp_path / "data")
    prof = ProfileConfig(name="test_cancel", stages={})
    runner = StageRunner(cfg, prof)

    with pytest.raises(AnalysisCancelledError):
        runner.run(
            _dummy_bundle(tmp_path),
            analyzers=[_FakeAnalyzer("s1", cancel_on_run=True), _FakeAnalyzer("s2")],
            hw={"modules": {}, "cuda_available": False, "mps_available": False},
            cancel_event=cancel_event,
        )

    assert calls == ["load:s1", "run:s1", "unload:s1"]


def test_cancel_endpoint_active_and_missing() -> None:
    client = TestClient(api_module.app)
    assert client.post("/api/v1/analyze/nonexistent/cancel").status_code == 404

    ev = threading.Event()
    job_id = "test-active-job-123"
    with api_module._ACTIVE_JOBS_LOCK:
        api_module._ACTIVE_JOBS[job_id] = ev
    try:
        resp = client.post(f"/api/v1/analyze/{job_id}/cancel")
        assert resp.status_code == 200
        assert resp.json() == {"job_id": job_id, "cancelled": True}
        assert ev.is_set()
    finally:
        with api_module._ACTIVE_JOBS_LOCK:
            api_module._ACTIVE_JOBS.pop(job_id, None)


def test_reports_list_delete_and_path_traversal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(tmp_path / "settings.json"))

    sha1 = "1" * 64
    sha2 = "2" * 64
    p1 = save_report(tmp_path, _sample_report(sha1, "older.wav", "fast_mvp"))
    p1_bal = save_report(tmp_path, _sample_report(sha1, "older.wav", "balanced"))
    p2 = save_report(tmp_path, _sample_report(sha2, "newer.wav", "balanced"))

    now = time.time()
    os.utime(p1, (now - 100, now - 100))
    os.utime(p1_bal, (now - 50, now - 50))
    os.utime(p2, (now, now))

    # Corrupt file must be skipped cleanly.
    corrupt = tmp_path / "reports" / "bad.json"
    corrupt.write_text("{not-json", encoding="utf-8")

    items = list_reports(tmp_path, limit=10)
    assert [i["filename"] for i in items] == ["newer.wav", "older.wav", "older.wav"]

    # Path traversal rejected.
    with pytest.raises(ValueError):
        report_path_for(tmp_path, "../evil")
    with pytest.raises(ValueError):
        delete_report(tmp_path, "..\\evil")

    client = TestClient(api_module.app)
    assert client.get("/api/v1/reports/..%2Fevil").status_code in (400, 404)
    assert client.get("/api/v1/reports").status_code == 200
    assert len(client.get("/api/v1/reports").json()["items"]) == 3

    # Delete single profile.
    r_del_one = client.delete(f"/api/v1/reports/{sha1}?profile=fast_mvp")
    assert r_del_one.status_code == 200
    assert r_del_one.json() == {"deleted": 1}
    assert client.get(f"/api/v1/reports/{sha1}?profile=fast_mvp").status_code == 404
    assert client.get(f"/api/v1/reports/{sha1}?profile=balanced").status_code == 200

    # Delete remaining profiles for sha1.
    r_del_all = client.delete(f"/api/v1/reports/{sha1}")
    assert r_del_all.status_code == 200
    assert r_del_all.json() == {"deleted": 1}
    assert client.delete(f"/api/v1/reports/{sha1}").status_code == 404


def test_models_status_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MSA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("MSA_USER_SETTINGS_PATH", str(tmp_path / "settings.json"))

    discogs_dir = tmp_path / "models" / "discogs"
    discogs_dir.mkdir(parents=True)
    (discogs_dir / "discogs-effnet-bsdynamic-1.onnx").write_bytes(b"0" * 1024 * 1024)
    (discogs_dir / "voice_instrumental-discogs-effnet-1.onnx").write_bytes(b"1" * 1024)

    client = TestClient(api_module.app)
    resp = client.get("/api/v1/models/status")
    assert resp.status_code == 200
    data = resp.json()
    by_id = {item["id"]: item for item in data["items"]}
    assert by_id["discogs_effnet"]["installed"] is True
    assert by_id["discogs_effnet"]["size_mb"] >= 1.0
    assert by_id["muq_mulan"]["installed"] is False
    assert data["total_size_mb"] >= 1.0
