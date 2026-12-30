"""Atomic JSON report persistence under data_dir/reports/{sha256}.json."""

from __future__ import annotations

import json
import os
from pathlib import Path

from msa.api.schemas import AnalysisReport


def report_path_for(data_dir: Path, sha256: str, profile: str | None = None) -> Path:
    suffix = f".{profile}" if profile else ""
    return data_dir / "reports" / f"{sha256}{suffix}.json"


def save_report(data_dir: Path, report: AnalysisReport) -> Path:
    profile = report.runtime_meta.profile if report.runtime_meta else None
    out_path = report_path_for(data_dir, report.track.sha256, profile=profile)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f"{out_path.name}.part")
    payload = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def load_report(data_dir: Path, sha256: str, profile: str | None = None) -> AnalysisReport | None:
    path = report_path_for(data_dir, sha256, profile=profile)
    if not path.is_file() and profile is None:
        matches = sorted(
            (data_dir / "reports").glob(f"{sha256}.*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        path = matches[0] if matches else path
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return AnalysisReport.model_validate(data)
