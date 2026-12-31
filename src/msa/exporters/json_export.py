"""Atomic JSON report persistence, history listing, and deletion under data_dir/reports/."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from msa.api.schemas import AnalysisReport
from msa.core.platform_paths import atomic_write_text

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_safe_token(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned or ".." in cleaned or not _SAFE_TOKEN_RE.match(cleaned):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return cleaned


def report_path_for(data_dir: Path, sha256: str, profile: str | None = None) -> Path:
    safe_sha = _validate_safe_token(sha256, "sha256")
    reports_dir = (data_dir / "reports").resolve()
    if profile is not None:
        safe_profile = _validate_safe_token(profile, "profile")
        filename = f"{safe_sha}.{safe_profile}.json"
    else:
        filename = f"{safe_sha}.json"
    out = (reports_dir / filename).resolve()
    if out.parent != reports_dir:
        raise ValueError(f"Report path escapes reports directory: {filename!r}")
    return out


def save_report(data_dir: Path, report: AnalysisReport) -> Path:
    profile = report.runtime_meta.profile if report.runtime_meta else None
    out_path = report_path_for(data_dir, report.track.sha256, profile=profile)
    payload = json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False)
    return atomic_write_text(out_path, payload, encoding="utf-8")


def load_report(data_dir: Path, sha256: str, profile: str | None = None) -> AnalysisReport | None:
    safe_sha = _validate_safe_token(sha256, "sha256")
    path = report_path_for(data_dir, safe_sha, profile=profile)
    if not path.is_file() and profile is None:
        reports_dir = data_dir / "reports"
        matches = sorted(
            reports_dir.glob(f"{safe_sha}.*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        path = matches[0] if matches else path
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return AnalysisReport.model_validate(data)


def list_reports(data_dir: Path, limit: int = 100) -> list[dict[str, Any]]:
    """Return report summaries sorted by modification time descending (skips unreadable files)."""
    reports_dir = data_dir / "reports"
    if not reports_dir.is_dir():
        return []
    cap = max(1, min(int(limit), 500))
    files = sorted(
        (p for p in reports_dir.glob("*.json") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    items: list[dict[str, Any]] = []
    for path in files:
        if len(items) >= cap:
            break
        try:
            stat = path.stat()
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                continue
            track = data.get("track") or {}
            rhythm = data.get("rhythm_and_key") or {}
            meta = data.get("runtime_meta") or {}
            prompt = data.get("ace_music_prompt") or {}
            errors = data.get("engine_errors") or []
            sha256 = str(track.get("sha256") or "")
            if not sha256:
                continue
            items.append(
                {
                    "sha256": sha256,
                    "profile": str(meta.get("profile") or ""),
                    "filename": str(track.get("filename") or path.name),
                    "duration_sec": track.get("duration_sec"),
                    "bpm": rhythm.get("bpm"),
                    "key": rhythm.get("key"),
                    "updated_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                    "has_errors": bool(errors),
                    "style_tags_zh": str(prompt.get("style_tags_zh") or ""),
                    "style_tags_en": str(prompt.get("style_tags_en") or ""),
                }
            )
        except Exception:
            continue
    return items


def delete_report(data_dir: Path, sha256: str, profile: str | None = None) -> int:
    """Delete one profile report (or all profiles for sha256 when profile is None)."""
    safe_sha = _validate_safe_token(sha256, "sha256")
    reports_dir = (data_dir / "reports").resolve()
    if not reports_dir.is_dir():
        return 0
    if profile is not None:
        target = report_path_for(data_dir, safe_sha, profile=profile)
        if target.is_file():
            target.unlink()
            return 1
        return 0
    deleted = 0
    candidates = [report_path_for(data_dir, safe_sha, profile=None)]
    candidates.extend(reports_dir.glob(f"{safe_sha}.*.json"))
    for path in candidates:
        resolved = path.resolve()
        if resolved.parent == reports_dir and resolved.is_file():
            resolved.unlink()
            deleted += 1
    return deleted
