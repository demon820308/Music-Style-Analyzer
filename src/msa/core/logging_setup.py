"""Rotating file logger configuration for the MSA backend."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from msa.core.platform_paths import resolve_platform_paths

_HANDLER_NAME = "msa_rotating_file"


def configure_logging(logs_dir: Path | None = None) -> Path:
    """Attach a rotating UTF-8 file handler to the 'msa' logger idempotently."""
    target_dir = logs_dir if logs_dir is not None else resolve_platform_paths().logs_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "backend.log"

    logger = logging.getLogger("msa")
    logger.setLevel(logging.INFO)

    for handler in logger.handlers:
        if handler.get_name() == _HANDLER_NAME:
            return log_file

    handler = RotatingFileHandler(
        log_file,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    handler.set_name(_HANDLER_NAME)
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    return log_file
