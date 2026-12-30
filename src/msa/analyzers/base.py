from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from msa.core.audio_io import AudioBundle
from msa.core.config import RuntimeConfig


@dataclass
class AnalyzerResult:
    payload: dict[str, Any] | None
    warnings: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
    model_version: str | None = None


@dataclass
class AnalysisContext:
    config: RuntimeConfig
    results: dict[str, Any] = field(default_factory=dict)


class AnalyzerProtocol(Protocol):
    name: str

    def load(self, device: str, model_dir: Path) -> None: ...

    def run(self, bundle: AudioBundle, context: AnalysisContext) -> AnalyzerResult: ...

    def unload(self) -> None: ...
