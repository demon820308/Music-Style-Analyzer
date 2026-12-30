from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TrackInfo(BaseModel):
    sha256: str = Field(..., min_length=64, max_length=64)
    filename: str
    duration_sec: float
    sample_rate_hz: int
    channels: int
    codec: str


class BpmCandidate(BaseModel):
    value: float
    confidence: float = Field(..., ge=0.0, le=1.0)
    label: Literal["primary", "double_time", "half_time"] | str


class RhythmAndKey(BaseModel):
    bpm: float | None = None
    bpm_candidates: list[BpmCandidate] = Field(default_factory=list)
    tempo_stability: float | None = None
    time_signature: str | None = None
    key: str | None = None
    camelot: str | None = None
    key_confidence: float | None = None
    user_override_bpm_multiplier: float = 1.0


class BandEnergyRatio(BaseModel):
    sub_20_60hz: float
    bass_60_250hz: float
    low_mid_250_500hz: float
    mid_500_2000hz: float
    upper_mid_2000_4000hz: float
    presence_4000_6000hz: float
    brilliance_6000_20000hz: float


class LoudnessAndDynamics(BaseModel):
    integrated_lufs: float | None = None
    loudness_range_lu: float | None = None
    true_peak_dbtp: float | None = None
    dynamic_complexity: float | None = None
    stereo_width: float | None = None
    harmonic_percussive_ratio: float | None = None
    band_energy_ratio: BandEnergyRatio | None = None


class StructureSegment(BaseModel):
    label: str
    start_sec: float
    end_sec: float
    rms_db: float | None = None
    top_style_hint: str | None = None


class StructureInfo(BaseModel):
    source_model: str
    segments: list[StructureSegment] = Field(default_factory=list)


class DiscogsTag(BaseModel):
    tag: str
    score: float


class BilingualTag(BaseModel):
    zh: str
    en: str
    score: float


class MuqMulanBilingual(BaseModel):
    genre: list[BilingualTag] = Field(default_factory=list)
    subgenre: list[BilingualTag] = Field(default_factory=list)
    mood: list[BilingualTag] = Field(default_factory=list)
    instrument: list[BilingualTag] = Field(default_factory=list)
    vocal: list[BilingualTag] = Field(default_factory=list)
    production: list[BilingualTag] = Field(default_factory=list)
    era: list[BilingualTag] = Field(default_factory=list)


class TagsInfo(BaseModel):
    is_instrumental_prob: float | None = None
    discogs_top_k: list[DiscogsTag] = Field(default_factory=list)
    muq_mulan_bilingual: MuqMulanBilingual | None = None


class AceMusicPrompt(BaseModel):
    style_tags_en: str
    style_tags_zh: str
    caption_en: str
    caption_zh: str
    negative_hints: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    generated_by: str


class EngineError(BaseModel):
    stage: str
    error_type: str
    message: str


class RuntimeMeta(BaseModel):
    profile: str
    device: str
    elapsed_sec: float
    model_versions: dict[str, str] = Field(default_factory=dict)


class AnalysisReport(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    track: TrackInfo
    rhythm_and_key: RhythmAndKey | None = None
    loudness_and_dynamics: LoudnessAndDynamics | None = None
    structure: StructureInfo | None = None
    tags: TagsInfo | None = None
    stems: dict[str, Any] | None = None
    llm_caption: dict[str, Any] | str | None = None
    ace_music_prompt: AceMusicPrompt | None = None
    engine_errors: list[EngineError] = Field(default_factory=list)
    runtime_meta: RuntimeMeta


class ModuleStatus(BaseModel):
    available: bool
    device: str
    reason: str | None = None


class HardwareResponse(BaseModel):
    platform: str
    python_version: str
    torch_version: str | None = None
    cuda_available: bool
    cuda_device_name: str | None = None
    vram_total_gb: float | None = None
    vram_free_gb: float | None = None
    mps_available: bool
    ram_total_gb: float | None = None
    cpu_count: int
    ffmpeg_available: bool
    ffprobe_available: bool
    onnxruntime_version: str | None = None
    onnx_providers: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    modules: dict[str, ModuleStatus] = Field(default_factory=dict)
