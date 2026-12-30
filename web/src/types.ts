export interface TrackInfo {
  sha256: string;
  filename: string;
  duration_sec: number;
  sample_rate_hz: number;
  channels: number;
  codec: string;
}

export interface BpmCandidate {
  value: number;
  confidence: number;
  label: "primary" | "double_time" | "half_time" | string;
}

export interface RhythmAndKey {
  bpm: number | null;
  bpm_candidates: BpmCandidate[];
  tempo_stability: number | null;
  time_signature: string | null;
  key: string | null;
  camelot: string | null;
  key_confidence: number | null;
  user_override_bpm_multiplier: number;
}

export interface BandEnergyRatio {
  sub_20_60hz: number;
  bass_60_250hz: number;
  low_mid_250_500hz: number;
  mid_500_2000hz: number;
  upper_mid_2000_4000hz: number;
  presence_4000_6000hz: number;
  brilliance_6000_20000hz: number;
}

export interface LoudnessAndDynamics {
  integrated_lufs: number | null;
  loudness_range_lu: number | null;
  true_peak_dbtp: number | null;
  dynamic_complexity: number | null;
  stereo_width: number | null;
  harmonic_percussive_ratio: number | null;
  band_energy_ratio: BandEnergyRatio | null;
}

export interface StructureSegment {
  label: string;
  start_sec: number;
  end_sec: number;
  rms_db: number | null;
  top_style_hint: string | null;
}

export interface StructureInfo {
  source_model: string;
  segments: StructureSegment[];
}

export interface DiscogsTag {
  tag: string;
  score: number;
}

export interface BilingualTag {
  zh: string;
  en: string;
  score: number;
}

export interface MuqMulanBilingual {
  genre: BilingualTag[];
  subgenre: BilingualTag[];
  mood: BilingualTag[];
  instrument: BilingualTag[];
  vocal: BilingualTag[];
  production: BilingualTag[];
  era: BilingualTag[];
}

export interface TagsInfo {
  is_instrumental_prob: number | null;
  discogs_top_k: DiscogsTag[];
  muq_mulan_bilingual: MuqMulanBilingual | null;
}

export interface AceMusicPrompt {
  style_tags_en: string;
  style_tags_zh: string;
  caption_en: string;
  caption_zh: string;
  negative_hints: string[];
  confidence: number;
  generated_by: string;
}

export interface EngineError {
  stage: string;
  error_type: string;
  message: string;
}

export interface RuntimeMeta {
  profile: string;
  device: string;
  elapsed_sec: number;
  model_versions: Record<string, string>;
}

export interface AnalysisReport {
  schema_version: "1.0.0";
  track: TrackInfo;
  rhythm_and_key: RhythmAndKey | null;
  loudness_and_dynamics: LoudnessAndDynamics | null;
  structure: StructureInfo | null;
  tags: TagsInfo | null;
  stems: Record<string, unknown> | null;
  llm_caption: Record<string, unknown> | string | null;
  ace_music_prompt: AceMusicPrompt | null;
  engine_errors: EngineError[];
  runtime_meta: RuntimeMeta;
}

export interface ModuleStatus {
  available: boolean;
  device: string;
  reason: string | null;
}

export interface HardwareResponse {
  platform: string;
  python_version: string;
  torch_version: string | null;
  cuda_available: boolean;
  cuda_device_name: string | null;
  vram_total_gb: number | null;
  vram_free_gb: number | null;
  mps_available: boolean;
  ram_total_gb: number | null;
  cpu_count: number;
  ffmpeg_available: boolean;
  ffprobe_available: boolean;
  onnxruntime_version: string | null;
  onnx_providers: string[];
  warnings: string[];
  modules: Record<string, ModuleStatus>;
}

export interface BackendStatus {
  ready: boolean;
  api_base: string;
  message: string;
  error: string | null;
}

export interface AnalyzeProgressEvent {
  type: "status" | "progress" | "download" | "report" | "error";
  stage?: string;
  status?: "running" | "done" | "error";
  index?: number;
  total?: number;
  percent?: number;
  elapsed_sec?: number;
  device?: string;
  filename?: string;
  downloaded_mb?: number;
  total_mb?: number;
  speed_mbps?: number;
  message?: string;
  error?: string;
  cached?: boolean;
  report?: AnalysisReport;
}
