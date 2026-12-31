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
  needs_bootstrap?: boolean;
  bootstrapping?: boolean;
}

export interface AnalyzeProgressEvent {
  type: "job" | "status" | "progress" | "download" | "report" | "cancelled" | "error";
  job_id?: string;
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

export interface ReportSummary {
  sha256: string;
  profile: string;
  filename: string;
  duration_sec: number | null;
  bpm: number | null;
  key: string | null;
  updated_at: string;
  has_errors: boolean;
  style_tags_zh: string;
  style_tags_en: string;
}

export interface ReportListResponse {
  items: ReportSummary[];
}

export type MirrorSource = "modelscope" | "huggingface";

export interface SettingsOverrides {
  data_dir: string | null;
  mirror_order: MirrorSource[] | null;
  default_profile: string | null;
  ffmpeg_path: string | null;
  roformer_model_dir: string | null;
  qwen_model_path: string | null;
  http_proxy: string | null;
  https_proxy: string | null;
}

export interface SettingsEffective {
  data_dir: string;
  ffmpeg_path: string | null;
  ffprobe_path: string | null;
  mirror_order: MirrorSource[];
  default_profile: string;
  roformer_model_dir: string;
  qwen_model_path: string;
  http_proxy: string | null;
  https_proxy: string | null;
}

export interface SettingsResponse {
  schema_version: number;
  config_file: string;
  logs_dir: string;
  available_profiles: string[];
  defaults: {
    data_dir: string;
    mirror_order: MirrorSource[];
    default_profile: string;
  };
  overrides: SettingsOverrides;
  effective: SettingsEffective;
}

export type SettingsPatchPayload = Partial<SettingsOverrides>;

export interface ModelInventoryItem {
  id: string;
  label: string;
  installed: boolean;
  path: string;
  size_mb: number;
  profiles: string[];
  vram_hint_gb: number;
  source: string;
  downloadable?: boolean;
  deletable?: boolean;
}

export interface ModelInventoryResponse {
  models_dir: string;
  total_size_mb: number;
  items: ModelInventoryItem[];
}

export interface ModelDownloadEvent {
  type: "job" | "status" | "download" | "done" | "cancelled" | "error";
  job_id?: string;
  model_id?: string;
  message?: string;
  filename?: string;
  downloaded_mb?: number;
  total_mb?: number;
  percent?: number;
  speed_mbps?: number;
  inventory?: ModelInventoryResponse;
}

export interface ModelDeleteResponse {
  model_id: string;
  deleted: boolean;
  freed_mb: number;
  inventory: ModelInventoryResponse;
}
