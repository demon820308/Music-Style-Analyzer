import { useEffect, useMemo, useRef, useState } from "react";
import {
  analyzeAudio,
  fetchBackendStatus,
  fetchHardware,
  overrideBpm,
} from "./api";
import WaveformView from "./components/WaveformView";
import type {
  AnalysisReport,
  BackendStatus,
  BandEnergyRatio,
  BilingualTag,
  HardwareResponse,
  MuqMulanBilingual,
} from "./types";

const BAND_LABELS: Array<[keyof BandEnergyRatio, string]> = [
  ["sub_20_60hz", "20-60Hz"],
  ["bass_60_250hz", "60-250Hz"],
  ["low_mid_250_500hz", "250-500Hz"],
  ["mid_500_2000hz", "500-2kHz"],
  ["upper_mid_2000_4000hz", "2k-4kHz"],
  ["presence_4000_6000hz", "4k-6kHz"],
  ["brilliance_6000_20000hz", "6k-20kHz"],
];

const TAG_GROUPS: Array<[keyof MuqMulanBilingual, string]> = [
  ["genre", "流派"],
  ["subgenre", "子流派"],
  ["mood", "情绪"],
  ["instrument", "乐器"],
  ["vocal", "人声"],
  ["production", "制作"],
  ["era", "年代"],
];

function fmtNum(value: number | null | undefined, digits = 1, unit = ""): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${value.toFixed(digits)}${unit}`;
}

export default function App() {
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    const saved = localStorage.getItem("msa-theme");
    return saved === "dark" ? "dark" : "light";
  });
  const [profile, setProfile] = useState("fast_mvp");
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);
  const [backendStatus, setBackendStatus] = useState<BackendStatus | null>(null);
  const [hwError, setHwError] = useState<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);

  const [analyzing, setAnalyzing] = useState(false);
  const [progress, setProgress] = useState<{
    percent: number;
    message: string;
    stage?: string;
    device?: string;
    status?: "running" | "done" | "error";
    elapsedSec: number;
  } | null>(null);
  const [downloadProgress, setDownloadProgress] = useState<{
    filename: string;
    downloadedMb: number;
    totalMb: number;
    percent: number;
    speedMbps: number;
  } | null>(null);
  const [stageWarnings, setStageWarnings] = useState<string[]>([]);
  const [overriding, setOverriding] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [report, setReport] = useState<AnalysisReport | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [reanalyzeOpen, setReanalyzeOpen] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const analyzeStartRef = useRef<number>(0);

  useEffect(() => {
    if (!analyzing) return;
    const id = window.setInterval(() => {
      const elapsedSec = Math.floor((Date.now() - analyzeStartRef.current) / 1000);
      setProgress((prev) => (prev ? { ...prev, elapsedSec } : prev));
    }, 1000);
    return () => window.clearInterval(id);
  }, [analyzing]);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("msa-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    let timer: number | undefined;

    const poll = async () => {
      const status = await fetchBackendStatus();
      if (cancelled) return;
      if (status) {
        setBackendStatus(status);
        if (!status.ready && !status.error) {
          timer = window.setTimeout(poll, 700);
          return;
        }
        if (status.error) {
          setHwError(status.error);
          return;
        }
      }
      try {
        const hw = await fetchHardware();
        if (!cancelled) {
          setHardware(hw);
          setHwError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setHwError(err instanceof Error ? err.message : String(err));
          timer = window.setTimeout(poll, 1500);
        }
      }
    };

    poll();
    return () => {
      cancelled = true;
      if (timer) window.clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const handleSelectFile = (file: File | undefined) => {
    if (!file) return;
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setSelectedFile(file);
    setAudioUrl(URL.createObjectURL(file));
    setErrorMsg(null);
  };

  const handleAnalyze = async (forceRefresh = false, qwenOnly = false): Promise<boolean> => {
    if (!selectedFile) return false;
    analyzeStartRef.current = Date.now();
    let hitCache = false;
    setAnalyzing(true);
    setErrorMsg(null);
    setStageWarnings([]);
    setDownloadProgress(null);
    setProgress({
      percent: 1,
      message: "正在上传音频到分析引擎...",
      status: "running",
      elapsedSec: 0,
    });
    try {
      const data = await analyzeAudio(selectedFile, profile, forceRefresh, (ev) => {
        const elapsedSec = Math.floor((Date.now() - analyzeStartRef.current) / 1000);
        if (ev.type === "download") {
          setDownloadProgress({
            filename: ev.filename || "模型文件",
            downloadedMb: ev.downloaded_mb ?? 0,
            totalMb: ev.total_mb ?? 0,
            percent: Math.max(0, Math.min(100, ev.percent ?? 0)),
            speedMbps: ev.speed_mbps ?? 0,
          });
        } else if (ev.type === "status" || ev.type === "progress") {
          if (ev.status === "done" || ev.status === "error" || ev.type === "status") {
            setDownloadProgress(null);
          }
          setProgress({
            percent: Math.max(0, Math.min(100, ev.percent ?? 0)),
            message: ev.message || "处理中...",
            stage: ev.stage,
            device: ev.device,
            status: ev.status ?? "running",
            elapsedSec,
          });
          if (ev.status === "error" && ev.message) {
            setStageWarnings((prev) => [...prev, ev.error ? `${ev.message}: ${ev.error}` : ev.message!]);
          }
        } else if (ev.type === "report") {
          hitCache = Boolean(ev.cached);
          setDownloadProgress(null);
          setProgress({
            percent: 100,
            message: ev.cached ? "已命中缓存报告" : "分析完成",
            status: "done",
            elapsedSec,
          });
        }
      }, qwenOnly);
      setReport(data);
      return hitCache;
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setProgress(null);
      setDownloadProgress(null);
      return false;
    } finally {
      setAnalyzing(false);
    }
  };

  const canQwenOnly = profile === "deep" || profile === "Qwen2.5-Omni-7B";

  const handleAnalyzeClick = async () => {
    if (!selectedFile) return;
    if (
      report &&
      report.track.filename === selectedFile.name &&
      report.runtime_meta?.profile === profile
    ) {
      setReanalyzeOpen(true);
      return;
    }
    const hitCache = await handleAnalyze(false, false);
    if (hitCache) {
      setReanalyzeOpen(true);
    }
  };

  const handleBpmMultiplier = async (factor: number) => {
    if (!report?.rhythm_and_key) return;
    const nextMultiplier = Number(
      (report.rhythm_and_key.user_override_bpm_multiplier * factor).toFixed(4)
    );
    if (nextMultiplier < 0.25 || nextMultiplier > 4.0) return;
    setOverriding(true);
    setErrorMsg(null);
    try {
      const updated = await overrideBpm(report.track.sha256, nextMultiplier);
      setReport(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setOverriding(false);
    }
  };

  const copyText = async (key: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1200);
    } catch {
      setErrorMsg("剪贴板写入失败");
    }
  };

  const hardwareLabel = useMemo(() => {
    if (hwError) return `后端异常: ${hwError}`;
    if (backendStatus && !backendStatus.ready) return backendStatus.message || "正在启动后端...";
    if (!hardware) return "检测硬件中...";
    if (hardware.cuda_available && hardware.cuda_device_name) {
      const vram = hardware.vram_total_gb ? ` ${hardware.vram_total_gb.toFixed(1)}GB` : "";
      return `CUDA · ${hardware.cuda_device_name}${vram}`;
    }
    return `CPU · ${hardware.cpu_count}T`;
  }, [backendStatus, hardware, hwError]);

  const rk = report?.rhythm_and_key ?? null;
  const ld = report?.loudness_and_dynamics ?? null;
  const bands = ld?.band_energy_ratio ?? null;
  const bilingual = report?.tags?.muq_mulan_bilingual ?? null;
  const prompt = report?.ace_music_prompt ?? null;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <h1>Music Style Analyzer</h1>
          <span className="brand-sub">Schema 1.0.0</span>
        </div>
        <div className="topbar-controls">
          <span
            className={`status-chip ${hwError ? "error" : hardware ? "ready" : ""}`}
            title={hwError ?? hardware?.onnx_providers.join(", ")}
          >
            {hardwareLabel}
          </span>
          <button
            className="btn"
            type="button"
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "light" ? "黑金红" : "纯白"}
          </button>
        </div>
      </header>

      <section
        className={`upload-bar ${dragging ? "dragging" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleSelectFile(e.dataTransfer.files?.[0]);
        }}
      >
        <input
          ref={inputRef}
          className="hidden-input"
          type="file"
          accept="audio/*,.flac,.wav,.mp3,.m4a,.ogg,.opus,.aac"
          onChange={(e) => handleSelectFile(e.target.files?.[0])}
        />
        <div className="upload-info">
          <div className="upload-title">
            {selectedFile ? selectedFile.name : "拖拽音频文件到这里，或点击选择"}
          </div>
          <div className="upload-meta">
            {selectedFile
              ? `${(selectedFile.size / 1024 / 1024).toFixed(2)} MB`
              : "支持 WAV / FLAC / MP3 / M4A / OGG / OPUS"}
          </div>
        </div>
        <div className="upload-actions">
          <select
            className="select"
            value={profile}
            onChange={(e) => setProfile(e.target.value)}
            aria-label="分析配置"
          >
            <option value="fast_mvp">fast_mvp</option>
            <option value="balanced">balanced</option>
            <option value="deep">deep</option>
            <option value="Qwen2.5-Omni-7B">Qwen2.5-Omni-7B</option>
          </select>
          <button
            className="btn"
            type="button"
            onClick={() => inputRef.current?.click()}
          >
            选择文件
          </button>
          <button
            className="btn btn-primary"
            type="button"
            disabled={!selectedFile || analyzing || Boolean(hwError && !hardware)}
            onClick={() => void handleAnalyzeClick()}
          >
            {analyzing ? "分析中..." : "开始分析"}
          </button>
        </div>
      </section>

      {analyzing && progress && (
        <section className="progress-card" aria-live="polite">
          <div className="progress-header">
            <span className="progress-message">{progress.message}</span>
            <span className="progress-stats">
              {progress.percent}% · {progress.elapsedSec}s
            </span>
          </div>
          <div
            className="progress-track"
            role="progressbar"
            aria-valuenow={progress.percent}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div
              className="progress-fill"
              style={{ width: `${progress.percent}%` }}
            />
          </div>
          {downloadProgress && (
            <div className="download-progress">
              <div className="download-progress-header">
                <span>正在下载：{downloadProgress.filename}</span>
                <span>
                  {downloadProgress.downloadedMb.toFixed(1)} / {downloadProgress.totalMb.toFixed(1)} MB ({downloadProgress.percent}%) · {downloadProgress.speedMbps.toFixed(2)} MB/s
                </span>
              </div>
              <div className="progress-track download-track">
                <div
                  className="progress-fill download-fill"
                  style={{ width: `${downloadProgress.percent}%` }}
                />
              </div>
            </div>
          )}
          <div className="progress-meta">
            <span>
              profile: {profile}
              {progress.device ? ` · ${progress.device}` : ""}
            </span>
            {!downloadProgress && (progress.stage === "tagger_muq_mulan" || progress.stage === "structure_allin1") ? (
              <span>首次运行可能正在自动下载模型权重，请耐心等待</span>
            ) : null}
          </div>
          {stageWarnings.length > 0 && (
            <ul className="alert-list">
              {stageWarnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          )}
        </section>
      )}

      {errorMsg && (
        <div className="alert" role="alert">
          {errorMsg}
        </div>
      )}

      {report && report.engine_errors.length > 0 && (
        <div className="alert" role="alert">
          <strong>部分分析阶段返回错误（相关字段已保持为空）</strong>
          <ul className="alert-list">
            {report.engine_errors.map((e, i) => (
              <li key={`${e.stage}-${i}`}>
                [{e.stage}] {e.error_type}: {e.message}
              </li>
            ))}
          </ul>
        </div>
      )}

      <WaveformView
        audioUrl={audioUrl}
        segments={report?.structure?.segments ?? []}
        theme={theme}
      />

      {report && (
        <>
          <div className="grid-two">
            <section className="panel">
              <div className="panel-head">
                <h2 className="panel-title">节奏、调性与声学指标</h2>
                <span className="panel-meta">
                  {report.runtime_meta.profile} · {report.runtime_meta.elapsed_sec.toFixed(2)}s
                </span>
              </div>
              <div className="metric-grid">
                <div className="metric-cell">
                  <span className="metric-label">BPM</span>
                  <div className="metric-value-row">
                    <span className="metric-value">{fmtNum(rk?.bpm, 1)}</span>
                    <div style={{ display: "flex", gap: 4 }}>
                      <button
                        className="btn btn-sm"
                        type="button"
                        disabled={!rk?.bpm || overriding}
                        onClick={() => handleBpmMultiplier(0.5)}
                      >
                        ÷2
                      </button>
                      <button
                        className="btn btn-sm"
                        type="button"
                        disabled={!rk?.bpm || overriding}
                        onClick={() => handleBpmMultiplier(2)}
                      >
                        ×2
                      </button>
                    </div>
                  </div>
                  <span className="metric-sub">
                    倍率 {rk ? `${rk.user_override_bpm_multiplier}×` : "—"} · 稳定性{" "}
                    {fmtNum(rk?.tempo_stability, 2)}
                  </span>
                </div>

                <div className="metric-cell">
                  <span className="metric-label">调性 / Camelot</span>
                  <span className="metric-value">
                    {rk?.key ?? "—"} {rk?.camelot ? `(${rk.camelot})` : ""}
                  </span>
                  <span className="metric-sub">
                    置信度 {fmtNum(rk?.key_confidence, 2)} · 拍号 {rk?.time_signature ?? "—"}
                  </span>
                </div>

                <div className="metric-cell">
                  <span className="metric-label">综合响度 / 动态</span>
                  <span className="metric-value">{fmtNum(ld?.integrated_lufs, 1, " LUFS")}</span>
                  <span className="metric-sub">
                    LRA {fmtNum(ld?.loudness_range_lu, 1, " LU")} · 峰值{" "}
                    {fmtNum(ld?.true_peak_dbtp, 1, " dBTP")}
                  </span>
                </div>

                <div className="metric-cell">
                  <span className="metric-label">声场 / 和声打击比</span>
                  <span className="metric-value">{fmtNum(ld?.stereo_width, 2)}</span>
                  <span className="metric-sub">
                    HPR {fmtNum(ld?.harmonic_percussive_ratio, 2)} · 器乐概率{" "}
                    {report.tags?.is_instrumental_prob != null
                      ? `${(report.tags.is_instrumental_prob * 100).toFixed(0)}%`
                      : "—"}
                  </span>
                </div>
              </div>

              {bands && (
                <div className="bands">
                  {BAND_LABELS.map(([key, label]) => {
                    const val = bands[key] ?? 0;
                    const pct = Math.max(0, Math.min(100, val * 100));
                    return (
                      <div key={key} className="band-row">
                        <span className="muted">{label}</span>
                        <div className="band-track">
                          <div className="band-fill" style={{ width: `${pct}%` }} />
                        </div>
                        <span>{pct.toFixed(1)}%</span>
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <section className="panel">
              <div className="panel-head">
                <h2 className="panel-title">风格与双语语义标签</h2>
                <span className="panel-meta">
                  {report.track.sample_rate_hz} Hz · {report.track.channels}ch ·{" "}
                  {report.track.codec}
                </span>
              </div>

              <div className="tag-section">
                {bilingual ? (
                  TAG_GROUPS.map(([key, label]) => {
                    const items: BilingualTag[] = bilingual[key] ?? [];
                    if (items.length === 0) return null;
                    return (
                      <div key={key} className="tag-group">
                        <span className="tag-group-label">{label}</span>
                        <div className="tag-list">
                          {items.map((t) => (
                            <span key={`${key}-${t.en}`} className="tag-chip">
                              {t.zh} / {t.en}
                              <span className="tag-score">{t.score.toFixed(2)}</span>
                            </span>
                          ))}
                        </div>
                      </div>
                    );
                  })
                ) : (
                  <span className="muted">
                    当前 Profile（{report.runtime_meta.profile}）未启用 MuQ-MuLan 双语标签。
                  </span>
                )}

                {report.tags && report.tags.discogs_top_k.length > 0 && (
                  <div className="tag-group">
                    <span className="tag-group-label">Discogs</span>
                    <div className="tag-list">
                      {report.tags.discogs_top_k.slice(0, 8).map((t) => (
                        <span key={t.tag} className="tag-chip">
                          {t.tag}
                          <span className="tag-score">{t.score.toFixed(2)}</span>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </section>
          </div>

          {prompt && (
            <section className="panel">
              <div className="panel-head">
                <h2 className="panel-title">ACE-Music 提示词</h2>
                <span className="panel-meta">
                  置信度 {prompt.confidence.toFixed(2)} · {prompt.generated_by}
                </span>
              </div>

              <div className="prompt-grid">
                <div className="prompt-box">
                  <div className="prompt-head">
                    <span>style_tags_en</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("tags_en", prompt.style_tags_en)}
                    >
                      {copiedKey === "tags_en" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <pre className="prompt-text">{prompt.style_tags_en}</pre>
                </div>

                <div className="prompt-box">
                  <div className="prompt-head">
                    <span>style_tags_zh</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("tags_zh", prompt.style_tags_zh)}
                    >
                      {copiedKey === "tags_zh" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <pre className="prompt-text">{prompt.style_tags_zh}</pre>
                </div>

                <div className="prompt-box">
                  <div className="prompt-head">
                    <span>caption_en</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("cap_en", prompt.caption_en)}
                    >
                      {copiedKey === "cap_en" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <pre className="prompt-text">{prompt.caption_en}</pre>
                </div>

                <div className="prompt-box">
                  <div className="prompt-head">
                    <span>caption_zh</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("cap_zh", prompt.caption_zh)}
                    >
                      {copiedKey === "cap_zh" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <pre className="prompt-text">{prompt.caption_zh}</pre>
                </div>
              </div>

              {prompt.negative_hints.length > 0 && (
                <div style={{ marginTop: 12 }}>
                  <div className="prompt-head" style={{ marginBottom: 6 }}>
                    <span>negative_hints</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("neg", prompt.negative_hints.join(", "))}
                    >
                      {copiedKey === "neg" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <div className="tag-list">
                    {prompt.negative_hints.map((h) => (
                      <span key={h} className="tag-chip">
                        {h}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>
          )}
          {report.llm_caption && (
            <section className="card">
              <div className="card-header">
                <h2>Qwen2.5-Omni 描述</h2>
                <span className="card-meta">
                  {typeof report.llm_caption === "string"
                    ? "llm_caption"
                    : String(report.llm_caption.source_model ?? "llm_caption")}
                </span>
              </div>
              {typeof report.llm_caption === "string" ? (
                <div className="prompt-box">
                  <div className="prompt-head">
                    <span>llm_caption</span>
                    <button
                      className="btn btn-sm"
                      type="button"
                      onClick={() => copyText("llm_caption", report.llm_caption as string)}
                    >
                      {copiedKey === "llm_caption" ? "已复制" : "复制"}
                    </button>
                  </div>
                  <pre className="prompt-text">{report.llm_caption}</pre>
                </div>
              ) : (
                <div className="prompt-grid">
                  {Boolean(report.llm_caption.summary_zh) && (
                    <div className="prompt-box">
                      <div className="prompt-head">
                        <span>summary_zh</span>
                        <button
                          className="btn btn-sm"
                          type="button"
                          onClick={() =>
                            copyText(
                              "summary_zh",
                              String((report.llm_caption as Record<string, unknown>).summary_zh)
                            )
                          }
                        >
                          {copiedKey === "summary_zh" ? "已复制" : "复制"}
                        </button>
                      </div>
                      <pre className="prompt-text">{String(report.llm_caption.summary_zh)}</pre>
                    </div>
                  )}
                  {Boolean(report.llm_caption.summary_en) && (
                    <div className="prompt-box">
                      <div className="prompt-head">
                        <span>summary_en</span>
                        <button
                          className="btn btn-sm"
                          type="button"
                          onClick={() =>
                            copyText(
                              "summary_en",
                              String((report.llm_caption as Record<string, unknown>).summary_en)
                            )
                          }
                        >
                          {copiedKey === "summary_en" ? "已复制" : "复制"}
                        </button>
                      </div>
                      <pre className="prompt-text">{String(report.llm_caption.summary_en)}</pre>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}
        </>
      )}
      {reanalyzeOpen && (
        <div
          className="modal-backdrop"
          role="presentation"
          onClick={() => setReanalyzeOpen(false)}
        >
          <div
            className="modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="reanalyze-title"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 id="reanalyze-title" className="modal-title">该音频已有分析结果</h3>
            <p className="modal-desc">
              当前配置（<code>{profile}</code>）下已命中缓存，请选择重新分析方式：
            </p>
            <div className="modal-actions">
              {canQwenOnly && (
                <button
                  className="btn btn-primary"
                  type="button"
                  onClick={() => {
                    setReanalyzeOpen(false);
                    void handleAnalyze(false, true);
                  }}
                >
                  仅重跑 Qwen 描述
                </button>
              )}
              <button
                className={canQwenOnly ? "btn" : "btn btn-primary"}
                type="button"
                onClick={() => {
                  setReanalyzeOpen(false);
                  void handleAnalyze(true, false);
                }}
              >
                从头重新分析
              </button>
              <button
                className="btn"
                type="button"
                onClick={() => setReanalyzeOpen(false)}
              >
                取消
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
