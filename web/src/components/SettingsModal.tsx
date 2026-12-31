import { useEffect, useState } from "react";
import { CheckCircle2, Circle, Download, RefreshCw, Square, Trash2, X } from "lucide-react";
import {
  cancelModelDownload,
  deleteModelById,
  downloadModel,
  fetchModelsStatus,
  fetchSettings,
  ModelDownloadCancelledError,
  patchSettings,
} from "../api";
import type {
  HardwareResponse,
  MirrorSource,
  ModelInventoryItem,
  ModelInventoryResponse,
  SettingsResponse,
} from "../types";

interface Props {
  open: boolean;
  initialTab?: "settings" | "models";
  hardware: HardwareResponse | null;
  onClose: () => void;
  onSettingsSaved: (updated: SettingsResponse) => void;
}

function fmtSize(mb: number): string {
  if (mb <= 0) return "0 MB";
  if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GB`;
  return `${mb.toFixed(1)} MB`;
}

export default function SettingsModal({
  open,
  initialTab = "settings",
  hardware,
  onClose,
  onSettingsSaved,
}: Props) {
  const [tab, setTab] = useState<"settings" | "models">(initialTab);
  const [settings, setSettings] = useState<SettingsResponse | null>(null);
  const [models, setModels] = useState<ModelInventoryResponse | null>(null);
  const [loadingSettings, setLoadingSettings] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);
  const [saving, setSaving] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [noticeMsg, setNoticeMsg] = useState<string | null>(null);

  const [defaultProfile, setDefaultProfile] = useState("balanced");
  const [mirrorOrder, setMirrorOrder] = useState("modelscope,huggingface");
  const [dataDir, setDataDir] = useState("");
  const [ffmpegPath, setFfmpegPath] = useState("");
  const [roformerDir, setRoformerDir] = useState("");
  const [qwenPath, setQwenPath] = useState("");
  const [httpProxy, setHttpProxy] = useState("");
  const [httpsProxy, setHttpsProxy] = useState("");
  const [activeDownload, setActiveDownload] = useState<{
    modelId: string;
    jobId: string | null;
    message: string;
    filename: string;
    downloadedMb: number;
    totalMb: number;
    percent: number;
    speedMbps: number;
  } | null>(null);
  const [cancellingDownload, setCancellingDownload] = useState(false);
  const [confirmDeleteModelId, setConfirmDeleteModelId] = useState<string | null>(null);
  const [deletingModelId, setDeletingModelId] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setTab(initialTab);
    setErrorMsg(null);
    setNoticeMsg(null);
  }, [open, initialTab]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const hydrateForm = (data: SettingsResponse) => {
    const candidateProfile = data.overrides.default_profile ?? data.effective.default_profile;
    setDefaultProfile(
      data.available_profiles.includes(candidateProfile) ? candidateProfile : "balanced"
    );
    setMirrorOrder((data.overrides.mirror_order ?? data.effective.mirror_order).join(","));
    setDataDir(data.overrides.data_dir ?? "");
    setFfmpegPath(data.overrides.ffmpeg_path ?? "");
    setRoformerDir(data.overrides.roformer_model_dir ?? "");
    setQwenPath(data.overrides.qwen_model_path ?? "");
    setHttpProxy(data.overrides.http_proxy ?? "");
    setHttpsProxy(data.overrides.https_proxy ?? "");
  };

  const loadSettings = async () => {
    setLoadingSettings(true);
    setErrorMsg(null);
    try {
      const data = await fetchSettings();
      setSettings(data);
      hydrateForm(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingSettings(false);
    }
  };

  const loadModels = async () => {
    setLoadingModels(true);
    setErrorMsg(null);
    try {
      const data = await fetchModelsStatus();
      setModels(data);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoadingModels(false);
    }
  };

  const runModelDownload = async (item: ModelInventoryItem): Promise<boolean> => {
    setErrorMsg(null);
    setNoticeMsg(null);
    setConfirmDeleteModelId(null);
    setActiveDownload({
      modelId: item.id,
      jobId: null,
      message: "正在准备下载...",
      filename: "",
      downloadedMb: 0,
      totalMb: 0,
      percent: 0,
      speedMbps: 0,
    });
    try {
      const updated = await downloadModel(item.id, (ev) => {
        setActiveDownload((prev) => {
          if (!prev || prev.modelId !== item.id) return prev;
          if (ev.type === "job") {
            return { ...prev, jobId: ev.job_id ?? prev.jobId };
          }
          if (ev.type === "status") {
            return { ...prev, message: ev.message ?? prev.message };
          }
          if (ev.type === "download") {
            return {
              ...prev,
              filename: ev.filename ?? prev.filename,
              downloadedMb: ev.downloaded_mb ?? prev.downloadedMb,
              totalMb: ev.total_mb ?? prev.totalMb,
              percent: ev.percent ?? prev.percent,
              speedMbps: ev.speed_mbps ?? prev.speedMbps,
            };
          }
          return prev;
        });
      });
      setModels(updated);
      setNoticeMsg(`${item.label} 已下载完成`);
      return true;
    } catch (err) {
      if (err instanceof ModelDownloadCancelledError) {
        setNoticeMsg(`${item.label} 下载已取消`);
      } else {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      }
      return false;
    } finally {
      setActiveDownload(null);
      setCancellingDownload(false);
    }
  };

  const handleCancelDownload = async () => {
    if (!activeDownload?.jobId || cancellingDownload) return;
    setCancellingDownload(true);
    try {
      await cancelModelDownload(activeDownload.jobId);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
      setCancellingDownload(false);
    }
  };

  const handleDeleteModel = async (item: ModelInventoryItem) => {
    setDeletingModelId(item.id);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const res = await deleteModelById(item.id);
      setModels(res.inventory);
      setConfirmDeleteModelId(null);
      setNoticeMsg(`已删除 ${item.label}，释放 ${fmtSize(res.freed_mb)}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setDeletingModelId(null);
    }
  };

  const handleDownloadProfileModels = async (targetProfile: string) => {
    if (!models || activeDownload) return;
    const missing = models.items.filter(
      (item) => !item.installed && item.profiles.includes(targetProfile)
    );
    if (missing.length === 0) {
      setNoticeMsg(`${targetProfile} 所需模型已全部就绪`);
      return;
    }
    for (const item of missing) {
      const ok = await runModelDownload(item);
      if (!ok) break;
    }
  };

  useEffect(() => {
    if (!open) return;
    if (tab === "settings") {
      void loadSettings();
    } else {
      void loadModels();
    }
  }, [open, tab]);

  if (!open) return null;

  const handleSave = async () => {
    setSaving(true);
    setErrorMsg(null);
    setNoticeMsg(null);
    try {
      const parsedOrder = mirrorOrder
        .split(",")
        .map((s) => s.trim())
        .filter((s): s is MirrorSource => s === "modelscope" || s === "huggingface");

      const updated = await patchSettings({
        default_profile: defaultProfile,
        mirror_order: parsedOrder,
        data_dir: dataDir,
        ffmpeg_path: ffmpegPath,
        roformer_model_dir: roformerDir,
        qwen_model_path: qwenPath,
        http_proxy: httpProxy,
        https_proxy: httpsProxy,
      });
      setSettings(updated);
      hydrateForm(updated);
      setNoticeMsg("设置已保存");
      onSettingsSaved(updated);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setSaving(false);
    }
  };

  const profiles = settings?.available_profiles ?? [
    "fast_mvp",
    "balanced",
    "Qwen2.5-Omni-3B",
    "Qwen2.5-Omni-7B",
  ];

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-card modal-wide"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-header">
          <h3 id="settings-modal-title" className="modal-title">
            设置与模型
          </h3>
          <button
            className="btn-icon"
            type="button"
            onClick={onClose}
            aria-label="关闭弹窗"
            title="关闭弹窗"
          >
            <X size={16} />
          </button>
        </div>

        <div className="modal-tabs" role="tablist" aria-label="设置分类">
          <button
            type="button"
            role="tab"
            aria-selected={tab === "settings"}
            className={`modal-tab ${tab === "settings" ? "active" : ""}`}
            onClick={() => {
              setErrorMsg(null);
              setNoticeMsg(null);
              setTab("settings");
            }}
          >
            运行设置
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={tab === "models"}
            className={`modal-tab ${tab === "models" ? "active" : ""}`}
            onClick={() => {
              setErrorMsg(null);
              setNoticeMsg(null);
              setTab("models");
            }}
          >
            模型管理
          </button>
        </div>

        {errorMsg && (
          <div className="alert modal-alert" role="alert">
            {errorMsg}
          </div>
        )}
        {noticeMsg && (
          <div className="notice-banner modal-alert" role="status">
            {noticeMsg}
          </div>
        )}

        {tab === "settings" ? (
          <div className="modal-body">
            {loadingSettings && !settings ? (
              <div className="muted">正在读取设置...</div>
            ) : (
              <>
                <div className="settings-form">
                  <label className="form-field">
                    <span className="form-label">默认分析配置</span>
                    <select
                      className="select"
                      value={defaultProfile}
                      onChange={(e) => setDefaultProfile(e.target.value)}
                    >
                      {profiles.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="form-field">
                    <span className="form-label">模型下载镜像顺序</span>
                    <select
                      className="select"
                      value={mirrorOrder}
                      onChange={(e) => setMirrorOrder(e.target.value)}
                    >
                      <option value="modelscope,huggingface">
                        ModelScope 优先（国内推荐）
                      </option>
                      <option value="huggingface,modelscope">
                        Hugging Face 优先
                      </option>
                    </select>
                  </label>

                  <label className="form-field form-field-full">
                    <span className="form-label">数据目录（留空使用默认位置）</span>
                    <input
                      className="text-input"
                      type="text"
                      value={dataDir}
                      onChange={(e) => setDataDir(e.target.value)}
                      placeholder={settings?.defaults.data_dir ?? ""}
                    />
                  </label>

                  <label className="form-field form-field-full">
                    <span className="form-label">FFmpeg 路径（留空自动检测）</span>
                    <input
                      className="text-input"
                      type="text"
                      value={ffmpegPath}
                      onChange={(e) => setFfmpegPath(e.target.value)}
                      placeholder="留空自动检测"
                    />
                  </label>

                  <label className="form-field form-field-full">
                    <span className="form-label">BS-RoFormer 模型目录</span>
                    <input
                      className="text-input"
                      type="text"
                      value={roformerDir}
                      onChange={(e) => setRoformerDir(e.target.value)}
                      placeholder="留空使用数据目录下 models/roformer"
                    />
                  </label>

                  <label className="form-field form-field-full">
                    <span className="form-label">Qwen2.5-Omni 模型路径或仓库 ID</span>
                    <input
                      className="text-input"
                      type="text"
                      value={qwenPath}
                      onChange={(e) => setQwenPath(e.target.value)}
                      placeholder="例如 Qwen/Qwen2.5-Omni-7B 或 Qwen/Qwen2.5-Omni-3B"
                    />
                  </label>

                  <label className="form-field">
                    <span className="form-label">HTTP 代理</span>
                    <input
                      className="text-input"
                      type="text"
                      value={httpProxy}
                      onChange={(e) => setHttpProxy(e.target.value)}
                      placeholder="例如 http://127.0.0.1:7890"
                    />
                  </label>

                  <label className="form-field">
                    <span className="form-label">HTTPS 代理</span>
                    <input
                      className="text-input"
                      type="text"
                      value={httpsProxy}
                      onChange={(e) => setHttpsProxy(e.target.value)}
                      placeholder="例如 http://127.0.0.1:7890"
                    />
                  </label>
                </div>

                {settings && (
                  <div className="diag-block">
                    <div className="diag-row">
                      <span className="diag-key">生效数据目录</span>
                      <span className="diag-val">{settings.effective.data_dir}</span>
                    </div>
                    <div className="diag-row">
                      <span className="diag-key">生效 FFmpeg</span>
                      <span className="diag-val">
                        {settings.effective.ffmpeg_path ?? "未检测到"}
                      </span>
                    </div>
                    <div className="diag-row">
                      <span className="diag-key">配置文件</span>
                      <span className="diag-val">{settings.config_file}</span>
                    </div>
                    <div className="diag-row">
                      <span className="diag-key">日志目录</span>
                      <span className="diag-val">{settings.logs_dir}</span>
                    </div>
                  </div>
                )}

                <div className="modal-actions">
                  <button className="btn" type="button" onClick={onClose}>
                    关闭
                  </button>
                  <button
                    className="btn btn-primary"
                    type="button"
                    disabled={saving || loadingSettings}
                    onClick={() => void handleSave()}
                  >
                    {saving ? "保存中..." : "保存设置"}
                  </button>
                </div>
              </>
            )}
          </div>
        ) : (
          <div className="modal-body">
            <div className="models-head">
              <div className="models-summary">
                <span className="diag-val">{models?.models_dir ?? "—"}</span>
                <span className="muted">
                  已占用：{models ? fmtSize(models.total_size_mb) : "—"}
                </span>
              </div>
              <button
                className="btn btn-sm"
                type="button"
                disabled={loadingModels}
                onClick={() => void loadModels()}
              >
                <RefreshCw size={13} className={loadingModels ? "spin" : undefined} />
                刷新
              </button>
            </div>

            <div className="models-presets">
              <span className="muted">按档位补齐：</span>
              {(["balanced", "Qwen2.5-Omni-3B", "Qwen2.5-Omni-7B"] as const).map(
                (preset) => {
                  const missingCount =
                    models?.items.filter(
                      (m) => !m.installed && m.profiles.includes(preset)
                    ).length ?? 0;
                  return (
                    <button
                      key={preset}
                      className="btn btn-sm"
                      type="button"
                      disabled={!models || Boolean(activeDownload) || missingCount === 0}
                      onClick={() => void handleDownloadProfileModels(preset)}
                    >
                      {preset}
                      {models ? (missingCount > 0 ? ` (${missingCount})` : " 已就绪") : ""}
                    </button>
                  );
                }
              )}
            </div>

            {loadingModels && !models ? (
              <div className="muted">正在扫描模型目录...</div>
            ) : (
              <div className="model-list">
                {models?.items.map((item) => {
                  const vramTight =
                    hardware?.vram_total_gb != null &&
                    hardware.vram_total_gb < item.vram_hint_gb;
                  const isDownloading = activeDownload?.modelId === item.id;
                  const isConfirmingDelete = confirmDeleteModelId === item.id;
                  const isDeleting = deletingModelId === item.id;
                  const busyOther = Boolean(activeDownload) && !isDownloading;
                  return (
                    <div key={item.id} className="model-card">
                      <div className="model-card-top">
                        <span className="model-card-title">{item.label}</span>
                        <span
                          className={`status-badge ${item.installed ? "installed" : ""}`}
                        >
                          {item.installed ? (
                            <CheckCircle2 size={13} aria-hidden="true" />
                          ) : (
                            <Circle size={13} aria-hidden="true" />
                          )}
                          {item.installed ? "已就绪" : "未下载"}
                        </span>
                      </div>
                      <div className="model-card-meta">
                        <span>占用 {fmtSize(item.size_mb)}</span>
                        <span>来源 {item.source}</span>
                        <span>显存参考 {item.vram_hint_gb.toFixed(1)} GB</span>
                      </div>
                      {vramTight && (
                        <div className="model-vram-note">
                          需约 {item.vram_hint_gb.toFixed(1)} GB 显存，当前显存可能不足
                        </div>
                      )}
                      <div className="tag-list">
                        {item.profiles.map((p) => (
                          <span key={p} className="tag-chip">
                            {p}
                          </span>
                        ))}
                      </div>
                      <div className="model-path" title={item.path}>
                        {item.path}
                      </div>

                      {isDownloading && activeDownload && (
                        <div className="model-progress">
                          <div className="model-progress-meta">
                            <span>
                              {activeDownload.filename || activeDownload.message}
                            </span>
                            <span>
                              {activeDownload.totalMb > 0
                                ? `${activeDownload.downloadedMb.toFixed(1)} / ${activeDownload.totalMb.toFixed(1)} MB`
                                : activeDownload.downloadedMb > 0
                                  ? `${activeDownload.downloadedMb.toFixed(1)} MB`
                                  : "连接中..."}
                              {activeDownload.speedMbps > 0
                                ? ` · ${activeDownload.speedMbps.toFixed(2)} MB/s`
                                : ""}
                            </span>
                          </div>
                          <div className="model-progress-bar">
                            <div
                              className="model-progress-fill"
                              style={{
                                width: `${Math.max(
                                  activeDownload.totalMb > 0 ? activeDownload.percent : 12,
                                  4
                                )}%`,
                              }}
                            />
                          </div>
                        </div>
                      )}

                      <div className="model-card-actions">
                        {isDownloading ? (
                          <button
                            className="btn btn-sm"
                            type="button"
                            disabled={!activeDownload?.jobId || cancellingDownload}
                            onClick={() => void handleCancelDownload()}
                          >
                            <Square size={12} aria-hidden="true" />
                            {cancellingDownload ? "取消中..." : "取消"}
                          </button>
                        ) : (
                          <>
                            <button
                              className={`btn btn-sm ${item.installed ? "" : "btn-primary"}`}
                              type="button"
                              disabled={busyOther || isDeleting}
                              onClick={() => void runModelDownload(item)}
                            >
                              <Download size={13} aria-hidden="true" />
                              {item.installed ? "重新下载" : "下载"}
                            </button>
                            {item.installed && item.deletable !== false && (
                              isConfirmingDelete ? (
                                <>
                                  <button
                                    className="btn btn-sm"
                                    type="button"
                                    disabled={isDeleting}
                                    onClick={() => void handleDeleteModel(item)}
                                  >
                                    {isDeleting ? "删除中..." : "确认删除"}
                                  </button>
                                  <button
                                    className="btn btn-sm"
                                    type="button"
                                    disabled={isDeleting}
                                    onClick={() => setConfirmDeleteModelId(null)}
                                  >
                                    取消
                                  </button>
                                </>
                              ) : (
                                <button
                                  className="btn btn-sm"
                                  type="button"
                                  disabled={busyOther}
                                  onClick={() => setConfirmDeleteModelId(item.id)}
                                >
                                  <Trash2 size={13} aria-hidden="true" />
                                  删除
                                </button>
                              )
                            )}
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <div className="modal-actions">
              <button className="btn" type="button" onClick={onClose}>
                关闭
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
