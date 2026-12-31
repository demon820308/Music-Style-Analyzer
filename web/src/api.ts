import { invoke } from "@tauri-apps/api/core";
import type {
  AnalysisReport,
  AnalyzeProgressEvent,
  BackendStatus,
  HardwareResponse,
  ModelDeleteResponse,
  ModelDownloadEvent,
  ModelInventoryResponse,
  ReportListResponse,
  ReportSummary,
  SettingsPatchPayload,
  SettingsResponse,
} from "./types";

export class ApiError extends Error {
  status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export class AnalysisCancelledError extends Error {
  constructor(message = "分析已取消") {
    super(message);
    this.name = "AnalysisCancelledError";
  }
}

export class ModelDownloadCancelledError extends Error {
  constructor(message = "模型下载已取消") {
    super(message);
    this.name = "ModelDownloadCancelledError";
  }
}

const isTauri = () =>
  typeof window !== "undefined" &&
  ("__TAURI_INTERNALS__" in window || "__TAURI__" in window);

let cachedBase: string | null = null;

export async function resolveApiBase(): Promise<string> {
  if (cachedBase !== null) return cachedBase;
  if (isTauri()) {
    try {
      cachedBase = await invoke<string>("get_api_base");
      return cachedBase;
    } catch {
      return "http://127.0.0.1:18766";
    }
  }
  // In Vite dev server, empty string uses /api proxy to 127.0.0.1:18766.
  cachedBase = "";
  return cachedBase;
}

export async function fetchBackendStatus(): Promise<BackendStatus | null> {
  if (!isTauri()) return null;
  try {
    return await invoke<BackendStatus>("get_backend_status");
  } catch {
    return null;
  }
}

export async function startRuntimeBootstrap(
  tier: "core" | "full" = "core",
  cnMirror = true
): Promise<void> {
  if (!isTauri()) return;
  await invoke("start_runtime_bootstrap", { tier, cnMirror });
}

async function readErrorDetail(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
  } catch {
    // Fallback to HTTP status text.
  }
  return `HTTP ${res.status} ${res.statusText}`;
}

export async function fetchHardware(): Promise<HardwareResponse> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/system/hardware`);
  if (!res.ok) throw new Error(await readErrorDetail(res));
  return res.json();
}

export async function analyzeAudio(
  file: File,
  profile: string,
  forceRefresh = false,
  onProgress?: (event: AnalyzeProgressEvent) => void,
  qwenOnly = false
): Promise<AnalysisReport> {
  const base = await resolveApiBase();
  const form = new FormData();
  form.append("file", file);
  form.append("profile", profile);
  form.append("force_refresh", String(forceRefresh));
  form.append("qwen_only", String(qwenOnly));
  const res = await fetch(`${base}/api/v1/analyze/stream`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await readErrorDetail(res));
  if (!res.body) throw new Error("Streaming response body unavailable");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalReport: AnalysisReport | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      const ev = JSON.parse(trimmed) as AnalyzeProgressEvent;
      onProgress?.(ev);
      if (ev.type === "cancelled") {
        throw new AnalysisCancelledError(ev.message || "分析已取消");
      }
      if (ev.type === "error") {
        throw new Error(ev.message || "分析失败");
      }
      if (ev.type === "report" && ev.report) {
        finalReport = ev.report;
      }
    }
  }
  const tail = buffer.trim();
  if (tail) {
    const ev = JSON.parse(tail) as AnalyzeProgressEvent;
    onProgress?.(ev);
    if (ev.type === "cancelled") {
      throw new AnalysisCancelledError(ev.message || "分析已取消");
    }
    if (ev.type === "error") throw new Error(ev.message || "分析失败");
    if (ev.type === "report" && ev.report) finalReport = ev.report;
  }
  if (!finalReport) throw new Error("分析流提前结束，未收到报告");
  return finalReport;
}

export async function cancelAnalyzeJob(jobId: string): Promise<void> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/analyze/${encodeURIComponent(jobId)}/cancel`, {
    method: "POST",
  });
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
}

export async function fetchReports(limit = 100): Promise<ReportSummary[]> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/reports?limit=${limit}`);
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  const data = (await res.json()) as ReportListResponse;
  return data.items;
}

export async function fetchReportById(
  sha256: string,
  profile?: string
): Promise<AnalysisReport> {
  const base = await resolveApiBase();
  const qs = profile ? `?profile=${encodeURIComponent(profile)}` : "";
  const res = await fetch(`${base}/api/v1/reports/${encodeURIComponent(sha256)}${qs}`);
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  return res.json();
}

export async function deleteReportById(
  sha256: string,
  profile?: string
): Promise<number> {
  const base = await resolveApiBase();
  const qs = profile ? `?profile=${encodeURIComponent(profile)}` : "";
  const res = await fetch(`${base}/api/v1/reports/${encodeURIComponent(sha256)}${qs}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  const data = (await res.json()) as { deleted: number };
  return data.deleted;
}

export async function fetchSettings(): Promise<SettingsResponse> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/settings`);
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  return res.json();
}

export async function patchSettings(
  payload: SettingsPatchPayload
): Promise<SettingsResponse> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/settings`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  return res.json();
}

export async function fetchModelsStatus(): Promise<ModelInventoryResponse> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/models/status`);
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  return res.json();
}

export async function downloadModel(
  modelId: string,
  onProgress?: (event: ModelDownloadEvent) => void
): Promise<ModelInventoryResponse> {
  const base = await resolveApiBase();
  const res = await fetch(
    `${base}/api/v1/models/${encodeURIComponent(modelId)}/download`,
    { method: "POST" }
  );
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  if (!res.body) throw new Error("Streaming response body unavailable");

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalInventory: ModelInventoryResponse | null = null;

  const handleLine = (raw: string) => {
    const trimmed = raw.trim();
    if (!trimmed) return;
    const ev = JSON.parse(trimmed) as ModelDownloadEvent;
    onProgress?.(ev);
    if (ev.type === "cancelled") {
      throw new ModelDownloadCancelledError(ev.message || "模型下载已取消");
    }
    if (ev.type === "error") {
      throw new Error(ev.message || "模型下载失败");
    }
    if (ev.type === "done" && ev.inventory) {
      finalInventory = ev.inventory;
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";
    for (const line of lines) handleLine(line);
  }
  handleLine(buffer);

  if (!finalInventory) throw new Error("下载流提前结束，未收到最新模型状态");
  return finalInventory;
}

export async function cancelModelDownload(jobId: string): Promise<void> {
  const base = await resolveApiBase();
  const res = await fetch(
    `${base}/api/v1/models/downloads/${encodeURIComponent(jobId)}/cancel`,
    { method: "POST" }
  );
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
}

export async function deleteModelById(
  modelId: string
): Promise<ModelDeleteResponse> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/models/${encodeURIComponent(modelId)}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new ApiError(res.status, await readErrorDetail(res));
  return res.json();
}

export async function overrideBpm(
  sha256: string,
  multiplier: number
): Promise<AnalysisReport> {
  const base = await resolveApiBase();
  const res = await fetch(`${base}/api/v1/reports/${sha256}/bpm-override`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ multiplier }),
  });
  if (!res.ok) throw new Error(await readErrorDetail(res));
  return res.json();
}
