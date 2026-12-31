import { useMemo, useState } from "react";
import { AlertTriangle, RefreshCw, Search, Trash2, X } from "lucide-react";
import type { ReportSummary } from "../types";

interface Props {
  open: boolean;
  items: ReportSummary[];
  loading: boolean;
  activeSha256: string | null;
  activeProfile: string | null;
  onRefresh: () => void;
  onSelect: (item: ReportSummary) => void;
  onDelete: (item: ReportSummary) => Promise<void>;
  onClose: () => void;
}

function fmtShortTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "";
  const mm = String(date.getMonth() + 1).padStart(2, "0");
  const dd = String(date.getDate()).padStart(2, "0");
  const hh = String(date.getHours()).padStart(2, "0");
  const mi = String(date.getMinutes()).padStart(2, "0");
  return `${mm}-${dd} ${hh}:${mi}`;
}

export default function HistorySidebar({
  open,
  items,
  loading,
  activeSha256,
  activeProfile,
  onRefresh,
  onSelect,
  onDelete,
  onClose,
}: Props) {
  const [query, setQuery] = useState("");
  const [confirmKey, setConfirmKey] = useState<string | null>(null);
  const [deletingKey, setDeletingKey] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter((item) => {
      const hay = [
        item.filename,
        item.profile,
        item.key ?? "",
        item.style_tags_zh,
        item.style_tags_en,
      ]
        .join(" ")
        .toLowerCase();
      return hay.includes(q);
    });
  }, [items, query]);

  if (!open) return null;

  const handleConfirmDelete = async (item: ReportSummary, key: string) => {
    setDeletingKey(key);
    try {
      await onDelete(item);
      setConfirmKey(null);
    } finally {
      setDeletingKey(null);
    }
  };

  return (
    <aside className="history-sidebar" aria-label="历史报告">
      <div className="sidebar-head">
        <div className="sidebar-title-group">
          <h2 className="sidebar-title">历史报告</h2>
          <span className="sidebar-count">{items.length}</span>
        </div>
        <div className="sidebar-actions">
          <button
            className="btn-icon"
            type="button"
            onClick={onRefresh}
            disabled={loading}
            aria-label="刷新历史报告"
            title="刷新历史报告"
          >
            <RefreshCw size={14} className={loading ? "spin" : undefined} />
          </button>
          <button
            className="btn-icon"
            type="button"
            onClick={onClose}
            aria-label="收起历史面板"
            title="收起历史面板"
          >
            <X size={14} />
          </button>
        </div>
      </div>

      <div className="history-search-wrap">
        <Search size={14} className="history-search-icon" aria-hidden="true" />
        <input
          type="search"
          className="history-search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="筛选文件名、标签或调性"
          aria-label="筛选历史报告"
        />
      </div>

      <div className="history-list">
        {loading && items.length === 0 ? (
          <div className="history-empty">正在读取历史报告...</div>
        ) : filtered.length === 0 ? (
          <div className="history-empty">
            {items.length === 0 ? "暂无历史报告" : "无匹配的历史报告"}
          </div>
        ) : (
          filtered.map((item) => {
            const key = `${item.sha256}::${item.profile}`;
            const isActive =
              activeSha256 === item.sha256 &&
              (!activeProfile || activeProfile === item.profile);
            const isConfirming = confirmKey === key;
            const isDeleting = deletingKey === key;

            return (
              <div
                key={key}
                className={`history-item ${isActive ? "active" : ""}`}
              >
                <button
                  className="history-item-main"
                  type="button"
                  onClick={() => onSelect(item)}
                  title={item.filename}
                >
                  <div className="history-item-top">
                    <span className="history-filename">{item.filename}</span>
                    {item.has_errors && (
                      <AlertTriangle
                        size={13}
                        className="history-warn-icon"
                        aria-label="包含阶段错误"
                      />
                    )}
                  </div>
                  <div className="history-item-meta">
                    <span className="history-profile">{item.profile || "default"}</span>
                    <span>
                      {item.bpm != null ? `${item.bpm.toFixed(0)} BPM` : "—"}
                    </span>
                    <span>{item.key || "—"}</span>
                  </div>
                  <div className="history-item-time">
                    {fmtShortTime(item.updated_at)}
                  </div>
                </button>

                {isConfirming ? (
                  <div className="history-confirm-row">
                    <button
                      className="btn btn-sm btn-danger"
                      type="button"
                      disabled={isDeleting}
                      onClick={() => void handleConfirmDelete(item, key)}
                    >
                      {isDeleting ? "删除中..." : "确认删除"}
                    </button>
                    <button
                      className="btn btn-sm"
                      type="button"
                      disabled={isDeleting}
                      onClick={() => setConfirmKey(null)}
                    >
                      取消
                    </button>
                  </div>
                ) : (
                  <button
                    className="btn-icon history-delete-btn"
                    type="button"
                    onClick={() => setConfirmKey(key)}
                    aria-label={`删除 ${item.filename}`}
                    title={`删除 ${item.filename}`}
                  >
                    <Trash2 size={13} />
                  </button>
                )}
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
}
