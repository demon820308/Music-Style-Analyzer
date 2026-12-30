import { useEffect, useRef, useState } from "react";
import WaveSurfer from "wavesurfer.js";
import RegionsPlugin from "wavesurfer.js/dist/plugins/regions.esm.js";
import type { StructureSegment } from "../types";

interface Props {
  audioUrl: string | null;
  segments: StructureSegment[];
  theme: "light" | "dark";
}

function fmtTime(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
}

export default function WaveformView({ audioUrl, segments, theme }: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const wsRef = useRef<WaveSurfer | null>(null);
  const regionsRef = useRef<RegionsPlugin | null>(null);
  const [playing, setPlaying] = useState(false);
  const [currentSec, setCurrentSec] = useState(0);
  const [durationSec, setDurationSec] = useState(0);

  useEffect(() => {
    if (!containerRef.current || !audioUrl) return;
    const style = getComputedStyle(document.documentElement);
    const regions = RegionsPlugin.create();
    const ws = WaveSurfer.create({
      container: containerRef.current,
      url: audioUrl,
      height: 84,
      waveColor: style.getPropertyValue("--wave").trim() || "#8b8b82",
      progressColor: style.getPropertyValue("--wave-progress").trim() || "#161614",
      cursorWidth: 1,
      barWidth: 2,
      barGap: 1,
      plugins: [regions],
    });

    ws.on("play", () => setPlaying(true));
    ws.on("pause", () => setPlaying(false));
    ws.on("finish", () => setPlaying(false));
    ws.on("audioprocess", (t) => setCurrentSec(t));
    ws.on("interaction", (t) => setCurrentSec(t));
    ws.on("ready", () => {
      setDurationSec(ws.getDuration());
      setCurrentSec(0);
    });

    wsRef.current = ws;
    regionsRef.current = regions;

    return () => {
      ws.destroy();
      wsRef.current = null;
      regionsRef.current = null;
      setPlaying(false);
    };
  }, [audioUrl]);

  useEffect(() => {
    const ws = wsRef.current;
    if (!ws) return;
    const style = getComputedStyle(document.documentElement);
    ws.setOptions({
      waveColor: style.getPropertyValue("--wave").trim() || "#8b8b82",
      progressColor: style.getPropertyValue("--wave-progress").trim() || "#161614",
    });
  }, [theme]);

  useEffect(() => {
    const ws = wsRef.current;
    const regions = regionsRef.current;
    if (!ws || !regions) return;
    const applyRegions = () => {
      regions.clearRegions();
      const style = getComputedStyle(document.documentElement);
      const fill = style.getPropertyValue("--region-fill").trim() || "rgba(22,22,20,0.08)";
      for (const seg of segments) {
        regions.addRegion({
          start: seg.start_sec,
          end: seg.end_sec,
          content: seg.label,
          color: fill,
          drag: false,
          resize: false,
        });
      }
    };
    if (ws.getDuration() > 0) {
      applyRegions();
    } else {
      ws.once("ready", applyRegions);
    }
  }, [segments, audioUrl, theme]);

  if (!audioUrl) {
    return null;
  }

  return (
    <section className="panel">
      <div className="panel-head">
        <h2 className="panel-title">波形与段落结构</h2>
        <div className="wave-controls">
          <span className="panel-meta">
            {fmtTime(currentSec)} / {fmtTime(durationSec)}
          </span>
          <button
            className="btn btn-sm"
            onClick={() => wsRef.current?.playPause()}
            type="button"
          >
            {playing ? "暂停" : "播放"}
          </button>
        </div>
      </div>
      <div ref={containerRef} className="wave-host" />
      {segments.length > 0 && (
        <div className="segment-strip">
          {segments.map((seg, i) => (
            <button
              key={`${seg.label}-${seg.start_sec}-${i}`}
              className="seg-pill"
              type="button"
              onClick={() => {
                const ws = wsRef.current;
                if (ws && durationSec > 0) {
                  ws.setTime(seg.start_sec);
                }
              }}
            >
              {seg.label} {fmtTime(seg.start_sec)}-{fmtTime(seg.end_sec)}
              {seg.rms_db != null ? ` (${seg.rms_db.toFixed(1)} dB)` : ""}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
