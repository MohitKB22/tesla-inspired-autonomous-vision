/**
 * Horizontal metrics strip beneath the camera feed.
 *
 * These describe the *pipeline*, not the frame currently displayed, so they read
 * from the newest event rather than the one synced to playback. Mixing the two
 * would make FPS appear to stall whenever the user paused the video.
 */

import { formatMs, formatNumber, formatPercent, riskColorClass } from '../lib/format';
import type { FrameEvent } from '../types';

interface MetricsStripProps {
  live: FrameEvent | null;
  displayed: FrameEvent | null;
  droppedEvents: number;
}

interface MetricProps {
  label: string;
  value: string;
  tone?: string;
  title?: string;
}

function Metric({ label, value, tone = 'text-bright', title }: MetricProps) {
  return (
    <div className="flex min-w-0 flex-1 flex-col px-3 py-2" title={title}>
      <span className="truncate text-2xs uppercase tracking-widest text-muted">{label}</span>
      <span className={`font-mono text-sm font-semibold tabular-nums ${tone}`}>{value}</span>
    </div>
  );
}

export function MetricsStrip({ live, displayed, droppedEvents }: MetricsStripProps) {
  const risk = displayed?.risk ?? live?.risk ?? null;

  return (
    <div
      className="flex divide-x divide-edge overflow-x-auto border-t border-edge bg-ink-800"
      role="region"
      aria-label="Pipeline metrics"
    >
      <Metric
        label="FPS"
        value={formatNumber(live?.fps, 1)}
        title="Pipeline throughput, rolling average over the last 30 frames"
      />
      <Metric
        label="Latency"
        value={formatMs(live?.latency_ms)}
        title="End-to-end time to process one frame"
      />
      <Metric
        label="Objects"
        value={formatNumber(displayed?.counts.objects ?? live?.counts.objects)}
        title="Detections in the displayed frame"
      />
      <Metric
        label="Tracks"
        value={formatNumber(displayed?.counts.tracks ?? live?.counts.tracks)}
        title="Confirmed tracks in the displayed frame"
      />
      <Metric
        label="Lane conf."
        value={formatPercent(displayed?.lanes.lane_confidence ?? live?.lanes.lane_confidence)}
        title="Lane detection confidence"
      />
      <Metric
        label="Risk"
        value={risk?.level ?? '—'}
        tone={risk ? riskColorClass(risk.level) : 'text-muted'}
        title={risk?.reason ?? 'No assessment yet'}
      />
      <Metric
        label="Frame"
        value={formatNumber(displayed?.frame_id ?? live?.frame_id)}
        title="Frame index in the source"
      />
      {droppedEvents > 0 && (
        <Metric
          label="Dropped"
          value={formatNumber(droppedEvents)}
          tone="text-risk-medium"
          title="Events dropped because this client could not keep up. The pipeline was unaffected."
        />
      )}
    </div>
  );
}
