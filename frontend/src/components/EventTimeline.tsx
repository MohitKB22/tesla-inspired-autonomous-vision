/**
 * Event and track timeline beneath the metrics strip.
 *
 * Two views over the same buffer: a risk-score sparkline (Recharts) and a
 * chronological list of MEDIUM/HIGH events with their reasons. The chart shows
 * *when* something happened; the list explains *what*. Clicking an event seeks
 * the video to that moment, which is the whole point of keeping the buffer.
 */

import { useMemo } from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatDuration, formatTtc, riskColorClass } from '../lib/format';
import type { FrameEvent, RiskAssessment } from '../types';

interface EventTimelineProps {
  buffer: FrameEvent[];
  currentTime: number;
  onSeek: (time: number) => void;
}

interface TimelinePoint {
  t: number;
  score: number;
  tracks: number;
  level: string;
}

interface TimelineEvent extends RiskAssessment {
  key: string;
}

export function EventTimeline({ buffer, currentTime, onSeek }: EventTimelineProps) {
  const points = useMemo<TimelinePoint[]>(() => {
    if (buffer.length === 0) return [];
    // Downsample to keep the chart cheap: 300 points is more than any display
    // can resolve, and re-rendering 1000 SVG nodes per frame is not free.
    const stride = Math.max(1, Math.floor(buffer.length / 300));
    const sampled: TimelinePoint[] = [];
    for (let i = 0; i < buffer.length; i += stride) {
      const event = buffer[i]!;
      sampled.push({
        t: Number(event.timestamp.toFixed(2)),
        score: Number(event.risk.score.toFixed(3)),
        tracks: event.counts.tracks,
        level: event.risk.level,
      });
    }
    return sampled;
  }, [buffer]);

  const events = useMemo<TimelineEvent[]>(() => {
    const collected: TimelineEvent[] = [];
    const seen = new Set<string>();
    // Walk newest-first so the list shows the most recent incidents, and
    // deduplicate per (track, level) so one sustained event is a single row
    // rather than a hundred identical ones.
    for (let i = buffer.length - 1; i >= 0 && collected.length < 40; i -= 1) {
      for (const assessment of buffer[i]!.risk_events) {
        const key = `${assessment.track_id}-${assessment.level}`;
        if (seen.has(key)) continue;
        seen.add(key);
        collected.push({ ...assessment, key: `${key}-${assessment.timestamp}` });
      }
    }
    return collected;
  }, [buffer]);

  return (
    <section
      aria-labelledby="timeline-heading"
      className="flex min-h-0 shrink-0 flex-col border-t border-edge bg-ink-850"
      style={{ height: '168px' }}
    >
      <div className="flex items-baseline justify-between px-3 pb-1 pt-2">
        <h2
          id="timeline-heading"
          className="text-2xs font-semibold uppercase tracking-widest text-muted"
        >
          Event / Track Timeline
        </h2>
        <span className="font-mono text-2xs text-muted">
          {buffer.length} frames buffered · {events.length} flagged
        </span>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-2 px-3 pb-2 lg:grid-cols-[1fr_320px]">
        <div className="min-h-0">
          {points.length < 2 ? (
            <div className="flex h-full items-center justify-center text-2xs text-muted">
              Waiting for frames…
            </div>
          ) : (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={points}
                margin={{ top: 4, right: 8, bottom: 0, left: -28 }}
                onClick={(state) => {
                  const label = state?.activeLabel;
                  if (typeof label === 'number') onSeek(label);
                }}
              >
                <CartesianGrid stroke="#26303d" strokeDasharray="2 4" vertical={false} />
                <XAxis
                  dataKey="t"
                  tick={{ fill: '#7b8798', fontSize: 9 }}
                  stroke="#26303d"
                  tickFormatter={(v: number) => formatDuration(v)}
                  minTickGap={40}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fill: '#7b8798', fontSize: 9 }}
                  stroke="#26303d"
                  width={44}
                />
                <Tooltip
                  contentStyle={{
                    background: '#0f131a',
                    border: '1px solid #26303d',
                    borderRadius: 4,
                    fontSize: 11,
                  }}
                  labelFormatter={(v: number) => `t = ${formatDuration(v)}`}
                  formatter={(value: number, name: string) => [value, name]}
                />
                <ReferenceLine y={0.7} stroke="#ff4d5e" strokeDasharray="3 3" strokeOpacity={0.5} />
                <ReferenceLine y={0.4} stroke="#f5a524" strokeDasharray="3 3" strokeOpacity={0.5} />
                <ReferenceLine x={Number(currentTime.toFixed(2))} stroke="#4da3ff" strokeWidth={1} />
                <Line
                  type="monotone"
                  dataKey="score"
                  name="risk score"
                  stroke="#4da3ff"
                  strokeWidth={1.5}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          )}
        </div>

        <ul className="min-h-0 space-y-1 overflow-y-auto pr-1">
          {events.length === 0 ? (
            <li className="py-3 text-center text-2xs text-muted">
              No MEDIUM or HIGH risk events.
            </li>
          ) : (
            events.map((event) => (
              <li key={event.key}>
                <button
                  type="button"
                  onClick={() => onSeek(event.timestamp)}
                  className="w-full rounded bg-ink-800 px-2 py-1.5 text-left transition-colors hover:bg-ink-750"
                  title={event.reason}
                >
                  <div className="flex items-baseline gap-2">
                    <span
                      className={`font-mono text-2xs font-semibold ${riskColorClass(event.level)}`}
                    >
                      {event.level}
                    </span>
                    <span className="font-mono text-2xs text-muted">
                      {formatDuration(event.timestamp)}
                    </span>
                    <span className="ml-auto font-mono text-2xs text-muted">
                      {formatTtc(event.ttc_seconds)}
                    </span>
                  </div>
                  <p className="mt-0.5 line-clamp-2 text-2xs leading-snug text-muted">
                    {event.reason}
                  </p>
                </button>
              </li>
            ))
          )}
        </ul>
      </div>
    </section>
  );
}
