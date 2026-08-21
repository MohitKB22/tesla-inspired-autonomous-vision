/**
 * Collision-risk display.
 *
 * The design constraint from the specification: risk must be *visually obvious
 * but not sensationalised*. So the level gets colour and size, but there is no
 * flashing, no siren iconography, and no red border around the whole app. The
 * reason text is given equal prominence to the level itself, because a risk
 * state you cannot interrogate is not useful in a research tool.
 */

import { formatPercent, formatTtc, riskColorClass } from '../lib/format';
import type { RiskAssessment } from '../types';

interface RiskPanelProps {
  risk: RiskAssessment | null;
  events: RiskAssessment[];
}

const LEVEL_BACKGROUND: Record<string, string> = {
  HIGH: 'bg-risk-high/10 border-risk-high/40',
  MEDIUM: 'bg-risk-medium/10 border-risk-medium/40',
  LOW: 'bg-risk-low/10 border-risk-low/30',
  UNKNOWN: 'bg-ink-700 border-edge',
};

export function RiskPanel({ risk, events }: RiskPanelProps) {
  const level = risk?.level ?? 'UNKNOWN';

  return (
    <section aria-labelledby="risk-heading" className="border-t border-edge p-3">
      <h2
        id="risk-heading"
        className="mb-2 text-2xs font-semibold uppercase tracking-widest text-muted"
      >
        Collision Risk
      </h2>

      <div className={`rounded-md border px-3 py-2.5 ${LEVEL_BACKGROUND[level]}`}>
        <div className="flex items-baseline justify-between gap-2">
          <span
            className={`font-mono text-2xl font-bold leading-none ${riskColorClass(level)}`}
            role="status"
            aria-live="polite"
          >
            {level}
          </span>
          <div className="text-right">
            <div className="font-mono text-xs text-bright">
              {risk ? risk.score.toFixed(2) : '—'}
            </div>
            <div className="text-2xs text-muted">score</div>
          </div>
        </div>

        {/* The reason is the point of this panel, not a footnote. */}
        <p className="mt-2 text-2xs leading-relaxed text-muted">
          {risk?.reason ?? 'Awaiting inference…'}
        </p>

        <dl className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1 border-t border-edge/60 pt-2">
          <div className="flex justify-between">
            <dt className="text-2xs text-muted">TTC</dt>
            <dd className="font-mono text-2xs text-bright">
              {formatTtc(risk?.ttc_seconds ?? null)}
            </dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-2xs text-muted">Quality</dt>
            <dd className="font-mono text-2xs text-bright">
              {formatPercent(risk?.quality)}
            </dd>
          </div>
        </dl>
      </div>

      {events.length > 0 && (
        <div className="mt-2.5">
          <h3 className="mb-1.5 text-2xs font-semibold uppercase tracking-widest text-muted">
            Flagged objects ({events.length})
          </h3>
          <ul className="space-y-1">
            {events.slice(0, 4).map((event) => (
              <li
                key={`${event.track_id}-${event.timestamp}`}
                className="flex items-baseline gap-2 rounded bg-ink-750 px-2 py-1.5"
              >
                <span
                  className={`font-mono text-2xs font-semibold ${riskColorClass(event.level)}`}
                >
                  {event.level}
                </span>
                <span className="truncate text-2xs text-muted">
                  {event.class_name} #{event.track_id}
                </span>
                <span className="ml-auto shrink-0 font-mono text-2xs text-muted">
                  {formatTtc(event.ttc_seconds)}
                </span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {risk && Object.keys(risk.factors).length > 0 && (
        <details className="mt-2.5 group">
          <summary className="cursor-pointer text-2xs text-muted hover:text-bright">
            Score breakdown
          </summary>
          <dl className="mt-1.5 space-y-1">
            {Object.entries(risk.factors).map(([key, value]) => (
              <div key={key} className="flex items-center gap-2">
                <dt className="w-20 shrink-0 text-2xs capitalize text-muted">
                  {key.replace(/_/g, ' ')}
                </dt>
                <dd className="flex-1">
                  <div className="h-1 overflow-hidden rounded-full bg-ink-600">
                    <div
                      className="h-full rounded-full bg-accent/70"
                      style={{ width: `${Math.min(100, Math.abs(value) * 100)}%` }}
                    />
                  </div>
                </dd>
                <span className="w-10 shrink-0 text-right font-mono text-2xs text-muted">
                  {value.toFixed(2)}
                </span>
              </div>
            ))}
          </dl>
        </details>
      )}
    </section>
  );
}
