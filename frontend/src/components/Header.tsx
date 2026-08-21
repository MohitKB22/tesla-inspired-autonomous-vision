/**
 * Application header.
 *
 * The safety disclaimer lives here, permanently, at full contrast. It is not a
 * dismissible banner and not a tooltip - the specification requires it to be
 * visible, and a notice the user can close is a notice they will close.
 */

import type { ModelsResponse, ReadinessResponse } from '../types';

interface HeaderProps {
  readiness: ReadinessResponse | null;
  models: ModelsResponse | null;
  connection: string;
  demo: boolean;
}

const CONNECTION_LABEL: Record<string, { text: string; tone: string }> = {
  idle: { text: 'Idle', tone: 'text-muted' },
  connecting: { text: 'Connecting', tone: 'text-risk-medium' },
  open: { text: 'Streaming', tone: 'text-risk-low' },
  closed: { text: 'Finished', tone: 'text-muted' },
  error: { text: 'Disconnected', tone: 'text-risk-high' },
};

export function Header({ readiness, models, connection, demo }: HeaderProps) {
  const status = CONNECTION_LABEL[connection] ?? CONNECTION_LABEL.idle!;
  const degraded = models?.models.filter((m) => m.degraded_from) ?? [];

  return (
    <header className="border-b border-edge bg-ink-850">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 px-4 py-2.5">
        <div className="flex items-baseline gap-2.5">
          <h1 className="text-sm font-semibold tracking-tight text-bright">
            Autonomous Vision Platform
          </h1>
          {models && (
            <span className="rounded border border-edge bg-ink-750 px-1.5 py-0.5 font-mono text-2xs uppercase text-muted">
              {models.mode} · {models.device_resolved}
            </span>
          )}
        </div>

        {/* Permanent, non-dismissible safety notice. */}
        <span className="rounded border border-risk-medium/40 bg-risk-medium/10 px-2 py-0.5 text-2xs font-semibold uppercase tracking-wider text-risk-medium">
          Research / Simulation Only — Not for Real-World Driving
        </span>

        {demo && (
          <span className="rounded border border-accent/40 bg-accent/10 px-2 py-0.5 text-2xs font-semibold uppercase tracking-wider text-accent">
            Demo data
          </span>
        )}

        <div className="ml-auto flex items-center gap-3">
          {readiness && (
            <span
              className="font-mono text-2xs text-muted"
              title={readiness.issues.join(' · ') || 'All stages available'}
            >
              {readiness.stages_ready}/{readiness.stages_total} stages
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                connection === 'open'
                  ? 'animate-pulse-slow bg-risk-low'
                  : connection === 'error'
                    ? 'bg-risk-high'
                    : 'bg-muted'
              }`}
              aria-hidden="true"
            />
            <span className={`font-mono text-2xs ${status.tone}`}>{status.text}</span>
          </span>
        </div>
      </div>

      {/* A substituted backend is surfaced immediately, not buried in /api/models. */}
      {degraded.length > 0 && (
        <div className="border-t border-risk-medium/20 bg-risk-medium/5 px-4 py-1.5">
          <p className="text-2xs leading-relaxed text-risk-medium">
            <span className="font-semibold">Degraded backends:</span>{' '}
            {degraded
              .map((m) => `${m.stage} is running ${m.backend} instead of ${m.degraded_from}`)
              .join('; ')}
            . Results are real but less accurate.
          </p>
        </div>
      )}

      {readiness?.status === 'not_ready' && (
        <div className="border-t border-risk-high/20 bg-risk-high/5 px-4 py-1.5" role="alert">
          <p className="text-2xs leading-relaxed text-risk-high">
            <span className="font-semibold">Not ready:</span> {readiness.issues.join('; ')}
          </p>
        </div>
      )}
    </header>
  );
}
