/**
 * Lane state display.
 *
 * When the detector degrades, this panel shows *why* rather than a blank or a
 * zero. That reason string comes straight from the lane pipeline's plausibility
 * checks, so a user debugging a bad clip can see whether the fit failed, the
 * boundaries crossed, or confidence simply fell below the floor.
 */

import { formatPercent } from '../lib/format';
import type { LaneResult } from '../types';

interface LanePanelProps {
  lanes: LaneResult | null;
}

const EGO_LANE_LABEL: Record<string, string> = {
  left: 'Left of centre',
  center: 'Centred',
  right: 'Right of centre',
  unknown: 'Unknown',
};

export function LanePanel({ lanes }: LanePanelProps) {
  const confidence = lanes?.lane_confidence ?? 0;
  const degraded = lanes?.degraded ?? true;
  const egoLane = lanes?.ego_lane ?? 'unknown';

  const barColor =
    confidence >= 0.6 ? 'bg-risk-low' : confidence >= 0.3 ? 'bg-risk-medium' : 'bg-risk-unknown';

  return (
    <section aria-labelledby="lane-heading" className="border-t border-edge p-3">
      <div className="mb-2 flex items-baseline justify-between">
        <h2
          id="lane-heading"
          className="text-2xs font-semibold uppercase tracking-widest text-muted"
        >
          Lane
        </h2>
        <span className="font-mono text-2xs text-bright">{formatPercent(confidence)}</span>
      </div>

      <div
        className="h-1 overflow-hidden rounded-full bg-ink-600"
        role="meter"
        aria-valuenow={Math.round(confidence * 100)}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-label="Lane detection confidence"
      >
        <div
          className={`h-full rounded-full transition-all duration-300 ${barColor}`}
          style={{ width: `${Math.max(2, confidence * 100)}%` }}
        />
      </div>

      <dl className="mt-2.5 space-y-1.5">
        <div className="flex items-baseline justify-between">
          <dt className="text-2xs text-muted">Ego position</dt>
          <dd
            className={`font-mono text-2xs ${
              egoLane === 'unknown' ? 'text-muted' : 'text-bright'
            }`}
          >
            {EGO_LANE_LABEL[egoLane]}
          </dd>
        </div>
        <div className="flex items-baseline justify-between">
          <dt className="text-2xs text-muted">Boundaries</dt>
          <dd className="font-mono text-2xs text-bright">
            {lanes?.lanes.length ?? 0} / 2
          </dd>
        </div>
        {lanes?.lane_offset_px !== null && lanes?.lane_offset_px !== undefined && (
          <div className="flex items-baseline justify-between">
            <dt className="text-2xs text-muted">Centre offset</dt>
            <dd className="font-mono text-2xs text-bright">
              {lanes.lane_offset_px > 0 ? '+' : ''}
              {lanes.lane_offset_px.toFixed(0)} px
            </dd>
          </div>
        )}
      </dl>

      {degraded && lanes?.reason && (
        <p className="mt-2 rounded bg-ink-750 px-2 py-1.5 text-2xs leading-relaxed text-muted">
          <span className="font-semibold text-risk-medium">Degraded:</span> {lanes.reason}
        </p>
      )}
    </section>
  );
}
