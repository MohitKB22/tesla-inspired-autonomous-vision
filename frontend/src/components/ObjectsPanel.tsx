/**
 * Tracked-object list.
 *
 * Sorted nearest-first because that is the order that matters for the risk
 * question the dashboard exists to answer. Distances carry a `~` prefix when the
 * camera is uncalibrated - the same convention as the canvas overlay, so the two
 * never disagree.
 */

import {
  EM_DASH,
  classColor,
  classGlyph,
  formatSpeed,
  humanizeClass,
  sortTracksByRelevance,
} from '../lib/format';
import type { Track } from '../types';

interface ObjectsPanelProps {
  tracks: Track[];
  maxVisible?: number;
}

export function ObjectsPanel({ tracks, maxVisible = 8 }: ObjectsPanelProps) {
  const confirmed = tracks.filter((t) => t.confirmed);
  const sorted = sortTracksByRelevance(confirmed).slice(0, maxVisible);
  const tentative = tracks.length - confirmed.length;

  return (
    <section aria-labelledby="objects-heading" className="min-h-0 flex-1 overflow-hidden p-3">
      <div className="mb-2 flex items-baseline justify-between">
        <h2
          id="objects-heading"
          className="text-2xs font-semibold uppercase tracking-widest text-muted"
        >
          Objects
        </h2>
        <span className="font-mono text-2xs text-muted">
          {confirmed.length}
          {tentative > 0 && <span className="text-muted/60"> +{tentative}</span>}
        </span>
      </div>

      {sorted.length === 0 ? (
        <p className="py-4 text-center text-2xs text-muted">
          No confirmed tracks.
          {tentative > 0 && (
            <>
              <br />
              {tentative} tentative track{tentative === 1 ? '' : 's'} awaiting confirmation.
            </>
          )}
        </p>
      ) : (
        <ul className="space-y-1 overflow-y-auto">
          {sorted.map((track) => {
            const metric = track.depth?.metric ?? false;
            const distance =
              track.distance_m === null
                ? EM_DASH
                : `${metric ? '' : '~'}${track.distance_m.toFixed(1)} m`;

            return (
              <li
                key={track.track_id}
                className="flex items-center gap-2 rounded bg-ink-750 px-2 py-1.5 transition-colors hover:bg-ink-700"
              >
                <span
                  className="w-8 shrink-0 font-mono text-2xs font-semibold"
                  style={{ color: classColor(track.class_name) }}
                  title={humanizeClass(track.class_name)}
                >
                  {classGlyph(track.class_name)}
                </span>

                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-1.5">
                    <span className="truncate text-2xs text-bright">
                      {humanizeClass(track.class_name)}
                    </span>
                    <span className="font-mono text-2xs text-muted">#{track.track_id}</span>
                  </div>
                  <div className="truncate text-2xs text-muted">
                    {formatSpeed(track.velocity_mps)}
                  </div>
                </div>

                <div className="shrink-0 text-right">
                  <div
                    className="font-mono text-2xs text-bright"
                    title={metric ? 'Calibrated measurement' : 'Uncalibrated estimate'}
                  >
                    {distance}
                  </div>
                  <div className="font-mono text-2xs text-muted">
                    {Math.round(track.confidence * 100)}%
                  </div>
                </div>
              </li>
            );
          })}
        </ul>
      )}

      {confirmed.some((t) => !(t.depth?.metric ?? false) && t.distance_m !== null) && (
        <p className="mt-2 text-2xs leading-relaxed text-muted/70">
          <span className="font-mono">~</span> marks an uncalibrated estimate. Set{' '}
          <code className="font-mono">AVP_CAMERA_FOCAL_PX</code> for metric distances.
        </p>
      )}
    </section>
  );
}
