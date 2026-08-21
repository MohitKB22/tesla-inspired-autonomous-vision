/**
 * Source selection, playback transport and overlay toggles.
 *
 * Frame stepping pauses first and then nudges `currentTime` by one frame period
 * derived from the source's own fps - stepping by a hard-coded 1/30 s would
 * drift on any clip that is not exactly 30fps.
 */

import { useRef, useState } from 'react';
import { formatDuration } from '../lib/format';
import type { OverlayFlags } from '../types';

interface SourceSelectorProps {
  samples: string[];
  selected: string | null;
  onSelect: (sample: string) => void;
  onUpload: (file: File) => void;
  busy: boolean;
  maxUploadMb: number;
}

export function SourceSelector({
  samples,
  selected,
  onSelect,
  onUpload,
  busy,
  maxUploadMb,
}: SourceSelectorProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    setUploadError(null);
    // Check the size client-side too: rejecting a 2 GB file after uploading it
    // wastes the user's bandwidth when the server will refuse it anyway.
    if (file.size > maxUploadMb * 1024 * 1024) {
      setUploadError(
        `File is ${(file.size / 1e6).toFixed(0)} MB; the limit is ${maxUploadMb} MB.`,
      );
      return;
    }
    onUpload(file);
  };

  return (
    <section aria-labelledby="source-heading" className="border-b border-edge p-3">
      <h2
        id="source-heading"
        className="mb-2 text-2xs font-semibold uppercase tracking-widest text-muted"
      >
        Source
      </h2>

      <label className="sr-only" htmlFor="sample-select">
        Sample clip
      </label>
      <select
        id="sample-select"
        value={selected ?? ''}
        onChange={(e) => e.target.value && onSelect(e.target.value)}
        disabled={busy || samples.length === 0}
        className="w-full rounded border border-edge bg-ink-750 px-2 py-1.5 text-2xs text-bright outline-none transition-colors focus:border-accent disabled:opacity-50"
      >
        <option value="" disabled>
          {samples.length === 0 ? 'No samples — run make sample' : 'Select a sample clip…'}
        </option>
        {samples.map((sample) => (
          <option key={sample} value={sample}>
            {sample}
          </option>
        ))}
      </select>

      <input
        ref={inputRef}
        type="file"
        accept="video/mp4,video/webm,video/x-msvideo,video/quicktime,.mp4,.webm,.avi,.mov,.mkv"
        className="sr-only"
        onChange={(e) => handleFile(e.target.files?.[0])}
      />
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        disabled={busy}
        className="mt-1.5 w-full rounded border border-edge bg-ink-750 px-2 py-1.5 text-2xs text-bright transition-colors hover:border-accent hover:text-accent disabled:opacity-50"
      >
        Upload video…
      </button>

      {uploadError && (
        <p className="mt-1.5 text-2xs text-risk-high" role="alert">
          {uploadError}
        </p>
      )}
    </section>
  );
}

interface TransportProps {
  isPlaying: boolean;
  onPlayPause: () => void;
  onStep: (direction: 1 | -1) => void;
  onSeek: (time: number) => void;
  onStop: () => void;
  playbackRate: number;
  onRateChange: (rate: number) => void;
  currentTime: number;
  duration: number;
  disabled: boolean;
  jobRunning: boolean;
}

const RATES = [0.25, 0.5, 1, 2] as const;

export function Transport({
  isPlaying,
  onPlayPause,
  onStep,
  onSeek,
  onStop,
  playbackRate,
  onRateChange,
  currentTime,
  duration,
  disabled,
  jobRunning,
}: TransportProps) {
  return (
    <div className="flex flex-wrap items-center gap-2 border-t border-edge bg-ink-800 px-3 py-2">
      <button
        type="button"
        onClick={onPlayPause}
        disabled={disabled}
        aria-label={isPlaying ? 'Pause' : 'Play'}
        className="rounded border border-edge bg-ink-750 px-3 py-1 font-mono text-2xs text-bright transition-colors hover:border-accent hover:text-accent disabled:opacity-40"
      >
        {isPlaying ? '❙❙ Pause' : '▶ Play'}
      </button>

      <div className="flex">
        <button
          type="button"
          onClick={() => onStep(-1)}
          disabled={disabled}
          aria-label="Previous frame"
          className="rounded-l border border-edge bg-ink-750 px-2 py-1 font-mono text-2xs text-bright transition-colors hover:text-accent disabled:opacity-40"
        >
          ◀|
        </button>
        <button
          type="button"
          onClick={() => onStep(1)}
          disabled={disabled}
          aria-label="Next frame"
          className="rounded-r border border-l-0 border-edge bg-ink-750 px-2 py-1 font-mono text-2xs text-bright transition-colors hover:text-accent disabled:opacity-40"
        >
          |▶
        </button>
      </div>

      <label className="flex items-center gap-1.5">
        <span className="text-2xs text-muted">Speed</span>
        <select
          value={playbackRate}
          onChange={(e) => onRateChange(Number(e.target.value))}
          disabled={disabled}
          className="rounded border border-edge bg-ink-750 px-1.5 py-1 font-mono text-2xs text-bright outline-none focus:border-accent disabled:opacity-40"
          aria-label="Playback speed"
        >
          {RATES.map((rate) => (
            <option key={rate} value={rate}>
              {rate}×
            </option>
          ))}
        </select>
      </label>

      <div className="flex min-w-[180px] flex-1 items-center gap-2">
        <span className="font-mono text-2xs tabular-nums text-muted">
          {formatDuration(currentTime)}
        </span>
        <input
          type="range"
          min={0}
          max={Math.max(duration, 0.1)}
          step={0.01}
          value={Math.min(currentTime, duration || 0)}
          onChange={(e) => onSeek(Number(e.target.value))}
          disabled={disabled || duration <= 0}
          aria-label="Seek"
          className="h-1 flex-1 cursor-pointer appearance-none rounded-full bg-ink-600 accent-accent disabled:opacity-40"
        />
        <span className="font-mono text-2xs tabular-nums text-muted">
          {formatDuration(duration)}
        </span>
      </div>

      {jobRunning && (
        <button
          type="button"
          onClick={onStop}
          className="rounded border border-risk-high/40 bg-risk-high/10 px-2.5 py-1 font-mono text-2xs text-risk-high transition-colors hover:bg-risk-high/20"
        >
          ■ Stop job
        </button>
      )}
    </div>
  );
}

interface OverlayTogglesProps {
  flags: OverlayFlags;
  onChange: (flags: OverlayFlags) => void;
}

const TOGGLE_LABELS: { key: keyof OverlayFlags; label: string; hint: string }[] = [
  { key: 'boxes', label: 'Boxes', hint: 'Bounding boxes for tracked objects' },
  { key: 'lanes', label: 'Lanes', hint: 'Fitted lane boundaries and drivable region' },
  { key: 'trackIds', label: 'Track IDs', hint: 'Persistent identifier per object' },
  { key: 'distance', label: 'Distance', hint: 'Estimated distance; ~ marks uncalibrated' },
  { key: 'trajectory', label: 'Trajectory', hint: 'Recent path of each track' },
  { key: 'confidence', label: 'Confidence', hint: 'Detector confidence per object' },
  { key: 'signs', label: 'Signs', hint: 'Traffic signs and light states' },
];

export function OverlayToggles({ flags, onChange }: OverlayTogglesProps) {
  return (
    <section aria-labelledby="overlays-heading" className="border-t border-edge p-3">
      <h2
        id="overlays-heading"
        className="mb-2 text-2xs font-semibold uppercase tracking-widest text-muted"
      >
        Overlays
      </h2>
      <div className="grid grid-cols-2 gap-1">
        {TOGGLE_LABELS.map(({ key, label, hint }) => (
          <label
            key={key}
            title={hint}
            className="flex cursor-pointer items-center gap-1.5 rounded px-1.5 py-1 transition-colors hover:bg-ink-750"
          >
            <input
              type="checkbox"
              checked={flags[key]}
              onChange={(e) => onChange({ ...flags, [key]: e.target.checked })}
              className="h-3 w-3 accent-accent"
            />
            <span className="text-2xs text-bright">{label}</span>
          </label>
        ))}
      </div>
    </section>
  );
}
