/**
 * Display formatting.
 *
 * The rule throughout: **never render a placeholder number for missing data.**
 * A distance of `null` shows as "—", not "0.0 m". The backend is careful to
 * distinguish unknown from zero, and that distinction has to survive to the
 * screen or the care taken upstream is wasted.
 */

import type { LightState, RiskLevel, Track } from '../types';

export const EM_DASH = '—';

export function formatDistance(
  distanceM: number | null,
  metric: boolean,
): { text: string; qualifier: string } {
  if (distanceM === null || !Number.isFinite(distanceM)) {
    return { text: EM_DASH, qualifier: 'unavailable' };
  }
  return {
    text: `${distanceM.toFixed(1)} m`,
    // The qualifier is shown next to the value so an uncalibrated estimate is
    // never mistaken for a measurement.
    qualifier: metric ? 'measured' : 'estimated',
  };
}

export function formatSpeed(velocityMps: number | null): string {
  if (velocityMps === null || !Number.isFinite(velocityMps)) return EM_DASH;
  const kmh = Math.abs(velocityMps) * 3.6;
  const direction = velocityMps < -0.2 ? 'closing' : velocityMps > 0.2 ? 'receding' : 'steady';
  return `${kmh.toFixed(0)} km/h ${direction}`;
}

export function formatTtc(ttcSeconds: number | null): string {
  if (ttcSeconds === null || !Number.isFinite(ttcSeconds)) return EM_DASH;
  return `${ttcSeconds.toFixed(1)} s`;
}

export function formatPercent(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return `${value.toFixed(1)} ms`;
}

export function formatNumber(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return EM_DASH;
  return value.toFixed(digits);
}

export function formatDuration(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return '0:00';
  const minutes = Math.floor(seconds / 60);
  const remainder = Math.floor(seconds % 60);
  return `${minutes}:${remainder.toString().padStart(2, '0')}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(2)} GB`;
}

/** Tailwind text colour for a risk level. */
export function riskColorClass(level: RiskLevel): string {
  switch (level) {
    case 'HIGH':
      return 'text-risk-high';
    case 'MEDIUM':
      return 'text-risk-medium';
    case 'LOW':
      return 'text-risk-low';
    default:
      return 'text-risk-unknown';
  }
}

/** Canvas stroke colour for a risk level. */
export function riskStrokeColor(level: RiskLevel): string {
  switch (level) {
    case 'HIGH':
      return '#ff4d5e';
    case 'MEDIUM':
      return '#f5a524';
    case 'LOW':
      return '#3ddc97';
    default:
      return '#7b8798';
  }
}

/** Per-class overlay colour. Muted by design so risk state stays dominant. */
export function classColor(className: string): string {
  const palette: Record<string, string> = {
    car: '#4da3ff',
    truck: '#7c9cff',
    bus: '#9b8cff',
    motorcycle: '#4dd0e1',
    bicycle: '#4db6ac',
    pedestrian: '#ffd166',
    traffic_light: '#c77dff',
    traffic_sign: '#ff9f7d',
  };
  return palette[className] ?? '#9aa7b8';
}

const CLASS_GLYPHS: Record<string, string> = {
  car: 'CAR',
  truck: 'TRK',
  bus: 'BUS',
  motorcycle: 'MOT',
  bicycle: 'CYC',
  pedestrian: 'PED',
  traffic_light: 'LGT',
  traffic_sign: 'SGN',
};

export function classGlyph(className: string): string {
  return CLASS_GLYPHS[className] ?? className.slice(0, 3).toUpperCase();
}

export function humanizeClass(className: string): string {
  return className
    .split('_')
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

export function lightStateColor(state: LightState): string {
  switch (state) {
    case 'red':
      return 'text-risk-high';
    case 'yellow':
      return 'text-risk-medium';
    case 'green':
      return 'text-risk-low';
    default:
      return 'text-muted';
  }
}

/** Sort tracks by relevance: nearest confirmed objects first. */
export function sortTracksByRelevance(tracks: Track[]): Track[] {
  return [...tracks].sort((a, b) => {
    if (a.confirmed !== b.confirmed) return a.confirmed ? -1 : 1;
    const aDistance = a.distance_m ?? Number.POSITIVE_INFINITY;
    const bDistance = b.distance_m ?? Number.POSITIVE_INFINITY;
    if (aDistance !== bDistance) return aDistance - bDistance;
    return b.confidence - a.confidence;
  });
}
