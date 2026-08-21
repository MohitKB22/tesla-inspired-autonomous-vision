/**
 * Canvas overlay rendering.
 *
 * The canvas is sized to the video's *displayed* box and all geometry is scaled
 * from source-frame coordinates at draw time. This is what keeps overlays locked
 * to the pixels they describe when the window is resized or the video is letter-
 * boxed inside its container.
 *
 * Everything here is a pure function of `(context, event, transform, flags)`,
 * with no React or DOM state, so the render path stays cheap enough to run every
 * animation frame.
 */

import type { FrameEvent, LaneResult, OverlayFlags, RiskAssessment, Track } from '../types';
import { classColor, classGlyph, riskStrokeColor } from './format';

/** Maps source-frame coordinates onto the canvas. */
export interface Transform {
  scaleX: number;
  scaleY: number;
  offsetX: number;
  offsetY: number;
}

/**
 * Compute the transform for a video rendered with `object-fit: contain`.
 *
 * The video keeps its aspect ratio inside the element, so there are usually
 * letterbox bars. Ignoring them is the classic source of overlays that drift
 * further off as the window shape changes.
 */
export function computeTransform(
  sourceWidth: number,
  sourceHeight: number,
  displayWidth: number,
  displayHeight: number,
): Transform {
  if (sourceWidth <= 0 || sourceHeight <= 0) {
    return { scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0 };
  }
  const scale = Math.min(displayWidth / sourceWidth, displayHeight / sourceHeight);
  return {
    scaleX: scale,
    scaleY: scale,
    offsetX: (displayWidth - sourceWidth * scale) / 2,
    offsetY: (displayHeight - sourceHeight * scale) / 2,
  };
}

const toX = (x: number, t: Transform) => x * t.scaleX + t.offsetX;
const toY = (y: number, t: Transform) => y * t.scaleY + t.offsetY;

function roundedRect(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  radius: number,
): void {
  const r = Math.min(radius, width / 2, height / 2);
  context.beginPath();
  context.moveTo(x + r, y);
  context.arcTo(x + width, y, x + width, y + height, r);
  context.arcTo(x + width, y + height, x, y + height, r);
  context.arcTo(x, y + height, x, y, r);
  context.arcTo(x, y, x + width, y, r);
  context.closePath();
}

function drawLabel(
  context: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  color: string,
): void {
  context.font = '600 11px Inter, system-ui, sans-serif';
  const metrics = context.measureText(text);
  const paddingX = 5;
  const height = 16;
  const width = metrics.width + paddingX * 2;

  // Keep the label on screen when the box is near the top edge.
  const labelY = y - height < 2 ? y + 2 : y - height - 2;

  context.fillStyle = 'rgba(7, 9, 12, 0.82)';
  roundedRect(context, x, labelY, width, height, 3);
  context.fill();

  context.fillStyle = color;
  context.fillText(text, x + paddingX, labelY + 11.5);
}

/** Draw the drivable-lane region and its boundaries. */
export function drawLanes(
  context: CanvasRenderingContext2D,
  lanes: LaneResult,
  transform: Transform,
): void {
  if (lanes.lanes.length === 0) return;

  // Confidence drives opacity, so a weak detection literally looks weak.
  const alpha = Math.max(0.25, Math.min(1, lanes.lane_confidence));

  // Fill between the two boundaries when both are present.
  const left = lanes.lanes.find((l) => l.side === 'left');
  const right = lanes.lanes.find((l) => l.side === 'right');
  if (left && right && left.points.length > 1 && right.points.length > 1 && !lanes.degraded) {
    context.beginPath();
    left.points.forEach(([x, y], index) => {
      const px = toX(x, transform);
      const py = toY(y, transform);
      if (index === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    });
    for (let i = right.points.length - 1; i >= 0; i -= 1) {
      const [x, y] = right.points[i]!;
      context.lineTo(toX(x, transform), toY(y, transform));
    }
    context.closePath();
    context.fillStyle = `rgba(77, 163, 255, ${0.10 * alpha})`;
    context.fill();
  }

  for (const lane of lanes.lanes) {
    if (lane.points.length < 2) continue;
    context.beginPath();
    lane.points.forEach(([x, y], index) => {
      const px = toX(x, transform);
      const py = toY(y, transform);
      if (index === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    });
    context.strokeStyle = `rgba(77, 163, 255, ${alpha})`;
    context.lineWidth = 2.5;
    context.lineCap = 'round';
    context.lineJoin = 'round';
    // Dash a degraded boundary so "uncertain" is visible at a glance.
    context.setLineDash(lanes.degraded ? [8, 6] : []);
    context.stroke();
    context.setLineDash([]);
  }

  if (lanes.lane_center_x !== null && !lanes.degraded) {
    const x = toX(lanes.lane_center_x, transform);
    const bottom = context.canvas.height;
    context.beginPath();
    context.moveTo(x, bottom - 6);
    context.lineTo(x, bottom - 26);
    context.strokeStyle = `rgba(61, 220, 151, ${alpha})`;
    context.lineWidth = 2;
    context.stroke();
  }
}

/** Draw one tracked object: box, label, trajectory. */
export function drawTrack(
  context: CanvasRenderingContext2D,
  track: Track,
  transform: Transform,
  flags: OverlayFlags,
  riskByTrack: Map<number, RiskAssessment>,
): void {
  const [x1, y1, x2, y2] = track.bbox;
  const x = toX(x1, transform);
  const y = toY(y1, transform);
  const width = (x2 - x1) * transform.scaleX;
  const height = (y2 - y1) * transform.scaleY;
  if (width < 1 || height < 1) return;

  const risk = riskByTrack.get(track.track_id);
  // A risk state on this object overrides the class colour: risk is the thing
  // the user is scanning for, so it must win the visual hierarchy.
  const isRisky = risk && (risk.level === 'HIGH' || risk.level === 'MEDIUM');
  const color = isRisky ? riskStrokeColor(risk.level) : classColor(track.class_name);

  if (flags.trajectory && track.trajectory.length > 1) {
    context.beginPath();
    track.trajectory.forEach(([tx, ty], index) => {
      const px = toX(tx, transform);
      const py = toY(ty, transform);
      if (index === 0) context.moveTo(px, py);
      else context.lineTo(px, py);
    });
    context.strokeStyle = `${color}66`;
    context.lineWidth = 1.5;
    context.stroke();
  }

  if (flags.boxes) {
    context.strokeStyle = color;
    context.lineWidth = isRisky ? 2.5 : 1.5;
    // Tentative tracks are dashed - they have not met the hit threshold yet.
    context.setLineDash(track.confirmed ? [] : [4, 4]);
    roundedRect(context, x, y, width, height, 3);
    context.stroke();
    context.setLineDash([]);

    if (isRisky) {
      context.fillStyle = `${color}1a`;
      context.fill();
    }
  }

  const parts: string[] = [classGlyph(track.class_name)];
  if (flags.trackIds) parts.push(`#${track.track_id}`);
  if (flags.confidence) parts.push(`${Math.round(track.confidence * 100)}%`);
  if (flags.distance && track.distance_m !== null) {
    // The tilde is deliberate: it marks an uncalibrated estimate inline.
    const prefix = track.depth?.metric ? '' : '~';
    parts.push(`${prefix}${track.distance_m.toFixed(1)}m`);
  }

  if (parts.length > 0 && flags.boxes) {
    drawLabel(context, parts.join(' · '), x, y, color);
  }
}

/** Draw sign and traffic-light boxes with their recognised state. */
export function drawSigns(
  context: CanvasRenderingContext2D,
  event: FrameEvent,
  transform: Transform,
): void {
  for (const sign of event.signs) {
    const [x1, y1, x2, y2] = sign.bbox;
    const x = toX(x1, transform);
    const y = toY(y1, transform);
    const width = (x2 - x1) * transform.scaleX;
    const height = (y2 - y1) * transform.scaleY;
    if (width < 2 || height < 2) continue;

    const stateColors: Record<string, string> = {
      red: '#ff4d5e',
      yellow: '#f5a524',
      green: '#3ddc97',
      unknown: '#7b8798',
    };
    const color =
      sign.sign_type === 'traffic_light'
        ? stateColors[sign.light_state] ?? '#7b8798'
        : '#ff9f7d';

    context.strokeStyle = color;
    context.lineWidth = 1.5;
    roundedRect(context, x, y, width, height, 2);
    context.stroke();

    const label =
      sign.sign_type === 'traffic_light'
        ? sign.light_state.toUpperCase()
        : (sign.value ?? sign.sign_type).toUpperCase();
    drawLabel(context, label, x, y, color);
  }
}

/** Watermark drawn over demo-mode output. */
export function drawDemoWatermark(context: CanvasRenderingContext2D): void {
  const { width, height } = context.canvas;
  context.save();
  context.translate(width / 2, height / 2);
  context.rotate(-Math.PI / 12);
  context.font = '800 44px Inter, system-ui, sans-serif';
  context.textAlign = 'center';
  context.fillStyle = 'rgba(245, 165, 36, 0.16)';
  context.fillText('DEMO — SYNTHETIC DATA', 0, 0);
  context.restore();
}

/** Persistent notice that this is not a driving system. */
export function drawDisclaimer(context: CanvasRenderingContext2D): void {
  const { height } = context.canvas;
  context.font = '600 10px Inter, system-ui, sans-serif';
  const text = 'RESEARCH / SIMULATION ONLY — NOT FOR REAL-WORLD DRIVING';
  const metrics = context.measureText(text);

  context.fillStyle = 'rgba(7, 9, 12, 0.7)';
  roundedRect(context, 8, height - 24, metrics.width + 14, 17, 3);
  context.fill();

  context.fillStyle = 'rgba(232, 237, 244, 0.75)';
  context.fillText(text, 15, height - 12);
}

/** Full overlay pass for one frame. */
export function renderOverlay(
  context: CanvasRenderingContext2D,
  event: FrameEvent | null,
  flags: OverlayFlags,
  displayWidth: number,
  displayHeight: number,
): void {
  context.clearRect(0, 0, displayWidth, displayHeight);
  if (!event) {
    drawDisclaimer(context);
    return;
  }

  const transform = computeTransform(event.width, event.height, displayWidth, displayHeight);

  if (flags.lanes) drawLanes(context, event.lanes, transform);

  const riskByTrack = new Map<number, RiskAssessment>();
  for (const assessment of event.risk_events) {
    if (assessment.track_id !== null) riskByTrack.set(assessment.track_id, assessment);
  }

  if (flags.boxes || flags.trajectory) {
    // Draw the highest-risk objects last so they sit on top.
    const ordered = [...event.tracks].sort((a, b) => {
      const aRisk = riskByTrack.get(a.track_id)?.score ?? 0;
      const bRisk = riskByTrack.get(b.track_id)?.score ?? 0;
      return aRisk - bRisk;
    });
    for (const track of ordered) {
      drawTrack(context, track, transform, flags, riskByTrack);
    }
  }

  if (flags.signs) drawSigns(context, event, transform);
  if (event.demo) drawDemoWatermark(context);
  drawDisclaimer(context);
}
