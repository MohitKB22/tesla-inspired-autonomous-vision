/**
 * Types mirroring the backend's Pydantic schemas.
 *
 * Fields that can legitimately be unknown are `number | null`, not optional -
 * the backend always sends the key, and `null` carries meaning ("unavailable")
 * that `undefined` would blur.
 */

export type RiskLevel = 'LOW' | 'MEDIUM' | 'HIGH' | 'UNKNOWN';
export type EgoLane = 'left' | 'center' | 'right' | 'unknown';
export type LightState = 'red' | 'yellow' | 'green' | 'unknown';
export type InferenceMode = 'real' | 'classical' | 'demo';
export type JobStatus = 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';

/** `[x1, y1, x2, y2]` in source-frame pixels. */
export type BBox = [number, number, number, number];

export interface Detection {
  bbox: BBox;
  confidence: number;
  class_name: string;
  class_id: number;
  frame_id: number;
  timestamp: number;
  attributes: Record<string, unknown>;
}

export interface LaneLine {
  side: string;
  points: [number, number][];
  coefficients: number[];
  confidence: number;
  support: number;
}

export interface LaneResult {
  lanes: LaneLine[];
  lane_confidence: number;
  ego_lane: EgoLane;
  lane_center_x: number | null;
  lane_offset_px: number | null;
  degraded: boolean;
  reason: string;
}

export interface SignDetection {
  bbox: BBox;
  confidence: number;
  sign_type: string;
  light_state: LightState;
  value: string | null;
}

export interface DepthEstimate {
  /** Null when unavailable. Never zero-filled. */
  distance_m: number | null;
  /** False when the camera is uncalibrated - the value is then relative. */
  metric: boolean;
  quality: number;
  method: string;
}

export interface Track {
  track_id: number;
  class_name: string;
  bbox: BBox;
  confidence: number;
  age: number;
  hits: number;
  time_since_update: number;
  last_seen: number;
  frame_id: number;
  depth: DepthEstimate | null;
  distance_m: number | null;
  velocity_px: [number, number];
  /** Range rate in m/s; negative means closing. Null when not estimable. */
  velocity_mps: number | null;
  confirmed: boolean;
  trajectory: [number, number][];
}

export interface RiskAssessment {
  level: RiskLevel;
  risk: RiskLevel;
  score: number;
  ttc_seconds: number | null;
  /** Always populated - the UI shows this verbatim. */
  reason: string;
  quality: number;
  track_id: number | null;
  class_name: string | null;
  timestamp: number;
  factors: Record<string, number>;
}

export interface StageTiming {
  detection_ms: number;
  lanes_ms: number;
  signs_ms: number;
  depth_ms: number;
  tracking_ms: number;
  risk_ms: number;
  total_ms: number;
}

export interface FrameEvent {
  frame_id: number;
  timestamp: number;
  fps: number;
  latency_ms: number;
  width: number;
  height: number;
  objects: Detection[];
  lanes: LaneResult;
  signs: SignDetection[];
  tracks: Track[];
  risk: RiskAssessment;
  risk_events: RiskAssessment[];
  timings: StageTiming;
  mode: InferenceMode;
  /** True only for synthetic demo-mode results. */
  demo: boolean;
  counts: { objects: number; tracks: number; signs: number };
  dropped_events?: number;
}

export interface SourceInfo {
  kind: string;
  path: string;
  width: number;
  height: number;
  fps: number;
  frame_count: number;
  duration_seconds: number;
}

export interface JobSummary {
  frames_processed: number;
  frames_skipped: number;
  total_detections: number;
  unique_tracks: number;
  class_counts: Record<string, number>;
  risk_counts: Record<string, number>;
  mean_latency_ms: number;
  p95_latency_ms: number;
  mean_fps: number;
  lane_detection_rate: number;
  stage_errors: number;
}

export interface Job {
  job_id: string;
  status: JobStatus;
  source: Partial<SourceInfo> & { path?: string };
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  duration_seconds: number | null;
  progress: number;
  error: string | null;
  mode: InferenceMode;
  demo: boolean;
  summary: JobSummary;
  websocket_url?: string | null;
}

export interface ModelInfo {
  name: string;
  stage: string;
  backend: string;
  version: string;
  available: boolean;
  status: 'ready' | 'unavailable';
  device: string;
  weights_path: string | null;
  error: string | null;
  warmed_up: boolean;
  limitations: string[];
  degraded_from: string | null;
  degraded_reason: string | null;
}

export interface ModelsResponse {
  mode: InferenceMode;
  device_requested: string;
  device_resolved: string;
  strict_models: boolean;
  all_available: boolean;
  models: ModelInfo[];
}

export interface DatasetEntry {
  name: string;
  adapter: string;
  available: boolean;
  root: string | null;
  license: string;
  url: string;
  splits: string[];
  supports: Record<string, boolean>;
  setup_hint: string | null;
}

export interface DatasetsResponse {
  dataset_root: string;
  datasets: DatasetEntry[];
  samples: string[];
}

export interface ReadinessResponse {
  status: 'ready' | 'degraded' | 'not_ready';
  mode: InferenceMode;
  device: string;
  stages_ready: number;
  stages_total: number;
  issues: string[];
  active_jobs: number;
}

/** Which overlay layers are drawn on the camera feed. */
export interface OverlayFlags {
  boxes: boolean;
  lanes: boolean;
  trackIds: boolean;
  distance: boolean;
  trajectory: boolean;
  confidence: boolean;
  signs: boolean;
}

export type WsMessage =
  | { type: 'connected'; job_id: string; status: JobStatus; mode: InferenceMode; demo: boolean; source: SourceInfo | null; disclaimer: string }
  | { type: 'frame'; data: FrameEvent }
  | { type: 'complete'; job_id: string; status: JobStatus; error: string | null; frames_sent: number; summary: JobSummary }
  | { type: 'error'; error: string; message: string }
  | { type: 'pong' }
  | { type: 'stopping'; job_id: string }
  | { type: 'status'; data: Job | null };

export type ConnectionState = 'idle' | 'connecting' | 'open' | 'closed' | 'error';
