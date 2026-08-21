/**
 * Typed REST client.
 *
 * Every call goes through `request`, which normalises the backend's structured
 * error body into a single `ApiError` carrying the code, message and request id.
 * That id is what the user quotes when reporting a problem, so it is surfaced in
 * the UI rather than swallowed.
 */

import type {
  DatasetsResponse,
  FrameEvent,
  Job,
  ModelsResponse,
  ReadinessResponse,
} from '../types';

/** Empty in dev: Vite proxies /api to the backend, so requests stay same-origin. */
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? '';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string = 'error',
    readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }
}

interface BackendError {
  error?: string;
  message?: string;
  request_id?: string | null;
  details?: { errors?: { field: string; message: string }[] };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init?.body instanceof FormData ? {} : { 'Content-Type': 'application/json' }),
        ...init?.headers,
      },
    });
  } catch (cause) {
    // A network-level failure is the common case when the backend is not
    // running, so say that rather than surfacing "Failed to fetch".
    throw new ApiError(
      'Cannot reach the backend. Is it running on port 8000?',
      0,
      'network_error',
    );
  }

  const requestId = response.headers.get('X-Request-ID');

  if (!response.ok) {
    let body: BackendError = {};
    try {
      body = (await response.json()) as BackendError;
    } catch {
      /* non-JSON error body; fall through to the status text */
    }

    const fieldErrors = body.details?.errors
      ?.map((e) => `${e.field}: ${e.message}`)
      .join('; ');

    throw new ApiError(
      body.message ?? fieldErrors ?? response.statusText ?? 'Request failed',
      response.status,
      body.error ?? 'http_error',
      body.request_id ?? requestId,
    );
  }

  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  ready: () => request<ReadinessResponse>('/ready'),

  models: () => request<ModelsResponse>('/api/models'),

  datasets: () => request<DatasetsResponse>('/api/datasets'),

  config: () => request<Record<string, unknown>>('/api/config'),

  listJobs: () => request<Job[]>('/api/inference/jobs'),

  getJob: (jobId: string) => request<Job>(`/api/inference/${jobId}`),

  startJob: (source: string, maxFrames?: number) =>
    request<Job>('/api/inference/start', {
      method: 'POST',
      body: JSON.stringify({
        source,
        ...(maxFrames ? { max_frames: maxFrames } : {}),
      }),
    }),

  stopJob: (jobId: string) =>
    request<Job>('/api/inference/stop', {
      method: 'POST',
      body: JSON.stringify({ job_id: jobId }),
    }),

  results: (jobId: string, limit = 200) =>
    request<Job & { events: FrameEvent[]; events_available: number }>(
      `/api/results/${jobId}?limit=${limit}`,
    ),

  uploadVideo: (file: File, maxFrames?: number) => {
    const form = new FormData();
    form.append('file', file);
    const query = new URLSearchParams({ autostart: 'true' });
    if (maxFrames) query.set('max_frames', String(maxFrames));
    return request<{
      upload_id: string;
      filename: string;
      size_bytes: number;
      job_id: string | null;
      websocket_url: string | null;
    }>(`/api/inference/video?${query}`, { method: 'POST', body: form });
  },

  inferImage: (file: File) => {
    const form = new FormData();
    form.append('file', file);
    return request<FrameEvent>('/api/inference/image', { method: 'POST', body: form });
  },

  /** URL for the <video> element to play a source directly. */
  mediaUrl: (scheme: 'sample' | 'upload', filename: string) =>
    `${API_BASE}/api/media/${scheme}/${encodeURIComponent(filename)}`,

  websocketUrl: (jobId: string) => {
    const base = import.meta.env.VITE_WS_BASE_URL;
    if (base) return `${base}/ws/inference/${jobId}`;
    const protocol = window.location.protocol === 'https:' ? 'wss' : 'ws';
    return `${protocol}://${window.location.host}/ws/inference/${jobId}`;
  },
};
