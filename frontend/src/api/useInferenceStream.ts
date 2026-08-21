/**
 * WebSocket hook for the live frame-event stream.
 *
 * Two design points that matter for correctness:
 *
 * 1. **Events are buffered by timestamp, not rendered on arrival.** The backend
 *    processes faster than real time, so painting each event as it lands would
 *    run the overlays ahead of the video. The buffer is indexed by source
 *    timestamp and the renderer looks up the frame matching `video.currentTime`,
 *    which keeps boxes locked to the pixels they describe.
 *
 * 2. **The latest event is tracked separately from the buffer.** Metrics (FPS,
 *    latency, queue depth) describe the *pipeline*, not the displayed frame, so
 *    they update immediately rather than waiting for playback to catch up.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './client';
import type { ConnectionState, FrameEvent, JobSummary, WsMessage } from '../types';

/** Frames retained for scrubbing. At 25fps this is ~40s of history. */
const MAX_BUFFERED_EVENTS = 1000;

export interface StreamState {
  connection: ConnectionState;
  /** Newest event received, regardless of playback position. */
  latest: FrameEvent | null;
  /** All events, ordered by timestamp. */
  buffer: FrameEvent[];
  finished: boolean;
  summary: JobSummary | null;
  error: string | null;
  droppedEvents: number;
  framesReceived: number;
}

const INITIAL: StreamState = {
  connection: 'idle',
  latest: null,
  buffer: [],
  finished: false,
  summary: null,
  error: null,
  droppedEvents: 0,
  framesReceived: 0,
};

export function useInferenceStream(jobId: string | null) {
  const [state, setState] = useState<StreamState>(INITIAL);
  const socketRef = useRef<WebSocket | null>(null);
  const bufferRef = useRef<FrameEvent[]>([]);
  // Batch incoming frames into one state update per animation frame. Without
  // this, a fast pipeline triggers a React render per frame and the UI stutters
  // under its own bookkeeping.
  const pendingRef = useRef<FrameEvent[]>([]);
  const flushHandleRef = useRef<number | null>(null);

  const flush = useCallback(() => {
    flushHandleRef.current = null;
    const pending = pendingRef.current;
    if (pending.length === 0) return;
    pendingRef.current = [];

    bufferRef.current = [...bufferRef.current, ...pending].slice(-MAX_BUFFERED_EVENTS);
    const newest = pending[pending.length - 1]!;

    setState((previous) => ({
      ...previous,
      latest: newest,
      buffer: bufferRef.current,
      framesReceived: previous.framesReceived + pending.length,
      droppedEvents: newest.dropped_events ?? previous.droppedEvents,
    }));
  }, []);

  const scheduleFlush = useCallback(() => {
    if (flushHandleRef.current !== null) return;
    flushHandleRef.current = window.requestAnimationFrame(flush);
  }, [flush]);

  useEffect(() => {
    if (!jobId) {
      setState(INITIAL);
      bufferRef.current = [];
      pendingRef.current = [];
      return;
    }

    setState({ ...INITIAL, connection: 'connecting' });
    bufferRef.current = [];
    pendingRef.current = [];

    let socket: WebSocket;
    try {
      socket = new WebSocket(api.websocketUrl(jobId));
    } catch {
      setState((s) => ({ ...s, connection: 'error', error: 'Could not open a WebSocket.' }));
      return;
    }
    socketRef.current = socket;

    socket.onopen = () => setState((s) => ({ ...s, connection: 'open' }));

    socket.onmessage = (event) => {
      let message: WsMessage;
      try {
        message = JSON.parse(event.data as string) as WsMessage;
      } catch {
        return; // ignore malformed frames rather than tearing down the stream
      }

      switch (message.type) {
        case 'frame':
          pendingRef.current.push(message.data);
          scheduleFlush();
          break;
        case 'complete':
          flush();
          setState((s) => ({
            ...s,
            finished: true,
            summary: message.summary,
            error: message.error ?? s.error,
          }));
          break;
        case 'error':
          setState((s) => ({ ...s, error: message.message, connection: 'error' }));
          break;
        default:
          break; // connected / pong / stopping / status need no state change
      }
    };

    socket.onerror = () =>
      setState((s) =>
        s.finished ? s : { ...s, connection: 'error', error: 'WebSocket connection failed.' },
      );

    socket.onclose = () =>
      setState((s) => ({ ...s, connection: s.finished ? 'closed' : s.connection }));

    // Keepalive: proxies commonly drop idle WebSocket connections after ~60s,
    // and a long video with sparse output would otherwise be cut off.
    const keepalive = window.setInterval(() => {
      if (socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({ action: 'ping' }));
      }
    }, 20_000);

    return () => {
      window.clearInterval(keepalive);
      if (flushHandleRef.current !== null) {
        window.cancelAnimationFrame(flushHandleRef.current);
        flushHandleRef.current = null;
      }
      if (socket.readyState === WebSocket.OPEN || socket.readyState === WebSocket.CONNECTING) {
        socket.close();
      }
      socketRef.current = null;
    };
  }, [jobId, flush, scheduleFlush]);

  const stop = useCallback(() => {
    const socket = socketRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ action: 'stop' }));
    }
  }, []);

  return { ...state, stop };
}

/**
 * Find the buffered event closest to a playback time.
 *
 * Binary search over the timestamp-ordered buffer. Returns null when the nearest
 * event is further away than `toleranceSeconds` - showing a half-second-stale
 * box would be worse than showing none, because the user cannot tell it is stale.
 */
export function findEventAtTime(
  buffer: FrameEvent[],
  time: number,
  toleranceSeconds = 0.25,
): FrameEvent | null {
  if (buffer.length === 0) return null;

  let low = 0;
  let high = buffer.length - 1;
  while (low < high) {
    const mid = (low + high) >> 1;
    if (buffer[mid]!.timestamp < time) low = mid + 1;
    else high = mid;
  }

  const candidate = buffer[low]!;
  const previous = low > 0 ? buffer[low - 1]! : null;
  const best =
    previous && Math.abs(previous.timestamp - time) < Math.abs(candidate.timestamp - time)
      ? previous
      : candidate;

  return Math.abs(best.timestamp - time) <= toleranceSeconds ? best : null;
}
