/**
 * The camera feed: video element with a canvas overlay locked on top.
 *
 * The video is the source of truth for time. Overlays are looked up from the
 * event buffer by `video.currentTime` on every animation frame, so what you see
 * drawn always describes the frame underneath it - even when the pipeline is
 * running well ahead of playback, or the user scrubs backwards.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { findEventAtTime } from '../api/useInferenceStream';
import { renderOverlay } from '../lib/draw';
import type { FrameEvent, OverlayFlags } from '../types';

interface CameraFeedProps {
  videoUrl: string | null;
  buffer: FrameEvent[];
  liveEvent: FrameEvent | null;
  flags: OverlayFlags;
  playbackRate: number;
  isPlaying: boolean;
  onTimeUpdate: (time: number, duration: number) => void;
  onDisplayedEvent: (event: FrameEvent | null) => void;
  onPlayingChange: (playing: boolean) => void;
  videoRef: React.RefObject<HTMLVideoElement>;
}

export function CameraFeed({
  videoUrl,
  buffer,
  liveEvent,
  flags,
  playbackRate,
  isPlaying,
  onTimeUpdate,
  onDisplayedEvent,
  onPlayingChange,
  videoRef,
}: CameraFeedProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<number | null>(null);
  const [videoError, setVideoError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  // Keep the latest props in refs so the render loop does not need to be torn
  // down and rebuilt on every state change.
  const stateRef = useRef({ buffer, liveEvent, flags });
  stateRef.current = { buffer, liveEvent, flags };

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    const video = videoRef.current;
    if (!canvas || !container) return;

    const context = canvas.getContext('2d');
    if (!context) return;

    const { width, height } = container.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;

    // Resize only when needed: assigning to canvas.width clears it and is
    // surprisingly expensive at 60fps.
    if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) {
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
    }
    context.setTransform(dpr, 0, 0, dpr, 0, 0);

    const { buffer: currentBuffer, liveEvent: currentLive, flags: currentFlags } = stateRef.current;

    // With a video, sync to playback time. Without one (single-image mode),
    // fall back to the newest event.
    const event =
      video && videoUrl
        ? findEventAtTime(currentBuffer, video.currentTime) ?? null
        : currentLive;

    renderOverlay(context, event, currentFlags, width, height);
    onDisplayedEvent(event);

    if (video && !video.paused && !video.ended) {
      onTimeUpdate(video.currentTime, video.duration || 0);
    }
  }, [onDisplayedEvent, onTimeUpdate, videoRef, videoUrl]);

  // Single rAF loop for the lifetime of the component.
  useEffect(() => {
    const loop = () => {
      draw();
      frameRef.current = window.requestAnimationFrame(loop);
    };
    frameRef.current = window.requestAnimationFrame(loop);
    return () => {
      if (frameRef.current !== null) window.cancelAnimationFrame(frameRef.current);
    };
  }, [draw]);

  // Redraw on container resize so overlays stay aligned through layout changes.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const observer = new ResizeObserver(() => draw());
    observer.observe(container);
    return () => observer.disconnect();
  }, [draw]);

  useEffect(() => {
    const video = videoRef.current;
    if (video) video.playbackRate = playbackRate;
  }, [playbackRate, videoRef]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || !videoUrl) return;
    if (isPlaying && video.paused) {
      video.play().catch(() => onPlayingChange(false));
    } else if (!isPlaying && !video.paused) {
      video.pause();
    }
  }, [isPlaying, videoUrl, onPlayingChange, videoRef]);

  useEffect(() => {
    setVideoError(null);
    setIsLoading(Boolean(videoUrl));
  }, [videoUrl]);

  return (
    <div
      ref={containerRef}
      className="relative min-h-0 w-full flex-1 overflow-hidden rounded-lg border border-edge bg-black"
      role="region"
      aria-label="Camera feed with perception overlays"
    >
      {videoUrl ? (
        <video
          ref={videoRef}
          src={videoUrl}
          className="h-full w-full object-contain"
          playsInline
          muted
          loop={false}
          preload="auto"
          onLoadedData={() => setIsLoading(false)}
          onError={() =>
            setVideoError(
              'Could not load the video. The backend may be unreachable, or the codec is unsupported by this browser.',
            )
          }
          onPlay={() => onPlayingChange(true)}
          onPause={() => onPlayingChange(false)}
          onEnded={() => onPlayingChange(false)}
          onSeeked={draw}
          onLoadedMetadata={(e) => onTimeUpdate(0, e.currentTarget.duration || 0)}
        />
      ) : (
        <div className="flex h-full w-full items-center justify-center">
          <div className="max-w-sm px-6 text-center">
            <div className="mb-3 text-2xl text-muted" aria-hidden="true">
              ▣
            </div>
            <p className="text-sm font-medium text-bright">No source selected</p>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">
              Choose a sample clip or upload a video to begin. Inference runs on the
              backend and streams here over WebSocket.
            </p>
          </div>
        </div>
      )}

      <canvas
        ref={canvasRef}
        className="pointer-events-none absolute inset-0"
        aria-hidden="true"
      />

      {isLoading && !videoError && (
        <div className="absolute inset-0 flex items-center justify-center bg-ink-900/60">
          <div className="flex items-center gap-2.5 text-xs text-muted">
            <span className="h-2 w-2 animate-pulse rounded-full bg-accent" />
            Loading video…
          </div>
        </div>
      )}

      {videoError && (
        <div
          className="absolute inset-0 flex items-center justify-center bg-ink-900/85 p-6"
          role="alert"
        >
          <div className="max-w-md text-center">
            <p className="text-sm font-medium text-risk-high">Playback failed</p>
            <p className="mt-1.5 text-xs leading-relaxed text-muted">{videoError}</p>
          </div>
        </div>
      )}
    </div>
  );
}
