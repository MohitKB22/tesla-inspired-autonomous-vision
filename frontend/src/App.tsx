/**
 * Dashboard shell.
 *
 * Layout follows the specification: the camera feed is visually dominant, the
 * right rail carries object/lane/risk state, the metrics strip sits directly
 * under the feed, and the event timeline runs across the bottom.
 *
 * State ownership:
 * - `App` owns the job, the source, and playback state.
 * - `useInferenceStream` owns the WebSocket and the event buffer.
 * - `CameraFeed` owns the render loop and reports which buffered event it is
 *   currently displaying, so the panels describe the frame on screen rather
 *   than whichever event happened to arrive last.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import { ApiError, api } from './api/client';
import { useInferenceStream } from './api/useInferenceStream';
import { CameraFeed } from './components/CameraFeed';
import { OverlayToggles, SourceSelector, Transport } from './components/Controls';
import { EventTimeline } from './components/EventTimeline';
import { Header } from './components/Header';
import { LanePanel } from './components/LanePanel';
import { MetricsStrip } from './components/MetricsStrip';
import { ObjectsPanel } from './components/ObjectsPanel';
import { RiskPanel } from './components/RiskPanel';
import type {
  FrameEvent,
  Job,
  ModelsResponse,
  OverlayFlags,
  ReadinessResponse,
} from './types';

const DEFAULT_FLAGS: OverlayFlags = {
  boxes: true,
  lanes: true,
  trackIds: true,
  distance: true,
  trajectory: false,
  confidence: false,
  signs: true,
};

/** Fallback frame period for stepping when the source fps is unknown. */
const FALLBACK_FPS = 25;

export default function App() {
  const [readiness, setReadiness] = useState<ReadinessResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [samples, setSamples] = useState<string[]>([]);
  const [maxUploadMb, setMaxUploadMb] = useState(200);

  const [job, setJob] = useState<Job | null>(null);
  const [selectedSample, setSelectedSample] = useState<string | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [sourceFps, setSourceFps] = useState(FALLBACK_FPS);

  const [flags, setFlags] = useState<OverlayFlags>(DEFAULT_FLAGS);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackRate, setPlaybackRate] = useState(1);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [displayed, setDisplayed] = useState<FrameEvent | null>(null);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement>(null);
  const stream = useInferenceStream(job?.job_id ?? null);

  // --- initial load -------------------------------------------------------

  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const [readyResult, modelsResult, datasetsResult, configResult] = await Promise.all([
          api.ready(),
          api.models(),
          api.datasets(),
          api.config(),
        ]);
        if (cancelled) return;

        setReadiness(readyResult);
        setModels(modelsResult);
        setSamples(datasetsResult.samples);

        const limits = (configResult as { limits?: { max_upload_mb?: number } }).limits;
        if (limits?.max_upload_mb) setMaxUploadMb(limits.max_upload_mb);

        if (datasetsResult.samples.length > 0 && !cancelled) {
          setSelectedSample(datasetsResult.samples[0]!);
        }
      } catch (cause) {
        if (!cancelled) {
          setError(
            cause instanceof ApiError
              ? `${cause.message}${cause.requestId ? ` (request ${cause.requestId})` : ''}`
              : 'Failed to reach the backend.',
          );
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, []);

  // Poll readiness while a job runs so a mid-run degradation becomes visible.
  useEffect(() => {
    if (!job || job.status !== 'running') return;
    const handle = window.setInterval(() => {
      api.ready().then(setReadiness).catch(() => undefined);
    }, 5000);
    return () => window.clearInterval(handle);
  }, [job]);

  // --- job control --------------------------------------------------------

  const startSample = useCallback(async (sample: string) => {
    setBusy(true);
    setError(null);
    setDisplayed(null);
    try {
      const created = await api.startJob(`sample:${sample}`);
      setJob(created);
      setSelectedSample(sample);
      setVideoUrl(api.mediaUrl('sample', sample));
      setSourceFps(created.source.fps ?? FALLBACK_FPS);
      setCurrentTime(0);
      // Autoplay so the dashboard is live immediately. Browsers allow this
      // because the video element is muted.
      setIsPlaying(true);
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'Could not start the job.');
    } finally {
      setBusy(false);
    }
  }, []);

  const uploadVideo = useCallback(async (file: File) => {
    setBusy(true);
    setError(null);
    setDisplayed(null);
    try {
      const upload = await api.uploadVideo(file);
      if (!upload.job_id) throw new Error('Upload succeeded but no job was created.');
      const created = await api.getJob(upload.job_id);
      setJob(created);
      setSelectedSample(null);
      setVideoUrl(api.mediaUrl('upload', upload.filename));
      setSourceFps(created.source.fps ?? FALLBACK_FPS);
      setCurrentTime(0);
      setIsPlaying(true);
    } catch (cause) {
      setError(cause instanceof ApiError ? cause.message : 'Upload failed.');
    } finally {
      setBusy(false);
    }
  }, []);

  const stopJob = useCallback(async () => {
    if (!job) return;
    stream.stop();
    try {
      const stopped = await api.stopJob(job.job_id);
      setJob(stopped);
    } catch {
      /* the socket-level stop already took effect */
    }
  }, [job, stream]);

  // Refresh the job record once the stream reports completion, so the summary
  // shown in the UI is the server's final one rather than a partial.
  useEffect(() => {
    if (!stream.finished || !job) return;
    api.getJob(job.job_id).then(setJob).catch(() => undefined);
  }, [stream.finished, job?.job_id]); // eslint-disable-line react-hooks/exhaustive-deps

  // --- playback -----------------------------------------------------------

  const seek = useCallback((time: number) => {
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = Math.max(0, Math.min(time, video.duration || time));
    setCurrentTime(video.currentTime);
  }, []);

  const step = useCallback(
    (direction: 1 | -1) => {
      const video = videoRef.current;
      if (!video) return;
      video.pause();
      setIsPlaying(false);
      // Step by the source's real frame period, not an assumed 1/30 s.
      const period = 1 / (sourceFps || FALLBACK_FPS);
      seek(video.currentTime + direction * period);
    },
    [seek, sourceFps],
  );

  const handleTimeUpdate = useCallback((time: number, total: number) => {
    setCurrentTime(time);
    if (total > 0) setDuration(total);
  }, []);

  // Keyboard transport. Ignored while typing in a form control.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)) return;

      switch (event.key) {
        case ' ':
          event.preventDefault();
          setIsPlaying((p) => !p);
          break;
        case 'ArrowRight':
          event.preventDefault();
          step(1);
          break;
        case 'ArrowLeft':
          event.preventDefault();
          step(-1);
          break;
        default:
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [step]);

  const jobRunning = job?.status === 'running';
  const panelEvent = displayed ?? stream.latest;

  return (
    <div className="flex h-full flex-col bg-ink-900">
      <Header
        readiness={readiness}
        models={models}
        connection={stream.connection}
        demo={Boolean(stream.latest?.demo)}
      />

      {(error || stream.error) && (
        <div className="border-b border-risk-high/30 bg-risk-high/10 px-4 py-2" role="alert">
          <p className="text-xs text-risk-high">{error ?? stream.error}</p>
        </div>
      )}

      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[1fr_300px]">
        {/* Camera feed column - visually dominant by design. */}
        <div className="flex min-h-0 flex-col p-3">
          <CameraFeed
            videoUrl={videoUrl}
            buffer={stream.buffer}
            liveEvent={stream.latest}
            flags={flags}
            playbackRate={playbackRate}
            isPlaying={isPlaying}
            onTimeUpdate={handleTimeUpdate}
            onDisplayedEvent={setDisplayed}
            onPlayingChange={setIsPlaying}
            videoRef={videoRef}
          />

          <Transport
            isPlaying={isPlaying}
            onPlayPause={() => setIsPlaying((p) => !p)}
            onStep={step}
            onSeek={seek}
            onStop={stopJob}
            playbackRate={playbackRate}
            onRateChange={setPlaybackRate}
            currentTime={currentTime}
            duration={duration}
            disabled={!videoUrl}
            jobRunning={jobRunning}
          />

          <MetricsStrip
            live={stream.latest}
            displayed={displayed}
            droppedEvents={stream.droppedEvents}
          />
        </div>

        {/* Right rail. */}
        <aside
          className="flex min-h-0 flex-col overflow-y-auto border-l border-edge bg-ink-850"
          aria-label="Perception state"
        >
          <SourceSelector
            samples={samples}
            selected={selectedSample}
            onSelect={startSample}
            onUpload={uploadVideo}
            busy={busy}
            maxUploadMb={maxUploadMb}
          />
          <ObjectsPanel tracks={panelEvent?.tracks ?? []} />
          <LanePanel lanes={panelEvent?.lanes ?? null} />
          <RiskPanel
            risk={panelEvent?.risk ?? null}
            events={panelEvent?.risk_events ?? []}
          />
          <OverlayToggles flags={flags} onChange={setFlags} />

          {job && (
            <section className="border-t border-edge p-3" aria-labelledby="job-heading">
              <h2
                id="job-heading"
                className="mb-2 text-2xs font-semibold uppercase tracking-widest text-muted"
              >
                Job
              </h2>
              <dl className="space-y-1">
                <div className="flex justify-between gap-2">
                  <dt className="text-2xs text-muted">Status</dt>
                  <dd className="font-mono text-2xs text-bright">{job.status}</dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-2xs text-muted">Frames</dt>
                  <dd className="font-mono text-2xs text-bright">
                    {job.summary.frames_processed}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-2xs text-muted">Mean FPS</dt>
                  <dd className="font-mono text-2xs text-bright">
                    {job.summary.mean_fps.toFixed(1)}
                  </dd>
                </div>
                <div className="flex justify-between gap-2">
                  <dt className="text-2xs text-muted">Unique tracks</dt>
                  <dd className="font-mono text-2xs text-bright">
                    {job.summary.unique_tracks}
                  </dd>
                </div>
              </dl>
              {job.error && (
                <p className="mt-2 text-2xs text-risk-high" role="alert">
                  {job.error}
                </p>
              )}
            </section>
          )}
        </aside>
      </main>

      <EventTimeline buffer={stream.buffer} currentTime={currentTime} onSeek={seek} />
    </div>
  );
}
