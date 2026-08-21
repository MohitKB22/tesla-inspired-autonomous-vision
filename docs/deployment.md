# Deployment

> Research / Simulation Only — Not for Real-World Driving.
>
> This platform is a research tool. Do not deploy it into any path where a
> person's safety depends on its output.

## Docker Compose (recommended)

```bash
cp .env.example .env
docker compose up -d          # frontend :5173, backend :8000
docker compose logs -f
docker compose down -v
```

The frontend container runs nginx, which serves the built SPA and reverse-proxies
`/api`, `/ws`, `/health`, `/ready` and `/metrics` to the backend. The browser
therefore sees a single origin and CORS never enters the picture.

### GPU

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Requires the NVIDIA driver and Container Toolkit. The override sets
`AVP_STRICT_MODELS=true` on purpose: if you asked for a GPU run, a silent CPU
fallback would invalidate any benchmark you take from it.

## Container design

Both images:

- run as a **non-root** user (uid 10001), enforced by a CI check
- declare a `HEALTHCHECK`
- set `no-new-privileges`
- carry a memory limit
- build in two stages, so no compiler toolchain reaches the runtime image

The backend generates its synthetic sample at build time, so a fresh container is
usable immediately with no network access and no third-party data.

### Why one uvicorn worker

The job manager keeps in-process state — jobs, subscribers, the shared pipeline.
Multiple workers would each see only their own jobs, so a `GET /api/results/{id}`
would randomly 404 depending on which worker answered.

To scale beyond one process you need a shared job store (Redis) and a pub/sub
fan-out for the WebSocket. That is a real change, not a configuration flag. Until
then, scale by adding replicas that each own their jobs behind a sticky-session
load balancer.

## Volumes

| Mount | Purpose | Notes |
| --- | --- | --- |
| `uploads:/data/uploads` | user uploads | not auto-pruned; see below |
| `models:/data/models` | downloaded weights | populate with `make models` |
| `${AVP_DATASET_ROOT}:/data/datasets:ro` | your dataset copies | read-only by design |

**Uploads are never deleted automatically.** If you accept uploads from others,
add a retention job:

```bash
find /data/uploads -type f -mtime +7 -delete
```

## Configuration

Everything is `AVP_*` environment variables; see `.env.example`. The ones that
matter most in a deployment:

| Variable | Why |
| --- | --- |
| `AVP_INFERENCE_MODE` | `classical` (no weights) / `real` / `demo` |
| `AVP_STRICT_MODELS` | `true` to fail loudly instead of degrading |
| `AVP_MAX_UPLOAD_MB` | also enforce at the proxy |
| `AVP_MAX_CONCURRENT_JOBS` | each job holds a worker thread and a pipeline |
| `AVP_CORS_ORIGINS` | only needed for direct browser→backend access |
| `AVP_CAMERA_FOCAL_PX` | unset ⇒ every distance is non-metric |
| `AVP_LOG_FORMAT` | `json` in production |

## Observability

**Logs** are JSON on stdout with a `request_id` on every line, and a `job_id`
inside job and WebSocket context. Clients receive the same id in the
`X-Request-ID` header, so a user-reported problem is one grep away.

**Metrics** at `/metrics` in Prometheus text format:

```
avp_uptime_seconds
avp_requests_total{route,method,status}
avp_request_errors_total{route}
avp_request_duration_ms_bucket{le}
avp_inference_latency_ms_bucket{le}
avp_active_jobs
avp_stages_ready
avp_websocket_connections_total
avp_pipeline_stage_errors
```

Metrics are process-local. Scrape each replica.

**Probes**

| Probe | Endpoint | Behaviour |
| --- | --- | --- |
| liveness | `/health` | 200 while the process runs |
| readiness | `/ready` | **503** when a stage is unavailable |

`/ready` returning `degraded` is still 200 — the service works, but a backend was
substituted. Alert on it; do not fail the pod for it.

Kubernetes example:

```yaml
livenessProbe:
  httpGet: { path: /health, port: 8000 }
  initialDelaySeconds: 20
readinessProbe:
  httpGet: { path: /ready, port: 8000 }
  initialDelaySeconds: 25
  periodSeconds: 15
```

## Reverse proxy

If you terminate TLS in front of the stack, the WebSocket needs upgrade headers
and a generous read timeout — a long clip streams for minutes, and the default
60 s will cut it off:

```nginx
location /ws/ {
    proxy_pass http://backend:8000;
    proxy_http_version 1.1;
    proxy_set_header Upgrade $http_upgrade;
    proxy_set_header Connection "upgrade";
    proxy_read_timeout 3600s;
    proxy_buffering off;
}
```

The client sends a ping every 20 s, which keeps most intermediaries from closing
an idle connection.

## Security checklist

- [ ] `.env` is not committed (CI enforces this)
- [ ] `AVP_CORS_ORIGINS` lists only origins you control
- [ ] Upload size limited at both the proxy and the app
- [ ] Uploads on a volume with a size cap and a retention job
- [ ] Containers running as non-root (CI enforces this)
- [ ] `AVP_LOG_FORMAT=json`, shipped somewhere durable
- [ ] Dataset mounts read-only
- [ ] TLS terminated in front
- [ ] Authentication added if the deployment is not private — **the platform
      ships none**, by design, since it has no notion of users

## What this platform does not include

No authentication, no authorisation, no rate limiting beyond
`AVP_MAX_CONCURRENT_JOBS`, no multi-tenancy, no audit log, no persistent job
store. It is a research tool. If you need those, put it behind something that
provides them.

## Sizing

Measured on the bundled sample at 640×384, classical, one CPU core:

| Metric | Value |
| --- | --- |
| Throughput | ~56 FPS (2.26× realtime) |
| p50 latency | 17.5 ms |
| p95 latency | 19.0 ms |
| Peak RSS | ~119 MB |

Each concurrent job adds roughly one core's worth of load and ~120 MB. `real`
mode with YOLO adds ~500 MB and cuts CPU throughput by 3–4×.

Reproduce with `python scripts/benchmark.py --frames 200 --out reports/`.
