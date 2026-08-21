# Testing

> Research / Simulation Only — Not for Real-World Driving.

## Running the suites

```bash
make test              # unit + integration
make test-unit
make test-integration
make e2e               # needs a running stack
pytest tests/unit/test_risk.py -v
pytest --cov=ml --cov=inference --cov-report=term
```

## Layout

| Suite | Count | Runtime | Needs |
| --- | --- | --- | --- |
| `tests/unit` | 256 | ~15 s | nothing |
| `tests/integration` | 81 | ~40 s | sample media (auto-generated) |
| `tests/e2e` | 13 | ~30 s | running backend; Playwright for browser tests |

## What the unit tests actually pin down

Most of them assert ordinary behaviour. A handful encode the platform's honesty
invariants, and those are the ones worth protecting:

**`test_risk.py`** — the specification's rules as executable assertions:

- `test_proximity_alone_never_produces_high`
- `test_high_requires_temporal_evidence`
- `test_poor_quality_downgrades_to_unknown`
- `test_every_assessment_carries_a_reason`
- `test_none_when_receding` / `test_none_when_velocity_unknown` (TTC validity)

**`test_lanes.py`** — `test_degrades_rather_than_guessing_on_noise`. This one
caught a real defect: on pure random noise the detector confidently fitted lane
geometry. The density and residual gates in `ml/lanes/detector.py` exist because
of it.

**`test_depth.py`** — `test_uncalibrated_output_is_flagged_non_metric`,
`test_unknown_class_yields_none_not_zero`, `test_quality_is_capped_when_uncalibrated`.

**`test_tracking.py`** — `test_attach_depth_rejects_implausible_speeds`. A depth
artefact must not manufacture a 200 km/h closing rate and, through it, a false
HIGH risk.

**`test_security.py`** — every case is a real attack shape: traversal, Unicode
lookalike separators, symlink escape, content/extension mismatch, NUL bytes in
filenames.

**`test_config_and_detection.py`** —
`test_none_values_do_not_erase_base_values` (an unset env var must not blank a
YAML setting) and `test_real_mode_degrades_when_weights_are_missing`.

## Integration tests

`tests/integration/conftest.py` makes three decisions worth knowing:

1. **Demo mode is forced.** These suites assert the *contract* — status codes,
   payload shape, streaming order, error handling — not detector accuracy.
   Running full classical CV for every frame of 81 tests made the suite minutes
   long and its runtime dependent on the host CPU. The classical path is
   exercised directly in `test_pipeline.py`.
2. **One session-scoped client.** `app` is a module-level singleton, so a
   per-module client would share state anyway while re-running startup.
3. **Jobs are stopped after every test.** A leaked running job steals a
   concurrency slot and makes the next test fail with 429. The autouse fixture
   keeps them order-independent.

Environment must be set before `app.main` is imported, because settings are
cached at import time.

### Edge cases covered

Every case the specification lists: empty video, corrupted video, unsupported
format, zero detections, low-light frame, missing model, GPU unavailable, dropped
frames, malformed JSON, oversized uploads, concurrent requests, path traversal,
content/extension mismatch, unknown job, late WebSocket subscriber.

## E2E tests

Two tiers, both skipped cleanly when their prerequisites are absent:

- **API-level** needs only a backend. Drives a real job through HTTP and
  WebSocket against a live server.
- **Browser-level** additionally needs the frontend and Playwright browsers.
  Checks that the dashboard renders, the disclaimer is visible, overlay toggles
  work, the layout survives three viewport sizes, and **no uncaught JavaScript
  errors occur**.

```bash
make dev                        # terminal 1
pip install -e ".[e2e]" && playwright install chromium
make e2e                        # terminal 2
```

One E2E test is a safety assertion rather than a functional one:
`test_no_vehicle_control_endpoints_exist` scans the OpenAPI surface for
`steer`, `throttle`, `brake`, `actuat`, `drive`, `control`. It fails the build if
any appear.

## Frontend tests

```bash
cd apps/frontend
npm run lint        # eslint, zero warnings tolerated
npm run typecheck   # tsc --noEmit, strict mode
npm run build
```

TypeScript runs with `strict`, `noUnusedLocals`, `noUnusedParameters` and
`noUncheckedIndexedAccess`. The last one is the reason for the `!` assertions in
buffer indexing — they are load-bearing, not noise.

## CI

`.github/workflows/ci.yml` runs lint, typecheck, unit and integration tests on
Python 3.10/3.11/3.12, the frontend build, a live-backend smoke test that runs a
real inference job and asserts every risk state has a reason, a Docker build with
a non-root check, and a full Compose stack test.

`.github/workflows/security.yml` adds dependency audits, a secret scan, CodeQL,
and the **safety invariants** job — which fails the build if vehicle-control
identifiers appear anywhere, if the disclaimer goes missing from any of four
required files, or if a hardcoded machine path is committed.

Everything runs on free GitHub-hosted runners with no GPU and no dataset
downloads. If CI needed either, nobody could reproduce it from a fork.

## Writing new tests

- Assert the honest behaviour, not just the happy path. "Returns `None` when it
  cannot know" is the more valuable assertion.
- Prefer real objects to mocks. The integration suite runs the actual pipeline
  because the wiring is what breaks.
- Seed every generator. `tests/conftest.py` provides a seeded `rng` fixture.
- When you fix a bug, add the test that would have caught it — every invariant
  test above exists because something went wrong first.

## Known environment quirk

Under a sandboxed or network filesystem, pytest's `tmp_path` cleanup can raise a
`RecursionError` while removing nested temporary directories. Work around it with
`--basetemp` on a local filesystem:

```bash
pytest --basetemp=/tmp/avp-pytest
```

This is a filesystem interaction, not a defect in the suite.
