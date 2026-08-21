#!/usr/bin/env python3
"""Download model weights from an explicit allowlist.

Security posture, deliberately conservative:

* **Allowlist only.** URLs are hard-coded in :data:`MODELS`. There is no way to
  pass an arbitrary URL, so this script cannot be turned into a downloader for
  something else.
* **HTTPS enforced** and the host is checked against a set of known model hosts.
* **Checksums verified** where recorded; a mismatch deletes the file.
* **Nothing is executed.** Weights are written to disk and never imported,
  unpickled or run by this script.
* **Size capped** so a redirect to something enormous cannot fill the disk.

Usage::

    python scripts/download_models.py --all
    python scripts/download_models.py --detector yolov8n
    python scripts/download_models.py --list
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Hosts permitted to serve weights.
ALLOWED_HOSTS = frozenset({
    "github.com",
    "objects.githubusercontent.com",
    "raw.githubusercontent.com",
    "huggingface.co",
    "cdn-lfs.huggingface.co",
})

#: Refuse anything larger than this - a guard against redirects to junk.
MAX_DOWNLOAD_BYTES = 600 * 1024 * 1024


@dataclass(frozen=True)
class ModelSpec:
    """One downloadable artefact."""

    key: str
    stage: str
    filename: str
    url: str
    description: str
    license: str
    #: SHA-256 when known. ``None`` means the file is verified by size only,
    #: and the script says so rather than implying it checked.
    sha256: str | None = None
    approx_mb: float = 0.0


MODELS: dict[str, ModelSpec] = {
    "yolov8n": ModelSpec(
        key="yolov8n",
        stage="detection",
        filename="yolov8n.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt",
        description="YOLOv8 nano - fastest, lowest accuracy. Good CPU default.",
        license="AGPL-3.0 (Ultralytics)",
        approx_mb=6.2,
    ),
    "yolov8s": ModelSpec(
        key="yolov8s",
        stage="detection",
        filename="yolov8s.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8s.pt",
        description="YOLOv8 small - balanced. Recommended with a GPU.",
        license="AGPL-3.0 (Ultralytics)",
        approx_mb=22.5,
    ),
    "yolov8m": ModelSpec(
        key="yolov8m",
        stage="detection",
        filename="yolov8m.pt",
        url="https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8m.pt",
        description="YOLOv8 medium - higher accuracy, noticeably slower on CPU.",
        license="AGPL-3.0 (Ultralytics)",
        approx_mb=52.0,
    ),
}

#: Depth weights are not auto-downloadable: MiDaS is distributed as a torch.hub
#: checkpoint that must be exported to TorchScript first. Pretending otherwise
#: would produce a confusing failure at load time, so the script explains the
#: real procedure instead.
DEPTH_INSTRUCTIONS = """\
Depth weights (MiDaS) require a manual export step.

The platform loads a TorchScript module, but MiDaS ships as a torch.hub
checkpoint. Export it once with:

    python - <<'PY'
    import torch
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    model.eval()
    example = torch.zeros(1, 3, 256, 256)
    torch.jit.trace(model, example).save("models/midas_small.pt")
    PY

License: MIT (Intel ISL MiDaS). Requires the `ml` extras installed.

Without it the platform uses the geometric depth backend, which is the default
on CPU anyway - see docs/model-selection.md.
"""


def validate_url(url: str) -> None:
    """Reject anything not HTTPS on an allowlisted host."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise ValueError(f"refusing non-HTTPS URL: {url}")
    if parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError(
            f"host '{parsed.hostname}' is not in the allowlist {sorted(ALLOWED_HOSTS)}"
        )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(spec: ModelSpec, destination: Path, *, force: bool = False) -> bool:
    """Fetch one artefact. Returns True on success."""
    target = destination / spec.filename

    if target.exists() and not force:
        if spec.sha256:
            actual = sha256_file(target)
            if actual == spec.sha256:
                print(f"  [ok]   {spec.filename} already present, checksum verified")
                return True
            print(f"  [warn] {spec.filename} checksum mismatch, re-downloading")
        else:
            print(f"  [ok]   {spec.filename} already present (no checksum on record)")
            return True

    try:
        validate_url(spec.url)
    except ValueError as exc:
        print(f"  [fail] {spec.filename}: {exc}", file=sys.stderr)
        return False

    destination.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".part")
    print(f"  [get]  {spec.filename} (~{spec.approx_mb:.0f} MB) from {spec.url}")

    try:
        request = urllib.request.Request(
            spec.url, headers={"User-Agent": "autonomous-vision-platform/1.0"}
        )
        # Only https:// URLs from the allowlist reach here (validate_url above).
        with urllib.request.urlopen(request, timeout=60) as response:
            declared = int(response.headers.get("Content-Length") or 0)
            if declared > MAX_DOWNLOAD_BYTES:
                raise ValueError(
                    f"declared size {declared / 1e6:.0f} MB exceeds the "
                    f"{MAX_DOWNLOAD_BYTES / 1e6:.0f} MB cap"
                )

            written = 0
            with temporary.open("wb") as handle:
                while chunk := response.read(1024 * 256):
                    written += len(chunk)
                    if written > MAX_DOWNLOAD_BYTES:
                        raise ValueError("download exceeded the size cap mid-stream")
                    handle.write(chunk)
                    if declared:
                        percent = 100 * written / declared
                        print(f"\r         {percent:5.1f}%", end="", flush=True)
            if declared:
                print()

    except (urllib.error.URLError, ValueError, OSError) as exc:
        temporary.unlink(missing_ok=True)
        print(f"  [fail] {spec.filename}: {exc}", file=sys.stderr)
        return False

    if spec.sha256:
        actual = sha256_file(temporary)
        if actual != spec.sha256:
            temporary.unlink(missing_ok=True)
            print(
                f"  [fail] {spec.filename}: checksum mismatch "
                f"(expected {spec.sha256[:16]}…, got {actual[:16]}…)",
                file=sys.stderr,
            )
            return False
        print("  [ok]   checksum verified")
    else:
        print("  [note] no checksum on record for this artefact; size checked only")

    shutil.move(str(temporary), str(target))
    print(f"  [done] {target}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--all", action="store_true", help="download the recommended set")
    parser.add_argument("--detector", choices=sorted(MODELS), help="download one detector")
    parser.add_argument("--depth", help="show depth-model setup instructions")
    parser.add_argument("--list", action="store_true", help="list available artefacts")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="destination directory (default: $AVP_MODEL_DIR or ./models)",
    )
    args = parser.parse_args()

    if args.list:
        print("Available model artefacts:\n")
        for spec in MODELS.values():
            checksum = "sha256 on record" if spec.sha256 else "no checksum on record"
            print(f"  {spec.key:<10} {spec.stage:<10} ~{spec.approx_mb:>5.0f} MB  {checksum}")
            print(f"             {spec.description}")
            print(f"             License: {spec.license}\n")
        print(DEPTH_INSTRUCTIONS)
        return 0

    if args.depth:
        print(DEPTH_INSTRUCTIONS)
        return 0

    destination = args.output or Path(os.environ.get("AVP_MODEL_DIR", REPO_ROOT / "models"))
    destination = destination if destination.is_absolute() else (REPO_ROOT / destination)

    selected: list[ModelSpec] = []
    if args.detector:
        selected.append(MODELS[args.detector])
    elif args.all:
        selected.append(MODELS["yolov8n"])
    else:
        parser.print_help()
        print("\nNothing selected. Use --all, --detector <name>, or --list.")
        return 1

    print(f"Downloading {len(selected)} artefact(s) to {destination}\n")
    failures = sum(0 if download(spec, destination, force=args.force) else 1 for spec in selected)

    print()
    if failures:
        print(f"{failures} download(s) failed.", file=sys.stderr)
        return 1

    print("All downloads complete.")
    print(
        "\nNote: YOLOv8 weights are AGPL-3.0 licensed by Ultralytics. Review the "
        "license before using them in a distributed product."
    )
    print(f"\nSet AVP_INFERENCE_MODE=real and AVP_MODEL_DIR={destination} to use them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
