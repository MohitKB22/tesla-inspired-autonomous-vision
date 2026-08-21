"""Upload and path-handling safety.

Everything a user can influence - filenames, extensions, sizes, source
identifiers - is validated here rather than at the call site, so there is exactly
one place to audit.

Threats addressed:

* **Path traversal** - ``../`` and absolute paths in filenames and source ids.
* **Symlink escape** - a resolved path that lands outside its allowed root.
* **Extension/content mismatch** - a ``.mp4`` that is actually something else.
* **Resource exhaustion** - streaming size enforcement, so an oversized upload is
  rejected mid-stream rather than after it has been buffered.

No user input is ever passed to a shell; the platform executes no subprocesses on
request paths.
"""

from __future__ import annotations

import re
import unicodedata
import uuid
from pathlib import Path

#: Filenames are reduced to this alphabet before touching the filesystem.
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
_MULTI_DOT = re.compile(r"\.{2,}")

#: Magic-number prefixes used to confirm an upload is really what it claims.
_MAGIC_SIGNATURES: tuple[tuple[bytes, int, str], ...] = (
    (b"\x89PNG\r\n\x1a\n", 0, "image"),
    (b"\xff\xd8\xff", 0, "image"),          # JPEG
    (b"GIF87a", 0, "image"),
    (b"GIF89a", 0, "image"),
    (b"BM", 0, "image"),                     # BMP
    (b"RIFF", 0, "riff"),                    # WEBP or AVI - disambiguated below
    (b"ftyp", 4, "video"),                   # MP4/MOV family
    (b"\x1a\x45\xdf\xa3", 0, "video"),      # Matroska / WebM
)


class UnsafeUploadError(ValueError):
    """Raised when an upload or path fails validation."""

    def __init__(self, message: str, code: str = "invalid_upload") -> None:
        super().__init__(message)
        self.code = code


def sanitize_filename(filename: str, *, max_length: int = 120) -> str:
    """Reduce a user-supplied filename to a safe basename.

    Strips directory components, normalises Unicode (so visually-identical
    lookalikes cannot smuggle separators), removes anything outside a strict
    allowlist, and collapses consecutive dots that could reconstruct ``..``.
    """
    if not filename or not filename.strip():
        raise UnsafeUploadError("filename is empty", "invalid_filename")

    # Take the basename under both POSIX and Windows separator conventions.
    candidate = filename.replace("\\", "/").split("/")[-1].strip()
    candidate = unicodedata.normalize("NFKD", candidate)
    candidate = candidate.encode("ascii", "ignore").decode("ascii")
    candidate = _SAFE_CHARS.sub("_", candidate)
    candidate = _MULTI_DOT.sub(".", candidate).strip("._")

    if not candidate or candidate in (".", ".."):
        raise UnsafeUploadError(
            f"filename '{filename}' contains no usable characters", "invalid_filename"
        )

    if len(candidate) > max_length:
        suffix = Path(candidate).suffix[:10]
        candidate = candidate[: max_length - len(suffix)] + suffix

    return candidate


def unique_filename(filename: str) -> tuple[str, str]:
    """Return ``(upload_id, stored_filename)`` for a sanitised upload.

    A random id prefix guarantees uniqueness and prevents one user's upload from
    overwriting another's by name collision.
    """
    safe = sanitize_filename(filename)
    upload_id = uuid.uuid4().hex[:16]
    return upload_id, f"{upload_id}_{safe}"


def validate_extension(
    filename: str,
    allowed: frozenset[str] | set[str],
    *,
    kind: str = "file",
) -> str:
    """Check the extension against an allowlist, returning the lowercase suffix."""
    suffix = Path(filename).suffix.lower()
    if not suffix:
        raise UnsafeUploadError(
            f"{kind} '{filename}' has no extension; allowed: {sorted(allowed)}",
            "unsupported_media_type",
        )
    if suffix not in allowed:
        raise UnsafeUploadError(
            f"unsupported {kind} extension '{suffix}'. Allowed: {sorted(allowed)}",
            "unsupported_media_type",
        )
    return suffix


def sniff_content_kind(header: bytes) -> str | None:
    """Identify a payload from its magic bytes.

    Returns ``"image"``, ``"video"`` or ``None`` when unrecognised. Used to catch
    a mismatch between a claimed extension and actual content; an unrecognised
    payload is reported rather than silently trusted.
    """
    if len(header) < 12:
        return None

    for signature, offset, kind in _MAGIC_SIGNATURES:
        if header[offset:offset + len(signature)] == signature:
            if kind != "riff":
                return kind
            # RIFF containers: WEBP is an image, AVI is a video.
            fourcc = header[8:12]
            if fourcc == b"WEBP":
                return "image"
            if fourcc == b"AVI ":
                return "video"
            return None
    return None


def enforce_size(total_bytes: int, max_bytes: int) -> None:
    """Raise when an upload exceeds the configured limit."""
    if total_bytes > max_bytes:
        raise UnsafeUploadError(
            f"upload is {total_bytes / 1e6:.1f} MB, which exceeds the "
            f"{max_bytes / 1e6:.0f} MB limit (AVP_MAX_UPLOAD_MB)",
            "payload_too_large",
        )


def resolve_within(root: Path, *parts: str) -> Path:
    """Join ``parts`` under ``root`` and verify the result stays inside it.

    Resolves symlinks before comparing, so a symlink inside ``root`` pointing
    outside it is rejected too.
    """
    root_resolved = root.resolve()
    candidate = root_resolved.joinpath(*parts).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise UnsafeUploadError(
            f"path escapes its allowed directory: {'/'.join(parts)}", "path_traversal"
        ) from None
    return candidate


def parse_source_identifier(source: str) -> tuple[str, str]:
    """Split a ``scheme:path`` source identifier and validate the scheme.

    Accepted schemes are ``sample``, ``upload`` and ``dataset``. A bare string is
    treated as ``sample:`` for convenience. The path component is *not* resolved
    here - callers must pass it through :func:`resolve_within`.
    """
    if not source or not source.strip():
        raise UnsafeUploadError("source identifier is empty", "invalid_source")

    source = source.strip()
    if ":" not in source:
        return "sample", source

    scheme, _, remainder = source.partition(":")
    scheme = scheme.lower().strip()
    remainder = remainder.strip()

    if scheme not in ("sample", "upload", "dataset"):
        raise UnsafeUploadError(
            f"unsupported source scheme '{scheme}'. Use sample:, upload: or dataset:",
            "invalid_source",
        )
    if not remainder:
        raise UnsafeUploadError(f"source '{source}' has an empty path", "invalid_source")
    if remainder.startswith("/") or ".." in remainder.split("/"):
        raise UnsafeUploadError(
            f"source path '{remainder}' must be relative and must not contain '..'",
            "path_traversal",
        )
    return scheme, remainder
