"""Unit tests for upload and path-handling safety.

These are the tests most worth reading: each case corresponds to a real attack
shape, not a hypothetical.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from app.security import (
    UnsafeUploadError,
    enforce_size,
    parse_source_identifier,
    resolve_within,
    sanitize_filename,
    sniff_content_kind,
    unique_filename,
    validate_extension,
)


class TestSanitizeFilename:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("video.mp4", "video.mp4"),
            ("My Clip (1).mp4", "My_Clip_1_.mp4"),
            ("../../etc/passwd", "passwd"),
            ("..\\..\\windows\\system32", "system32"),
            ("/absolute/path/file.mp4", "file.mp4"),
            ("....//....//evil.mp4", "evil.mp4"),
            # A NUL becomes an underscore rather than vanishing, so two distinct
            # uploads cannot collapse onto the same stored name.
            ("nul\x00byte.mp4", "nul_byte.mp4"),
        ],
    )
    def test_strips_directory_components_and_unsafe_characters(self, raw, expected):
        assert sanitize_filename(raw) == expected

    def test_normalises_unicode_lookalikes(self):
        # A fullwidth solidus must not survive as a path separator.
        result = sanitize_filename("a／b.mp4")  # noqa: RUF001
        assert "/" not in result

    def test_rejects_empty_input(self):
        for candidate in ("", "   ", "..", "."):
            with pytest.raises(UnsafeUploadError):
                sanitize_filename(candidate)

    def test_truncates_long_names_but_keeps_the_extension(self):
        result = sanitize_filename("a" * 400 + ".mp4", max_length=60)
        assert len(result) <= 60
        assert result.endswith(".mp4")

    def test_unique_filename_prefixes_a_random_id(self):
        upload_id, stored = unique_filename("clip.mp4")
        assert len(upload_id) == 16
        assert stored.startswith(upload_id)
        assert stored.endswith("clip.mp4")

    def test_unique_filenames_do_not_collide(self):
        ids = {unique_filename("same.mp4")[0] for _ in range(200)}
        assert len(ids) == 200


class TestValidateExtension:
    def test_accepts_allowlisted_extension(self):
        assert validate_extension("clip.MP4", {".mp4", ".avi"}) == ".mp4"

    def test_rejects_unknown_extension(self):
        with pytest.raises(UnsafeUploadError) as excinfo:
            validate_extension("payload.exe", {".mp4"})
        assert excinfo.value.code == "unsupported_media_type"

    def test_rejects_missing_extension(self):
        with pytest.raises(UnsafeUploadError, match="no extension"):
            validate_extension("noextension", {".mp4"})

    def test_double_extension_uses_the_last_one(self):
        with pytest.raises(UnsafeUploadError):
            validate_extension("clip.mp4.exe", {".mp4"})


class TestSniffContentKind:
    def test_identifies_png(self):
        assert sniff_content_kind(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16) == "image"

    def test_identifies_jpeg(self):
        assert sniff_content_kind(b"\xff\xd8\xff\xe0" + b"\x00" * 16) == "image"

    def test_identifies_mp4(self):
        assert sniff_content_kind(b"\x00\x00\x00\x20ftypisom" + b"\x00" * 8) == "video"

    def test_disambiguates_riff_containers(self):
        assert sniff_content_kind(b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 8) == "image"
        assert sniff_content_kind(b"RIFF\x00\x00\x00\x00AVI " + b"\x00" * 8) == "video"

    def test_unknown_payload_returns_none(self):
        assert sniff_content_kind(b"not a real file header at all") is None

    def test_short_payload_returns_none(self):
        assert sniff_content_kind(b"abc") is None


class TestEnforceSize:
    def test_allows_within_limit(self):
        enforce_size(1000, 2000)

    def test_rejects_over_limit(self):
        with pytest.raises(UnsafeUploadError) as excinfo:
            enforce_size(3000, 2000)
        assert excinfo.value.code == "payload_too_large"


class TestResolveWithin:
    def test_allows_a_path_inside_the_root(self, tmp_path: Path):
        (tmp_path / "clip.mp4").write_bytes(b"x")
        assert resolve_within(tmp_path, "clip.mp4").parent == tmp_path.resolve()

    def test_allows_nested_paths(self, tmp_path: Path):
        nested = tmp_path / "a" / "b"
        nested.mkdir(parents=True)
        assert resolve_within(tmp_path, "a", "b").exists()

    def test_blocks_parent_traversal(self, tmp_path: Path):
        with pytest.raises(UnsafeUploadError) as excinfo:
            resolve_within(tmp_path, "..", "..", "etc", "passwd")
        assert excinfo.value.code == "path_traversal"

    def test_blocks_symlink_escape(self, tmp_path: Path):
        """A symlink inside the root that points outside it must be refused."""
        outside = tmp_path.parent / "outside_target"
        outside.mkdir(exist_ok=True)
        (outside / "secret.txt").write_text("secret")

        root = tmp_path / "root"
        root.mkdir()
        link = root / "escape"
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks unavailable on this platform")

        with pytest.raises(UnsafeUploadError, match="escapes"):
            resolve_within(root, "escape", "secret.txt")


class TestParseSourceIdentifier:
    def test_bare_string_defaults_to_sample(self):
        assert parse_source_identifier("clip.mp4") == ("sample", "clip.mp4")

    @pytest.mark.parametrize("scheme", ["sample", "upload", "dataset"])
    def test_accepts_known_schemes(self, scheme):
        assert parse_source_identifier(f"{scheme}:file.mp4") == (scheme, "file.mp4")

    def test_rejects_unknown_scheme(self):
        with pytest.raises(UnsafeUploadError, match="unsupported source scheme"):
            parse_source_identifier("file:/etc/passwd")

    def test_rejects_traversal_in_the_path(self):
        with pytest.raises(UnsafeUploadError) as excinfo:
            parse_source_identifier("sample:../../etc/passwd")
        assert excinfo.value.code == "path_traversal"

    def test_rejects_absolute_path(self):
        with pytest.raises(UnsafeUploadError, match="must be relative"):
            parse_source_identifier("sample:/etc/passwd")

    def test_rejects_empty_input(self):
        with pytest.raises(UnsafeUploadError):
            parse_source_identifier("")
        with pytest.raises(UnsafeUploadError, match="empty path"):
            parse_source_identifier("sample:")

    def test_allows_nested_relative_dataset_paths(self):
        assert parse_source_identifier("dataset:kitti/training/img.png") == (
            "dataset",
            "kitti/training/img.png",
        )
