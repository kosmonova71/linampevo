"""Unit tests for cover art caching, folder scan, and path/URL validation."""

from __future__ import annotations

import base64
import os

import pytest

import linamp_app.coverart as coverart
from linamp_app.coverart import (
    CoverArt,
    _find_cover_in_folder,
    _tag_key_matches,
    _validate_file_path,
    _validate_url,
    extract_cover_art,
)

# 1x1 PNG
_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_PNG_BYTES = base64.b64decode(_PNG_B64)


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "cover_cache"
    monkeypatch.setattr(coverart, "COVER_CACHE_DIR", d, raising=False)
    return d


@pytest.fixture
def audio_file(tmp_path):
    f = tmp_path / "song.mp3"
    f.write_bytes(b"fake audio")
    return f


class TestCacheKey:
    def test_deterministic_and_path_dependent(self, audio_file):
        k1 = CoverArt.get_cache_key(str(audio_file))
        k2 = CoverArt.get_cache_key(str(audio_file))
        assert k1 == k2 and len(k1) == 16

    def test_changes_with_file_content(self, audio_file):
        before = CoverArt.get_cache_key(str(audio_file))
        audio_file.write_bytes(b"fake audio v2, longer")
        assert CoverArt.get_cache_key(str(audio_file)) != before

    def test_missing_file_returns_empty(self, tmp_path):
        assert CoverArt.get_cache_key(str(tmp_path / "nope.mp3")) == ""


class TestNormalizeFormat:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("jpg", "jpg"),
            ("JPEG", "jpg"),
            ("jpeg", "jpg"),
            ("png", "png"),
            ("PNG", "png"),
            ("webp", "webp"),
            ("bmp", "bmp"),
            ("gif", "gif"),
            ("tiff", "jpg"),  # unknown -> jpg fallback
            ("", "jpg"),
        ],
    )
    def test_formats(self, raw, expected):
        assert CoverArt.normalize_format(raw) == expected


class TestSaveAndLoadCache:
    def test_roundtrip(self, cache_dir, audio_file):
        art = CoverArt(bytes_data=_PNG_BYTES, format="png")
        cache_path = art.save_to_cache(str(audio_file))
        assert cache_path is not None
        assert os.path.exists(cache_path)

        loaded = CoverArt.load_from_cache(str(audio_file))
        assert loaded is not None
        assert loaded.source == "cache"
        assert loaded.bytes_data == _PNG_BYTES
        assert loaded.path == cache_path

    def test_get_cache_path_finds_saved_file(self, cache_dir, audio_file):
        art = CoverArt(bytes_data=_PNG_BYTES, format="jpg")
        art.save_to_cache(str(audio_file))
        found = CoverArt.get_cache_path(str(audio_file))
        assert found is not None and found.suffix == ".jpg"

    def test_save_rejects_empty_and_oversized(self, cache_dir, audio_file):
        assert CoverArt(bytes_data=b"", format="png").save_to_cache(
            str(audio_file)
        ) is None
        assert CoverArt(bytes_data=b"x" * (32 * 1024 * 1024 + 1)).save_to_cache(
            str(audio_file)
        ) is None

    def test_missing_file_no_cache(self, cache_dir, tmp_path):
        assert CoverArt.load_from_cache(str(tmp_path / "nope.mp3")) is None
        assert CoverArt(bytes_data=_PNG_BYTES).save_to_cache(
            str(tmp_path / "nope.mp3")
        ) is None


class TestFindCoverInFolder:
    def test_finds_cover_file(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        (tmp_path / "cover.png").write_bytes(_PNG_BYTES)
        art = _find_cover_in_folder(str(audio))
        assert art is not None
        assert art.source == "folder"
        assert art.format == "png"
        assert art.bytes_data == _PNG_BYTES

    def test_pattern_priority_cover_before_folder(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        (tmp_path / "cover.jpg").write_bytes(b"first")
        (tmp_path / "folder.png").write_bytes(b"second")
        art = _find_cover_in_folder(str(audio))
        assert art.path.endswith("cover.jpg")

    def test_no_cover_returns_none(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        assert _find_cover_in_folder(str(audio)) is None

    def test_oversized_cover_skipped(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        big = tmp_path / "cover.jpg"
        big.write_bytes(b"x" * (32 * 1024 * 1024 + 1))
        assert _find_cover_in_folder(str(audio)) is None


class TestExtractCoverArt:
    def test_missing_file_returns_none(self, tmp_path):
        art, path = extract_cover_art(str(tmp_path / "nope.mp3"))
        assert art is None and path is None

    def test_folder_cover_for_non_audio_file(self, cache_dir, tmp_path):
        # A plain file mutagen can't parse still picks up folder art.
        txt = tmp_path / "notes.txt"
        txt.write_bytes(b"not audio")
        (tmp_path / "cover.jpg").write_bytes(_PNG_BYTES)
        art, cache_path = extract_cover_art(str(txt))
        assert art is not None and art.source == "folder"
        assert cache_path is not None  # promoted into the cache

    def test_cached_result_preferred(self, cache_dir, audio_file):
        art = CoverArt(bytes_data=_PNG_BYTES, format="png")
        art.save_to_cache(str(audio_file))
        found, _path = extract_cover_art(str(audio_file))
        assert found is not None and found.source == "cache"


class TestValidation:
    @pytest.mark.parametrize(
        "url,expected",
        [
            ("https://example.com/x.png", True),
            ("http://example.com", True),
            ("ftp://example.com/x", False),
            ("file:///etc/passwd", False),
            ("notaurl", False),
            ("", False),
            (None, False),
        ],
    )
    def test_validate_url(self, url, expected):
        assert _validate_url(url) is expected

    def test_validate_file_path(self, tmp_path):
        f = tmp_path / "a.bin"
        f.write_bytes(b"x")
        assert _validate_file_path(str(f))
        assert not _validate_file_path(str(tmp_path / "missing"))
        assert not _validate_file_path("")
        assert not _validate_file_path(str(f) + "\0junk")
        assert not _validate_file_path(None)


class TestTagKeyMatches:
    def test_string_prefix(self):
        assert _tag_key_matches("APIC:cover", "APIC:")
        assert not _tag_key_matches("TIT2:title", "APIC:")

    def test_tuple_keys(self):
        assert _tag_key_matches(("APIC", "TIT2"), "APIC")
        assert not _tag_key_matches(("TIT2",), "APIC")
