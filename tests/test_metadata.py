"""Unit tests for linamp_app.metadata (mutagen tag/duration helpers)."""

from __future__ import annotations

import linamp_app.metadata as metadata
from linamp_app.metadata import TrackTags, read_track_duration, read_track_tags


class _FakeEasyAudio:
    """Stand-in for mutagen.File(..., easy=True) tag access."""

    def __init__(self, tags):
        self._tags = tags

    def get(self, key, default=None):
        return self._tags.get(key, default if default is not None else [""])


class _FakeInfo:
    def __init__(self, length):
        self.length = length


class _FakeAudio:
    def __init__(self, length):
        self.info = _FakeInfo(length)


def _patch_file(monkeypatch, easy_audio=None, plain_audio=None):
    calls = []

    def fake_file(path, easy=False):
        calls.append((path, easy))
        return easy_audio if easy else plain_audio

    monkeypatch.setattr(metadata, "File", fake_file)
    return calls


class TestReadTrackTags:
    def test_missing_path_returns_empty(self):
        assert read_track_tags("/nonexistent/dir/song.mp3") == TrackTags()

    def test_empty_path_returns_empty(self):
        assert read_track_tags("") == TrackTags()

    def test_no_mutagen_returns_empty(self, monkeypatch):
        monkeypatch.setattr(metadata, "File", None)
        assert read_track_tags("/tmp/x.mp3") == TrackTags()

    def test_reads_artist_album_title(self, tmp_path, monkeypatch):
        f = tmp_path / "song.mp3"
        f.write_bytes(b"x")
        _patch_file(
            monkeypatch,
            easy_audio=_FakeEasyAudio(
                {"artist": ["Someone"], "album": ["Somewhere"], "title": ["Song"]}
            ),
        )
        tags = read_track_tags(str(f))
        assert tags == TrackTags(artist="Someone", album="Somewhere", title="Song")

    def test_albumartist_fallback(self, tmp_path, monkeypatch):
        f = tmp_path / "song.flac"
        f.write_bytes(b"x")
        _patch_file(
            monkeypatch,
            easy_audio=_FakeEasyAudio({"albumartist": ["Album Artist"]}),
        )
        assert read_track_tags(str(f)).artist == "Album Artist"

    def test_corrupt_file_returns_empty(self, tmp_path, monkeypatch):
        f = tmp_path / "bad.mp3"
        f.write_bytes(b"x")

        def boom(path, easy=False):
            raise ValueError("corrupt")

        monkeypatch.setattr(metadata, "File", boom)
        assert read_track_tags(str(f)) == TrackTags()

    def test_cache_hit_skips_mutagen(self, tmp_path, monkeypatch):
        f = tmp_path / "song.mp3"
        f.write_bytes(b"x")
        calls = _patch_file(
            monkeypatch, easy_audio=_FakeEasyAudio({"title": ["T"]})
        )
        first = read_track_tags(str(f))
        second = read_track_tags(str(f))
        assert first == second == TrackTags(title="T")
        assert len(calls) == 1

    def test_retag_invalidates_cache(self, tmp_path, monkeypatch):
        f = tmp_path / "song.mp3"
        f.write_bytes(b"x")
        audio = _FakeEasyAudio({"title": ["Old"]})
        calls = _patch_file(monkeypatch, easy_audio=audio)
        assert read_track_tags(str(f)).title == "Old"
        # Mutate the file so mtime/size change the cache key.
        f.write_bytes(b"xy" * 100)
        audio._tags = {"title": ["New"]}
        assert read_track_tags(str(f)).title == "New"
        assert len(calls) == 2


class TestReadTrackDuration:
    def test_missing_path_returns_zero(self):
        assert read_track_duration("/nonexistent/x.mp3") == 0.0

    def test_no_mutagen_returns_zero(self, monkeypatch):
        monkeypatch.setattr(metadata, "File", None)
        assert read_track_duration("/tmp/x.mp3") == 0.0

    def test_reads_length(self, tmp_path, monkeypatch):
        f = tmp_path / "song.mp3"
        f.write_bytes(b"x")
        _patch_file(monkeypatch, plain_audio=_FakeAudio(123.4))
        assert read_track_duration(str(f)) == 123.4

    def test_corrupt_file_returns_zero(self, tmp_path, monkeypatch):
        f = tmp_path / "bad.mp3"
        f.write_bytes(b"x")

        def boom(path, easy=False):
            raise RuntimeError("nope")

        monkeypatch.setattr(metadata, "File", boom)
        assert read_track_duration(str(f)) == 0.0
