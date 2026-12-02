"""Unit tests for linamp_app's pure data/logic modules (no GTK needed)."""

from __future__ import annotations

import json
import os

import pytest

from linamp_app import core, stations
from linamp_app.models import PodcastEpisode, PodcastFeed
from linamp_app.playlist_model import PlaylistItem, read_m3u_paths, write_m3u_lines
from linamp_app.settings_model import PlayerSettings


class TestPlaylistItem:
    def test_path_is_normalized(self, tmp_path):
        item = PlaylistItem(path="~/music/../music/song.mp3")
        assert item.path == os.path.abspath(os.path.expanduser("~/music/song.mp3"))

    def test_title_defaults_to_basename(self):
        item = PlaylistItem(path="/music/artist/song.flac")
        assert item.title == "song.flac"

    def test_id_is_deterministic(self):
        a = PlaylistItem(path="/music/song.mp3")
        b = PlaylistItem(path="/music/song.mp3")
        assert a.id == b.id
        assert len(a.id) == 32

    def test_explicit_id_and_title_preserved(self):
        item = PlaylistItem(path="/x/y.mp3", title="Song", id="abc")
        assert item.title == "Song"
        assert item.id == "abc"

    def test_dict_roundtrip(self):
        item = PlaylistItem(path="/music/song.mp3", title="Song", duration=200)
        clone = PlaylistItem.from_dict(item.to_dict())
        assert clone == item

    def test_from_dict_accepts_filename_key(self):
        item = PlaylistItem.from_dict({"filename": "/music/song.mp3", "title": "S"})
        assert item.path == "/music/song.mp3"

    def test_from_dict_rejects_non_dict(self):
        with pytest.raises(TypeError):
            PlaylistItem.from_dict(["not", "a", "dict"])

    def test_from_dict_requires_path(self):
        with pytest.raises(ValueError):
            PlaylistItem.from_dict({"title": "no path"})

    def test_from_dict_filters_unknown_fields(self):
        item = PlaylistItem.from_dict(
            {"path": "/m/s.mp3", "artist": "Someone", "bogus": 1}
        )
        assert item.path == "/m/s.mp3"
        assert not hasattr(item, "artist")

    def test_json_roundtrip(self):
        item = PlaylistItem(path="/music/song.mp3", duration=42)
        assert PlaylistItem.from_dict(json.loads(item.to_json())) == item

    def test_exists_and_cover_art(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        cover = tmp_path / "cover.png"
        cover.write_bytes(b"x")
        item = PlaylistItem(path=str(audio), cover_art_path=str(cover))
        assert item.exists()
        assert item.has_cover_art()
        assert item.get_display_name() == "song.mp3"

        missing = PlaylistItem(path=str(tmp_path / "nope.mp3"))
        assert not missing.exists()
        assert not missing.has_cover_art()


class TestM3u:
    def test_write_and_read_roundtrip(self, tmp_path):
        song = tmp_path / "song.mp3"
        song.write_bytes(b"audio")
        other = tmp_path / "other.flac"
        other.write_bytes(b"audio")

        items = [
            PlaylistItem(path=str(song), title="Song", duration=61),
            PlaylistItem(path=str(other), title="Other", duration=0),
        ]
        m3u = tmp_path / "list.m3u"
        write_m3u_lines(str(m3u), items)

        content = m3u.read_text()
        assert content.startswith("#EXTM3U\n")
        assert "#EXTINF:61,Song\n" in content

        paths = read_m3u_paths(str(m3u))
        assert paths == [str(song), str(other)]

    def test_read_skips_comments_missing_and_non_audio(self, tmp_path):
        good = tmp_path / "good.mp3"
        good.write_bytes(b"a")
        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("not audio")
        missing = tmp_path / "gone.mp3"

        m3u = tmp_path / "list.m3u"
        m3u.write_text(
            "#EXTM3U\n"
            "#EXTINF:10,Ignored\n"
            f"{good}\n"
            f"{bad_ext}\n"
            f"{missing}\n"
            "\n"
        )
        assert read_m3u_paths(str(m3u)) == [str(good)]

    def test_read_resolves_relative_paths(self, tmp_path):
        song = tmp_path / "rel.mp3"
        song.write_bytes(b"a")
        m3u = tmp_path / "list.m3u"
        m3u.write_text("#EXTM3U\nrel.mp3\n")
        assert read_m3u_paths(str(m3u)) == [str(song)]

    def test_write_skips_missing_paths(self, tmp_path):
        real = tmp_path / "real.mp3"
        real.write_bytes(b"a")
        items = [
            PlaylistItem(path=str(real)),
            PlaylistItem(path=str(tmp_path / "ghost.mp3")),
        ]
        m3u = tmp_path / "out.m3u"
        write_m3u_lines(str(m3u), items)
        assert read_m3u_paths(str(m3u)) == [str(real)]


class TestPlayerSettings:
    def test_defaults_on_empty_and_non_dict(self):
        assert PlayerSettings.from_dict({}) == PlayerSettings()
        assert PlayerSettings.from_dict(None) == PlayerSettings()  # type: ignore[arg-type]
        assert PlayerSettings.from_dict("junk") == PlayerSettings()  # type: ignore[arg-type]

    def test_numeric_clamping(self):
        s = PlayerSettings.from_dict({"volume": 5.0, "beat_threshold": -1.0})
        assert s.volume == 1.0
        assert s.beat_threshold == 0.0
        s = PlayerSettings.from_dict({"volume": "loud", "crossfade_seconds": 999.0})
        assert s.volume == 1.0  # falls back to default
        assert s.crossfade_seconds == 30.0

    def test_int_clamping(self):
        s = PlayerSettings.from_dict({"cover_art_size": 10})
        assert s.cover_art_size == 50
        s = PlayerSettings.from_dict({"cover_art_size": 99999})
        assert s.cover_art_size == 800

    def test_pair_clamping(self):
        s = PlayerSettings.from_dict({"window_size": [10, 20000]})
        assert s.window_size == (100, 16384)
        s = PlayerSettings.from_dict({"window_size": "wide"})
        assert s.window_size == (600, 450)
        s = PlayerSettings.from_dict({"window_position": [-99999, 0]})
        assert s.window_position == (-16384, 0)

    def test_enum_fields_fall_back(self):
        s = PlayerSettings.from_dict({"repeat_mode": "sometimes", "cover_art_shape": "blob"})
        assert s.repeat_mode == "none"
        assert s.cover_art_shape == "square"
        s = PlayerSettings.from_dict({"repeat_mode": "all", "cover_art_shape": "circle"})
        assert s.repeat_mode == "all"
        assert s.cover_art_shape == "circle"

    def test_equalizer_bands_normalized(self):
        s = PlayerSettings.from_dict({"equalizer_settings": [5.0, -30.0, "x"]})
        assert s.equalizer_settings == [5.0, -24.0, 0.0] + [0.0] * 7
        s = PlayerSettings.from_dict({"equalizer_settings": "nope"})
        assert s.equalizer_settings == [0.0] * 10
        s = PlayerSettings.from_dict({"equalizer_settings": None})
        assert s.equalizer_settings == [0.0] * 10

    def test_bool_fields_require_real_bools(self):
        s = PlayerSettings.from_dict({"shuffle_mode": "yes", "auto_play_next": 1})
        assert s.shuffle_mode is False
        assert s.auto_play_next is True

    def test_dict_roundtrip(self):
        original = PlayerSettings(volume=0.5, repeat_mode="one", cover_art_size=300)
        assert PlayerSettings.from_dict(original.to_dict()) == original


class TestPodcastModels:
    def test_episode_roundtrip_and_coercion(self):
        ep = PodcastEpisode.from_dict(
            {
                "guid": "g1",
                "title": "Ep",
                "duration": "123",
                "played": "true",
                "position": "12.5",
                "unknown_field": "ignored",
            }
        )
        assert ep.duration == 123
        assert ep.played is True
        assert ep.position == 12.5
        assert PodcastEpisode.from_dict(ep.to_dict()) == ep

    def test_episode_rejects_non_dict(self):
        with pytest.raises(TypeError):
            PodcastEpisode.from_dict("x")

    def test_feed_id_generation_is_normalized(self):
        a = PodcastFeed.generate_feed_id("HTTPS://Example.com/Feed.xml ")
        b = PodcastFeed.generate_feed_id("https://example.com/feed.xml")
        assert a == b
        assert len(a) == 64

    def test_feed_from_dict_skips_bad_episodes_and_derives_id(self):
        feed = PodcastFeed.from_dict(
            {
                "title": "Show",
                "feed_url": "https://example.com/feed.xml",
                "episodes": [
                    {"guid": "ok", "title": "Good"},
                    "not-a-dict",
                    {"guid": "also-ok"},
                ],
            }
        )
        assert feed.feed_id == PodcastFeed.generate_feed_id("https://example.com/feed.xml")
        assert [e.guid for e in feed.episodes] == ["ok", "also-ok"]

    def test_feed_roundtrip(self):
        feed = PodcastFeed(
            feed_id="f1",
            title="Show",
            episodes=[PodcastEpisode(guid="e1", title="Ep1")],
        )
        clone = PodcastFeed.from_dict(feed.to_dict())
        assert clone == feed


class TestCoreHelpers:
    def test_safe_feed_id(self):
        assert core._is_safe_feed_id("feed-123.ok")
        assert not core._is_safe_feed_id("")
        assert not core._is_safe_feed_id("../evil")
        assert not core._is_safe_feed_id("a/b")
        assert not core._is_safe_feed_id("a\\b")
        assert not core._is_safe_feed_id(None)
        assert not core._is_safe_feed_id("has space")

    def test_atomic_write_json(self, tmp_path):
        target = tmp_path / "sub" / "data.json"
        assert core._atomic_write_json(target, {"a": [1, 2]}) is True
        assert json.loads(target.read_text()) == {"a": [1, 2]}
        # No leftover temp files
        assert list(tmp_path.rglob("*.tmp")) == []

    def test_atomic_write_json_failure_returns_false(self, tmp_path):
        target = tmp_path / "bad.json"
        assert core._atomic_write_json(target, {"x": object()}) is False
        assert not target.exists()

    def test_validate_url_dns_rejects_without_network(self):
        assert core._validate_url_dns("") is False
        assert core._validate_url_dns("not a url") is False
        assert core._validate_url_dns("file:///etc/passwd") is False
        assert core._validate_url_dns("http://") is False
        assert core._validate_url_dns("ftp://example.com/x") is False

    def test_safe_http_get_blocked_url_returns_none(self):
        assert core._safe_http_get("file:///etc/passwd") is None
        assert core._safe_http_get("") is None

    def test_image_cache_path_is_deterministic(self, tmp_path):
        a = core._image_cache_path("https://x/img.png", tmp_path)
        b = core._image_cache_path("https://x/img.png", tmp_path)
        c = core._image_cache_path("https://x/other.png", tmp_path)
        assert a == b
        assert a != c
        assert a.suffix == ".png"

    def test_read_response_capped(self):
        class FakeResp:
            def __init__(self, chunks):
                self._chunks = chunks

            def iter_content(self, chunk_size=65536):
                yield from self._chunks

        assert core._read_response_capped(FakeResp([b"ab", b"cd"]), max_bytes=10) == b"abcd"
        assert core._read_response_capped(FakeResp([b"ab", b"cd"]), max_bytes=3) is None


class TestStations:
    def test_load_defaults_when_file_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(stations, "RADIO_STATIONS_FILE", tmp_path / "none.json")
        loaded = stations.load_radio_stations()
        assert loaded == [dict(s) for s in stations.DEFAULT_RADIO_STATIONS]

    def test_load_merges_defaults_for_missing_fields(self, tmp_path, monkeypatch):
        path = tmp_path / "stations.json"
        path.write_text(
            json.dumps(
                [
                    {"name": "AfterHours FM (AH.FM)", "genre": "Trance",
                     "url": "http://example.com:8000/live"},
                    {"name": "Custom", "genre": "Rock", "url": "http://x/1"},
                    "not-a-dict",
                    {"name": 123, "url": "http://x/2"},
                ]
            )
        )
        monkeypatch.setattr(stations, "RADIO_STATIONS_FILE", path)
        loaded = stations.load_radio_stations()
        assert len(loaded) == 3  # non-dict entry skipped
        first = loaded[0]
        # logo/homepage backfilled from the built-in default of the same name
        assert first["logo"].startswith("https://ah.fm/")
        assert first["homepage"] == "https://ah.fm/"
        custom = loaded[1]
        assert custom["name"] == "Custom"
        coerced = loaded[2]
        assert coerced["name"] == "123"  # non-str coerced to str

    def test_load_falls_back_on_corrupt_file(self, tmp_path, monkeypatch):
        path = tmp_path / "stations.json"
        path.write_text("{not json")
        monkeypatch.setattr(stations, "RADIO_STATIONS_FILE", path)
        assert stations.load_radio_stations() == [
            dict(s) for s in stations.DEFAULT_RADIO_STATIONS
        ]
