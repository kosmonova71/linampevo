"""Unit tests for PlaybackStats persistence, recording, and ranking."""

from __future__ import annotations

import json

import pytest

from linamp_app.stats import PlaybackStats


@pytest.fixture
def stats(tmp_path):
    return PlaybackStats(tmp_path / "stats.json")


class _Item:
    def __init__(self, path):
        self.path = path


class TestRecording:
    def test_record_play_increments_and_sets_title(self, stats):
        stats.record_play("/music/a.mp3", "Song A")
        stats.record_play("/music/a.mp3")
        entry = stats.get("/music/a.mp3")
        assert entry["plays"] == 2
        assert entry["title"] == "Song A"
        assert entry["last"] > 0

    def test_record_play_ignores_empty_path(self, stats):
        stats.record_play("")
        assert stats.get("")["plays"] == 0

    def test_add_listen_time_accumulates(self, stats):
        stats.add_listen_time("/music/a.mp3", 30.0)
        stats.add_listen_time("/music/a.mp3", 12.5)
        assert stats.seconds("/music/a.mp3") == pytest.approx(42.5)

    def test_add_listen_time_ignores_nonpositive(self, stats):
        stats.add_listen_time("/music/a.mp3", 0)
        stats.add_listen_time("/music/a.mp3", -5)
        assert stats.seconds("/music/a.mp3") == 0.0

    def test_unknown_path_returns_zeroed_entry(self, stats):
        entry = stats.get("/nope.mp3")
        assert entry == {"plays": 0, "secs": 0.0, "last": 0.0, "title": ""}
        assert stats.plays("/nope.mp3") == 0


class TestPersistence:
    def test_save_and_reload_roundtrip(self, tmp_path):
        path = tmp_path / "stats.json"
        s1 = PlaybackStats(path)
        s1.record_play("/music/a.mp3", "A")
        s1.add_listen_time("/music/a.mp3", 60)
        assert s1.save()

        s2 = PlaybackStats(path)
        assert s2.plays("/music/a.mp3") == 1
        assert s2.seconds("/music/a.mp3") == pytest.approx(60.0)
        assert s2.get("/music/a.mp3")["title"] == "A"

    def test_clean_stats_save_is_noop(self, tmp_path):
        path = tmp_path / "stats.json"
        s = PlaybackStats(path)
        path.write_text("{}")
        assert s.save()  # not dirty and file exists -> True without rewrite
        assert path.read_text() == "{}"

    def test_load_tolerates_malformed_entries(self, tmp_path):
        path = tmp_path / "stats.json"
        path.write_text(
            json.dumps(
                {
                    "good": {"plays": "3", "secs": "10.5", "last": "1.0", "title": "T"},
                    "bad_plays": {"plays": "notanint"},
                    "not_a_dict": 42,
                    "bad_secs": {"secs": "notafloat"},
                }
            )
        )
        s = PlaybackStats(path)
        assert s.plays("good") == 3
        assert s.seconds("good") == pytest.approx(10.5)
        # Malformed entries are skipped, not fatal.
        assert s.plays("not_a_dict") == 0

    def test_load_corrupt_file_starts_empty(self, tmp_path):
        path = tmp_path / "stats.json"
        path.write_text("{corrupt")
        s = PlaybackStats(path)
        assert s.get("/x")["plays"] == 0

    def test_load_non_dict_json_starts_empty(self, tmp_path):
        path = tmp_path / "stats.json"
        path.write_text("[1, 2, 3]")
        s = PlaybackStats(path)
        assert s.get("/x")["plays"] == 0


class TestRankItems:
    @pytest.fixture
    def ranked(self, tmp_path):
        s = PlaybackStats(tmp_path / "stats.json")
        s.record_play("/m/played.mp3")
        s.record_play("/m/played.mp3")
        s.record_play("/m/played.mp3")
        s.record_play("/m/once.mp3")
        s.add_listen_time("/m/played.mp3", 100)
        return s

    def _items(self):
        return [
            _Item("/m/played.mp3"),
            _Item("/m/once.mp3"),
            _Item("/m/never.mp3"),
        ]

    def test_most_played_orders_by_plays(self, ranked):
        items = ranked.rank_items(self._items(), "most_played")
        assert [i.path for i in items] == [
            "/m/played.mp3",
            "/m/once.mp3",
            "/m/never.mp3",
        ]

    def test_recently_played_puts_unplayed_last(self, ranked):
        items = ranked.rank_items(self._items(), "recently_played")
        assert items[-1].path == "/m/never.mp3"
        assert items[0].path == "/m/once.mp3"  # recorded most recently

    def test_least_played_orders_ascending(self, ranked):
        items = ranked.rank_items(self._items(), "least_played")
        assert items[0].path == "/m/never.mp3"
        assert items[-1].path == "/m/played.mp3"

    def test_never_played_filters(self, ranked):
        items = ranked.rank_items(self._items(), "never_played")
        assert [i.path for i in items] == ["/m/never.mp3"]

    def test_unknown_key_returns_copy(self, ranked):
        items = self._items()
        result = ranked.rank_items(items, "bogus")
        assert result == items
        assert result is not items

    def test_dict_items_supported(self, ranked):
        items = [{"path": "/m/never.mp3"}, {"path": "/m/played.mp3"}]
        result = ranked.rank_items(items, "never_played")
        assert result == [{"path": "/m/never.mp3"}]


class TestTrackCap:
    def test_evicts_least_recently_played(self, tmp_path, monkeypatch):
        import linamp_app.stats as stats_mod

        monkeypatch.setattr(stats_mod, "_MAX_TRACKS", 8)
        s = PlaybackStats(tmp_path / "stats.json")
        # Fill beyond the cap; the earliest "last" timestamps should drop.
        for i in range(12):
            s.record_play(f"/m/{i}.mp3")
        # 12 entries, cap 8 -> 4 oldest evicted on the next insert beyond cap.
        assert len(s._data) <= 8 + 4  # eviction happens on insert past cap
        # Force one more insert to trigger eviction cleanly.
        s.record_play("/m/trigger.mp3")
        assert len(s._data) <= 8
        # The most recently played tracks survive.
        assert "/m/trigger.mp3" in s._data
