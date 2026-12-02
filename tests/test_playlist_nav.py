"""Tests for playlist navigation, shuffle peeking, m3u I/O, and lyrics parsing."""

import os

import pytest

from linamp_app.playlist import PlaylistController
from linamp_app.playlist_model import PlaylistItem, read_m3u_paths, write_m3u_lines


def _controller(items, *, shuffle=False, repeat="none", current=0):
    """Bare PlaylistController mixin with just the state navigation needs."""
    c = PlaylistController()
    c.playlist = list(items)
    c.current_track = current
    c.shuffle_mode = shuffle
    c.repeat_mode = repeat
    c.shuffled_indices = []
    c.shuffle_position = -1
    return c


def _items(n, tmp_path=None):
    return [PlaylistItem(path=f"/music/track{i}.mp3", title=f"Track {i}") for i in range(n)]


class TestSequentialNavigation:
    def test_next_advances(self):
        c = _controller(_items(3), current=0)
        assert c.get_next_track_index() == 1
        c.current_track = 1
        assert c.get_next_track_index() == 2

    def test_next_stops_at_end_without_repeat(self):
        c = _controller(_items(3), current=2)
        assert c.get_next_track_index() is None

    def test_next_wraps_with_repeat_all(self):
        c = _controller(_items(3), current=2, repeat="all")
        assert c.get_next_track_index() == 0

    def test_empty_playlist_returns_none(self):
        c = _controller([], current=-1)
        assert c.get_next_track_index() is None
        assert c.peek_next_track_index() is None
        assert c.peek_previous_track_index() is None

    def test_peek_matches_get_next(self):
        c = _controller(_items(4), current=1)
        assert c.peek_next_track_index() == 2
        assert c.get_next_track_index() == 2


class TestPreviousNavigation:
    def test_prev_steps_back(self):
        c = _controller(_items(3), current=2)
        assert c.get_previous_track_index() == 1

    def test_prev_at_start_returns_none(self):
        c = _controller(_items(3), current=0)
        assert c.get_previous_track_index() is None

    def test_prev_wraps_with_repeat_all(self):
        c = _controller(_items(3), current=0, repeat="all")
        assert c.get_previous_track_index() == 2


class TestShuffleNavigation:
    def _shuffled(self, n=5):
        c = _controller(_items(n), shuffle=True, current=0)
        c.regenerate_shuffle_list()
        # Play the first shuffled track so position points somewhere real.
        first = c.get_next_shuffled_index()
        c.current_track = first
        return c

    def test_peek_does_not_mutate_shuffle_position(self):
        c = self._shuffled()
        before = c.shuffle_position
        peeked = c.peek_next_track_index()
        assert c.shuffle_position == before
        # The real call must advance to the same index the peek reported.
        assert c.get_next_track_index() == peeked

    def test_peek_previous_does_not_mutate(self):
        c = self._shuffled()
        # Advance a couple of steps so there is a previous to peek.
        c.get_next_shuffled_index()
        c.get_next_shuffled_index()
        before = c.shuffle_position
        peeked = c.peek_previous_track_index()
        assert c.shuffle_position == before
        assert peeked is not None

    def test_shuffle_repeat_all_regenerates(self):
        c = self._shuffled(n=4)
        # Burn through the whole order; repeat=all wraps via regenerate.
        c.repeat_mode = "all"
        seen = []
        for _ in range(6):
            nxt = c.get_next_track_index()
            if nxt is None:
                break
            seen.append(nxt)
        assert len(seen) == 6
        assert all(0 <= i < 4 for i in seen)


class TestShuffleInvalidation:
    """Every playlist mutation must drop the saved shuffle order so the
    lazy regenerate in ``get_next_shuffled_index`` rebuilds it over the
    *current* playlist — otherwise new tracks are excluded and removals
    leave out-of-range indices."""

    def test_add_to_playlist_clears_shuffle_order(self, tmp_path):
        f = tmp_path / "new.mp3"
        f.write_bytes(b"x")
        c = _controller(_items(2), shuffle=True)
        c.shuffled_indices = [0, 1]
        c.shuffle_position = 0
        c.add_to_playlist([str(f)])
        assert c.shuffled_indices == []

    def test_load_playlist_clears_shuffle_order(self, tmp_path):
        import json

        audio = tmp_path / "a.mp3"
        audio.write_bytes(b"x")
        pl = tmp_path / "playlist.json"
        pl.write_text(
            json.dumps([{"path": str(audio), "title": "A"}]), encoding="utf-8"
        )
        c = _controller(_items(3), shuffle=True)
        c.shuffled_indices = [2, 0, 1]
        c.load_playlist(str(pl))
        assert c.shuffled_indices == []
        # Next shuffle pick must cover the loaded playlist, not the old one.
        nxt = c.get_next_track_index()
        assert nxt == 0  # only one track loaded

    def test_added_tracks_join_shuffle_eventually(self, tmp_path):
        f = tmp_path / "late.mp3"
        f.write_bytes(b"x")
        c = _controller(_items(2), shuffle=True)
        c.regenerate_shuffle_list()
        c.current_track = c.shuffled_indices[0]
        c.shuffle_position = 0
        c.add_to_playlist([str(f)])
        # After the lazy regenerate the new index is reachable.
        seen = set()
        c.repeat_mode = "all"
        for _ in range(6):
            nxt = c.get_next_track_index()
            if nxt is None:
                break
            seen.add(nxt)
        assert seen == {0, 1, 2}


class TestM3uIO:
    def test_roundtrip(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"fake")
        other = tmp_path / "other.flac"
        other.write_bytes(b"fake")
        missing = tmp_path / "gone.mp3"

        m3u = tmp_path / "list.m3u"
        items = [
            PlaylistItem(path=str(audio), title="Song", duration=123),
            PlaylistItem(path=str(other), title="Other"),
            PlaylistItem(path=str(missing), title="Gone"),
        ]
        write_m3u_lines(str(m3u), items)

        text = m3u.read_text(encoding="utf-8")
        assert text.startswith("#EXTM3U")
        assert "#EXTINF:123,Song" in text
        assert str(missing) not in text  # missing files are skipped

        paths = read_m3u_paths(str(m3u))
        assert paths == [os.path.abspath(str(audio)), os.path.abspath(str(other))]

    def test_read_skips_comments_and_relative(self, tmp_path):
        audio = tmp_path / "a.mp3"
        audio.write_bytes(b"x")
        m3u = tmp_path / "rel.m3u"
        m3u.write_text("#EXTM3U\n# comment\n\na.mp3\n", encoding="utf-8")
        assert read_m3u_paths(str(m3u)) == [os.path.abspath(str(audio))]

    def test_read_ignores_non_audio(self, tmp_path):
        (tmp_path / "notes.txt").write_text("hi", encoding="utf-8")
        m3u = tmp_path / "x.m3u"
        m3u.write_text("#EXTM3U\nnotes.txt\n", encoding="utf-8")
        assert read_m3u_paths(str(m3u)) == []


class TestLrcParsing:
    def test_basic_timestamps(self):
        from linamp_app.lyrics import parse_lrc

        lines = parse_lrc("[00:01.00]Hello\n[00:02.50]World\n")
        assert [ln.text for ln in lines] == ["Hello", "World"]
        assert lines[0].time_sec == pytest.approx(1.0)
        assert lines[1].time_sec == pytest.approx(2.5)

    def test_multiple_stamps_one_line(self):
        from linamp_app.lyrics import parse_lrc

        lines = parse_lrc("[00:01.00][00:05.00]Chorus\n")
        assert len(lines) == 2
        assert sorted(ln.time_sec for ln in lines) == pytest.approx([1.0, 5.0])

    def test_metadata_tags_ignored(self):
        from linamp_app.lyrics import parse_lrc

        lines = parse_lrc("[ti:Song]\n[ar:Artist]\n[00:10.00]Lyric\n")
        assert len(lines) == 1
        assert lines[0].text == "Lyric"

    def test_plain_text_returns_empty(self):
        from linamp_app.lyrics import parse_lrc

        assert parse_lrc("no timestamps here") == []


class TestPlaybackStats:
    def test_record_and_query(self, tmp_path):
        from linamp_app.stats import PlaybackStats

        stats = PlaybackStats(tmp_path / "stats.json")
        stats.record_play("/music/a.mp3", "A")
        stats.add_listen_time("/music/a.mp3", 12.5)
        stats.record_play("/music/a.mp3", "A")
        assert stats.plays("/music/a.mp3") == 2
        assert stats.seconds("/music/a.mp3") == pytest.approx(12.5)

    def test_persistence_roundtrip(self, tmp_path):
        from linamp_app.stats import PlaybackStats

        path = tmp_path / "stats.json"
        s1 = PlaybackStats(path)
        s1.record_play("/music/b.flac", "B")
        s1.save()

        s2 = PlaybackStats(path)
        assert s2.plays("/music/b.flac") == 1

    def test_rank_most_played(self, tmp_path):
        from linamp_app.stats import PlaybackStats

        stats = PlaybackStats(tmp_path / "stats.json")
        items = _items(3)
        stats.record_play(items[0].path)
        stats.record_play(items[0].path)
        stats.record_play(items[1].path)
        ranked = stats.rank_items(items, "most_played")
        assert ranked[0] is items[0]
        assert ranked[-1] is items[2]  # never played sorts last
