"""Unit tests for podcast feed/episode persistence and journal recovery.

Covers the transactional save path (``save_podcast_state``), torn-commit
recovery in ``load_podcasts``, and ``remove_podcast_feed`` — the logic that
keeps podcast subscriptions consistent across crashes.
"""

from __future__ import annotations

import json

import pytest

import linamp_app.podcasts as podcasts
from linamp_app.models import PodcastEpisode, PodcastFeed


@pytest.fixture
def podcast_dirs(tmp_path, monkeypatch):
    """Redirect all podcast storage paths into a tmp dir."""
    cfg = tmp_path / "podcasts_cfg"
    monkeypatch.setattr(podcasts, "PODCASTS_CONFIG_DIR", cfg, raising=False)
    monkeypatch.setattr(podcasts, "PODCASTS_FILE", cfg / "podcasts.json", raising=False)
    monkeypatch.setattr(
        podcasts, "PODCAST_EPISODES_DIR", cfg / "podcast_episodes", raising=False
    )
    monkeypatch.setattr(
        podcasts, "PODCAST_STATE_JOURNAL", cfg / "state.journal", raising=False
    )
    return cfg


def _feed(feed_url: str, title: str = "Feed") -> PodcastFeed:
    return PodcastFeed(
        feed_id=PodcastFeed.generate_feed_id(feed_url),
        title=title,
        feed_url=feed_url,
    )


def _episodes(*guids: str) -> list[PodcastEpisode]:
    return [
        PodcastEpisode(guid=g, title=f"ep-{g}", audio_url=f"https://x/{g}.mp3")
        for g in guids
    ]


def _index_entries() -> list[dict]:
    return json.loads(podcasts._get_podcasts_file().read_text(encoding="utf-8"))


class TestSaveAndLoad:
    def test_roundtrip(self, podcast_dirs):
        feed = _feed("https://example.com/a")
        eps = _episodes("e1", "e2")
        assert podcasts.save_podcast_state([feed], feed.feed_id, eps)

        # Journal retired, episode file written, index has no inline episodes.
        assert not podcasts._get_podcast_state_journal().exists()
        ep_file = podcasts._get_podcast_episodes_dir() / f"{feed.feed_id}.json"
        assert ep_file.exists()
        index = _index_entries()
        assert len(index) == 1
        assert "episodes" not in index[0]

        loaded = podcasts.load_podcasts()
        assert len(loaded) == 1
        assert loaded[0].feed_id == feed.feed_id
        assert [e.guid for e in loaded[0].episodes] == ["e1", "e2"]

    def test_load_missing_index_returns_empty(self, podcast_dirs):
        assert podcasts.load_podcasts() == []

    def test_corrupt_index_returns_empty(self, podcast_dirs):
        podcasts._get_podcasts_file().parent.mkdir(parents=True, exist_ok=True)
        podcasts._get_podcasts_file().write_text("{not json", encoding="utf-8")
        assert podcasts.load_podcasts() == []

    def test_legacy_embedded_episodes_still_load(self, podcast_dirs):
        feed = _feed("https://example.com/legacy")
        eps = _episodes("old1")
        entry = feed.to_dict()
        entry["episodes"] = [e.to_dict() for e in eps]
        podcasts._get_podcasts_file().parent.mkdir(parents=True, exist_ok=True)
        podcasts._get_podcasts_file().write_text(json.dumps([entry]))
        loaded = podcasts.load_podcasts()
        assert len(loaded) == 1
        assert [e.guid for e in loaded[0].episodes] == ["old1"]


class TestJournalRecovery:
    def test_remove_journal_deletes_feed_and_episodes(self, podcast_dirs):
        feed_a = _feed("https://example.com/a", "A")
        feed_b = _feed("https://example.com/b", "B")
        podcasts.save_podcast_state([feed_a], feed_a.feed_id, _episodes("a1"))
        podcasts.save_podcast_state([feed_a, feed_b], feed_b.feed_id, _episodes("b1"))

        # Simulate a crash mid-remove: index already rewritten without A,
        # but A's episode file remains and the removal journal is pending.
        index = [f for f in _index_entries() if f["feed_id"] != feed_a.feed_id]
        podcasts._get_podcasts_file().write_text(json.dumps(index))
        podcasts._get_podcast_state_journal().write_text(
            json.dumps({"feed_id": feed_a.feed_id, "type": "remove"})
        )
        ep_file_a = podcasts._get_podcast_episodes_dir() / f"{feed_a.feed_id}.json"
        assert ep_file_a.exists()

        loaded = podcasts.load_podcasts()
        assert [f.feed_id for f in loaded] == [feed_b.feed_id]
        assert not ep_file_a.exists()
        assert not podcasts._get_podcast_state_journal().exists()

    def test_save_journal_reconstructs_missing_feed(self, podcast_dirs):
        feed_a = _feed("https://example.com/a", "A")
        orphan = _feed("https://example.com/orphan", "Orphan")
        podcasts.save_podcast_state([feed_a], feed_a.feed_id, _episodes("a1"))
        # Episodes exist for a feed that never made it into the index
        # (torn index write), plus a pending save journal for it.
        podcasts.save_feed_episodes(orphan.feed_id, _episodes("o1", "o2"))
        podcasts._get_podcast_state_journal().write_text(
            json.dumps({"feed_id": orphan.feed_id})
        )

        loaded = podcasts.load_podcasts()
        ids = {f.feed_id for f in loaded}
        assert orphan.feed_id in ids
        orphan_feed = next(f for f in loaded if f.feed_id == orphan.feed_id)
        assert [e.guid for e in orphan_feed.episodes] == ["o1", "o2"]
        assert not podcasts._get_podcast_state_journal().exists()

    def test_malformed_journal_is_ignored_and_cleared(self, podcast_dirs):
        feed = _feed("https://example.com/a")
        podcasts.save_podcast_state([feed], feed.feed_id, _episodes("a1"))
        podcasts._get_podcast_state_journal().write_text("{corrupt", encoding="utf-8")
        loaded = podcasts.load_podcasts()
        assert [f.feed_id for f in loaded] == [feed.feed_id]
        assert not podcasts._get_podcast_state_journal().exists()


class TestRemovePodcastFeed:
    def test_removes_feed_index_and_episodes(self, podcast_dirs):
        feed_a = _feed("https://example.com/a")
        feed_b = _feed("https://example.com/b")
        podcasts.save_podcast_state([feed_a], feed_a.feed_id, _episodes("a1"))
        podcasts.save_podcast_state([feed_a, feed_b], feed_b.feed_id, _episodes("b1"))

        assert podcasts.remove_podcast_feed(feed_a.feed_id)
        assert [f.feed_id for f in podcasts.load_podcasts()] == [feed_b.feed_id]
        assert not (
            podcasts._get_podcast_episodes_dir() / f"{feed_a.feed_id}.json"
        ).exists()
        assert not podcasts._get_podcast_state_journal().exists()

    def test_unsafe_feed_id_rejected(self, podcast_dirs):
        assert not podcasts.remove_podcast_feed("../etc/passwd")
        assert not podcasts.save_feed_episodes("a/b", [])
        assert podcasts.load_feed_episodes("a\\b") == []


class TestEmptyIndexGuard:
    def test_refuses_to_clobber_populated_index(self, podcast_dirs):
        feed = _feed("https://example.com/a")
        podcasts.save_podcast_state([feed], feed.feed_id, _episodes("a1"))
        before = _index_entries()

        # A caller passing an empty feed list must not wipe the index.
        assert not podcasts.save_podcast_state([], feed.feed_id, [])
        assert _index_entries() == before
