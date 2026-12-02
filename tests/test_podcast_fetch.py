"""Unit tests for podcast feed fetching and sync merge behaviour.

HTTP is faked by patching ``podcasts._safe_http_get`` and
``podcasts._validate_url_dns`` — no real network access.
"""

from __future__ import annotations

import pytest

import linamp_app.podcasts as podcasts
from linamp_app.models import PodcastEpisode, PodcastFeed
from tests.test_podcast_parse import RSS_FEED

FEED_URL = "https://example.com/podcast.xml"


class _FakeResponse:
    def __init__(self, status_code=200, body=b"<rss/>", content_type="application/rss+xml"):
        self.status_code = status_code
        self._body = body
        self.headers = {"Content-Type": content_type}
        self.closed = False

    def iter_content(self, chunk_size: int = 8192):
        # Yield in small chunks to exercise the accumulation loop.
        for i in range(0, len(self._body), 4):
            yield self._body[i : i + 4]

    def close(self):
        self.closed = True


@pytest.fixture
def fetch_env(monkeypatch):
    monkeypatch.setattr(podcasts, "_validate_url_dns", lambda url: True)
    return monkeypatch


def _patch_get(monkeypatch, resp_or_exc):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        if isinstance(resp_or_exc, Exception):
            raise resp_or_exc
        return resp_or_exc

    monkeypatch.setattr(podcasts, "_safe_http_get", fake_get)
    return calls


class TestFetchFeedContent:
    def test_blocked_url_returns_empty(self, fetch_env, monkeypatch):
        monkeypatch.setattr(podcasts, "_validate_url_dns", lambda url: False)
        calls = _patch_get(monkeypatch, _FakeResponse())
        assert podcasts.fetch_feed_content(FEED_URL) == ""
        assert calls == []

    def test_none_response_returns_empty(self, fetch_env, monkeypatch):
        _patch_get(monkeypatch, None)
        assert podcasts.fetch_feed_content(FEED_URL) == ""

    def test_non_200_returns_empty(self, fetch_env, monkeypatch):
        _patch_get(monkeypatch, _FakeResponse(status_code=404))
        assert podcasts.fetch_feed_content(FEED_URL) == ""

    def test_success_returns_decoded_body(self, fetch_env, monkeypatch):
        body = RSS_FEED.encode("utf-8")
        resp = _FakeResponse(body=body)
        _patch_get(monkeypatch, resp)
        assert podcasts.fetch_feed_content(FEED_URL) == RSS_FEED
        assert resp.closed

    def test_non_xml_content_type_still_returns_body(self, fetch_env, monkeypatch):
        # Only a warning is logged; the body is still returned.
        _patch_get(
            monkeypatch,
            _FakeResponse(body=b"<rss/>", content_type="text/html"),
        )
        assert podcasts.fetch_feed_content(FEED_URL) == "<rss/>"

    def test_oversized_body_returns_empty(self, fetch_env, monkeypatch):
        big = b"x" * (podcasts.MAX_FEED_CONTENT_SIZE + 1)
        _patch_get(monkeypatch, _FakeResponse(body=big))
        assert podcasts.fetch_feed_content(FEED_URL) == ""

    def test_exception_returns_empty(self, fetch_env, monkeypatch):
        _patch_get(monkeypatch, RuntimeError("boom"))
        assert podcasts.fetch_feed_content(FEED_URL) == ""


class TestSyncFeed:
    def test_parses_feed(self, monkeypatch):
        monkeypatch.setattr(podcasts, "fetch_feed_content", lambda url: RSS_FEED)
        feed = podcasts.sync_feed(FEED_URL)
        assert feed.title == "Test Cast"
        assert len(feed.episodes) == 2

    def test_empty_content_raises(self, monkeypatch):
        monkeypatch.setattr(podcasts, "fetch_feed_content", lambda url: "")
        with pytest.raises(ValueError, match="Failed to fetch"):
            podcasts.sync_feed(FEED_URL)

    def test_preserves_playback_state(self, monkeypatch):
        monkeypatch.setattr(podcasts, "fetch_feed_content", lambda url: RSS_FEED)
        existing = PodcastFeed(
            feed_id=PodcastFeed.generate_feed_id(FEED_URL),
            feed_url=FEED_URL,
            episodes=[
                PodcastEpisode(
                    guid="ep1",
                    played=True,
                    position=42.5,
                    downloaded_path="/tmp/ep1.mp3",
                )
            ],
        )
        feed = podcasts.sync_feed(FEED_URL, existing)
        ep1 = next(e for e in feed.episodes if e.guid == "ep1")
        assert ep1.played is True
        assert ep1.position == 42.5
        assert ep1.downloaded_path == "/tmp/ep1.mp3"
        # Episode not present in the existing feed gets defaults.
        ep2 = feed.episodes[1]
        assert ep2.played is False
        assert ep2.position == 0.0
