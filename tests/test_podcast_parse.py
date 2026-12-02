"""Unit tests for RSS/Atom feed parsing in linamp_app.podcasts."""

from __future__ import annotations

from xml.etree import ElementTree as ET

import pytest

from linamp_app.models import PodcastFeed
from linamp_app.podcasts import _looks_like_audio_link, _parse_duration, parse_rss_feed

FEED_URL = "https://example.com/podcast.xml"

RSS_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"
     xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
     xmlns:media="http://search.yahoo.com/mrss/">
  <channel>
    <title>Test Cast</title>
    <itunes:author>Host Name</itunes:author>
    <description>A test podcast</description>
    <link>https://example.com</link>
    <itunes:image href="https://example.com/art.jpg"/>
    <item>
      <guid>ep1</guid>
      <title>Episode 1</title>
      <description>First episode</description>
      <pubDate>Mon, 01 Jan 2024 00:00:00 GMT</pubDate>
      <enclosure url="https://example.com/ep1.mp3" type="audio/mpeg" length="123"/>
      <itunes:duration>1:02:03</itunes:duration>
      <itunes:image href="https://example.com/ep1.jpg"/>
    </item>
    <item>
      <title>No guid, relative audio</title>
      <enclosure url="/relative/ep2.mp3"/>
      <media:thumbnail url="https://example.com/thumb.jpg"/>
      <itunes:duration>90</itunes:duration>
    </item>
    <item>
      <title>Missing audio URL</title>
      <description>dropped</description>
    </item>
  </channel>
</rss>
"""

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"
      xmlns:media="http://search.yahoo.com/mrss/">
  <title>Atom Cast</title>
  <author><name>Atom Author</name></author>
  <subtitle>Atom subtitle</subtitle>
  <link rel="alternate" href="https://example.com"/>
  <entry>
    <id>atom-ep1</id>
    <title>Atom Episode</title>
    <summary>Summary text</summary>
    <published>2024-01-01T00:00:00Z</published>
    <link rel="enclosure" href="https://example.com/a.mp3" type="audio/mpeg"/>
    <media:content url="https://example.com/a.mp3" duration="125"/>
    <itunes:image href="https://example.com/a.jpg"/>
  </entry>
  <entry>
    <title>Not audio</title>
    <link rel="alternate" href="https://example.com/page"/>
  </entry>
</feed>
"""


class TestParseRssFeed:
    def test_rss_channel_metadata_and_episodes(self):
        feed = parse_rss_feed(FEED_URL, RSS_FEED)
        assert feed.feed_id == PodcastFeed.generate_feed_id(FEED_URL)
        assert feed.title == "Test Cast"
        assert feed.author == "Host Name"
        assert feed.description == "A test podcast"
        assert feed.artwork_url == "https://example.com/art.jpg"
        assert feed.homepage == "https://example.com"
        assert feed.feed_url == FEED_URL

    def test_rss_episode_fields(self):
        feed = parse_rss_feed(FEED_URL, RSS_FEED)
        assert len(feed.episodes) == 2  # item without audio_url is dropped
        ep1 = feed.episodes[0]
        assert ep1.guid == "ep1"
        assert ep1.title == "Episode 1"
        assert ep1.duration == 3723  # 1:02:03
        assert ep1.audio_url == "https://example.com/ep1.mp3"
        assert ep1.artwork_url == "https://example.com/ep1.jpg"
        assert ep1.pub_date == "Mon, 01 Jan 2024 00:00:00 GMT"

    def test_rss_relative_url_resolved_and_guid_falls_back(self):
        feed = parse_rss_feed(FEED_URL, RSS_FEED)
        ep2 = feed.episodes[1]
        assert ep2.audio_url == "https://example.com/relative/ep2.mp3"
        # No <guid>: falls back to the resolved audio URL.
        assert ep2.guid == "https://example.com/relative/ep2.mp3"
        assert ep2.artwork_url == "https://example.com/thumb.jpg"

    def test_bom_prefix_recovers(self):
        # A UTF-8 BOM before the XML declaration fails the first parse and
        # is stripped by the recovery path.
        feed = parse_rss_feed(FEED_URL, "\ufeff" + RSS_FEED)
        assert feed.title == "Test Cast"


class TestParseAtomFeed:
    def test_atom_metadata_and_episode(self):
        feed = parse_rss_feed(FEED_URL, ATOM_FEED)
        assert feed.title == "Atom Cast"
        assert feed.author == "Atom Author"
        assert feed.description == "Atom subtitle"
        assert feed.homepage == "https://example.com"
        assert len(feed.episodes) == 1  # non-audio entry dropped
        ep = feed.episodes[0]
        assert ep.guid == "atom-ep1"
        assert ep.title == "Atom Episode"
        assert ep.audio_url == "https://example.com/a.mp3"
        assert ep.duration == 125  # from media:content duration
        assert ep.artwork_url == "https://example.com/a.jpg"
        assert ep.pub_date == "2024-01-01T00:00:00Z"


class TestParseRejections:
    def test_html_page_suggests_feed_url(self):
        html = (
            "<html><head><link rel='alternate' "
            "type='application/rss+xml' href='/feed.xml'></head></html>"
        )
        with pytest.raises(ValueError, match="webpage, not an RSS feed"):
            parse_rss_feed(FEED_URL, html)
        try:
            parse_rss_feed(FEED_URL, html)
        except ValueError as e:
            assert "https://example.com/feed.xml" in str(e)

    def test_html_page_without_feed_link(self):
        with pytest.raises(ValueError, match="webpage, not an RSS feed"):
            parse_rss_feed(FEED_URL, "<html><body>hi</body></html>")

    def test_unknown_root_element(self):
        with pytest.raises(ValueError, match="Unknown feed format"):
            parse_rss_feed(FEED_URL, "<foo/>")

    def test_empty_content(self):
        with pytest.raises(ValueError):
            parse_rss_feed(FEED_URL, "")

    def test_rss_without_channel(self):
        with pytest.raises(ValueError, match="no channel"):
            parse_rss_feed(FEED_URL, "<rss version='2.0'/>")


class TestParseDuration:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", 0),
            (None, 0),
            ("abc", 0),
            ("3723", 3723),
            ("1:02:03", 3723),
            ("12:30", 750),
            ("1:90:30", 9030),  # overflow tolerated
            ("10.5", 10),
            ("-5", 0),
            (1234, 1234),
        ],
    )
    def test_durations(self, raw, expected):
        assert _parse_duration(raw) == expected


class TestLooksLikeAudioLink:
    def _link(self, **attrs):
        el = ET.Element("link")
        for k, v in attrs.items():
            el.set(k, v)
        return el

    def test_rel_enclosure(self):
        assert _looks_like_audio_link(self._link(rel="enclosure"))

    def test_audio_mime(self):
        assert _looks_like_audio_link(self._link(type="audio/mpeg"))
        assert _looks_like_audio_link(self._link(type="audio/ogg"))

    def test_bare_extension_type(self):
        assert _looks_like_audio_link(self._link(type="mp3"))
        assert _looks_like_audio_link(self._link(type="FLAC"))

    def test_non_audio(self):
        assert not _looks_like_audio_link(self._link(type="text/html"))
        assert not _looks_like_audio_link(self._link(rel="alternate"))
        assert not _looks_like_audio_link(self._link())
