"""Unit tests for the radio station logo fetch/cache path.

Network access is faked by patching ``stations._get_safe_session`` and
``stations._validate_url_dns``; the cache directory is redirected to tmp.
"""

from __future__ import annotations

import base64

import pytest

import linamp_app.stations as stations

# 1x1 transparent PNG
_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk"
    "+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)
_PNG_BYTES = base64.b64decode(_PNG_B64)


class _FakeResponse:
    def __init__(self, status_code: int, body: bytes = _PNG_BYTES):
        self.status_code = status_code
        self._body = body
        self.closed = False

    def iter_content(self, chunk_size: int = 8192):
        yield self._body

    def close(self):
        self.closed = True


class _FakeSession:
    """Counts GET calls and returns queued responses."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, **kwargs):
        self.calls += 1
        if not self.responses:
            raise AssertionError("unexpected extra HTTP call")
        resp = self.responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


@pytest.fixture
def logo_env(tmp_path, monkeypatch):
    cache_dir = tmp_path / "logos"
    monkeypatch.setattr(stations, "RADIO_LOGO_CACHE_DIR", cache_dir, raising=False)
    monkeypatch.setattr(stations, "_validate_url_dns", lambda url: True)
    with stations._LOGO_FETCH_LOCK:
        stations._FAILED_LOGO_URLS.clear()
        stations._INFLIGHT_LOGO_URLS.clear()
    yield {"cache_dir": cache_dir}
    with stations._LOGO_FETCH_LOCK:
        stations._FAILED_LOGO_URLS.clear()
        stations._INFLIGHT_LOGO_URLS.clear()


def _use_session(monkeypatch, session: _FakeSession) -> None:
    monkeypatch.setattr(stations, "_get_safe_session", lambda: session)


class TestFetchRadioLogo:
    def test_empty_and_invalid_urls(self, logo_env):
        assert stations.fetch_radio_logo("") is None
        assert stations.fetch_radio_logo(None) is None
        assert stations.fetch_radio_logo("ftp://example.com/x.png") is None

    def test_local_file_path(self, tmp_path, logo_env):
        img = tmp_path / "logo.png"
        img.write_bytes(_PNG_BYTES)
        assert stations.fetch_radio_logo(str(img)) == img
        assert stations.fetch_radio_logo(str(tmp_path / "missing.png")) is None

    def test_success_downloads_and_caches(self, logo_env, monkeypatch):
        session = _FakeSession([_FakeResponse(200)])
        _use_session(monkeypatch, session)
        url = "https://example.com/logo.png"
        result = stations.fetch_radio_logo(url)
        assert result is not None and result.exists() and result.stat().st_size > 0
        assert session.calls == 1
        # Second call is served from cache without another HTTP request.
        assert stations.fetch_radio_logo(url) == result
        assert session.calls == 1

    def test_404_marks_failed_and_skips_retry(self, logo_env, monkeypatch):
        session = _FakeSession([_FakeResponse(404), _FakeResponse(404)])
        _use_session(monkeypatch, session)
        url = "https://example.com/dead.png"
        assert stations.fetch_radio_logo(url) is None
        assert stations.fetch_radio_logo(url) is None
        assert session.calls == 1  # remembered as failed

    def test_500_is_transient_not_marked_failed(self, logo_env, monkeypatch):
        session = _FakeSession([_FakeResponse(500), _FakeResponse(200)])
        _use_session(monkeypatch, session)
        url = "https://example.com/flaky.png"
        assert stations.fetch_radio_logo(url) is None
        result = stations.fetch_radio_logo(url)
        assert result is not None  # retried because 5xx isn't cached as failed
        assert session.calls == 2

    def test_network_error_returns_none(self, logo_env, monkeypatch):
        import requests

        # fetch_radio_logo retries once on RequestException
        session = _FakeSession(
            [requests.ConnectionError("boom"), requests.ConnectionError("boom")]
        )
        _use_session(monkeypatch, session)
        assert stations.fetch_radio_logo("https://example.com/x.png") is None

    def test_non_image_body_returns_none(self, logo_env, monkeypatch):
        session = _FakeSession([_FakeResponse(200, body=b"not an image")])
        _use_session(monkeypatch, session)
        assert stations.fetch_radio_logo("https://example.com/x.png") is None

    def test_dns_validation_blocks_fetch(self, logo_env, monkeypatch):
        monkeypatch.setattr(stations, "_validate_url_dns", lambda url: False)
        session = _FakeSession([])
        _use_session(monkeypatch, session)
        assert stations.fetch_radio_logo("https://internal.example/x.png") is None
        assert session.calls == 0
