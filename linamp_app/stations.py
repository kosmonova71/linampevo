"""Radio station model, on-disk config, and the station logo cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .constants import RADIO_LOGO_CACHE_DIR, RADIO_STATIONS_FILE
from .core import _atomic_write_json, _get_safe_session, _validate_url_dns
from .deps import PIL_AVAILABLE, REQUESTS_AVAILABLE, BytesIO, Image, requests

if REQUESTS_AVAILABLE:
    from .core import _read_response_capped

log = logging.getLogger(__name__)

DEFAULT_RADIO_STATIONS = [
    {
        "name": "AfterHours FM (AH.FM)",
        "genre": "Trance",
        "url": "http://198.244.201.21:8000/live",
        "logo": "https://ah.fm/wp-content/uploads/2023/03/transparent-white.png",
        "homepage": "https://ah.fm/",
    },
    {
        "name": "Party107",
        "genre": "Trance",
        "url": "https://party107.com/listen/party107-192.mp3",
        "logo": "https://www.party107.com/images/logo.jpg",
        "homepage": "https://www.party107.com/",
    },
    {
        "name": "Ganorium Radio",
        "genre": "Uplifting Trance",
        "url": "https://stream.ganorium.com",
        "logo": "https://ik.imagekit.io/8lskxw561nyg/ganoriumradio/wp-content/uploads/2024/06/ganorium-radio-2024-icon.png",
        "homepage": "https://www.ganorium.com/",
    },
    {
        "name": "SKellyWays Radio",
        "genre": "Trance",
        "url": "https://s31.ssl-stream.com:8200/radio.mp3",
        "logo": "https://skellywaysradio.com/SkellyWaysBadge.png",
        "homepage": "https://skellywaysradio.com/",
    },
    {
        "name": "SKellyWays Classic Trance",
        "genre": "Classic Trance",
        "url": "https://s31.ssl-stream.com:8210/radio.mp3",
        "logo": "https://skellywaysradio.com/SkellyWaysBadge.png",
        "homepage": "https://skellywaysradio.com/",
    },
    {
        "name": "SomaFM - The Trip",
        "genre": "Progressive Trance",
        "url": "https://ice5.somafm.com/thetrip-128-mp3",
        "logo": "https://somafm.com/logos/400/thetrip400.jpg",
        "homepage": "https://somafm.com/thetrip/",
    },
    {
        "name": "Intense Radio",
        "genre": "Dance / Trance",
        "url": "https://stream.intenseradio.net:8000/stream",
        "logo": "https://www.intenseradio.net/wp-content/uploads/2023/09/intense2017-logo3.png",
        "homepage": "https://www.intenseradio.net/",
    },
]


def load_radio_stations() -> list[dict[str, str]]:
    defaults_by_name = {s.get("name", ""): s for s in DEFAULT_RADIO_STATIONS}

    def _merge_defaults(stations: list) -> list[dict[str, str]]:
        """Fill missing logo/homepage fields from built-in defaults."""
        merged = []
        for s in stations:
            if not isinstance(s, dict):
                continue
            item = dict(s)
            # User-edited configs may contain non-string values; coerce the
            # fields the UI calls str methods on.
            for key in ("name", "genre", "url", "logo", "homepage"):
                value = item.get(key)
                if value is not None and not isinstance(value, str):
                    item[key] = str(value)
            base = defaults_by_name.get(item.get("name", ""), {})
            if not item.get("logo") and base.get("logo"):
                item["logo"] = base["logo"]
            if not item.get("homepage") and base.get("homepage"):
                item["homepage"] = base["homepage"]
            merged.append(item)
        return merged

    if not RADIO_STATIONS_FILE.exists():
        return [dict(s) for s in DEFAULT_RADIO_STATIONS]
    try:
        with open(RADIO_STATIONS_FILE, encoding="utf-8") as f:
            stations = json.load(f)
        # An empty list is a valid config ("user removed all stations"); only
        # malformed/non-list JSON falls back to the built-in defaults.
        if isinstance(stations, list):
            return _merge_defaults(stations)
    except (json.JSONDecodeError, OSError):
        log.debug("Failed to load radio stations config, using defaults")
    return [dict(s) for s in DEFAULT_RADIO_STATIONS]


def save_radio_stations(stations: list[dict[str, str]]) -> bool:
    return _atomic_write_json(RADIO_STATIONS_FILE, stations)


def _radio_logo_cache_path(logo_url: str) -> Path:
    key = hashlib.md5(logo_url.encode("utf-8")).hexdigest()[:16]
    # Prefer png extension for cached files
    return RADIO_LOGO_CACHE_DIR / f"{key}.png"


_FAILED_LOGO_URLS: set[str] = set()
_MAX_FAILED_LOGO_URLS = 512
# url -> Event: lets duplicate callers wait for the in-flight download
# instead of getting a spurious None (which the UI records as "no logo").
_INFLIGHT_LOGO_URLS: dict[str, threading.Event] = {}
_LOGO_FETCH_LOCK = threading.Lock()


def _logo_failed(url: str) -> bool:
    with _LOGO_FETCH_LOCK:
        return url in _FAILED_LOGO_URLS


def _logo_mark_failed(url: str) -> None:
    with _LOGO_FETCH_LOCK:
        if len(_FAILED_LOGO_URLS) >= _MAX_FAILED_LOGO_URLS:
            _FAILED_LOGO_URLS.clear()
        _FAILED_LOGO_URLS.add(url)


def _logo_mark_ok(url: str) -> None:
    with _LOGO_FETCH_LOCK:
        _FAILED_LOGO_URLS.discard(url)


def fetch_radio_logo(logo_url: str, timeout: float = 8.0) -> Path | None:
    """Download a station logo to the local cache and return its path.

    Returns None if the logo cannot be fetched or requests/PIL are unavailable.
    Failed URLs are remembered for the session so dead hosts are not retried
    on every list rebind; transient errors get one retry. Concurrent callers
    for the same URL wait on the in-flight fetch and re-check the cache.
    """
    if not logo_url or not isinstance(logo_url, str):
        return None
    if not logo_url.startswith(("http://", "https://")):
        # Local path support
        p = Path(logo_url).expanduser()
        return p if p.is_file() else None
    if _logo_failed(logo_url):
        return None
    cache_path = _radio_logo_cache_path(logo_url)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    if not _validate_url_dns(logo_url):
        return None
    if not REQUESTS_AVAILABLE or not PIL_AVAILABLE:
        return None
    with _LOGO_FETCH_LOCK:
        event = _INFLIGHT_LOGO_URLS.get(logo_url)
        if event is None:
            event = threading.Event()
            _INFLIGHT_LOGO_URLS[logo_url] = event
            is_fetcher = True
        else:
            is_fetcher = False
    if not is_fetcher:
        # Another thread is downloading this logo; wait for it, then serve
        # the cache it populated (or give up if it failed).
        event.wait(timeout + 2.0)
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return cache_path
        return None
    try:
        RADIO_LOGO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        session = _get_safe_session()
        resp = None
        for attempt in range(2):
            try:
                resp = session.get(logo_url, timeout=timeout, verify=True, stream=True)
                break
            except requests.RequestException:
                if attempt == 1:
                    raise
                time.sleep(0.75)
        try:
            if resp.status_code != 200:
                if resp.status_code == 429 or resp.status_code >= 500:
                    # Rate-limited / server-side failures are transient:
                    # don't poison the session cache, retry next time.
                    log.debug(
                        "Transient logo fetch failure for %s: HTTP %s",
                        logo_url, resp.status_code,
                    )
                    return None
                # Dead endpoints are remembered too, not just exceptions, so
                # a 404 logo isn't re-fetched on every list rebind.
                _logo_mark_failed(logo_url)
                return None
            data = _read_response_capped(resp)
        finally:
            resp.close()
        if not data:
            return None
        img = Image.open(BytesIO(data))
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
        else:
            img = img.convert("RGB")
        img.thumbnail((128, 128), Image.Resampling.LANCZOS)
        # Temp file + rename: never let a reader see a partial PNG.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(RADIO_LOGO_CACHE_DIR),
            prefix=cache_path.name + ".",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "wb") as tmp_f:
                img.save(tmp_f, format="PNG", optimize=True)
            os.replace(tmp_name, cache_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        _logo_mark_ok(logo_url)
        return cache_path
    except (requests.RequestException, OSError, Image.UnidentifiedImageError) as e:
        _logo_mark_failed(logo_url)
        log.debug("Failed to fetch radio logo from %s: %s", logo_url, e)
        return None
    finally:
        with _LOGO_FETCH_LOCK:
            _INFLIGHT_LOGO_URLS.pop(logo_url, None)
        event.set()


def preload_radio_logos(stations: list[dict]) -> None:
    """Best-effort background preload of station logos into the cache."""
    if not REQUESTS_AVAILABLE or not PIL_AVAILABLE:
        return

    def _worker() -> None:
        for s in stations:
            url = (s or {}).get("logo") or ""
            if url:
                try:
                    fetch_radio_logo(url)
                except Exception as e:
                    log.debug("Radio logo preload failed: %s", e)

    threading.Thread(target=_worker, daemon=True, name="RadioLogoPreload").start()


@dataclass
class RadioStation:
    name: str = ""
    genre: str = ""
    url: str = ""
    logo: str = ""
    homepage: str = ""

    def to_dict(self) -> dict[str, str]:
        d = {"name": self.name, "genre": self.genre, "url": self.url}
        if self.logo:
            d["logo"] = self.logo
        if self.homepage:
            d["homepage"] = self.homepage
        return d

    @classmethod
    def from_dict(cls, data: dict[str, str]) -> RadioStation:
        return cls(
            name=data.get("name", ""),
            genre=data.get("genre", ""),
            url=data.get("url", ""),
            logo=data.get("logo", ""),
            homepage=data.get("homepage", ""),
        )

    @staticmethod
    def validate_url(url: str) -> bool:
        try:
            parsed = urlparse(url or "")
        except ValueError:
            return False
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
