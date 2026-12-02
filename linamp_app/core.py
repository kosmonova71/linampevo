"""Shared helpers for podcast/feed fetching and on-disk state.

This module is imported by :mod:`linamp_app.podcasts`; it must not import
anything from ``podcasts`` or the UI layer.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from .constants import CACHE_DIR, CONFIG_DIR
from .deps import (
    PIL_AVAILABLE,
    REQUESTS_AVAILABLE,
    BytesIO,
    Image,
    requests,
)

log = logging.getLogger(__name__)

_PODCAST_STATE_LOCK = threading.Lock()

MAX_EPISODES_PER_FEED = 500
MAX_FEED_CONTENT_SIZE = 10 * 1024 * 1024  # 10 MiB
MAX_REMOTE_BYTES = 8 * 1024 * 1024  # 8 MiB for images/other binary fetches

try:
    import defusedxml.ElementTree as DefusedET  # noqa: F401  (re-exported)
except ImportError as e:
    # Podcast feeds are untrusted XML; the stdlib parser permits entity
    # expansion (billion-laughs).  defusedxml is a declared dependency, so
    # a missing install is a broken environment — fail loudly instead of
    # silently downgrading the parser's security.
    raise RuntimeError(
        "defusedxml is required for safe podcast feed parsing"
    ) from e

PODCASTS_CONFIG_DIR = CONFIG_DIR / "podcasts"
PODCASTS_FILE = CONFIG_DIR / "podcasts.json"
PODCAST_EPISODES_DIR = CONFIG_DIR / "podcast_episodes"
PODCAST_STATE_JOURNAL = PODCASTS_CONFIG_DIR / "state.journal"
PODCAST_ART_CACHE_DIR = CACHE_DIR / "podcast_art"

_SAFE_FEED_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$")


def _linamp_attr(name: str, default):
    """Resolve *name* on the podcasts module (or package) for test overrides."""
    for mod_name in ("linamp_app.podcasts", "linamp_app"):
        mod = sys.modules.get(mod_name)
        if mod is not None and hasattr(mod, name):
            return getattr(mod, name)
    return default


def _is_safe_feed_id(feed_id: str) -> bool:
    """Feed IDs become filenames; reject anything path-like."""
    if not feed_id or not isinstance(feed_id, str):
        return False
    if ".." in feed_id or "/" in feed_id or "\\" in feed_id:
        return False
    return bool(_SAFE_FEED_ID_RE.match(feed_id))


def _fsync_dir(dir_path) -> None:
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _atomic_write_json(path, data) -> bool:
    """Write *data* as JSON via a temp file + rename, fsyncing the directory."""
    path = Path(path)
    tmp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
        return True
    except (OSError, TypeError, ValueError) as e:
        log.debug("Atomic JSON write failed for %s: %s", path, e)
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False


def _image_cache_path(url: str, cache_dir) -> Path:
    """Deterministic cache path for a remote image URL.

    ``fetch_image_to_cache`` always re-encodes to PNG, so the cache
    extension is always ``.png`` regardless of the source format.
    """
    key = hashlib.md5(url.encode("utf-8")).hexdigest()[:24]
    return Path(cache_dir) / f"{key}.png"


_DNS_CACHE_TTL = 300.0  # seconds
_DNS_CACHE_MAX = 512
_dns_cache: dict[str, tuple[float, list[str]]] = {}
_dns_cache_lock = threading.Lock()


def is_dns_cache_enabled() -> bool:
    """Whether hostname -> IP resolutions are memoised in memory."""
    return True


def _public_ips_for_host(hostname: str) -> list[str]:
    """Return the global IP addresses *hostname* resolves to (may be empty).

    Never raises: DNS failures (``gaierror``, timeouts, NXDOMAIN) and any
    other resolution error yield ``[]``.  Successful lookups are cached for
    ``_DNS_CACHE_TTL`` seconds when :func:`is_dns_cache_enabled`.
    """
    if is_dns_cache_enabled():
        now = time.monotonic()
        with _dns_cache_lock:
            entry = _dns_cache.get(hostname)
            if entry is not None and entry[0] > now:
                return list(entry[1])
    try:
        for attempt in range(2):
            try:
                infos = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
                break
            except socket.gaierror as exc:
                # EAI_AGAIN is the transient stub-resolver blip; retry once.
                if exc.errno == getattr(socket, "EAI_AGAIN", None) and attempt == 0:
                    time.sleep(0.15)
                    continue
                raise
    except Exception:
        return []
    ips: list[str] = []
    for info in infos:
        raw = info[4][0]
        try:
            ip = ipaddress.ip_address(raw)
        except ValueError:
            continue
        if ip.is_global:
            text = str(ip)
            if text not in ips:
                ips.append(text)
    if ips and is_dns_cache_enabled():
        with _dns_cache_lock:
            if len(_dns_cache) >= _DNS_CACHE_MAX:
                _dns_cache.clear()
            _dns_cache[hostname] = (time.monotonic() + _DNS_CACHE_TTL, ips)
    return ips


def _validate_url_dns(url: str) -> bool:
    """Accept only http(s) URLs whose host resolves to public addresses.

    Never raises: malformed URLs, resolution failures, and non-public
    addresses all evaluate to ``False``.
    """
    try:
        parsed = urlparse(url or "")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        hostname = parsed.hostname
        if not hostname:
            return False
        return bool(_public_ips_for_host(hostname))
    except Exception:
        return False


if REQUESTS_AVAILABLE:
    from requests.adapters import HTTPAdapter
    from requests.utils import select_proxy

    class _PinnedHostAdapter(HTTPAdapter):
        """Connect to a pre-validated IP while keeping the original hostname.

        The pool is keyed on the resolved IP, but ``server_hostname`` and
        ``assert_hostname`` preserve TLS SNI and certificate verification
        against the real host, and the prepared ``Host`` header is untouched.
        This closes the DNS-rebinding TOCTOU window between validation and
        connect. Proxied requests fall back to the default adapter path.
        """

        def get_connection(self, url, proxies=None):
            if proxies and select_proxy(url, proxies):
                return super().get_connection(url, proxies)
            parsed = urlparse(url)
            scheme = (parsed.scheme or "http").lower()
            host = parsed.hostname
            if not host:
                raise requests.ConnectionError(f"No host in URL: {url}")
            try:
                port = parsed.port or (443 if scheme == "https" else 80)
            except ValueError:
                raise requests.ConnectionError(f"Invalid port in URL: {url}") from None
            ips = _public_ips_for_host(host)
            if not ips:
                raise requests.ConnectionError(
                    f"Host does not resolve to a public address: {host}"
                )
            ip = ips[0]
            pinned_host = f"[{ip}]" if ":" in ip else ip
            request_context = {
                "scheme": scheme,
                "host": pinned_host,
                "port": port,
            }
            if scheme == "https":
                request_context["server_hostname"] = host
                request_context["assert_hostname"] = host
            return self.poolmanager.connection_from_context(request_context)


_SAFE_SESSION = None
_SAFE_SESSION_LOCK = threading.Lock()


def _get_safe_session():
    """Shared session for ``_safe_http_get`` so connections are reused."""
    global _SAFE_SESSION
    if _SAFE_SESSION is None:
        with _SAFE_SESSION_LOCK:
            if _SAFE_SESSION is None:
                session = requests.Session()
                session.mount("http://", _PinnedHostAdapter())
                session.mount("https://", _PinnedHostAdapter())
                session.headers.update(
                    {
                        "User-Agent": (
                            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                            "LinAmp/1.0"
                        )
                    }
                )
                _SAFE_SESSION = session
    return _SAFE_SESSION


def _safe_http_get(url: str, timeout=15.0, stream: bool = False, **kwargs):
    """GET *url* with a browser UA; returns the response or None on failure."""
    if not _validate_url_dns(url):
        log.warning("HTTP GET blocked by URL validation: %s", url)
        return None
    if not REQUESTS_AVAILABLE:
        return None
    try:
        return _get_safe_session().get(
            url, timeout=timeout, stream=stream, verify=True, **kwargs
        )
    except requests.RequestException as e:
        log.debug("HTTP GET failed for %s: %s", url, e)
        return None


def _read_response_capped(resp, max_bytes: int = MAX_REMOTE_BYTES) -> bytes | None:
    """Read a streaming response body, returning None if it exceeds *max_bytes*.

    The response must have been fetched with ``stream=True``.  This bounds
    memory use when a remote host serves an oversized or endless body.
    """
    chunks = []
    total = 0
    try:
        for chunk in resp.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > max_bytes:
                return None
            chunks.append(chunk)
    except requests.RequestException:
        return None
    return b"".join(chunks)


def fetch_image_to_cache(
    url: str,
    cache_dir,
    size: tuple[int, int] = (300, 300),
    timeout: float = 8.0,
) -> Path | None:
    """Download *url* to *cache_dir* (resized via PIL) and return the path."""
    if not url or not isinstance(url, str):
        return None
    if not url.startswith(("http://", "https://")):
        # Feed-supplied artwork may be a local path; only accept image
        # files so a hostile feed can't point the app at arbitrary files.
        p = Path(url).expanduser()
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}:
            return None
        return p if p.is_file() else None
    if not REQUESTS_AVAILABLE or not PIL_AVAILABLE:
        return None
    cache_path = _image_cache_path(url, cache_dir)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path
    try:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        resp = _safe_http_get(url, timeout=timeout, stream=True)
        if resp is None:
            return None
        try:
            if resp.status_code != 200:
                return None
            data = _read_response_capped(resp)
        finally:
            resp.close()
        if not data:
            return None
        try:
            img = Image.open(BytesIO(data))
            img.load()
        except Exception:
            return None
        if img.mode in ("RGBA", "LA", "P"):
            img = img.convert("RGBA")
        else:
            img = img.convert("RGB")
        img.thumbnail(size, Image.Resampling.LANCZOS)
        # Write via a temp file + rename: a concurrent reader must never
        # observe a partially-written PNG as a valid cache entry.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(Path(cache_dir)), prefix=cache_path.name + ".", suffix=".tmp"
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
        return cache_path
    except (OSError, ValueError) as e:
        log.debug("Image cache fetch failed for %s: %s", url, e)
        return None
