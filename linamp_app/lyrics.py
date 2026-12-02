"""Synced-lyrics (.lrc) parsing, local lookup, and LRCLIB fetching."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass

from .core import _safe_http_get
from .deps import REQUESTS_AVAILABLE

log = logging.getLogger(__name__)

# [mm:ss], [mm:ss.xx], [hh:mm:ss] and [hh:mm:ss.xx] are all accepted; the
# hour group is optional so plain mm:ss files keep working.
_LRC_LINE_RE = re.compile(
    r"\[(?:(\d{1,3}):)?(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]"
)


@dataclass
class LyricLine:
    time_sec: float
    text: str


def parse_lrc(text: str) -> list[LyricLine]:
    """Parse LRC content into sorted (time, text) lines.

    Handles ``[mm:ss]``, ``[mm:ss.xx]`` and ``[mm:ss.xxx]`` stamps, including
    lines carrying several stamps (each stamp yields its own entry).
    """
    lines: list[LyricLine] = []
    for raw in text.splitlines():
        stamps = _LRC_LINE_RE.findall(raw)
        if not stamps:
            continue
        # Strip every timestamp tag plus common metadata tags.
        body = _LRC_LINE_RE.sub("", raw).strip()
        if not body:
            continue
        for hours, minutes, seconds, frac in stamps:
            frac_val = float(f"0.{frac.ljust(3, '0')}") if frac else 0.0
            t = (
                (int(hours) * 3600 if hours else 0)
                + int(minutes) * 60
                + int(seconds)
                + frac_val
            )
            lines.append(LyricLine(time_sec=t, text=body))
    lines.sort(key=lambda ln: ln.time_sec)
    return lines


def find_local_lrc(audio_path: str) -> str | None:
    """Look for a .lrc file next to the audio file (same stem)."""
    if not audio_path:
        return None
    directory = os.path.dirname(os.path.abspath(audio_path))
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    for candidate in (f"{stem}.lrc", f"{stem}.LRC"):
        path = os.path.join(directory, candidate)
        if os.path.isfile(path):
            return path
    return None


def _strip_artist(title: str) -> str:
    """Best-effort 'Artist - Title' split for tagless files."""
    for sep in (" - ", " – ", " — ", "::"):  # noqa: RUF001 - unicode dashes are intentional
        if sep in title:
            left, right = title.split(sep, 1)
            return left.strip(), right.strip()
    return "", title.strip()


def _record_to_lyrics(data: dict) -> tuple[list[LyricLine], str] | None:
    """Extract lyrics from an LRCLIB record (``/api/get`` or search hit)."""
    if data.get("instrumental"):
        return None
    synced = data.get("syncedLyrics") or ""
    if synced:
        lines = parse_lrc(synced)
        if lines:
            return lines, "synced"
    plain = (data.get("plainLyrics") or "").strip()
    if plain:
        return [LyricLine(time_sec=0.0, text=plain)], "plain"
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _search_score(rec: dict, artist: str, duration_sec: float) -> tuple:
    """Rank a search result: synced lyrics, artist match, closest duration."""
    has_synced = bool(rec.get("syncedLyrics"))
    want, got = _norm(artist), _norm(rec.get("artistName") or "")
    artist_match = bool(want and got and (want == got or want in got or got in want))
    try:
        dur = float(rec.get("duration") or 0)
        dur_diff = abs(dur - duration_sec) if duration_sec > 0 and dur > 0 else 0.0
    except (TypeError, ValueError):
        dur_diff = 0.0
    return (has_synced, artist_match, -dur_diff)


def fetch_lyrics(
    artist: str,
    title: str,
    duration_sec: float = 0.0,
    album: str = "",
    timeout: float = 8.0,
) -> tuple[list[LyricLine], str] | None:
    """Query LRCLIB for synced lyrics.

    Returns ``(lines, source)`` where source is ``"synced"`` or ``"plain"``,
    or ``None`` when nothing usable came back. ``plain`` results are wrapped
    as a single untimed block so the UI can still show them.

    ``/api/get`` requires all of track/artist/album/duration, so it is only
    used for exact lookups; partial metadata falls back to ``/api/search``.
    """
    if not REQUESTS_AVAILABLE or not (artist or title):
        return None
    headers = {"User-Agent": "linamp/0.1 (+https://devin.ai)"}
    exact = bool(artist and title and album and duration_sec and duration_sec > 0)
    try:
        if exact:
            resp = _safe_http_get(
                "https://lrclib.net/api/get",
                params={
                    "track_name": title,
                    "artist_name": artist,
                    "album_name": album,
                    "duration": int(duration_sec),
                },
                timeout=timeout,
                headers=headers,
            )
            try:
                if resp is not None and resp.status_code != 404:
                    # A non-404 error (500, timeout-ish responses) shouldn't
                    # skip the /api/search fallback — treat it like a miss.
                    try:
                        resp.raise_for_status()
                        result = _record_to_lyrics(resp.json())
                    except Exception:
                        result = None
                    if result is not None:
                        return result
            finally:
                if resp is not None:
                    resp.close()
        search_params = {"track_name": title}
        if artist:
            search_params["artist_name"] = artist
        if album:
            search_params["album_name"] = album
        resp = _safe_http_get(
            "https://lrclib.net/api/search",
            params=search_params,
            timeout=timeout,
            headers=headers,
        )
        try:
            if resp is None or resp.status_code == 404:
                return None
            resp.raise_for_status()
            data = resp.json()
        finally:
            if resp is not None:
                resp.close()
    except Exception as e:
        log.info("LRCLIB fetch failed for %r - %r: %s", artist, title, e)
        return None

    if not isinstance(data, list):
        return _record_to_lyrics(data)
    candidates = [r for r in data if isinstance(r, dict) and not r.get("instrumental")]
    candidates.sort(key=lambda r: _search_score(r, artist, duration_sec), reverse=True)
    for rec in candidates:
        result = _record_to_lyrics(rec)
        if result is not None:
            return result
    return None


def guess_artist_title(item_path: str, item_title: str) -> tuple[str, str]:
    """Return (artist, title) using tags when available, else filename."""
    artist, _album, tag_title = "", "", ""
    try:
        from .mpris import _read_audio_tags

        artist, _album, tag_title = _read_audio_tags(item_path)
    except Exception:
        pass
    title = tag_title or item_title or os.path.basename(item_path or "")
    if not artist and title:
        artist, title = _strip_artist(title)
    return artist or "", title or item_title
