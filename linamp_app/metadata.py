"""Shared mutagen-based audio tag and duration reads.

Centralises the ``mutagen.File(..., easy=True)`` parsing that was previously
duplicated (with subtly different results) in ``mpris``, ``playlist`` and
``coverart``.  Tag reads are cached by ``(path, mtime, size)`` so retagged
files don't serve stale metadata; duration reads are uncached file I/O and
are meant to run on worker threads.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from .deps import File

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrackTags:
    artist: str = ""
    album: str = ""
    title: str = ""


_TAGS_CACHE: dict[tuple[str, int, int], TrackTags] = {}
_TAGS_CACHE_MAX = 512


def read_track_tags(path: str) -> TrackTags:
    """Return artist/album/title tags for ``path``, cached by file stat.

    Returns an empty ``TrackTags`` on any failure (missing file, unsupported
    format, corrupt tags, mutagen unavailable).  Safe to call from any
    thread; the cache is a plain dict guarded by the GIL.
    """
    if not path or File is None:
        return TrackTags()
    try:
        st = os.stat(path)
        cache_key = (path, st.st_mtime_ns, st.st_size)
    except OSError:
        return TrackTags()
    cached = _TAGS_CACHE.get(cache_key)
    if cached is not None:
        return cached
    result = TrackTags()
    try:
        audio = File(path, easy=True)
        if audio is not None:

            def get(key: str) -> str:
                return str(audio.get(key, [""])[0] or "")

            result = TrackTags(
                artist=get("artist") or get("albumartist"),
                album=get("album"),
                title=get("title"),
            )
    except Exception:
        pass
    if len(_TAGS_CACHE) >= _TAGS_CACHE_MAX:
        _TAGS_CACHE.clear()
    _TAGS_CACHE[cache_key] = result
    return result


def read_track_duration(path: str) -> float:
    """Return track length in seconds, or 0.0 on any failure.

    Unlike :func:`read_track_tags` this is not cached — callers batch it on
    worker threads (see ``PlaylistController._schedule_duration_fill``).
    """
    if not path or File is None:
        return 0.0
    try:
        audio = File(path)
        return float(getattr(getattr(audio, "info", None), "length", 0.0) or 0.0)
    except Exception:
        return 0.0
