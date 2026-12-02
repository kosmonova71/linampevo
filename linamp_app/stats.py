"""Persistent per-track playback statistics (plays, seconds listened)."""

from __future__ import annotations

import heapq
import json
import logging
import time
from pathlib import Path
from typing import Any

from .constants import CONFIG_DIR
from .core import _atomic_write_json

log = logging.getLogger(__name__)

STATS_FILE = Path(CONFIG_DIR) / "playback_stats.json"
_MAX_TRACKS = 20000


class PlaybackStats:
    """JSON-backed store: ``{path: {plays, secs, last, title}}``."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else STATS_FILE
        self._data: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _load(self) -> None:
        try:
            if not self._path.exists():
                return
            with open(self._path, encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                for key, value in raw.items():
                    if not isinstance(value, dict):
                        continue
                    try:
                        self._data[str(key)] = {
                            "plays": int(value.get("plays", 0) or 0),
                            "secs": float(value.get("secs", 0.0) or 0.0),
                            "last": float(value.get("last", 0.0) or 0.0),
                            "title": str(value.get("title", "") or ""),
                        }
                    except (TypeError, ValueError):
                        # One malformed entry must not discard the whole file.
                        continue
        except Exception as e:
            log.info("Playback stats load failed: %s", e)
            self._data = {}

    def save(self) -> bool:
        if not self._dirty and self._path.exists():
            return True
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            ok = _atomic_write_json(self._path, self._data)
            if ok:
                self._dirty = False
            return ok
        except Exception as e:
            log.info("Playback stats save failed: %s", e)
            return False

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_play(self, path: str, title: str = "") -> None:
        if not path:
            return
        entry = self._entry(path)
        entry["plays"] = entry.get("plays", 0) + 1
        entry["last"] = time.time()
        if title:
            entry["title"] = title
        self._dirty = True

    def add_listen_time(self, path: str, seconds: float) -> None:
        if not path or seconds <= 0:
            return
        entry = self._entry(path)
        entry["secs"] = entry.get("secs", 0.0) + seconds
        self._dirty = True

    def _entry(self, path: str) -> dict[str, Any]:
        entry = self._data.get(path)
        if entry is None:
            if len(self._data) >= _MAX_TRACKS:
                # Drop the least-recently-played entries to bound the file.
                # nsmallest avoids materializing a full sort of all entries.
                oldest = heapq.nsmallest(
                    len(self._data) // 4,
                    self._data.items(),
                    key=lambda kv: kv[1].get("last", 0.0),
                )
                for key, _ in oldest:
                    self._data.pop(key, None)
            entry = {"plays": 0, "secs": 0.0, "last": 0.0, "title": ""}
            self._data[path] = entry
        return entry

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get(self, path: str) -> dict[str, Any]:
        return self._data.get(path) or {"plays": 0, "secs": 0.0, "last": 0.0, "title": ""}

    def plays(self, path: str) -> int:
        return int(self.get(path).get("plays", 0))

    def seconds(self, path: str) -> float:
        return float(self.get(path).get("secs", 0.0))

    def rank_items(self, items: list, key: str) -> list:
        """Return *items* sorted by a smart-playlist criterion.

        ``key`` is one of ``most_played``, ``recently_played``,
        ``least_played``, ``never_played``.
        """

        def path_of(item) -> str:
            return getattr(item, "path", "") or (
                item.get("path", "") if isinstance(item, dict) else ""
            )

        def plays_of(item) -> int:
            return self.plays(path_of(item))

        def last_of(item) -> float:
            return float(self.get(path_of(item)).get("last", 0.0))

        if key == "most_played":
            return sorted(items, key=lambda i: (-plays_of(i), -last_of(i)))
        if key == "recently_played":
            return sorted(items, key=last_of, reverse=True)
        if key == "least_played":
            return sorted(items, key=lambda i: (plays_of(i), last_of(i)))
        if key == "never_played":
            return [i for i in items if plays_of(i) == 0]
        return list(items)
