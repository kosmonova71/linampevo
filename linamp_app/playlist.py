"""Playlist state, persistence, and track navigation.

Mixed into the window; see :mod:`linamp_app.audio` for the mixin rationale.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .constants import (
    AUDIO_EXTENSIONS,
    CONFIG_DIR,
    COVER_CACHE_DIR,
)
from .core import _atomic_write_json
from .coverart import (
    CoverArt,
    download_cover_for_audio,
    extract_cover_art,
)
from .deps import COVER_DOWNLOAD_AVAILABLE, GLib
from .metadata import read_track_duration
from .playlist_model import PlaylistItem

log = logging.getLogger(__name__)

_SMART_KINDS = {
    "most_played": "Most Played",
    "recently_played": "Recently Played",
    "least_played": "Least Played",
    "never_played": "Never Played",
}


class PlaylistController:
    """Owns ``self.playlist`` and everything that reads or writes it."""

    def _invalidate_playlist_index(self) -> None:
        self._playlist_realpaths = None

    def _existing_realpaths(self) -> set:
        """Real paths of current playlist entries, cached until mutation.

        ``add_to_playlist`` runs this dedup on every call; rebuilding the
        set costs one ``realpath`` per playlist entry, so cache it and let
        ``_invalidate_playlist_index`` (called on every playlist mutation)
        drop it. The returned set is shared — callers may add to it.
        """
        cached = getattr(self, "_playlist_realpaths", None)
        if cached is not None:
            return cached
        paths = set()
        for item in getattr(self, "playlist", []) or []:
            item_path = getattr(item, "path", None) or (
                item.get("path") if isinstance(item, dict) else None
            )
            if not item_path:
                continue
            try:
                paths.add(os.path.realpath(item_path))
            except OSError:
                paths.add(os.path.abspath(item_path))
        self._playlist_realpaths = paths
        return paths

    def add_to_playlist(self, file_paths):
        added_items = []
        existing_paths = self._existing_realpaths()
        for path in file_paths:
            try:
                normalized_path = os.path.abspath(os.path.expanduser(str(path)))
                if "\0" in normalized_path:
                    continue
                real_path = os.path.realpath(normalized_path)
                # isfile() stats once and is False for missing paths too.
                if not os.path.isfile(real_path):
                    continue
                if real_path.startswith(("/proc/", "/sys/")):
                    continue
                # Only audio files belong in the playlist; drag-drop and
                # argv entries bypass the m3u reader's extension filter.
                if os.path.splitext(real_path)[1].lower() not in AUDIO_EXTENSIONS:
                    continue
                if real_path in existing_paths:
                    continue
                existing_paths.add(real_path)
            except (OSError, ValueError):
                continue
            item = PlaylistItem(path=normalized_path, title=os.path.basename(normalized_path))
            self.playlist.append(item)
            backup = getattr(self, "_smart_backup", None)
            if backup is not None:
                backup.append(item)
            added_items.append(item)
        if hasattr(self, "playlist_tab") and added_items:
            store = self.playlist_tab.playlist_store
            rows = [f"{item.title}|{item.id}" for item in added_items]
            splice = getattr(store, "splice", None)
            if callable(splice):
                store.splice(store.get_n_items(), 0, rows)
            else:
                for row in rows:
                    store.append(row)
            self.playlist_tab.update_statistics()
            self._invalidate_playlist_index()
        if added_items:
            # New indices must enter the shuffle order; the lazy regenerate
            # in get_next_shuffled_index only fires on an empty list.
            self.shuffled_indices = []
            self._schedule_playlist_save()
            self._schedule_duration_fill(added_items)

    def add_folder_to_playlist(self, folder_path):
        try:
            normalized_path = os.path.abspath(os.path.expanduser(str(folder_path)))
            if "\0" in normalized_path:
                return
            if not os.path.exists(normalized_path) or not os.path.isdir(normalized_path):
                return
        except (OSError, ValueError):
            return
        GLib.idle_add(
            self.set_status_message, f"Scanning folder: {os.path.basename(normalized_path)}..."
        )
        # Snapshot the current paths cheaply (attribute access only); the
        # realpath() syscall-per-component work happens on the scan thread.
        existing_snapshot = [
            getattr(item, "path", "")
            or (item.get("path", "") if isinstance(item, dict) else "")
            for item in getattr(self, "playlist", []) or []
        ]

        # Snapshot whether the playlist was empty so the scan completion can
        # autoplay the first track — matching the immediate-play behaviour of
        # file adds, which the async folder scan would otherwise skip.
        autoplay = not getattr(self, "playlist", None)

        def scan_folder():
            candidates = []
            errors = []
            try:
                for root, dirs, files in os.walk(normalized_path):
                    dirs[:] = [d for d in dirs if not d.startswith(".")]
                    for file in files:
                        try:
                            file_path = os.path.join(root, file)
                            file_ext = os.path.splitext(file)[1].lower()
                            if file_ext in AUDIO_EXTENSIONS:
                                rel_path = os.path.relpath(file_path, normalized_path)
                                title = rel_path if rel_path != file_path else file
                                item = PlaylistItem(path=file_path, title=title)
                                try:
                                    real = os.path.realpath(item.path)
                                except OSError:
                                    real = os.path.abspath(item.path)
                                candidates.append((item, real))
                        except (OSError, ValueError) as e:
                            errors.append(f"{file}: {e}")
            except (OSError, PermissionError) as e:
                errors.append(f"Scan failed: {e}")
            # Dedup against the playlist snapshot and within the batch here,
            # off the UI thread — for large libraries this was thousands of
            # realpath calls blocking the main loop.
            seen = set()
            for path in existing_snapshot:
                if not path:
                    continue
                try:
                    seen.add(os.path.realpath(path))
                except OSError:
                    seen.add(os.path.abspath(path))
            added_items = []
            added_reals = []
            for item, real in candidates:
                if real in seen:
                    continue
                seen.add(real)
                added_items.append(item)
                added_reals.append(real)
            if getattr(self, "_cleanup_in_progress", False) or getattr(
                self, "_cleanup_complete", False
            ):
                return
            GLib.idle_add(
                self._on_folder_scan_complete, added_items, added_reals, errors, autoplay
            )

        thread = threading.Thread(target=scan_folder, daemon=True)
        thread.start()

    def _on_folder_scan_complete(self, added_items, added_reals, errors=None, autoplay=False):
        if getattr(self, "_cleanup_in_progress", False) or getattr(
            self, "_cleanup_complete", False
        ):
            return False
        errors = errors or []
        # Files added while the scan was running aren't in the thread's
        # snapshot; re-check against the live (cached) realpath set so the
        # same file can't land in the playlist twice. Real paths were
        # computed on the scan thread, so this is set lookups only.
        if added_items and added_reals:
            existing = self._existing_realpaths()
            kept = [
                (item, real)
                for item, real in zip(added_items, added_reals, strict=True)
                if real not in existing
            ]
            for _, real in kept:
                existing.add(real)
            added_items = [item for item, _ in kept]
        if added_items:
            self.playlist.extend(added_items)
            backup = getattr(self, "_smart_backup", None)
            if backup is not None:
                backup.extend(added_items)
            if hasattr(self, "playlist_tab"):
                store = self.playlist_tab.playlist_store
                rows = [f"{item.title}|{item.id}" for item in added_items]
                splice = getattr(store, "splice", None)
                if callable(splice):
                    store.splice(store.get_n_items(), 0, rows)
                else:
                    for row in rows:
                        store.append(row)
                self.playlist_tab.update_statistics()
                self._invalidate_playlist_index()
            self.shuffled_indices = []
            self._schedule_playlist_save()
            self._schedule_duration_fill(added_items)
            suffix = f" ({len(errors)} skipped)" if errors else ""
            GLib.idle_add(
                self.set_status_message,
                f"Added {len(added_items)} tracks to playlist{suffix}",
            )
            # Only autoplay when the playlist was empty at scan start AND
            # nothing has started playing since (e.g. the user hit play on
            # another track while the folder was still scanning).
            if (
                autoplay
                and not getattr(self, "playing", False)
                and getattr(self, "current_track", -1) < 0
            ):
                self.play_track(0)
        else:
            GLib.idle_add(self.set_status_message, "No audio files found in folder")
        return None

    def _schedule_duration_fill(self, items):
        """Backfill ``PlaylistItem.duration`` via mutagen on a worker thread.

        Tag parsing is file I/O, so it stays off the UI thread; results are
        applied on the main loop and persisted by the next playlist save.
        """
        targets = [
            item
            for item in items
            if isinstance(item, PlaylistItem) and not item.duration and item.path
        ]
        if not targets:
            return
        executor = getattr(self, "_duration_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=2)
            self._duration_executor = executor

        # Chunk the targets so both pool workers stay busy; a single task
        # would serialize all tag parsing onto one thread.
        chunk_size = max(1, (len(targets) + 7) // 8)

        def fill(chunk):
            filled = []
            for item in chunk:
                length = read_track_duration(item.path)
                if length > 0:
                    item.duration = int(length)
                    filled.append(item)
            if filled:
                GLib.idle_add(self._on_durations_filled, filled)

        for i in range(0, len(targets), chunk_size):
            executor.submit(fill, targets[i : i + chunk_size])

    def _on_durations_filled(self, items):
        if getattr(self, "_cleanup_in_progress", False) or getattr(
            self, "_cleanup_complete", False
        ):
            return False
        wanted = {id(item) for item in items}
        playlist = getattr(self, "playlist", None) or []
        store = getattr(getattr(self, "playlist_tab", None), "playlist_store", None)
        for i, it in enumerate(playlist):
            if id(it) not in wanted:
                continue
            if store is not None:
                try:
                    store.emit("items-changed", i, 1, 1)
                except (TypeError, ValueError):
                    pass
        tab = getattr(self, "playlist_tab", None)
        if tab is not None and hasattr(tab, "update_statistics"):
            tab.update_statistics()
        return False

    def _schedule_playlist_save(self):
        """Debounced playlist save - only writes after 2 seconds of no changes."""
        if hasattr(self, "_playlist_save_timer") and self._playlist_save_timer:
            self._safe_source_remove(self._playlist_save_timer)
        self._playlist_save_timer = GLib.timeout_add(2000, self._do_playlist_save)
        if not hasattr(self, "_active_timers"):
            self._active_timers = set()
        self._active_timers.add(self._playlist_save_timer)

    def _do_playlist_save(self):
        self.save_playlist()
        self._active_timers.discard(self._playlist_save_timer)
        self._playlist_save_timer = 0
        return False

    def save_playlist(self, filepath: str | None = None) -> bool:
        if not hasattr(self, "playlist"):
            return False
        if not filepath:
            filepath = os.path.join(str(CONFIG_DIR), "playlist.json")
        else:
            filepath = os.path.abspath(os.path.expanduser(filepath))
        playlist_data = []
        # Persist the full playlist even while a smart view is active.
        source = getattr(self, "_smart_backup", None) or self.playlist
        # One stat() per entry; for large playlists run the checks on a
        # thread pool so the (debounced) save doesn't stall the UI thread.
        if len(source) > 64:
            candidates = [
                item
                for item in source
                if hasattr(item, "to_dict") and callable(item.to_dict)
            ]
            workers = min(32, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flags = list(pool.map(lambda it: bool(it.path) and os.path.exists(it.path), candidates))
            return _atomic_write_json(
                filepath,
                [item.to_dict() for item, ok in zip(candidates, flags, strict=True) if ok],
            )
        for item in source:
            if (
                hasattr(item, "to_dict")
                and callable(item.to_dict)
                and hasattr(item, "path")
                and item.path
                and os.path.exists(item.path)
            ):
                playlist_data.append(item.to_dict())
        return _atomic_write_json(filepath, playlist_data)

    def load_playlist(self, filepath: str | None = None) -> bool:
        if not filepath:
            playlist_dir = str(CONFIG_DIR)
            filepath = os.path.join(playlist_dir, "playlist.json")
        else:
            filepath = os.path.abspath(os.path.expanduser(filepath))
        if not os.path.exists(filepath):
            return False
        if not os.access(filepath, os.R_OK):
            return False
        try:
            with open(filepath, encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    return False
            if not isinstance(data, list):
                return False
            if len(data) > 100000:
                return False
        except OSError:
            return False
        candidates = []
        invalid_items = 0
        for item_data in data:
            if not isinstance(item_data, dict):
                invalid_items += 1
                continue
            try:
                candidates.append(PlaylistItem.from_dict(item_data))
            except ValueError:
                invalid_items += 1
        # Existence checks are one stat() per entry; for large playlists run
        # them on a thread pool so startup isn't serialized on the disk.
        if len(candidates) > 64:
            workers = min(32, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flags = list(pool.map(PlaylistItem.exists, candidates))
            playlist = [item for item, ok in zip(candidates, flags, strict=True) if ok]
        else:
            playlist = [item for item in candidates if item.exists()]
        if invalid_items > 0:
            log.debug(
                "Skipped %d invalid playlist entries in %s", invalid_items, filepath
            )
        self.playlist = playlist
        self._invalidate_playlist_index()
        # A loaded playlist has different positions; any saved shuffle order
        # would point at the wrong tracks.
        self.shuffled_indices = []
        if hasattr(self, "playlist_tab") and self.playlist_tab:
            self._clear_playlist_store()
            self._update_playlist_display()
            # Rebuild the tab's ID->item index so Remove/durations/now-playing
            # work on a restored playlist.
            self.playlist_tab.update_statistics()
        return len(playlist) > 0

    def cleanup_invalid_tracks(self):
        if not self.playlist:
            return
        original_count = len(self.playlist)
        # item.exists() is a stat() per entry; for large playlists run the
        # checks on a thread pool instead of serially on the UI thread.
        if len(self.playlist) > 64:
            workers = min(32, os.cpu_count() or 4)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                flags = list(pool.map(lambda it: it.exists(), self.playlist))
            valid_tracks = [item for item, ok in zip(self.playlist, flags, strict=True) if ok]
        else:
            valid_tracks = [item for item in self.playlist if item.exists()]
        if len(valid_tracks) != original_count:
            self.playlist = valid_tracks
            backup = getattr(self, "_smart_backup", None)
            if backup is not None:
                backup[:] = [
                    item for item in backup
                    if not hasattr(item, "exists") or item.exists()
                ]
            self._invalidate_playlist_index()
            self.shuffled_indices = []
            self._update_playlist_display()
            if hasattr(self, "playlist_tab") and self.playlist_tab:
                self.playlist_tab.update_statistics()
            self._schedule_playlist_save()
            self.set_status_message(f"Removed {original_count - len(valid_tracks)} invalid tracks")

    def _clear_playlist_store(self) -> bool:
        if not hasattr(self, "playlist_tab") or not hasattr(self.playlist_tab, "playlist_store"):
            return False
        store = self.playlist_tab.playlist_store
        store.freeze_notify()
        if hasattr(store, "splice") and callable(store.splice):
            store.splice(0, store.get_n_items(), [])
        else:
            while store.get_n_items() > 0:
                store.remove(store.get_n_items() - 1)
        store.thaw_notify()
        return True

    def _update_playlist_display(self) -> bool:
        if not hasattr(self, "playlist_tab") or not hasattr(self.playlist_tab, "playlist_store"):
            return False
        store = self.playlist_tab.playlist_store
        if not self.playlist:
            self._clear_playlist_store()
            return True
        store.freeze_notify()
        current_count = store.get_n_items()
        display_names = []
        for item in self.playlist:
            if isinstance(item, PlaylistItem):
                display_names.append(f"{item.get_display_name()}|{item.id}")
            elif isinstance(item, dict):
                title = item.get("title") or os.path.basename(item.get("path", ""))
                path = item.get("path", "")
                track_id = (
                    item.get("id") or hashlib.md5(f"{path}:{title}".encode()).hexdigest()[:16]
                )
                display_names.append(f"{title}|{track_id}")
            else:
                s = str(item)
                track_id = hashlib.md5(s.encode()).hexdigest()[:16]
                display_names.append(f"{s}|{track_id}")
        # Replace the whole store: removals can happen at arbitrary
        # positions, so tail-truncation would desync the display.
        if hasattr(store, "splice") and callable(store.splice):
            store.splice(0, current_count, display_names)
        else:
            while store.get_n_items() > 0:
                store.remove(store.get_n_items() - 1)
            for name in display_names:
                store.append(name)
        store.thaw_notify()
        return True

    def play_track(self, index):
        if 0 <= index < len(self.playlist):
            item = self.playlist[index]
            path = getattr(item, "path", None) or (
                item.get("path") if isinstance(item, dict) else None
            )
            title = getattr(item, "title", None) or (
                item.get("title") if isinstance(item, dict) else None
            )
            if path and self.play_file(path, title):
                self.current_track = index
                stats = getattr(self, "_stats", None)
                if stats is not None:
                    try:
                        stats.record_play(path, title or "")
                    except Exception:
                        pass
                self.save_settings_on_track_change()
                if self.shuffle_mode and index in self.shuffled_indices:
                    self.shuffle_position = self.shuffled_indices.index(index)
                if hasattr(self, "playlist_tab") and hasattr(
                    self.playlist_tab, "select_track"
                ):
                    self.playlist_tab.select_track(index)
                self._load_cover_art_for_track(item)
                return True
        return False

    def _load_cover_art_for_track(self, item):
        if not hasattr(self, "player_tab") or not hasattr(self.player_tab, "cover_art_widget"):
            return
        item_path = getattr(item, "path", None) or (
            item.get("path") if isinstance(item, dict) else ""
        )
        if not item_path:
            return
        cover_widget = self.player_tab.cover_art_widget
        current_audio_path = cover_widget.current_cover_path
        if current_audio_path:
            if current_audio_path.startswith(str(COVER_CACHE_DIR)):
                try:
                    cache_filename = Path(current_audio_path).name
                    cache_key = cache_filename.split(".")[0]
                    item_cache_key = CoverArt.get_cache_key(item_path)
                    if cache_key == item_cache_key:
                        return
                except (OSError, ValueError):
                    log.debug(
                        "Cover art cache check failed for %s: %s", item_path, sys.exc_info()[1]
                    )
            elif current_audio_path == item_path:
                return
        allow_download = getattr(self, "auto_download_covers", False)

        # Tag parsing and cache reads do file I/O; keep them off the UI
        # thread. A generation counter drops results for superseded tracks.
        gen = getattr(self, "_cover_art_gen", 0) + 1
        self._cover_art_gen = gen

        def extract_and_load():
            try:
                cover, _cache_path = extract_cover_art(item_path)
            except Exception:
                log.debug(
                    "Cover extraction failed for %s", item_path, exc_info=True
                )
                cover = None
            GLib.idle_add(
                self._apply_cover_art_result,
                gen,
                cover,
                item_path,
                cover_widget,
                allow_download,
            )

        if getattr(self, "_cover_executor", None) is None:
            self._cover_executor = ThreadPoolExecutor(max_workers=2)
        self._cover_executor.submit(extract_and_load)

    def _apply_cover_art_result(self, gen, cover, item_path, cover_widget, allow_download):
        """Main-thread cover application; ignores stale (superseded) results."""
        if getattr(self, "_cleanup_in_progress", False) or getattr(
            self, "_cleanup_complete", False
        ):
            return False
        if gen != getattr(self, "_cover_art_gen", 0):
            return False
        if cover:
            cover_widget.load_cover(cover, item_path)
            return False
        if allow_download:
            if getattr(self, "_download_executor", None) is None:
                self._download_executor = ThreadPoolExecutor(max_workers=2)

            def download_and_load():
                try:
                    downloaded = download_cover_for_audio(item_path)
                except Exception:
                    log.debug(
                        "Cover download failed for %s", item_path, exc_info=True
                    )
                    return
                if downloaded:
                    GLib.idle_add(
                        self._apply_downloaded_cover,
                        gen,
                        downloaded,
                        item_path,
                        cover_widget,
                    )

            self._download_executor.submit(download_and_load)
        else:
            cover_widget.load_cover(None, item_path)
        return False

    def _apply_downloaded_cover(self, gen, cover, item_path, cover_widget):
        if getattr(self, "_cleanup_in_progress", False) or getattr(
            self, "_cleanup_complete", False
        ):
            return False
        if gen != getattr(self, "_cover_art_gen", 0):
            return False
        cover_widget.load_cover(cover, item_path)
        return False

    def on_prev(self, button):
        self.play_previous_track()

    def play_previous_track(self):
        if not self.playlist:
            return
        prev_index = self.get_previous_track_index()
        if prev_index is not None:
            self.play_track(prev_index)

    def get_previous_track_index(self):
        if not self.playlist:
            return None
        if self.shuffle_mode:
            return self.get_previous_shuffled_index()
        if self.current_track > 0:
            return self.current_track - 1
        if self.repeat_mode == "all":
            return len(self.playlist) - 1
        return None

    def get_previous_shuffled_index(self):
        if not self.shuffled_indices:
            self.regenerate_shuffle_list()
        if self.shuffle_position > 0:
            self.shuffle_position -= 1
            return self.shuffled_indices[self.shuffle_position]
        if self.repeat_mode == "all":
            self.shuffle_position = len(self.shuffled_indices) - 1
            return self.shuffled_indices[self.shuffle_position]
        return None

    def on_next(self, button):
        self.play_next_track()

    def play_next_track(self):
        if not self.playlist:
            return
        next_index = self.get_next_track_index()
        if next_index is not None:
            if hasattr(self, "playlist_tab") and hasattr(
                self.playlist_tab, "select_track"
            ):
                self.playlist_tab.select_track(next_index)
            self.play_track(next_index)

    def get_next_track_index(self):
        if not self.playlist:
            return None
        if self.shuffle_mode:
            return self.get_next_shuffled_index()
        if self.current_track < len(self.playlist) - 1:
            return self.current_track + 1
        if self.repeat_mode == "all":
            return 0
        return None

    def peek_next_track_index(self):
        """Like :meth:`get_next_track_index` but never mutates shuffle state.

        Used by MPRIS ``CanGoNext`` polling, which must be side-effect free.
        """
        if not self.playlist:
            return None
        if self.shuffle_mode:
            if not self.shuffled_indices:
                # Order not yet generated; get_next_track_index would
                # regenerate it, so a next track does exist — report the
                # first slot without mutating shuffle state.
                return 0
            indices = self.shuffled_indices
            if not indices:
                return None
            pos = getattr(self, "shuffle_position", -1)
            if pos < len(indices) - 1:
                return indices[pos + 1]
            if self.repeat_mode == "all":
                return indices[0]
            return None
        if self.current_track < len(self.playlist) - 1:
            return self.current_track + 1
        if self.repeat_mode == "all":
            return 0
        return None

    def peek_previous_track_index(self):
        """Like :meth:`get_previous_track_index` but never mutates state."""
        if not self.playlist:
            return None
        if self.shuffle_mode:
            if not self.shuffled_indices:
                # Order not yet generated; a previous track exists — report
                # the last slot without mutating shuffle state.
                return len(self.playlist) - 1
            indices = self.shuffled_indices
            if not indices:
                return None
            pos = getattr(self, "shuffle_position", -1)
            if pos > 0:
                return indices[pos - 1]
            if self.repeat_mode == "all":
                return indices[-1]
            return None
        if self.current_track > 0:
            return self.current_track - 1
        if self.repeat_mode == "all":
            return len(self.playlist) - 1
        return None

    def get_next_shuffled_index(self):
        if not self.shuffled_indices:
            self.regenerate_shuffle_list()
        if self.shuffle_position < len(self.shuffled_indices) - 1:
            self.shuffle_position += 1
            return self.shuffled_indices[self.shuffle_position]
        if self.repeat_mode == "all":
            self.regenerate_shuffle_list()
            self.shuffle_position = 0
            return self.shuffled_indices[0]
        return None

    def regenerate_shuffle_list(self):
        self.original_indices = list(range(len(self.playlist)))
        self.shuffled_indices = self.original_indices.copy()
        random.shuffle(self.shuffled_indices)
        self.shuffle_position = -1

    def toggle_repeat_mode(self):
        modes = ["none", "one", "all"]
        current_index = modes.index(self.repeat_mode)
        self.repeat_mode = modes[(current_index + 1) % len(modes)]
        self.update_status_display()
        self.auto_save_settings()

    def toggle_shuffle_mode(self):
        self.shuffle_mode = not self.shuffle_mode
        if self.shuffle_mode:
            self.regenerate_shuffle_list()
            if self.current_track >= 0:
                try:
                    self.shuffle_position = self.shuffled_indices.index(self.current_track)
                except ValueError:
                    self.shuffle_position = -1
        self.update_status_display()
        self.auto_save_settings()

    def toggle_auto_play_next(self):
        self.auto_play_next = not self.auto_play_next
        self.update_status_display()
        self.auto_save_settings()

    def toggle_beat_aware(self):
        self.beat_aware_enabled = not self.beat_aware_enabled
        self.update_status_display()
        self.auto_save_settings()

    def toggle_auto_download_covers(self):
        if not COVER_DOWNLOAD_AVAILABLE:
            self.set_status_message("Cover download requires requests and PIL libraries")
            return
        self.auto_download_covers = not self.auto_download_covers
        status = "enabled" if self.auto_download_covers else "disabled"
        self.set_status_message(f"Auto download covers: {status}")
        self.update_status_display()
        self.auto_save_settings()
        if (
            self.auto_download_covers
            and self.current_track >= 0
            and self.current_track < len(self.playlist)
        ):
            current_item = self.playlist[self.current_track]
            self._load_cover_art_for_track(current_item)

    def _status_parts(self) -> list[str]:
        """Status-bar flag tokens, shared by ``update_status_display`` and
        the per-tick ``update_display`` refresh so neither can drop flags
        the other sets (AUTO-DL, XFADE)."""
        status_parts = []
        if self.repeat_mode != "none":
            status_parts.append(f"Repeat: {self.repeat_mode.upper()}")
        if self.shuffle_mode:
            status_parts.append("SHUFFLE")
        if not self.auto_play_next:
            status_parts.append("NO AUTO-NEXT")
        if self.beat_aware_enabled:
            status_parts.append("BEAT-AWARE")
        if self.auto_download_covers:
            status_parts.append("AUTO-DL")
        fade_secs = float(
            getattr(getattr(self, "settings", None), "crossfade_seconds", 0.0) or 0.0
        )
        if fade_secs > 0.0:
            status_parts.append(f"XFADE {fade_secs:g}s")
        return status_parts

    def update_status_display(self):
        status_parts = self._status_parts()
        status_text = " | ".join(status_parts) if status_parts else "Ready"
        GLib.idle_add(self.set_status_message, status_text)
        self.update_button_states()

    def update_button_states(self):
        if not hasattr(self, "player_tab"):
            return
        if hasattr(self.player_tab, "repeat_btn"):
            if self.repeat_mode == "none":
                self.player_tab.repeat_btn.remove_css_class("active")
                self.player_tab.repeat_btn.set_tooltip_text("Repeat: Off")
            elif self.repeat_mode == "one":
                self.player_tab.repeat_btn.add_css_class("active")
                self.player_tab.repeat_btn.set_tooltip_text("Repeat: One Track")
            else:
                self.player_tab.repeat_btn.add_css_class("active")
                self.player_tab.repeat_btn.set_tooltip_text("Repeat: All")
        if hasattr(self.player_tab, "shuffle_btn"):
            if self.shuffle_mode:
                self.player_tab.shuffle_btn.add_css_class("active")
                self.player_tab.shuffle_btn.set_tooltip_text("Shuffle: On")
            else:
                self.player_tab.shuffle_btn.remove_css_class("active")
                self.player_tab.shuffle_btn.set_tooltip_text("Shuffle: Off")
        if hasattr(self.player_tab, "beat_btn"):
            if self.beat_aware_enabled:
                self.player_tab.beat_btn.add_css_class("active")
                self.player_tab.beat_btn.set_tooltip_text("Beat Detection: On")
            else:
                self.player_tab.beat_btn.remove_css_class("active")
                self.player_tab.beat_btn.set_tooltip_text("Beat Detection: Off")
        if hasattr(self.player_tab, "download_btn"):
            if self.auto_download_covers:
                self.player_tab.download_btn.add_css_class("active")
                self.player_tab.download_btn.set_tooltip_text("Auto Download Covers: On")
            else:
                self.player_tab.download_btn.remove_css_class("active")
                self.player_tab.download_btn.set_tooltip_text("Auto Download Covers: Off")
        if hasattr(self.player_tab, "autonext_btn"):
            if self.auto_play_next:
                self.player_tab.autonext_btn.add_css_class("active")
                self.player_tab.autonext_btn.set_tooltip_text("Auto Next: On")
            else:
                self.player_tab.autonext_btn.remove_css_class("active")
                self.player_tab.autonext_btn.set_tooltip_text("Auto Next: Off")

    # ------------------------------------------------------------------
    # Smart playlists (transient views over the full playlist, driven by
    # PlaybackStats). ``self._smart_backup`` holds the real playlist while a
    # smart view is active so playback/navigation still work normally.
    # ------------------------------------------------------------------

    def apply_smart_playlist(self, kind: str) -> bool:
        stats = getattr(self, "_stats", None)
        if stats is None or kind not in _SMART_KINDS:
            return False
        if getattr(self, "_smart_backup", None) is None:
            self._smart_backup = list(self.playlist)
        items = stats.rank_items(list(self._smart_backup), kind)
        self.playlist = items
        self.current_track = -1
        self._restore_playing_track_index(items)
        self._invalidate_playlist_index()
        self.shuffled_indices = []
        if hasattr(self, "playlist_tab") and self.playlist_tab:
            self._update_playlist_display()
            self.playlist_tab.update_statistics()
        self.set_status_message(
            f"Smart playlist: {_SMART_KINDS[kind]} ({len(items)} tracks)"
        )
        return True

    def clear_smart_playlist(self) -> bool:
        backup = getattr(self, "_smart_backup", None)
        if backup is None:
            return False
        self.playlist = backup
        self._smart_backup = None
        self.current_track = -1
        self._restore_playing_track_index(backup)
        self._invalidate_playlist_index()
        self.shuffled_indices = []
        if hasattr(self, "playlist_tab") and self.playlist_tab:
            self._update_playlist_display()
            self.playlist_tab.update_statistics()
        self._schedule_playlist_save()
        self.set_status_message("Restored full playlist")
        return True

    def _restore_playing_track_index(self, items) -> None:
        """Point ``current_track`` at the loaded URI's position in *items*."""
        loaded_uri = getattr(self, "_loaded_uri", None)
        if not loaded_uri:
            return
        try:
            from urllib.parse import unquote, urlparse

            loaded_path = unquote(urlparse(loaded_uri).path)
            for i, it in enumerate(items):
                p = getattr(it, "path", "") or (
                    it.get("path", "") if isinstance(it, dict) else ""
                )
                if p and os.path.abspath(p) == loaded_path:
                    self.current_track = i
                    return
        except Exception:
            pass
