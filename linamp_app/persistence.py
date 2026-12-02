"""Settings and podcast-state persistence, mixed into the main window.

This module is a mixin like :mod:`linamp_app.audio` and
:mod:`linamp_app.playlist`: it relies on attributes provided by the
composing window (``settings``, ``player``, ``playlist``, ``_active_timers``,
``_safe_source_remove``, ...) and must not import the window or UI layer.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

from .constants import AUTO_SAVE_DELAY, SETTINGS_FILE
from .core import _atomic_write_json
from .deps import GLib, Gst
from .settings_model import PlayerSettings

log = logging.getLogger(__name__)


class PersistenceController:
    """Debounced settings save/load and podcast snapshot persistence."""

    def _schedule_settings_save(self):
        """Debounced settings save - only writes after 2 seconds of no changes."""
        if hasattr(self, "_settings_save_timer") and self._settings_save_timer:
            self._safe_source_remove(self._settings_save_timer)
        self._settings_save_timer = GLib.timeout_add(AUTO_SAVE_DELAY, self._do_settings_save)
        self._active_timers.add(self._settings_save_timer)

    def _do_settings_save(self):
        self._update_settings_from_state()
        self.save_settings()
        stats = getattr(self, "_stats", None)
        if stats is not None:
            try:
                stats.save()
            except Exception:
                pass
        self._active_timers.discard(self._settings_save_timer)
        self._settings_save_timer = 0
        return False

    def save_settings(self):
        _atomic_write_json(SETTINGS_FILE, asdict(self.settings))

    def load_settings(self):
        if SETTINGS_FILE.exists():
            try:
                with open(SETTINGS_FILE, encoding="utf-8") as f:
                    content = f.read()
            except OSError:
                return
            if not content.strip():
                return
            try:
                settings_dict = json.loads(content)
                self.settings = PlayerSettings.from_dict(settings_dict)
            except (json.JSONDecodeError, TypeError, ValueError, KeyError):
                log.warning(
                    "Ignoring invalid settings file: %s", SETTINGS_FILE
                )
                return
            self._apply_settings_to_state()

    def _invalidate_podcast_persists(self, feed_id: str) -> None:
        """Invalidate in-flight podcast persist work for *feed_id*."""
        gen = self._podcast_persist_gen
        gen[feed_id] = gen.get(feed_id, 0) + 1

    def _flush_persist_futures(self, timeout: float = 1.0) -> bool:
        """Podcast persists run synchronously on the caller thread, so there
        are no persist futures to flush. Kept for API compatibility with the
        podcasts tab, which calls this before feed removal."""
        return True

    def _save_podcast_snapshot(self, feed_id: str, episodes, feeds) -> bool:
        """Persist a podcast feed's episodes + the feed index atomically."""
        try:
            from .podcasts import save_podcast_state

            return bool(save_podcast_state(list(feeds or []), feed_id, list(episodes or [])))
        except Exception:
            log.debug(
                "Podcast snapshot save failed for %s", feed_id, exc_info=True
            )
            return False

    def _update_settings_from_state(self):
        if not hasattr(self, "settings"):
            return
        self.settings.auto_play_next = self.auto_play_next
        self.settings.shuffle_mode = self.shuffle_mode
        self.settings.repeat_mode = self.repeat_mode
        self.settings.beat_aware_enabled = self.beat_aware_enabled
        self.settings.beat_threshold = self.beat_threshold
        self.settings.auto_download_covers = self.auto_download_covers
        if 0 <= self.current_track < len(self.playlist):
            current_item = self.playlist[self.current_track]
            track_path = getattr(current_item, "path", None) or (
                current_item.get("path") if isinstance(current_item, dict) else ""
            )
            if track_path:
                self.settings.last_played_track = track_path
            # Save the resume position whenever a track is loaded — not just
            # while playing — so pausing mid-track still records where to
            # resume. During a crossfade the incoming playbin owns the
            # position the UI reports, so query it rather than self.player
            # (which is still the outgoing pipeline until the handoff).
            player = getattr(self, "player", None)
            if player is not None and getattr(self, "_loaded_uri", None):
                xf = getattr(self, "_crossfade", None)
                query_player = (xf.get("in") if xf else None) or player
                success, position = query_player.query_position(Gst.Format.TIME)
                if success:
                    self.settings.last_played_position = position / Gst.SECOND
                else:
                    self.settings.last_played_position = 0.0
        if hasattr(self, "player") and self.player:
            volume = self.player.get_property("volume")
            if volume is not None:
                self.settings.volume = volume
        if hasattr(self, "get_width") and hasattr(self, "get_height"):
            width = self.get_width()
            height = self.get_height()
            if width > 0 and height > 0:
                self.settings.window_size = (width, height)
            elif hasattr(self, "get_default_size"):
                size = self.get_default_size()
                if size.width > 0 and size.height > 0:
                    self.settings.window_size = (size.width, size.height)
        elif hasattr(self, "get_default_size"):
            size = self.get_default_size()
            if size.width > 0 and size.height > 0:
                self.settings.window_size = (size.width, size.height)
        if hasattr(self, "equalizer") and self.equalizer:
            self.settings.equalizer_settings = []
            for i in range(10):
                value = self.equalizer.get_property("band" + str(i))
                self.settings.equalizer_settings.append(value)

    def _apply_settings_to_state(self):
        if not hasattr(self, "settings"):
            return
        self.auto_play_next = self.settings.auto_play_next
        self.shuffle_mode = self.settings.shuffle_mode
        self.repeat_mode = self.settings.repeat_mode
        self.beat_aware_enabled = self.settings.beat_aware_enabled
        self.beat_threshold = self.settings.beat_threshold
        self.auto_download_covers = self.settings.auto_download_covers
        if hasattr(self, "player") and self.player:
            volume = max(0.0, min(1.0, self.settings.volume))
            self.player.set_property("volume", volume)
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "volume_scale"):
            volume_percent = self.settings.volume * 100
            clamped_volume = max(0, min(100, volume_percent))
            self.player_tab.volume_scale.set_value(clamped_volume)
            if hasattr(self.player_tab, "volume_label"):
                self.player_tab.volume_label.set_label(f"{int(clamped_volume)}%")
        # NOTE: Gtk.Window has no move()/get_position() in GTK4, so
        # window_position is persisted for compatibility but cannot be
        # restored or meaningfully updated here.
        if hasattr(self, "equalizer") and self.equalizer and self.settings.equalizer_settings:
            for i, value in enumerate(self.settings.equalizer_settings[:10]):
                self.equalizer.set_property("band" + str(i), value)
        if hasattr(self, "equalizer_tab") and self.settings.equalizer_settings:
            for i, value in enumerate(self.settings.equalizer_settings[:10]):
                if i < len(self.equalizer_tab.band_scales):
                    scale, value_label = self.equalizer_tab.band_scales[i]
                    clamped_value = max(-24, min(12, value))
                    scale.set_value(clamped_value)
                    value_label.set_text(f"{clamped_value:+.1f} dB")

    def _apply_ui_settings_delayed(self):
        if not hasattr(self, "settings"):
            return False
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "volume_scale"):
            volume_percent = self.settings.volume * 100
            clamped_volume = max(0, min(100, volume_percent))
            self.player_tab.volume_scale.set_value(clamped_volume)
            if hasattr(self.player_tab, "volume_label"):
                self.player_tab.volume_label.set_label(f"{int(clamped_volume)}%")
        if hasattr(self, "equalizer_tab") and self.settings.equalizer_settings:
            for i, value in enumerate(self.settings.equalizer_settings[:10]):
                if i < len(self.equalizer_tab.band_scales):
                    scale, value_label = self.equalizer_tab.band_scales[i]
                    clamped_value = max(-24, min(12, value))
                    scale.set_value(clamped_value)
                    value_label.set_text(f"{clamped_value:+.1f} dB")
        return False

    def _apply_equalizer_settings_delayed(self):
        if (
            hasattr(self, "equalizer")
            and self.equalizer
            and hasattr(self, "settings")
            and self.settings.equalizer_settings
        ):
            for i, value in enumerate(self.settings.equalizer_settings[:10]):
                self.equalizer.set_property("band" + str(i), value)
        return False

    def save_settings_on_track_change(self):
        self._update_settings_from_state()
        self._schedule_settings_save()

    def save_settings_on_stop(self):
        self._update_settings_from_state()
        self._schedule_settings_save()

    def periodic_auto_save(self):
        if self.playing:
            self.auto_save_settings()
        return True

    def auto_save_settings(self):
        self._schedule_settings_save()
