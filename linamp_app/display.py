"""Playback position/duration queries and the status-bar refresh tick.

Mixin like :mod:`linamp_app.audio` and :mod:`linamp_app.persistence`: every
attribute is provided by the composing window and looked up lazily, so this
module must not import the window or UI layer.
"""

from __future__ import annotations

import logging
import time

from .constants import UPDATE_DISPLAY_INTERVAL
from .deps import Gst

log = logging.getLogger(__name__)


class DisplayController:
    """Per-tick UI refresh: progress bar, time label, header, status bar."""

    def playback_times(self, max_age: float = 0.45) -> tuple[int, int]:
        """Return ``(position, duration)`` in Gst time units for ``self.player``.

        ``update_display`` refreshes ``_playback_snapshot`` once per tick;
        other per-tick consumers (crossfade check, MPRIS poll, lyrics
        highlight) reuse it instead of each issuing their own
        ``query_position``/``query_duration`` calls on the pipeline. Values
        are 0 when the query fails or nothing is playing.
        """
        player = getattr(self, "player", None)
        # During a crossfade the incoming playbin is the one whose position
        # the UI reports; match update_display's snapshot key.
        xf = getattr(self, "_crossfade", None)
        if xf is not None:
            player = xf.get("in") or player
        if player is None or not getattr(self, "playing", False):
            return 0, 0
        now = time.monotonic()
        snap = self._playback_snapshot
        if snap is not None and snap[0] is player and now - snap[1] <= max_age:
            return snap[2], snap[3]
        pos = dur = 0
        ok_pos, p = player.query_position(Gst.Format.TIME)
        if ok_pos and p >= 0:
            pos = int(p)
        ok_dur, d = player.query_duration(Gst.Format.TIME)
        if ok_dur and d > 0:
            dur = int(d)
        self._playback_snapshot = (player, now, pos, dur)
        return pos, dur

    def update_display(self):
        # setup_player() may have failed before assigning self.playing.
        playing = getattr(self, "playing", False)
        is_radio = getattr(self, "_is_radio_stream", False)
        if playing != getattr(self, "_last_playing_state", None):
            self._last_playing_state = playing
            if hasattr(self, "player_tab"):
                self.player_tab.update_playback_state(playing)
        if hasattr(self, "player") and self.player and playing:
            if is_radio:
                elapsed = (
                    int(time.time() - self._radio_start_time)
                    if hasattr(self, "_radio_start_time")
                    else 0
                )
                mins = elapsed // 60
                secs = elapsed % 60
                live_str = f"LIVE {mins}:{secs:02d}"
                if live_str != self._last_live_str:
                    self._last_live_str = live_str
                    if self._ui_time_label:
                        self._ui_time_label.set_text(live_str)
                if self._ui_progress:
                    self._ui_progress.set_value(0)
                if self._ui_header_nowplaying:
                    title = (
                        self._radio_stream_title
                        if hasattr(self, "_radio_stream_title")
                        else "Radio"
                    )
                    header_text = f"{title}  •  {live_str}"
                    if header_text != self._last_header_text:
                        self._ui_header_nowplaying.set_text(header_text)
                        self._last_header_text = header_text
            else:
                # During a crossfade, report the incoming track's position so
                # the seek bar/time label track the song that's fading in.
                query_player = self.player
                xf = getattr(self, "_crossfade", None)
                if xf is not None:
                    query_player = xf.get("in") or self.player
                success, position = query_player.query_position(Gst.Format.TIME)
                if not success:
                    position = 0
                success, duration = query_player.query_duration(Gst.Format.TIME)
                if not success:
                    duration = 0
                position_sec = position // Gst.SECOND
                duration_sec = duration // Gst.SECOND
                self._playback_snapshot = (
                    query_player,
                    time.monotonic(),
                    int(position),
                    int(duration),
                )

                # Only update if position/duration changed significantly
                if position_sec != self._last_position_sec or duration_sec != self._last_duration_sec:
                    self._last_position_sec = position_sec
                    self._last_duration_sec = duration_sec

                    pos_str = f"{position_sec // 60}:{position_sec % 60:02d}"
                    dur_str = f"{duration_sec // 60}:{duration_sec % 60:02d}"

                    if self._ui_time_label:
                        self._ui_time_label.set_text(f"{pos_str} / {dur_str}")

                    if (
                        self._ui_progress
                        and duration_sec > 0
                        and position_sec >= 0
                        and not getattr(self.player_tab, "_seeking", False)
                    ):
                        fraction = position_sec / duration_sec
                        fraction = max(0.0, min(1.0, fraction))
                        current_value = self._ui_progress.get_value()
                        if abs(fraction * 100 - current_value) > 0.1:
                            self._ui_progress.set_value(fraction * 100)
                            # Update CSS classes only when state changes
                            if fraction > 0.75 and self._progress_css_state != 2:
                                self._ui_progress.remove_css_class("halfway")
                                self._ui_progress.add_css_class("near-end")
                                self._progress_css_state = 2
                            elif fraction > 0.5 and self._progress_css_state != 1:
                                self._ui_progress.remove_css_class("near-end")
                                self._ui_progress.add_css_class("halfway")
                                self._progress_css_state = 1
                            elif fraction <= 0.5 and self._progress_css_state != 0:
                                self._ui_progress.remove_css_class("near-end")
                                self._ui_progress.remove_css_class("halfway")
                                self._progress_css_state = 0
                    elif self._ui_progress:
                        self._ui_progress.set_value(0)
                        if self._progress_css_state != 0:
                            self._ui_progress.remove_css_class("near-end")
                            self._ui_progress.remove_css_class("halfway")
                            self._progress_css_state = 0

                    if self._ui_header_nowplaying and self.playlist and 0 <= self.current_track < len(self.playlist):
                        current = self.playlist[self.current_track]
                        title = getattr(current, "title", "") or "Playing"
                        header_text = f"{title}  •  {pos_str} / {dur_str}"
                        if header_text != self._last_header_text:
                            self._ui_header_nowplaying.set_text(header_text)
                            self._last_header_text = header_text

        # Build status text; share the flag list with update_status_display
        # so AUTO-DL/XFADE survive the per-tick refresh.
        parts_fn = getattr(self, "_status_parts", None)
        status_parts = parts_fn() if parts_fn is not None else []
        status_text = " | ".join(status_parts) if status_parts else "Ready"
        if playing:
            status_text = f"🎵 {status_text}"
        # CSS class churn triggers a style recalc; only toggle on transitions.
        want_playing = bool(playing)
        if self.status_bar and want_playing != self._status_playing_class:
            self._status_playing_class = want_playing
            if want_playing:
                self.status_bar.add_css_class("playing")
            else:
                self.status_bar.remove_css_class("playing")
        if not playing:
            if self._ui_header_nowplaying and self.playlist and 0 <= self.current_track < len(self.playlist):
                current = self.playlist[self.current_track]
                title = getattr(current, "title", "") or "Ready"
                if title != self._last_header_text:
                    self._ui_header_nowplaying.set_text(title)
                    self._last_header_text = title
            elif self._ui_header_nowplaying and self._last_header_text != "Ready":
                self._ui_header_nowplaying.set_text("Ready")
                self._last_header_text = "Ready"

        # Only update status label if text changed
        if status_text != self._last_status_text:
            self._last_status_text = status_text
            self.status_label.set_label(status_text)

        # Accumulate listened time for playback stats (~4 Hz timer).
        stats = getattr(self, "_stats", None)
        if (
            stats is not None
            and playing
            and not is_radio
            and getattr(self, "_current_podcast_episode", None) is None
        ):
            idx = getattr(self, "current_track", -1)
            plist = getattr(self, "playlist", None) or []
            if 0 <= idx < len(plist):
                item = plist[idx]
                path = getattr(item, "path", "") or (
                    item.get("path", "") if isinstance(item, dict) else ""
                )
                if path:
                    stats.add_listen_time(path, UPDATE_DISPLAY_INTERVAL / 1000.0)

        self._mpris_poll()
        try:
            self._crossfade_tick()
        except Exception:
            log.debug(
                "Crossfade tick failed", exc_info=True
            )
        lyrics_tab = getattr(self, "lyrics_tab", None)
        if lyrics_tab is not None:
            try:
                lyrics_tab.tick()
            except Exception:
                log.debug(
                    "Lyrics tick failed", exc_info=True
                )
        return True
