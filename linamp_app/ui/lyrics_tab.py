"""Lyrics tab: local .lrc files plus on-demand LRCLIB fetching, line-synced."""

from __future__ import annotations

import logging
import os
import threading

from ..deps import REQUESTS_AVAILABLE, GLib, Gst, Gtk, Pango
from ..lyrics import fetch_lyrics, find_local_lrc, guess_artist_title, parse_lrc
from .widgets import create_icon_button

log = logging.getLogger(__name__)


class LyricsTab(Gtk.Box):
    def __init__(self, player) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.player = player
        self.add_css_class("lyrics-tab")

        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        header.set_margin_top(8)
        header.set_margin_start(12)
        header.set_margin_end(12)
        self.append(header)

        self.track_label = Gtk.Label(label="No track playing")
        self.track_label.add_css_class("section-header")
        self.track_label.set_hexpand(True)
        self.track_label.set_halign(Gtk.Align.START)
        self.track_label.set_ellipsize(Pango.EllipsizeMode.END)
        header.append(self.track_label)

        self.source_label = Gtk.Label(label="")
        self.source_label.add_css_class("stats-label")
        header.append(self.source_label)

        self.fetch_btn = create_icon_button("Fetch Lyrics", "view-refresh-symbolic")
        self.fetch_btn.connect("clicked", self.on_fetch_clicked)
        header.append(self.fetch_btn)

        self.scrolled = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.NEVER,
            vscrollbar_policy=Gtk.PolicyType.AUTOMATIC,
        )
        self.scrolled.set_hexpand(True)
        self.scrolled.set_vexpand(True)
        self.scrolled.set_margin_top(8)
        self.scrolled.set_margin_start(12)
        self.scrolled.set_margin_end(12)
        self.scrolled.set_margin_bottom(12)
        self.append(self.scrolled)

        self.text_view = Gtk.TextView()
        self.text_view.set_editable(False)
        self.text_view.set_cursor_visible(False)
        self.text_view.set_wrap_mode(Gtk.WrapMode.WORD)
        self.text_view.add_css_class("lyrics-view")
        self.text_view.set_top_margin(12)
        self.text_view.set_bottom_margin(12)
        self.text_view.set_left_margin(12)
        self.text_view.set_right_margin(12)
        self.scrolled.set_child(self.text_view)

        self._buffer = self.text_view.get_buffer()
        self._now_tag = self._buffer.create_tag("lyrics-now")
        self._now_tag.set_property("weight", int(Pango.Weight.BOLD))
        try:
            from ..deps import Gdk

            rgba = Gdk.RGBA()
            if rgba.parse("#3584e4"):
                self._now_tag.set_property("foreground-rgba", rgba)
        except Exception:
            pass

        self._track_key = None
        self._lines: list = []  # list[tuple[float, str, int, int]] offsets
        self._synced = False
        self._fetching = False
        self._highlight_idx = -1

        self._show_message("Play a track to see lyrics")

    # ------------------------------------------------------------------
    # Track lifecycle (called from window.update_display via tick)
    # ------------------------------------------------------------------

    def _current_key(self):
        w = self.player
        ep = getattr(w, "_current_podcast_episode", None)
        if ep is not None:
            return f"podcast:{getattr(ep, 'guid', '') or getattr(ep, 'audio_url', '')}"
        if getattr(w, "_is_radio_stream", False):
            return f"radio:{getattr(w, '_radio_stream_uri', '')}"
        idx = getattr(w, "current_track", -1)
        playlist = getattr(w, "playlist", None) or []
        if 0 <= idx < len(playlist):
            item = playlist[idx]
            path = getattr(item, "path", "") or (
                item.get("path", "") if isinstance(item, dict) else ""
            )
            return f"file:{path}"
        return None

    def tick(self):
        """Cheap per-frame hook: reload on track change, advance highlight."""
        key = self._current_key()
        if key != self._track_key:
            self._track_key = key
            self._load_for_key(key)
        self._update_highlight()

    def _load_for_key(self, key):
        self._lines = []
        self._highlight_idx = -1
        self._synced = False
        self._fetching = False
        self.source_label.set_text("")
        if key is None or key.startswith("radio:"):
            self.track_label.set_text("Radio — no lyrics")
            self._show_message("Lyrics are not available for radio streams")
            return
        if key.startswith("podcast:"):
            self.track_label.set_text("Podcast episode")
            self._show_message("Lyrics are not available for podcasts")
            return

        path = key[len("file:") :]
        item = self._current_item()
        title = getattr(item, "title", "") or os.path.basename(path)
        self.track_label.set_text(title)

        settings = getattr(self.player, "settings", None)
        auto = getattr(settings, "lyrics_auto_fetch", True)
        can_fetch = auto and REQUESTS_AVAILABLE
        # Local .lrc discovery/parsing, tag reads and the network fetch all
        # do file/disk I/O — run the whole lookup on a worker thread so a
        # slow disk or network mount can't stall the UI on every track change.
        duration = self._duration_sec()
        self._fetching = True
        self._show_message("Loading lyrics…")

        def worker():
            lrc_path = find_local_lrc(path)
            lines = []
            source = ""
            if lrc_path:
                try:
                    with open(lrc_path, encoding="utf-8", errors="replace") as fh:
                        lines = parse_lrc(fh.read())
                except OSError:
                    lines = []
                if lines:
                    source = f"Local: {os.path.basename(lrc_path)}"
            if lines:
                GLib.idle_add(self._apply_local_lyrics, key, lines, source)
                return
            if not can_fetch:
                GLib.idle_add(self._apply_no_lyrics, key)
                return
            artist, clean_title = guess_artist_title(path, title)
            try:
                result = fetch_lyrics(artist, clean_title, duration)
            except Exception as e:
                log.info("lyrics fetch worker failed: %s", e)
                result = None
            GLib.idle_add(
                self._apply_fetch_result, key, result, artist, clean_title
            )

        threading.Thread(target=worker, daemon=True).start()

    def _current_item(self):
        w = self.player
        idx = getattr(w, "current_track", -1)
        playlist = getattr(w, "playlist", None) or []
        if 0 <= idx < len(playlist):
            return playlist[idx]
        return None

    def _duration_sec(self) -> float:
        player = getattr(self.player, "player", None)
        if player is None:
            return 0.0
        ok, dur = player.query_duration(Gst.Format.TIME)
        return dur / Gst.SECOND if ok and dur > 0 else 0.0

    # ------------------------------------------------------------------
    # Fetching
    # ------------------------------------------------------------------

    def on_fetch_clicked(self, button):
        key = self._track_key
        if key is None or not key.startswith("file:"):
            self._show_message("Nothing to fetch — play a file track first")
            return
        if self._fetching:
            return
        path = key[len("file:") :]
        item = self._current_item()
        title = getattr(item, "title", "") or os.path.basename(path)
        self._show_message("Fetching lyrics…")
        self._start_fetch(path, title)

    def _start_fetch(self, path, title):
        self._fetching = True
        duration = self._duration_sec()
        key = self._track_key

        def worker():
            # Tag parsing is file I/O; keep it off the UI thread.
            artist, clean_title = guess_artist_title(path, title)
            try:
                result = fetch_lyrics(artist, clean_title, duration)
            except Exception as e:
                log.info("lyrics fetch worker failed: %s", e)
                result = None
            GLib.idle_add(self._apply_fetch_result, key, result, artist, clean_title)

        threading.Thread(target=worker, daemon=True).start()

    def _cleanup_started(self) -> bool:
        player = getattr(self, "player", None)
        return getattr(player, "_cleanup_in_progress", False) or getattr(
            player, "_cleanup_complete", False
        )

    def _apply_local_lyrics(self, key, lines, source):
        if self._cleanup_started():
            return False
        if key != self._track_key:
            return False
        self._fetching = False
        self._apply_lines(lines, source)
        return False

    def _apply_no_lyrics(self, key):
        if self._cleanup_started():
            return False
        if key != self._track_key:
            return False
        self._fetching = False
        self._show_message("No lyrics found\nClick the refresh button to search online")
        return False

    def _apply_fetch_result(self, key, result, artist, title):
        if self._cleanup_started():
            return False
        if key != self._track_key:
            # A stale result must not clear the flag owned by the fetch
            # for the current track.
            return False
        self._fetching = False
        if result is None:
            self._show_message(f"No lyrics found for\n{artist + ' - ' if artist else ''}{title}")
            return False
        lines, kind = result
        if kind == "synced":
            self._apply_lines(lines, "Online (synced)")
        else:
            self._apply_lines(lines, "Online (plain)")
        return False

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _apply_lines(self, lines, source):
        self._lines = []
        buf = self._buffer
        buf.set_text("")
        buf.remove_tag_by_name("lyrics-now", buf.get_start_iter(), buf.get_end_iter())
        self._now_tag = buf.get_tag_table().lookup("lyrics-now")
        if self._now_tag is None:
            self._now_tag = buf.create_tag("lyrics-now")
            self._now_tag.set_weight(Pango.Weight.BOLD)
        self._synced = any(ln.time_sec > 0 for ln in lines)
        offset = 0
        for i, ln in enumerate(lines):
            self._lines.append((ln.time_sec, ln.text, offset, offset + len(ln.text)))
            buf.insert(buf.get_end_iter(), ln.text)
            offset += len(ln.text)
            if i < len(lines) - 1:
                buf.insert(buf.get_end_iter(), "\n")
                offset += 1
        self.source_label.set_text(source)
        self.text_view.scroll_to_iter(buf.get_start_iter(), 0.0, False, 0.0, 0.0)

    def _show_message(self, text):
        self._buffer.set_text(text)
        self._lines = []
        self._synced = False

    def _update_highlight(self):
        if not self._synced or not self._lines:
            return
        player = getattr(self.player, "player", None)
        if player is None or not getattr(self.player, "playing", False):
            return
        helper = getattr(self.player, "playback_times", None)
        if helper is not None:
            # Shares update_display's per-tick snapshot (0 = unknown).
            pos, _dur = helper()
            pos_sec = pos / Gst.SECOND
        else:
            ok, pos = player.query_position(Gst.Format.TIME)
            if not ok or pos < 0:
                return
            pos_sec = pos / Gst.SECOND
        idx = -1
        for i, (t, _text, _s, _e) in enumerate(self._lines):
            if t <= pos_sec + 0.05:
                idx = i
            else:
                break
        buf = self._buffer
        tag = self._now_tag
        if tag is None:
            return
        if idx == self._highlight_idx:
            return
        self._highlight_idx = idx
        buf.remove_tag(tag, buf.get_start_iter(), buf.get_end_iter())
        if idx < 0:
            return
        _t, _text, start, end = self._lines[idx]
        buf.apply_tag(tag, buf.get_iter_at_offset(start), buf.get_iter_at_offset(end))
        self.text_view.scroll_to_iter(buf.get_iter_at_offset(start), 0.15, False, 0.0, 0.0)
