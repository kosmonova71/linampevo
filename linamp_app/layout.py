"""Responsive layout: compact-mode switching and widget sizing.

Mixin like the other controllers: all attributes come from the composing
window, so this module must not import the window or UI layer.
"""

from __future__ import annotations

from .coverart import CoverArt
from .playlist_model import PlaylistItem


class LayoutController:
    """Re-layouts controls, cover art, and CSS classes on window resize."""

    def on_window_size_changed(self, widget, pspec):
        width = widget.get_width()
        if width <= 0:
            width = self.current_window_width
        was_compact = self.is_compact_mode
        if width < 600:
            self.is_compact_mode = True
        else:
            self.is_compact_mode = False
        # Resize notifies fire per-pixel during a drag; only re-lay out when
        # the compact flag flips or the width moved enough to matter.
        if (
            was_compact != self.is_compact_mode
            or abs(width - getattr(self, "_last_layout_width", -1)) >= 8
        ):
            self.apply_responsive_layout()
            self._last_layout_width = width
        self.current_window_width = width

    def _apply_control_button_sizes(self, buttons, size, margin):
        for btn in buttons:
            btn.set_size_request(size[0], size[1])
            btn.set_margin_start(margin)
            btn.set_margin_end(margin)

    def _apply_search_entry_margins(self, margin):
        if hasattr(self.playlist_tab, "search_entry"):
            self.playlist_tab.search_entry.set_margin_start(margin)
            self.playlist_tab.search_entry.set_margin_end(margin)
            self.playlist_tab.search_entry.set_size_request(-1, margin + 28)

    def _apply_cover_art_size(self, cover_size):
        if hasattr(self.player_tab, "cover_art_widget"):
            self.player_tab.cover_art_widget.set_size(cover_size)

    def apply_responsive_layout(self):
        window_width = self.current_window_width if hasattr(self, "current_window_width") else 600
        if window_width <= 400:
            cover_size = 100
        elif window_width <= 500:
            cover_size = 150
        elif window_width <= 600:
            cover_size = 200
        else:
            cover_size = 250
        control_buttons = [
            self.player_tab.prev_btn,
            self.player_tab.play_btn,
            self.player_tab.pause_btn,
            self.player_tab.stop_btn,
            self.player_tab.next_btn,
        ]
        if self.is_compact_mode:
            if hasattr(self.player_tab, "volume_scale"):
                self.player_tab.volume_scale.set_size_request(120, -1)
            self._apply_control_button_sizes(control_buttons, (28, 24), 2)
            self._apply_search_entry_margins(4)
            if hasattr(self.player_tab, "cover_art_widget"):
                compact_size = max(60, cover_size // 2)
                self._apply_cover_art_size(compact_size)
                cover_size = compact_size
            if hasattr(self.player_tab, "progress"):
                self.player_tab.progress.set_size_request(-1, 20)
        elif self.current_window_width < 800:
            if hasattr(self.player_tab, "volume_scale"):
                self.player_tab.volume_scale.set_size_request(160, -1)
            self._apply_control_button_sizes(control_buttons, (36, 30), 4)
            self._apply_search_entry_margins(8)
            if hasattr(self.player_tab, "cover_art_widget"):
                medium_size = max(100, cover_size - 30)
                self._apply_cover_art_size(medium_size)
                cover_size = medium_size
            if hasattr(self.player_tab, "progress"):
                self.player_tab.progress.set_size_request(-1, 24)
        else:
            if hasattr(self.player_tab, "volume_scale"):
                self.player_tab.volume_scale.set_size_request(200, -1)
            self._apply_control_button_sizes(control_buttons, (44, 36), 6)
            self._apply_search_entry_margins(16)
            if self.current_window_width >= 1200:
                large_size = min(350, cover_size + 100)
            elif self.current_window_width >= 1000:
                large_size = min(300, cover_size + 50)
            else:
                large_size = cover_size
            if hasattr(self.player_tab, "cover_art_widget"):
                cover_widget = self.player_tab.cover_art_widget
                if (
                    0 <= self.current_track < len(self.playlist)
                    and isinstance(self.playlist[self.current_track], PlaylistItem)
                ):
                    item = self.playlist[self.current_track]
                    cached_cover_path = CoverArt.get_cached_cover_path(item.path)
                    # Resize notifies fire repeatedly while dragging; skip the
                    # image decode/upload when the cover is already loaded.
                    if (
                        cached_cover_path
                        and cached_cover_path.exists()
                        and str(cached_cover_path)
                        != getattr(cover_widget, "current_cover_path", None)
                    ):
                        cover_widget.load_cover_from_path(cached_cover_path)
                self._apply_cover_art_size(large_size)
                cover_size = large_size
        # The wide layout is the only branch that wants the 28px progress
        # height; the compact/medium branches set 20/24 above and must not
        # be overridden here.
        if (
            hasattr(self.player_tab, "progress")
            and not self.is_compact_mode
            and self.current_window_width >= 800
        ):
            self.player_tab.progress.set_size_request(-1, 28)
        if self.is_compact_mode:
            self.main_box.add_css_class("compact-layout")
            if hasattr(self, "notebook"):
                self.notebook.add_css_class("compact-notebook")
        else:
            self.main_box.remove_css_class("compact-layout")
            if hasattr(self, "notebook"):
                self.notebook.remove_css_class("compact-notebook")
