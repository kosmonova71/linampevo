"""Playlist tab: search, sort, import/export, and the track list."""

from __future__ import annotations

import hashlib
import logging
import os
import random
import threading
from typing import Any

from ..deps import (
    METADATA_FIXER_AVAILABLE,
    Gdk,
    Gio,
    GLib,
    Gtk,
    MetadataFixer,
    Pango,
)
from ..playlist_model import PlaylistItem, read_m3u_paths, write_m3u_lines
from .widgets import create_icon_button

log = logging.getLogger(__name__)

_SMART_KIND_BY_INDEX = {
    1: "most_played",
    2: "recently_played",
    3: "least_played",
    4: "never_played",
}


class PlaylistTab(Gtk.Box):
    def __init__(self, player: Any) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.player = player
        self.add_css_class("playlist-tab")
        self.playlist_store = Gtk.StringList()
        self.filter_model = None
        self._search_debounce_id = None
        self._playlist_by_id = {}
        self._index_by_id = {}
        self._last_np_index = -1  # last playlist index shown as now-playing
        self._last_search_text = ""  # Cache last search to avoid redundant filters
        main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        main_box.set_margin_top(16)
        main_box.set_margin_bottom(16)
        main_box.set_margin_start(16)
        main_box.set_margin_end(16)
        self.append(main_box)
        search_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        main_box.append(search_section)
        search_header = Gtk.Label(label="Search Playlist")
        search_header.add_css_class("section-header")
        search_header.set_halign(Gtk.Align.START)
        search_section.append(search_header)
        search_container = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        search_section.append(search_container)
        self.search_entry = Gtk.Entry()
        self.search_entry.set_placeholder_text("Type to filter playlist...")
        self.search_entry.set_hexpand(True)
        self.search_entry.add_css_class("search-entry")
        self.search_entry.connect("changed", self.on_search_changed)
        search_container.append(self.search_entry)
        clear_search_btn = create_icon_button("Clear", "edit-clear-symbolic")
        clear_search_btn.connect("clicked", self.on_clear_search)
        search_container.append(clear_search_btn)
        toolbar_section = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        main_box.append(toolbar_section)
        toolbar_header = Gtk.Label(label="Playlist Actions")
        toolbar_header.add_css_class("section-header")
        toolbar_header.set_halign(Gtk.Align.START)
        toolbar_section.append(toolbar_header)
        main_toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        main_toolbar.set_homogeneous(True)
        toolbar_section.append(main_toolbar)
        add_btn = create_icon_button("Add Files", "list-add-symbolic")
        add_btn.connect("clicked", self.on_add_files)
        main_toolbar.append(add_btn)
        add_folder_btn = create_icon_button("Add Folder", "folder-open-symbolic")
        add_folder_btn.connect("clicked", self.on_add_folder)
        main_toolbar.append(add_folder_btn)
        remove_btn = create_icon_button("Remove", "list-remove-symbolic")
        remove_btn.connect("clicked", self.on_remove)
        main_toolbar.append(remove_btn)
        clear_btn = create_icon_button("Clear All", "edit-delete-symbolic")
        clear_btn.connect("clicked", self.on_clear)
        main_toolbar.append(clear_btn)
        shuffle_btn = create_icon_button("Shuffle", "media-playlist-shuffle-symbolic")
        shuffle_btn.connect("clicked", self.on_shuffle)
        main_toolbar.append(shuffle_btn)
        secondary_toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        secondary_toolbar.set_homogeneous(True)
        toolbar_section.append(secondary_toolbar)
        sort_dropdown = Gtk.DropDown.new_from_strings(
            ["Default Order", "By Title", "By Path", "By Duration"]
        )
        sort_dropdown.add_css_class("sort-dropdown")
        sort_dropdown.connect("notify::selected", self.on_sort_changed)
        secondary_toolbar.append(sort_dropdown)
        self.sort_dropdown = sort_dropdown
        import_btn = create_icon_button("Import", "document-open-symbolic")
        import_btn.connect("clicked", self.on_import_m3u)
        secondary_toolbar.append(import_btn)
        export_btn = create_icon_button("Export", "document-save-symbolic")
        export_btn.connect("clicked", self.on_export_m3u)
        secondary_toolbar.append(export_btn)
        remove_dups_btn = create_icon_button("Remove Dups", "view-refresh-symbolic")
        remove_dups_btn.connect("clicked", self.on_remove_duplicates)
        secondary_toolbar.append(remove_dups_btn)
        if METADATA_FIXER_AVAILABLE:
            fix_tags_btn = create_icon_button("Fix Tags", "document-edit-symbolic")
            fix_tags_btn.connect("clicked", self.on_fix_tags)
            secondary_toolbar.append(fix_tags_btn)
            self.fix_tags_btn = fix_tags_btn
        else:
            self.fix_tags_btn = None
        smart_dropdown = Gtk.DropDown.new_from_strings(
            [
                "Smart Playlist…",
                "Most Played",
                "Recently Played",
                "Least Played",
                "Never Played",
            ]
        )
        smart_dropdown.add_css_class("sort-dropdown")
        smart_dropdown.set_tooltip_text("Build a playlist from play statistics")
        smart_dropdown.connect("notify::selected", self.on_smart_selected)
        secondary_toolbar.append(smart_dropdown)
        self.smart_dropdown = smart_dropdown
        self.smart_restore_btn = create_icon_button("All Tracks", "view-refresh-symbolic")
        self.smart_restore_btn.set_tooltip_text("Exit smart playlist view")
        self.smart_restore_btn.set_visible(False)
        self.smart_restore_btn.connect("clicked", self.on_smart_restore)
        secondary_toolbar.append(self.smart_restore_btn)
        stats_container = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        stats_container.set_halign(Gtk.Align.END)
        stats_container.set_margin_top(8)
        toolbar_section.append(stats_container)
        self.stats_label = Gtk.Label(label="0 tracks")
        self.stats_label.add_css_class("stats-label")
        stats_container.append(self.stats_label)
        playlist_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        playlist_container.set_margin_top(12)
        main_box.append(playlist_container)
        playlist_header = Gtk.Label(label="Track List")
        playlist_header.add_css_class("section-header")
        playlist_header.set_halign(Gtk.Align.START)
        playlist_container.append(playlist_header)
        scrolled = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.AUTOMATIC, vscrollbar_policy=Gtk.PolicyType.AUTOMATIC
        )
        scrolled.add_css_class("playlist-scrolled")
        scrolled.set_hexpand(True)
        scrolled.set_vexpand(True)
        playlist_container.append(scrolled)
        list_overlay = Gtk.Overlay()
        list_overlay.set_hexpand(True)
        list_overlay.set_vexpand(True)
        scrolled.set_child(list_overlay)
        self._empty_label = Gtk.Label(label="")
        self._empty_label.add_css_class("empty-state")
        self._empty_label.set_halign(Gtk.Align.CENTER)
        self._empty_label.set_valign(Gtk.Align.CENTER)
        self._empty_label.set_visible(False)
        list_overlay.add_overlay(self._empty_label)
        self.sort_model = Gtk.SortListModel(model=self.playlist_store)
        self.filter_model = Gtk.FilterListModel(model=self.sort_model)
        self.selection_model = Gtk.SingleSelection(model=self.filter_model)
        self.column_view = Gtk.ColumnView(model=self.selection_model)
        self.column_view.add_css_class("playlist-view")
        self.column_view.set_hexpand(True)
        self.column_view.set_vexpand(True)
        self.column_view.set_size_request(-1, 180)
        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", self._on_factory_setup)
        factory.connect("bind", self._on_factory_bind)
        column = Gtk.ColumnViewColumn(title="Tracks", factory=factory)
        self.column_view.append_column(column)
        list_overlay.set_child(self.column_view)
        self.selection_model.connect("selection-changed", self.on_selection_changed)
        self.column_view.connect("activate", self.on_row_activated)
        self.column_view.set_focusable(True)
        delete_controller = Gtk.EventControllerKey()
        delete_controller.connect("key-pressed", self.on_list_key_pressed)
        self.column_view.add_controller(delete_controller)
        self._update_empty_state()

    def _rebuild_playlist_index(self):
        """Rebuild the playlist ID index for O(1) lookups."""
        self._playlist_by_id = {}
        self._index_by_id = {}
        for i, item in enumerate(self.player.playlist):
            item_id = getattr(item, "id", None) or (
                item.get("id") if isinstance(item, dict) else None
            )
            if not item_id:
                continue
            self._playlist_by_id[item_id] = item
            self._index_by_id[item_id] = i

    def on_add_files(self, button):
        dialog = Gtk.FileDialog(title="Add Files")
        dialog.set_modal(True)
        audio_filter = Gtk.FileFilter()
        audio_filter.set_name("Audio files")
        audio_filter.add_mime_type("audio/*")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(audio_filter)
        dialog.set_filters(filters)
        dialog.open_multiple(self.player, None, self._on_files_selected)

    def _on_files_selected(self, dialog, result):
        try:
            files = dialog.open_multiple_finish(result)
        except GLib.GError:
            return
        file_paths = [file.get_path() for file in files if file.get_path() is not None]
        if file_paths:
            self.player.add_to_playlist(file_paths)
        else:
            self.player.set_status_message("No files were selected.")

    def on_add_folder(self, button):
        dialog = Gtk.FileDialog(title="Add Music Folder")
        dialog.set_modal(True)
        dialog.select_folder(self.player, None, self._on_folder_selected)

    def _on_folder_selected(self, dialog, result):
        try:
            folder = dialog.select_folder_finish(result)
        except GLib.GError:
            return
        if folder:
            folder_path = folder.get_path()
            if folder_path:
                self.player.add_folder_to_playlist(folder_path)
            else:
                self.player.set_status_message("Folder selection did not return a valid path.")

    def on_remove(self, button):
        position = self.selection_model.get_selected()
        if position != Gtk.INVALID_LIST_POSITION:
            item = self.selection_model.get_item(position)
            if item is not None:
                stored_string = item.get_string()
                if "|" in stored_string:
                    track_title, track_id = stored_string.rsplit("|", 1)
                else:
                    track_title = stored_string
                    track_id = hashlib.md5(track_title.encode()).hexdigest()[:16]
                removed_index = self._find_playlist_index(track_id)
                if removed_index is None:
                    return
                self.player.playlist.pop(removed_index)
                # Keep the smart-playlist backup in sync so the item
                # doesn't resurrect when the smart view is cleared.
                backup = getattr(self.player, "_smart_backup", None)
                if backup is not None:
                    backup[:] = [
                        pitem for pitem in backup
                        if not (
                            (isinstance(pitem, PlaylistItem) and pitem.id == track_id)
                            or (isinstance(pitem, dict) and pitem.get("id") == track_id)
                        )
                    ]
                current = getattr(self.player, "current_track", -1)
                if removed_index == current:
                    self.player.current_track = -1
                elif removed_index < current:
                    self.player.current_track = current - 1
                self.player._invalidate_playlist_index()
                self.player.shuffled_indices = []
                self._rebuild_playlist_index()
                self.player._update_playlist_display()
                self.player._schedule_playlist_save()
                self.update_statistics()

    def on_clear(self, button):
        store = self.playlist_store
        splice = getattr(store, "splice", None)
        if callable(splice):
            store.splice(0, store.get_n_items(), [])
        else:
            while store.get_n_items() > 0:
                store.remove(store.get_n_items() - 1)
        self.player.playlist.clear()
        backup = getattr(self.player, "_smart_backup", None)
        if backup is not None:
            backup.clear()
            self.player._smart_backup = None
            if hasattr(self, "smart_restore_btn"):
                self.smart_restore_btn.set_visible(False)
            if hasattr(self, "smart_dropdown"):
                self.smart_dropdown.set_selected(0)
        self.player.current_track = -1
        self.player._invalidate_playlist_index()
        self.player.shuffled_indices = []
        self._rebuild_playlist_index()
        self.player._schedule_playlist_save()
        self.update_statistics()

    def _on_factory_setup(self, factory, list_item):
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        row.set_margin_top(3)
        row.set_margin_bottom(3)
        row.set_margin_start(8)
        row.set_margin_end(8)

        marker = Gtk.Label(label="")
        marker.add_css_class("track-marker")
        marker.set_size_request(18, -1)
        marker.set_halign(Gtk.Align.CENTER)
        row.append(marker)

        title_label = Gtk.Label(label="")
        title_label.set_hexpand(True)
        title_label.set_halign(Gtk.Align.START)
        title_label.set_ellipsize(Pango.EllipsizeMode.END)
        row.append(title_label)

        duration_label = Gtk.Label(label="")
        duration_label.add_css_class("track-duration")
        duration_label.set_halign(Gtk.Align.END)
        row.append(duration_label)

        list_item.set_child(row)

    @staticmethod
    def _format_track_duration(seconds) -> str:
        try:
            seconds = int(seconds or 0)
        except (TypeError, ValueError):
            return ""
        if seconds <= 0:
            return ""
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours:
            return f"{hours}:{minutes:02d}:{secs:02d}"
        return f"{minutes}:{secs:02d}"

    def _on_factory_bind(self, factory, list_item):
        item = list_item.get_item()
        row = list_item.get_child()
        if item is None or row is None or not isinstance(row, Gtk.Box):
            return
        text = item.get_string() if hasattr(item, "get_string") else str(item)
        if "|" in text:
            title, track_id = text.rsplit("|", 1)
        else:
            title, track_id = text, ""

        marker = row.get_first_child()
        title_label = marker.get_next_sibling() if marker else None
        duration_label = title_label.get_next_sibling() if title_label else None

        if title_label is not None:
            title_label.set_text(title)
        if duration_label is not None:
            pitem = self._playlist_by_id.get(track_id)
            duration = 0
            if pitem is not None:
                duration = getattr(pitem, "duration", 0) or (
                    pitem.get("duration", 0) if isinstance(pitem, dict) else 0
                )
            duration_label.set_text(self._format_track_duration(duration))

        is_playing = (
            track_id
            and self._index_by_id.get(track_id)
            == getattr(self.player, "current_track", -1)
            and getattr(self.player, "current_track", -1) >= 0
        )
        if marker is not None:
            marker.set_text("▶" if is_playing else "")
        if is_playing:
            row.add_css_class("track-playing")
        else:
            row.remove_css_class("track-playing")

    def on_selection_changed(self, selection, position, n_items):
        # Selection is view-only: clicking a row must not move the playback
        # position. Tracks start via row activation (double-click/Enter).
        pass

    def on_list_key_pressed(self, controller, keyval, keycode, state):
        if keyval in (Gdk.KEY_Delete, Gdk.KEY_BackSpace):
            self.on_remove(None)
            return True
        return False

    def refresh_now_playing(self):
        """Rebind the rows whose now-playing marker may have changed.

        Emits ``items-changed`` on the string store for the previous and
        current track positions so the view re-runs its bind function
        without rebuilding the whole list.
        """
        playlist = getattr(self.player, "playlist", None) or []
        if len(self._index_by_id) != len(playlist):
            self._rebuild_playlist_index()
        current = getattr(self.player, "current_track", -1)
        old = self._last_np_index
        if current == old:
            return
        for idx in {old, current}:
            if 0 <= idx < self.playlist_store.get_n_items():
                try:
                    self.playlist_store.emit("items-changed", idx, 1, 1)
                except (TypeError, ValueError):
                    pass
        self._last_np_index = current

    def _update_empty_state(self):
        visible = self.filter_model.get_n_items() if self.filter_model else 0
        total = self.playlist_store.get_n_items()
        if visible > 0:
            self._empty_label.set_visible(False)
        elif self._last_search_text:
            self._empty_label.set_text("No tracks match your search")
            self._empty_label.set_visible(True)
        elif total == 0:
            self._empty_label.set_text(
                "Playlist is empty\nAdd files or drop audio here"
            )
            self._empty_label.set_visible(True)
        else:
            self._empty_label.set_visible(False)

    def on_search_changed(self, entry):
        search_text = (entry.get_text() or "").strip().lower()
        # Skip if same as last search
        if search_text == self._last_search_text:
            return
        self._last_search_text = search_text

        if self._search_debounce_id is not None:
            cancel = getattr(self.player, "_cancel_source", None)
            if cancel is not None:
                cancel(self._search_debounce_id)
            else:
                GLib.source_remove(self._search_debounce_id)
            self._search_debounce_id = None

        def apply_filter():
            if not search_text:
                self.filter_model.set_filter(None)
            else:
                # Rebuild the filter each query: re-setting the same
                # CustomFilter instance may not trigger a refilter, and the
                # closure captures this call's latest search text anyway.
                self.filter_model.set_filter(
                    Gtk.CustomFilter.new(
                        lambda item: self._filter_func(item, search_text)
                    )
                )
            self._search_debounce_id = None
            GLib.idle_add(self._update_empty_state)
            return False

        # Increase debounce from 120ms to 200ms
        oneshot = getattr(self.player, "_register_oneshot_timer", None)
        register = oneshot or getattr(self.player, "_register_timer", None)
        if register is not None:
            self._search_debounce_id = register(200, apply_filter)
        else:
            self._search_debounce_id = GLib.timeout_add(200, apply_filter)

    def _filter_func(self, item, search_text):
        if item is None:
            return False
        raw = item.get_string() if hasattr(item, "get_string") else str(item)
        title, track_id = (*raw.rsplit("|", 1), "")[:2] if "|" in raw else (raw, "")
        terms = [t for t in search_text.split() if t]
        if not terms:
            return True
        haystacks = [title.lower()]
        if track_id:
            pitem = self._playlist_by_id.get(track_id)
            if pitem is not None:
                path = (
                    pitem.get("path", "")
                    if isinstance(pitem, dict)
                    else (pitem.path or "")
                )
                haystacks.append(path.lower())
        return all(any(term in h for h in haystacks) for term in terms)

    def on_smart_selected(self, dropdown, pspec):
        kind = _SMART_KIND_BY_INDEX.get(dropdown.get_selected())
        if kind is None:
            return
        if self.player.apply_smart_playlist(kind):
            self.smart_restore_btn.set_visible(True)
        dropdown.set_selected(0)

    def on_smart_restore(self, button):
        if self.player.clear_smart_playlist():
            self.smart_restore_btn.set_visible(False)
        self.smart_dropdown.set_selected(0)

    def on_clear_search(self, button):
        self.search_entry.set_text("")
        self.filter_model.set_filter(None)
        self._update_empty_state()

    def on_shuffle(self, button):
        if self.player.playlist:
            current_item = self._current_playlist_item()
            random.shuffle(self.player.playlist)
            self.player._invalidate_playlist_index()
            self.player.shuffled_indices = []
            self._rebuild_playlist_index()
            self.player._update_playlist_display()
            self.player.save_playlist()
            self._restore_current_track(current_item)

    def on_sort_changed(self, dropdown, pspec):
        selected = dropdown.get_selected()
        if selected == 0:
            return
        current_item = self._current_playlist_item()
        if selected == 1:
            self.player.playlist.sort(key=lambda x: (getattr(x, "title", "") or "").lower())
        elif selected == 2:
            self.player.playlist.sort(key=lambda x: (getattr(x, "path", "") or "").lower())
        elif selected == 3:
            self.player.playlist.sort(key=lambda x: getattr(x, "duration", 0) or 0)
        self.player._invalidate_playlist_index()
        self.player.shuffled_indices = []
        self._rebuild_playlist_index()
        self.player._update_playlist_display()
        self.player.save_playlist()
        self._restore_current_track(current_item)

    def select_track(self, playlist_index: int) -> None:
        """Select the view row for ``playlist_index`` in the playlist.

        The selection model sits on top of the sort+filter models, so a raw
        playlist index only matches the view when no filter is active.  Find
        the row whose stored ``title|id`` string carries this item's id.
        """
        playlist = getattr(self.player, "playlist", None) or []
        if not (0 <= playlist_index < len(playlist)):
            self.selection_model.set_selected(Gtk.INVALID_LIST_POSITION)
            return
        item = playlist[playlist_index]
        track_id = getattr(item, "id", None) or (
            item.get("id") if isinstance(item, dict) else None
        )
        if not track_id:
            return
        model = self.filter_model
        # Fast path: the sort model has no sorter and the store mirrors
        # playlist order, so when nothing is filtered out the view position
        # equals the playlist index — no per-row string scan needed.
        if model.get_n_items() == len(playlist):
            self.selection_model.set_selected(playlist_index)
            self.refresh_now_playing()
            return
        for pos in range(model.get_n_items()):
            row = model.get_item(pos)
            if row is None:
                continue
            row_id = row.get_string().rsplit("|", 1)[-1]
            if row_id == track_id:
                self.selection_model.set_selected(pos)
                self.refresh_now_playing()
                return
        self.refresh_now_playing()

    def _find_playlist_index(self, track_id: str):
        """O(1) track-id -> playlist index lookup with a linear fallback."""
        playlist = getattr(self.player, "playlist", None) or []
        idx = self._index_by_id.get(track_id)
        if idx is not None and 0 <= idx < len(playlist):
            pitem = playlist[idx]
            pid = getattr(pitem, "id", None) or (
                pitem.get("id") if isinstance(pitem, dict) else None
            )
            if pid == track_id:
                return idx
        for i, pitem in enumerate(playlist):
            pid = getattr(pitem, "id", None) or (
                pitem.get("id") if isinstance(pitem, dict) else None
            )
            if pid == track_id:
                return i
        return None

    def _current_playlist_item(self):
        """Return the playlist item at the current track index, if any."""
        idx = getattr(self.player, "current_track", -1)
        playlist = getattr(self.player, "playlist", None) or []
        if 0 <= idx < len(playlist):
            return playlist[idx]
        return None

    def _restore_current_track(self, item) -> None:
        """Point ``current_track`` back at ``item`` after a playlist reorder."""
        if item is None:
            return
        item_id = getattr(item, "id", None) or (item.get("id") if isinstance(item, dict) else None)
        if not item_id:
            return
        for i, pitem in enumerate(self.player.playlist):
            pid = getattr(pitem, "id", None) or (
                pitem.get("id") if isinstance(pitem, dict) else None
            )
            if pid == item_id:
                self.player.current_track = i
                return

    def update_statistics(self):
        total_tracks = len(self.player.playlist)
        total_duration = 0
        for item in self.player.playlist:
            if isinstance(item, PlaylistItem):
                dur = item.duration or 0
            elif isinstance(item, dict):
                dur = item.get("duration", 0) or 0
            else:
                continue
            if isinstance(dur, (bool, float)):
                dur = int(dur)
            elif isinstance(dur, str):
                try:
                    dur = int(float(dur))
                except ValueError:
                    dur = 0
            elif not isinstance(dur, int):
                dur = 0
            if dur > 0:
                total_duration += dur
        self._rebuild_playlist_index()
        if total_duration > 0:
            hours = total_duration // 3600
            minutes = (total_duration % 3600) // 60
            duration_text = f"{hours}h {minutes}m" if hours else f"{minutes}m"
            stats_text = f"{total_tracks} tracks • {duration_text}"
        else:
            stats_text = f"{total_tracks} tracks"
        self.stats_label.set_text(stats_text)
        self._update_empty_state()

    def on_import_m3u(self, button):
        dialog = Gtk.FileDialog(title="Import M3U Playlist")
        dialog.set_modal(True)
        m3u_filter = Gtk.FileFilter()
        m3u_filter.set_name("M3U playlist files")
        m3u_filter.add_mime_type("audio/x-mpegurl")
        m3u_filter.add_pattern("*.m3u")
        m3u_filter.add_pattern("*.M3U")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(m3u_filter)
        dialog.set_filters(filters)
        dialog.open(self.player, None, self._on_m3u_import_selected)

    def _on_m3u_import_selected(self, dialog, result):
        try:
            file = dialog.open_finish(result)
        except GLib.GError:
            return
        if file:
            filepath = file.get_path()
            if filepath:
                self._import_m3u_file(filepath)

    def _import_m3u_file(self, filepath):
        # Reading + stat-ing every referenced path is file I/O; keep it off
        # the UI thread and add the results on the main loop.
        def _read():
            try:
                paths = read_m3u_paths(filepath)
            except OSError:
                paths = []
            GLib.idle_add(self._apply_m3u_import, paths)

        threading.Thread(target=_read, daemon=True, name="M3UImport").start()

    def _apply_m3u_import(self, imported_files):
        if imported_files:
            self.player.add_to_playlist(imported_files)

    def on_export_m3u(self, button):
        if not self.player.playlist:
            return
        dialog = Gtk.FileDialog(title="Export M3U Playlist")
        dialog.set_modal(True)
        m3u_filter = Gtk.FileFilter()
        m3u_filter.set_name("M3U playlist files")
        m3u_filter.add_mime_type("audio/x-mpegurl")
        m3u_filter.add_pattern("*.m3u")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(m3u_filter)
        dialog.set_filters(filters)
        dialog.set_initial_name("playlist.m3u")
        dialog.save(self.player, None, self._on_m3u_export_selected)

    def _on_m3u_export_selected(self, dialog, result):
        try:
            file = dialog.save_finish(result)
        except GLib.GError:
            return
        if file:
            filepath = file.get_path()
            if filepath:
                if not filepath.lower().endswith(".m3u"):
                    filepath += ".m3u"
                self._export_m3u_file(filepath)

    def _export_m3u_file(self, filepath):
        # Snapshot the paths on the UI thread, then do the stat-per-item
        # writes on a worker so large playlists don't stall the UI.
        items = list(getattr(self.player, "playlist", []) or [])

        def _write():
            try:
                write_m3u_lines(filepath, items)
            except OSError:
                log.debug("M3U export failed for %s", filepath, exc_info=True)

        threading.Thread(target=_write, daemon=True, name="M3UExport").start()

    def on_remove_duplicates(self, button):
        if not self.player.playlist:
            return
        seen_paths = set()
        duplicates_removed = 0
        unique_playlist = []
        for item in self.player.playlist:
            item_path = getattr(item, "path", None) or (
                item.get("path") if isinstance(item, dict) else None
            )
            try:
                norm_path = os.path.realpath(item_path) if item_path else ""
            except OSError:
                norm_path = item_path or ""
            if norm_path and norm_path in seen_paths:
                duplicates_removed += 1
                continue
            if norm_path:
                seen_paths.add(norm_path)
            unique_playlist.append(item)
        if duplicates_removed > 0:
            # Capture the now-playing item's identity before reindexing so
            # current_track still points at the same song afterwards.
            current_id = None
            idx = getattr(self.player, "current_track", -1)
            if 0 <= idx < len(self.player.playlist):
                current_id = getattr(self.player.playlist[idx], "id", None)
            self.player.playlist = unique_playlist
            if current_id:
                for i, item in enumerate(unique_playlist):
                    if getattr(item, "id", None) == current_id:
                        self.player.current_track = i
                        break
                else:
                    self.player.current_track = -1
            # Mirror the dedup into the smart-playlist backup so removed
            # duplicates don't resurrect when the smart view is cleared.
            backup = getattr(self.player, "_smart_backup", None)
            if backup is not None:
                seen_backup = set()
                deduped = []
                for pitem in backup:
                    ppath = getattr(pitem, "path", "") or (
                        pitem.get("path", "") if isinstance(pitem, dict) else ""
                    )
                    try:
                        norm = os.path.realpath(ppath) if ppath else ""
                    except OSError:
                        norm = ppath
                    if norm:
                        if norm in seen_backup:
                            continue
                        seen_backup.add(norm)
                    deduped.append(pitem)
                self.player._smart_backup = deduped
            self.player._invalidate_playlist_index()
            self.player.shuffled_indices = []
            self._rebuild_playlist_index()
            self.player._update_playlist_display()
            self.player.save_playlist()
            self.update_statistics()

    def on_row_activated(self, column_view, position):
        item = self.selection_model.get_item(position)
        if item is None:
            return
        stored_string = item.get_string()
        if "|" in stored_string:
            track_title, track_id = stored_string.rsplit("|", 1)
        else:
            track_title = stored_string
            track_id = hashlib.md5(track_title.encode()).hexdigest()[:16]
        # O(1) id lookup instead of a linear scan over the playlist.
        idx = self._find_playlist_index(track_id)
        if idx is not None:
            self.player.play_track(idx)

    def on_fix_tags(self, button):
        if not hasattr(self.player, "playlist") or not self.player.playlist:
            self.player.set_status_message("No tracks in playlist to fix")
            return
        if not METADATA_FIXER_AVAILABLE:
            self.player.set_status_message("Metadata fixer not available")
            return
        self._run_fix_tags()

    def _run_fix_tags(self):
        if getattr(self, "_fix_tags_in_progress", False):
            self.player.set_status_message("Tag fix already in progress")
            return
        if not self.player.playlist:
            return
        file_paths = [
            item.path
            for item in self.player.playlist
            if hasattr(item, "path") and item.path and os.path.exists(item.path)
        ]
        if not file_paths:
            self.player.set_status_message("No valid files to fix")
            return
        self._fix_tags_in_progress = True
        self.player.set_status_message(f"Fixing metadata for {len(file_paths)} tracks...")

        def fix_in_background():
            fixer = MetadataFixer()
            results = fixer.fix_files_threaded(file_paths, metadata=None, cleanup_options=None)
            successful = sum(1 for r in results.values() if r.get("success", False))
            failed = len(results) - successful
            GLib.idle_add(self._on_fix_tags_complete, successful, failed)

        thread = threading.Thread(target=fix_in_background, daemon=True)
        thread.start()

    def _on_fix_tags_complete(self, successful: int, failed: int):
        # The in-progress flag was set in _run_fix_tags before the worker
        # started; the impl callback clears it.
        GLib.idle_add(self._on_fix_tags_complete_impl, successful, failed)

    def _on_fix_tags_complete_impl(self, successful: int, failed: int):
        self._fix_tags_in_progress = False
        self.player.set_status_message(f"Fixed {successful} tracks, {failed} failed")
        if hasattr(self.player, "_update_playlist_display"):
            self.player._update_playlist_display()
