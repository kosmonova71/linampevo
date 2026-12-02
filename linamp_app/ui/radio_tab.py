"""Internet radio tab: station list, filtering, and playback."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from ..deps import Gdk, GLib, Gtk, Pango
from ..stations import (
    DEFAULT_RADIO_STATIONS,
    RadioStation,
    _radio_logo_cache_path,
    fetch_radio_logo,
    load_radio_stations,
    preload_radio_logos,
    save_radio_stations,
)
from .widgets import create_icon_button

log = logging.getLogger(__name__)


class RadioTab(Gtk.Box):
    def __init__(self, player):
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.player = player
        self.add_css_class("radio-tab")
        self.set_spacing(8)
        self.set_margin_top(8)
        self.set_margin_bottom(8)
        self.set_margin_start(8)
        self.set_margin_end(8)
        self._is_playing_radio = False
        self._playing_station_url = ""
        self._radio_buffer_timer = 0
        self._live_timer_id = 0
        self._search_debounce_id = None
        self._stations = load_radio_stations()
        self._genres = self._build_genres()
        self._visible_stations = []
        # Warm logo cache in background so list rows paint quickly
        try:
            preload_radio_logos(self._stations)
        except Exception as e:
            log.debug("Radio logo preload failed: %s", e)

        header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        header.set_halign(Gtk.Align.START)
        self.append(header)
        title_label = Gtk.Label(label="Internet Radio")
        title_label.add_css_class("section-header")
        title_label.set_halign(Gtk.Align.START)
        header.append(title_label)

        self.live_indicator = Gtk.Label(label="")
        self.live_indicator.add_css_class("live-indicator")
        self.live_indicator.set_halign(Gtk.Align.END)
        header.append(self.live_indicator)

        # Now-playing strip: shown while a station is streaming.
        self.now_playing_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        self.now_playing_box.add_css_class("radio-now-playing")
        self.now_playing_box.set_visible(False)
        self.append(self.now_playing_box)

        np_logo = Gtk.Image()
        np_logo.set_size_request(36, 36)
        np_logo.set_pixel_size(36)
        np_logo.add_css_class("radio-np-logo")
        np_logo.set_from_icon_name("audio-x-generic")
        self.now_playing_box.append(np_logo)
        self._np_logo = np_logo

        np_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=1)
        np_text.set_valign(Gtk.Align.CENTER)
        np_text.set_hexpand(True)
        self.now_playing_box.append(np_text)

        self.np_name_label = Gtk.Label(label="")
        self.np_name_label.add_css_class("radio-np-name")
        self.np_name_label.set_halign(Gtk.Align.START)
        self.np_name_label.set_ellipsize(Pango.EllipsizeMode.END)
        np_text.append(self.np_name_label)

        self.np_sub_label = Gtk.Label(label="")
        self.np_sub_label.add_css_class("radio-np-sub")
        self.np_sub_label.set_halign(Gtk.Align.START)
        self.np_sub_label.set_ellipsize(Pango.EllipsizeMode.END)
        np_text.append(self.np_sub_label)

        self.np_live_label = Gtk.Label(label="")
        self.np_live_label.add_css_class("live-indicator")
        self.now_playing_box.append(self.np_live_label)

        np_stop_btn = Gtk.Button()
        np_stop_btn.add_css_class("flat")
        np_stop_btn.add_css_class("radio-play-btn")
        np_stop_btn.set_tooltip_text("Stop station")
        np_stop_btn.set_valign(Gtk.Align.CENTER)
        np_stop_img = Gtk.Image.new_from_icon_name("media-playback-stop-symbolic")
        np_stop_btn.set_child(np_stop_img)
        np_stop_btn.connect("clicked", self._on_now_playing_stop)
        self.now_playing_box.append(np_stop_btn)

        main_layout = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.append(main_layout)

        toolbar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        main_layout.append(toolbar)

        add_btn = create_icon_button("Add Stream", "list-add-symbolic")
        add_btn.connect("clicked", self.on_add_stream)
        toolbar.append(add_btn)

        remove_btn = create_icon_button("Remove", "list-remove-symbolic")
        remove_btn.connect("clicked", self.on_remove_station)
        toolbar.append(remove_btn)

        defaults_btn = create_icon_button("Load Defaults", "document-open-symbolic")
        defaults_btn.connect("clicked", self.on_load_defaults)
        toolbar.append(defaults_btn)

        refresh_btn = create_icon_button("Refresh", "view-refresh-symbolic")
        refresh_btn.connect("clicked", self.on_refresh)
        toolbar.append(refresh_btn)

        search_container = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        main_layout.append(search_container)

        self.search_entry = Gtk.Entry()
        self.search_entry.set_placeholder_text("Filter stations...")
        self.search_entry.set_hexpand(True)
        self.search_entry.add_css_class("search-entry")
        self.search_entry.connect("changed", self.on_search_changed)
        search_container.append(self.search_entry)

        self._genre_store = Gtk.StringList.new(self._genres)
        self.genre_filter = Gtk.DropDown.new(self._genre_store)
        self.genre_filter.add_css_class("radio-filter-dropdown")
        self.genre_filter.set_selected(0)
        self.genre_filter.connect("notify::selected", self.on_genre_filter_changed)
        search_container.append(self.genre_filter)

        self._sort_store = Gtk.StringList.new(["Sort: Default", "Sort: Name", "Sort: Genre"])
        self.sort_filter = Gtk.DropDown.new(self._sort_store)
        self.sort_filter.add_css_class("radio-filter-dropdown")
        self.sort_filter.set_selected(0)
        self.sort_filter.connect("notify::selected", self._on_sort_changed)
        search_container.append(self.sort_filter)

        station_container = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        station_container.set_margin_top(8)
        main_layout.append(station_container)

        station_header_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        station_container.append(station_header_row)
        station_header = Gtk.Label(label="Stations")
        station_header.add_css_class("section-header")
        station_header.set_halign(Gtk.Align.START)
        station_header_row.append(station_header)
        self.station_count_label = Gtk.Label(label="")
        self.station_count_label.add_css_class("radio-station-count")
        self.station_count_label.set_halign(Gtk.Align.END)
        self.station_count_label.set_hexpand(True)
        station_header_row.append(self.station_count_label)

        scrolled = Gtk.ScrolledWindow(
            hscrollbar_policy=Gtk.PolicyType.AUTOMATIC, vscrollbar_policy=Gtk.PolicyType.AUTOMATIC
        )
        scrolled.add_css_class("radio-scrolled")
        scrolled.set_hexpand(True)
        scrolled.set_vexpand(True)

        self.empty_label = Gtk.Label(label="No stations match your filters")
        self.empty_label.add_css_class("empty-state")
        self.empty_label.set_halign(Gtk.Align.CENTER)
        self.empty_label.set_valign(Gtk.Align.CENTER)
        self.empty_label.set_hexpand(True)
        self.empty_label.set_vexpand(True)
        self.empty_label.set_visible(False)
        overlay = Gtk.Overlay()
        overlay.set_hexpand(True)
        overlay.set_vexpand(True)
        overlay.set_child(scrolled)
        overlay.add_overlay(self.empty_label)
        station_container.append(overlay)

        self.store = Gtk.StringList()
        self._populate_store()

        self.selection_model = Gtk.SingleSelection(model=self.store)
        self.column_view = Gtk.ColumnView(model=self.selection_model)
        self.column_view.add_css_class("radio-view")
        self.column_view.set_hexpand(True)
        self.column_view.set_vexpand(True)
        factory = Gtk.SignalListItemFactory()
        factory.connect("setup", self._on_station_factory_setup)
        factory.connect("bind", self._on_station_factory_bind)
        col = Gtk.ColumnViewColumn(title="Stations", factory=factory)
        self.column_view.append_column(col)
        self.column_view.connect("activate", self.on_station_activated)
        scrolled.set_child(self.column_view)
        self.selection_model.connect("selection-changed", self.on_selection_changed)
        # Keep the per-row "now playing" marker in sync with the engine;
        # playback can also stop from the player tab or on track errors.
        register = getattr(self.player, "_register_timer", None)
        if register is not None:
            register(1000, self._sync_play_state)
        else:
            GLib.timeout_add(1000, self._sync_play_state)

    def _build_genres(self) -> list[str]:
        """Genre filter options: 'All Genres' plus every genre in use."""
        genres = ["All Genres"]
        seen = {"all genres"}
        for station in self._stations:
            genre = (station.get("genre") or "").strip()
            if genre and genre.lower() not in seen:
                seen.add(genre.lower())
                genres.append(genre)
        return genres

    def _refresh_genres(self):
        """Rebuild the genre dropdown after the station list changes."""
        self._genres = self._build_genres()
        self._genre_store.splice(0, self._genre_store.get_n_items(), self._genres)
        self.genre_filter.set_selected(0)

    def _populate_store(self):
        filter_text = (
            self.search_entry.get_text().lower() if hasattr(self, "search_entry") else ""
        )
        genre_idx = self.genre_filter.get_selected() if hasattr(self, "genre_filter") else 0
        genre = (
            self._genres[genre_idx]
            if 0 <= genre_idx < len(self._genres)
            else "All Genres"
        )
        matches = []
        for station in self._stations:
            name = station.get("name", "")
            station_genre = station.get("genre", "")
            url = station.get("url", "")
            if filter_text and filter_text not in name.lower() and filter_text not in url.lower():
                continue
            if genre != "All Genres" and station_genre.lower() != genre.lower():
                continue
            matches.append(station)

        sort_idx = (
            self.sort_filter.get_selected() if hasattr(self, "sort_filter") else 0
        )
        if sort_idx == 1:
            matches.sort(key=lambda s: s.get("name", "").lower())
        elif sort_idx == 2:
            matches.sort(
                key=lambda s: (
                    s.get("genre", "").lower(),
                    s.get("name", "").lower(),
                )
            )
        self._visible_stations = matches

        rows = []
        for station in matches:
            name = station.get("name", "")
            station_genre = station.get("genre", "")
            display = f"{name}  ·  {station_genre}" if station_genre else name
            rows.append(display)
        splice = getattr(self.store, "splice", None)
        if callable(splice):
            self.store.splice(0, self.store.get_n_items(), rows)
        else:
            for row in rows:
                self.store.append(row)

        count = len(matches)
        total = len(self._stations)
        self.empty_label.set_visible(count == 0)
        if count == total:
            self.station_count_label.set_text(f"{count} station{'s' if count != 1 else ''}")
        else:
            self.station_count_label.set_text(
                f"{count} of {total} stations"
            )

    def _on_station_factory_setup(self, factory, list_item):
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row.set_margin_top(4)
        row.set_margin_bottom(4)
        row.set_margin_start(8)
        row.set_margin_end(8)

        logo = Gtk.Image()
        logo.set_size_request(40, 40)
        logo.set_pixel_size(40)
        logo.add_css_class("radio-station-logo")
        logo.set_from_icon_name("audio-x-generic")
        row.append(logo)

        text_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        text_col.set_hexpand(True)
        text_col.set_valign(Gtk.Align.CENTER)

        title_label = Gtk.Label(label="")
        title_label.set_hexpand(True)
        title_label.set_halign(Gtk.Align.START)
        title_label.set_ellipsize(Pango.EllipsizeMode.END)
        title_label.add_css_class("radio-station-name")
        text_col.append(title_label)

        genre_label = Gtk.Label(label="")
        genre_label.add_css_class("radio-station-genre")
        genre_label.set_halign(Gtk.Align.START)
        genre_label.set_ellipsize(Pango.EllipsizeMode.END)
        text_col.append(genre_label)

        row.append(text_col)

        play_btn = Gtk.Button()
        play_btn.add_css_class("flat")
        play_btn.add_css_class("radio-play-btn")
        play_btn.set_tooltip_text("Play station")
        play_btn.set_valign(Gtk.Align.CENTER)
        play_img = Gtk.Image.new_from_icon_name("media-playback-start-symbolic")
        play_btn.set_child(play_img)
        play_btn.connect("clicked", self._on_station_play_clicked, list_item)
        row.append(play_btn)

        list_item.set_child(row)

    def _on_station_factory_bind(self, factory, list_item):
        # The store and _visible_stations are appended in the same order in
        # _populate_store, so the row position indexes stations directly —
        # no fragile display-string matching (which broke on duplicate names).
        pos = list_item.get_position()
        if pos is None or pos < 0 or pos >= len(self._visible_stations):
            return
        station_data = self._visible_stations[pos]

        row = list_item.get_child()
        if not row or not isinstance(row, Gtk.Box):
            return

        logo = row.get_first_child()
        text_col = logo.get_next_sibling() if logo else None
        play_btn = text_col.get_next_sibling() if text_col else None
        title_label = text_col.get_first_child() if text_col else None
        genre_label = title_label.get_next_sibling() if title_label else None

        if title_label and isinstance(title_label, Gtk.Label):
            title_label.set_text(station_data.get("name", ""))
        if genre_label and isinstance(genre_label, Gtk.Label):
            genre = station_data.get("genre", "")
            host = urlparse(station_data.get("url", "")).netloc
            genre_label.set_text(" · ".join(part for part in (genre, host) if part))

        if logo and isinstance(logo, Gtk.Image):
            logo_url = station_data.get("logo", "")
            self._apply_station_logo(logo, logo_url)

        is_playing = bool(
            self._playing_station_url
            and station_data.get("url") == self._playing_station_url
        )
        if is_playing:
            row.add_css_class("radio-row-playing")
        else:
            row.remove_css_class("radio-row-playing")
        if play_btn and isinstance(play_btn, Gtk.Button):
            play_btn.set_tooltip_text(
                "Stop station" if is_playing else "Play station"
            )
            play_img = play_btn.get_child()
            if play_img and isinstance(play_img, Gtk.Image):
                play_img.set_from_icon_name(
                    "media-playback-stop-symbolic"
                    if is_playing
                    else "media-playback-start-symbolic"
                )

    def _apply_station_logo(
        self, image_widget: Gtk.Image, logo_url: str, size: int = 40
    ) -> None:
        """Load a station logo into a Gtk.Image (cached; async-safe via idle).

        The now-playing strip calls this every second; skip the work when the
        same logo is already applied so we don't re-decode the PNG each tick.
        """
        # Track the applied (logo_url, size) on the widget itself: keying by
        # id(widget) in a side dict can alias a recycled widget address and
        # wrongly skip loading a logo for a new row.
        data_key = "linamp-applied-logo"

        def _get_applied():
            try:
                return image_widget.get_data(data_key)
            except Exception:
                return None

        def _set_applied(value):
            try:
                image_widget.set_data(data_key, value)
            except Exception:
                pass

        if not logo_url:
            image_widget.set_from_icon_name("audio-x-generic")
            _set_applied(None)
            return
        if _get_applied() == (logo_url, size):
            return
        _set_applied((logo_url, size))

        def _set_from_path(path_str: str) -> bool:
            try:
                texture = Gdk.Texture.new_from_filename(path_str)
                image_widget.set_from_paintable(texture)
                image_widget.set_size_request(size, size)
            except Exception:
                image_widget.set_from_icon_name("audio-x-generic")
            return False

        # Local bundled / already-cached path
        local = Path(logo_url).expanduser()
        if local.is_file():
            _set_from_path(str(local))
            return

        cache = _radio_logo_cache_path(logo_url)
        if cache.exists():
            _set_from_path(str(cache))
            return

        # Placeholder while downloading
        image_widget.set_from_icon_name("audio-x-generic")

        def _download():
            path = fetch_radio_logo(logo_url)
            if path and path.exists():
                GLib.idle_add(_set_from_path, str(path))

        threading.Thread(target=_download, daemon=True, name="RadioLogoFetch").start()

    def on_selection_changed(self, selection, position, n_items):
        pass  # Intentional: selection changes are handled by row activation

    def on_search_changed(self, entry):
        def apply_filter():
            self._search_debounce_id = None
            self._populate_store()
            return False

        if self._search_debounce_id:
            cancel = getattr(self.player, "_cancel_source", None)
            if cancel is not None:
                cancel(self._search_debounce_id)
            else:
                GLib.source_remove(self._search_debounce_id)
        oneshot = getattr(self.player, "_register_oneshot_timer", None)
        register = oneshot or getattr(self.player, "_register_timer", None)
        if register is not None:
            self._search_debounce_id = register(200, apply_filter)
        else:
            self._search_debounce_id = GLib.timeout_add(200, apply_filter)

    def on_genre_filter_changed(self, dropdown, pspec):
        self._populate_store()

    def _on_sort_changed(self, dropdown, pspec):
        self._populate_store()

    def on_station_activated(self, column_view, position):
        if position < 0 or position >= len(self._visible_stations):
            return
        station = self._visible_stations[position]
        self._play_station(station)

    def _on_station_play_clicked(self, button, list_item):
        pos = list_item.get_position()
        if pos is None or pos < 0 or pos >= len(self._visible_stations):
            return
        station = self._visible_stations[pos]
        url = station.get("url", "")
        if url and url == self._playing_station_url:
            # Clicking the playing station stops it.
            self._playing_station_url = ""
            self._is_playing_radio = False
            self.player.on_stop(None)
            self._update_now_playing()
            return
        self._play_station(station)

    def _sync_play_state(self):
        """Mirror the engine's radio state onto the station list rows.

        ``_is_playing_radio`` is derived from the engine every tick: playback
        can start/stop outside this tab (player tab, MPRIS, errors, tab
        switches), and a stale flag leaves the now-playing strip and LIVE
        indicator stuck.
        """
        player = self.player
        is_radio = (
            getattr(player, "_is_radio_stream", False)
            and getattr(player, "playing", False)
        )
        url = getattr(player, "_radio_stream_uri", "") if is_radio else ""
        if url != self._playing_station_url:
            self._playing_station_url = url
            self._populate_store()
        was_playing = self._is_playing_radio
        self._is_playing_radio = is_radio
        if is_radio:
            if self._live_timer_id == 0:
                # (Re)arm the LIVE readout — e.g. after the window suspended
                # it on a tab switch or playback resumed via MPRIS.
                self._update_live_indicator()
        elif was_playing:
            # Stream stopped or failed (e.g. reconnects exhausted): stop the
            # LIVE timer and clear the indicators.
            self._cancel_live_timer()
            GLib.idle_add(self.live_indicator.set_text, "")
            GLib.idle_add(self.np_live_label.set_text, "")
        self._update_now_playing()
        return True

    def _update_now_playing(self):
        """Show/hide the now-playing strip and refresh its contents."""
        url = self._playing_station_url if self._is_playing_radio else ""
        if not url:
            self.now_playing_box.set_visible(False)
            self.np_live_label.set_text("")
            return
        station = next(
            (s for s in self._stations if s.get("url") == url),
            {"name": getattr(self.player, "_radio_stream_title", "") or url},
        )
        self.np_name_label.set_text(station.get("name") or url)
        genre = station.get("genre", "")
        host = urlparse(url).netloc
        self.np_sub_label.set_text(" · ".join(p for p in (genre, host) if p))
        self._apply_station_logo(self._np_logo, station.get("logo", ""), size=36)
        self.now_playing_box.set_visible(True)

    def _play_station(self, station):
        if not station or not station.get("url"):
            return
        url = station["url"]
        name = station.get("name", url)
        if not RadioStation.validate_url(url):
            self.player.set_status_message("Invalid stream URL")
            return
        if hasattr(self.player, "play_uri") and self.player.play_uri(url, name):
            self._playing_station_url = url
            self._is_playing_radio = True
            self._radio_start_time = time.time()
            self._update_live_indicator()
            self._update_now_playing()
            GLib.idle_add(self._start_buffer_timer)
            # Show station logo on the player cover-art widget when available
            logo_url = station.get("logo") or ""
            if logo_url:

                def _show_logo():
                    path = fetch_radio_logo(logo_url)
                    cover = getattr(
                        getattr(self.player, "player_tab", None), "cover_art_widget", None
                    )
                    if path and cover and hasattr(cover, "load_cover_from_path"):
                        GLib.idle_add(cover.load_cover_from_path, str(path))
                    return False

                threading.Thread(target=_show_logo, daemon=True, name="RadioLogoPlay").start()

    def _start_buffer_timer(self):
        # Only one buffer-check timer may exist; repeated _play_station
        # calls used to leak a new repeating timer each time.
        if self._radio_buffer_timer:
            cancel = getattr(self.player, "_cancel_source", None)
            if cancel is not None:
                cancel(self._radio_buffer_timer)
            else:
                GLib.source_remove(self._radio_buffer_timer)
        self._radio_buffer_timer = GLib.timeout_add(2000, self._check_buffer)
        return False

    def _check_buffer(self):
        # Keep the timer alive only while radio is actually playing. The
        # LIVE readout is owned by _update_live_indicator; clearing it here
        # fought that 1 Hz update and caused flicker.
        return bool(
            self._is_playing_radio and getattr(self.player, "playing", False)
        )

    def _cancel_live_timer(self):
        """Remove the self-rescheduling LIVE timer, tracked or ad-hoc."""
        timer_id = getattr(self, "_live_timer_id", 0)
        if not timer_id:
            return
        self._live_timer_id = 0
        cancel = getattr(self.player, "_cancel_source", None)
        if cancel is not None:
            cancel(timer_id)
        else:
            try:
                GLib.source_remove(timer_id)
            except (TypeError, ValueError):
                pass

    def _update_live_indicator(self):
        # The LIVE timer reschedules itself every second via an ad-hoc
        # GLib.timeout_add that _active_timers never sees; without this
        # guard it would keep firing (and idle_add-ing onto dead widgets)
        # after the window is destroyed.
        player = getattr(self, "player", None)
        if getattr(player, "_cleanup_in_progress", False) or getattr(
            player, "_cleanup_complete", False
        ):
            self._cancel_live_timer()
            return
        self._cancel_live_timer()
        if not self._is_playing_radio:
            GLib.idle_add(self.live_indicator.set_text, "")
            GLib.idle_add(self.np_live_label.set_text, "")
            return
        # Prefer the engine's start time: it is also set when playback
        # resumes via MPRIS or a reconnect, not just _play_station.
        start = getattr(self.player, "_radio_start_time", 0) or getattr(
            self, "_radio_start_time", 0
        )
        elapsed = int(time.time() - start) if start else 0
        mins = elapsed // 60
        secs = elapsed % 60
        text = f"LIVE {mins}:{secs:02d}"
        GLib.idle_add(self.live_indicator.set_text, text)
        GLib.idle_add(self.np_live_label.set_text, text)
        self._live_timer_id = GLib.timeout_add(1000, self._update_live_indicator)

    def _on_now_playing_stop(self, button):
        self._playing_station_url = ""
        self._is_playing_radio = False
        self.player.on_stop(None)

    def on_refresh(self, button):
        self._stations = load_radio_stations()
        self._refresh_genres()
        self._populate_store()
        self.player.set_status_message("Radio stations refreshed")

    def on_load_defaults(self, button):
        self._stations = [dict(s) for s in DEFAULT_RADIO_STATIONS]
        save_radio_stations(self._stations)
        self._refresh_genres()
        self._populate_store()
        self.player.set_status_message("Default stations loaded")

    def on_add_stream(self, button):
        dialog = Gtk.Dialog(title="Add Radio Stream", transient_for=self.get_root())
        dialog.set_modal(True)
        dialog.add_css_class("radio-dialog")

        content = dialog.get_content_area()
        content.set_spacing(8)
        content.set_margin_top(12)
        content.set_margin_bottom(12)
        content.set_margin_start(12)
        content.set_margin_end(12)

        def add_field(caption: str, placeholder: str) -> Gtk.Entry:
            label = Gtk.Label(label=caption)
            label.add_css_class("radio-field-label")
            label.set_halign(Gtk.Align.START)
            content.append(label)
            entry = Gtk.Entry()
            entry.set_placeholder_text(placeholder)
            content.append(entry)
            return entry

        name_entry = add_field("Station name", "e.g. Jazz FM")
        genre_entry = add_field("Genre (optional)", "e.g. Jazz")
        url_entry = add_field("Stream URL", "http:// or https:// stream URL")

        dialog.add_button("Cancel", Gtk.ResponseType.CANCEL)
        dialog.add_button("Add", Gtk.ResponseType.OK)
        dialog.set_default_response(Gtk.ResponseType.OK)

        def on_response(dlg, response_id):
            if response_id == Gtk.ResponseType.OK:
                name = name_entry.get_text().strip()
                genre = genre_entry.get_text().strip()
                url = url_entry.get_text().strip()
                if not url or not RadioStation.validate_url(url):
                    self.player.set_status_message(
                        "Invalid URL — must start with http:// or https://"
                    )
                    dialog.destroy()
                    return
                if not name:
                    name = url
                self._stations.append({"name": name, "genre": genre, "url": url})
                save_radio_stations(self._stations)
                self._refresh_genres()
                self._populate_store()
                self.player.set_status_message(f"Added station: {name}")
            dialog.destroy()

        dialog.connect("response", on_response)
        dialog.set_visible(True)

    def on_remove_station(self, button):
        selected = self.selection_model.get_selected()
        if selected is None or selected == Gtk.INVALID_LIST_POSITION:
            self.player.set_status_message("No station selected")
            return
        if selected < 0 or selected >= len(self._visible_stations):
            return
        station = self._visible_stations[selected]
        try:
            self._stations.remove(station)
        except ValueError:
            return
        save_radio_stations(self._stations)
        # Removing the station that's currently streaming must stop it —
        # otherwise playback continues with no way to identify the source.
        url = station.get("url", "")
        if url and url == getattr(self.player, "_radio_stream_uri", ""):
            self._playing_station_url = ""
            self._is_playing_radio = False
            self.player.on_stop(None)
            self._update_now_playing()
        self._refresh_genres()
        self._populate_store()
        name = station.get("name", "Unknown")
        self.player.set_status_message(f"Removed station: {name}")
