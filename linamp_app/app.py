"""The Gtk.Application subclass and the process entry point."""

from __future__ import annotations

import ctypes
import logging
import os
import sys

from .deps import Gio, GLib, Gst, Gtk
from .window import WinampWindow


class LinAmpApp(Gtk.Application):
    def __init__(self):
        super().__init__(application_id="io.github.kosmonova71.linamp")
        self.win = None
        self._install_log_filters()
        Gst.init(None)
        self._warm_up_font_metrics()
        settings = Gtk.Settings.get_default()
        if settings:
            scheme = getattr(Gtk, "InterfaceColorScheme", None)
            if scheme and settings.find_property("gtk-interface-color-scheme"):
                settings.set_property("gtk-interface-color-scheme", scheme.DARK)
            elif settings.find_property("gtk-application-prefer-dark-theme"):
                settings.set_property("gtk-application-prefer-dark-theme", True)

    @staticmethod
    def _install_log_filters():
        """Silence known-benign GTK warnings emitted during early layout.

        GtkImage can report an uninitialized baseline (INT_MIN) when it is
        measured while Pango font metrics are still initializing; GTK then
        warns that the baseline is outside the widget's size. This is a
        cosmetic GTK4 quirk, not an app bug. GTK4 logs through structured
        logging, which bypasses ``GLib.log_set_handler``, so a log writer
        is used instead; it runs before any widgets exist.
        """

        def writer(log_level, fields, n_fields, user_data):
            domain = message = None
            for field in fields:
                try:
                    if field.key == "GLIB_DOMAIN":
                        domain = ctypes.string_at(field.value).decode(
                            "utf-8", "replace"
                        )
                    elif field.key == "MESSAGE":
                        message = ctypes.string_at(field.value).decode(
                            "utf-8", "replace"
                        )
                except Exception:
                    continue
            if (
                domain == "Gtk"
                and message
                and "reported baselines" in message
                and "GtkImage" in message
            ):
                return GLib.LogWriterOutput.HANDLED
            # A custom writer replaces the default chain entirely;
            # UNHANDLED would silently drop the message, so forward
            # everything else to the real default writer.
            return GLib.log_writer_default(log_level, fields, n_fields)

        GLib.log_set_writer_func(writer, None)

    @staticmethod
    def _warm_up_font_metrics():
        """Force Pango/fontconfig init before widgets are measured.

        GtkImage computes its baseline alignment from Pango font metrics at
        first measure; if fontconfig is still initializing, the metrics can
        come back zeroed and GTK logs spurious "reported baselines" warnings.
        """
        try:
            from .deps import Pango

            font_map = Pango.font_map_get_default()
            if font_map is None:
                return
            context = Pango.FontMap.create_context(font_map)
            context.get_metrics(None, None)
        except Exception:
            pass

    def do_activate(self):
        if not self.win:
            self.win = WinampWindow(application=self, title="LinAmp")
            self.win.present()
            self.win.grab_focus()
        else:
            self.win.present()

    def do_shutdown(self):
        if hasattr(self, "win") and self.win is not None:
            self.win.full_cleanup()
        Gtk.Application.do_shutdown(self)

    def do_startup(self):
        Gtk.Application.do_startup(self)
        self.setup_menu()
        resize_action = Gio.SimpleAction.new("resize_to_cover_art", None)
        resize_action.connect("activate", self.on_resize_to_cover_art)
        self.add_action(resize_action)
        self.set_accels_for_action("app.resize_to_cover_art", ["<Control>r"])
        args = [a for a in sys.argv[1:] if not a.startswith("-")]
        if args:
            if not self.win:
                self.win = WinampWindow(application=self, title="LinAmp")
            self.win.add_to_playlist(args)
            if self.win.playlist:
                self.win.cleanup_invalid_tracks()
                if self.win.playlist:
                    self.win.play_track(0)

    def setup_menu(self):
        open_action = Gio.SimpleAction.new("open", None)
        open_action.connect("activate", self.on_open)
        open_folder_action = Gio.SimpleAction.new("open_folder", None)
        open_folder_action.connect("activate", self.on_open_folder)
        add_to_playlist_action = Gio.SimpleAction.new("add_to_playlist", None)
        add_to_playlist_action.connect("activate", self.on_add_to_playlist)
        add_folder_to_playlist_action = Gio.SimpleAction.new("add_folder_to_playlist", None)
        add_folder_to_playlist_action.connect("activate", self.on_add_folder_to_playlist)
        cleanup_action = Gio.SimpleAction.new("cleanup_invalid", None)
        cleanup_action.connect("activate", self.on_cleanup_invalid)
        quit_action = Gio.SimpleAction.new("quit", None)
        quit_action.connect("activate", lambda *_: self.quit())
        self.add_action(open_action)
        self.add_action(open_folder_action)
        self.add_action(add_to_playlist_action)
        self.add_action(add_folder_to_playlist_action)
        self.add_action(cleanup_action)
        self.add_action(quit_action)
        menu = Gio.Menu()
        file_menu = Gio.Menu()
        file_menu.append("Open File", "app.open")
        file_menu.append("Open Folder", "app.open_folder")
        file_menu.append("Add to Playlist", "app.add_to_playlist")
        file_menu.append("Add Folder to Playlist", "app.add_folder_to_playlist")
        file_menu.append("Cleanup Invalid Tracks", "app.cleanup_invalid")
        file_menu.append("Resize Window to Cover Art", "app.resize_to_cover_art")
        file_menu.append("Quit", "app.quit")
        menu.append_submenu("File", file_menu)
        self.set_menubar(menu)

    @staticmethod
    def _audio_filters() -> Gio.ListStore:
        audio_filter = Gtk.FileFilter()
        audio_filter.set_name("Audio files")
        audio_filter.add_mime_type("audio/*")
        filters = Gio.ListStore.new(Gtk.FileFilter)
        filters.append(audio_filter)
        return filters

    def on_open(self, action, param):
        dialog = Gtk.FileDialog(title="Open Audio File")
        dialog.set_modal(True)
        dialog.set_filters(self._audio_filters())
        dialog.open(self.win, None, self._on_open_file_selected)

    def _on_open_file_selected(self, dialog, result):
        try:
            file = dialog.open_finish(result)
        except GLib.GError:
            return
        file_path = file.get_path() if file else None
        if file_path:
            self._reset_playlist()
            self._handle_playlist_addition(file_path, is_folder=False)

    def on_add_to_playlist(self, action, param):
        dialog = Gtk.FileDialog(title="Add to Playlist")
        dialog.set_modal(True)
        dialog.set_filters(self._audio_filters())
        dialog.open_multiple(self.win, None, self._on_add_files_selected)

    def _on_add_files_selected(self, dialog, result):
        try:
            files = dialog.open_multiple_finish(result)
        except GLib.GError:
            return
        paths = []
        for file in files:
            file_path = file.get_path()
            if file_path and os.path.isfile(file_path):
                paths.append(file_path)
        if paths:
            was_empty = not self.win.playlist
            # One batched call: add_to_playlist rebuilds its dedup set per
            # invocation, so per-file calls are O(n²) on large selections.
            self.win.add_to_playlist(paths)
            if was_empty and self.win.playlist:
                self.win.play_track(0)

    def on_open_folder(self, action, param):
        dialog = Gtk.FileDialog(title="Open Music Folder")
        dialog.set_modal(True)
        dialog.select_folder(self.win, None, self._on_open_folder_selected)

    def _on_open_folder_selected(self, dialog, result):
        try:
            folder = dialog.select_folder_finish(result)
        except GLib.GError:
            return
        folder_path = folder.get_path() if folder else None
        if folder_path:
            self._reset_playlist()
            self._handle_playlist_addition(folder_path, is_folder=True)

    def on_add_folder_to_playlist(self, action, param):
        dialog = Gtk.FileDialog(title="Add Music Folder to Playlist")
        dialog.set_modal(True)
        dialog.select_folder(self.win, None, self._on_add_folder_selected)

    def _on_add_folder_selected(self, dialog, result):
        try:
            folder = dialog.select_folder_finish(result)
        except GLib.GError:
            return
        folder_path = folder.get_path() if folder else None
        if folder_path:
            self._handle_playlist_addition(folder_path, is_folder=True)

    def _reset_playlist(self):
        win = self.win
        # "Open" replaces the queue and playback: stop the current track so
        # an async folder scan doesn't leave the old song playing over the
        # new queue (and so the scan-complete autoplay gate can fire).
        stop = getattr(win, "on_stop", None)
        if callable(stop):
            try:
                stop(None)
            except Exception:
                pass
        # A smart-playlist view is transient: restore the backing playlist
        # before clearing, otherwise new adds would land in the view while
        # _smart_backup (what save_playlist persists) kept the old tracks.
        if getattr(win, "_smart_backup", None) is not None:
            clear_smart = getattr(win, "clear_smart_playlist", None)
            if clear_smart is not None:
                clear_smart()
        win.playlist.clear()
        win.current_track = -1
        win.shuffled_indices = []
        win._invalidate_playlist_index()
        if hasattr(win, "playlist_tab"):
            win.playlist_tab.selection_model.set_selected(Gtk.INVALID_LIST_POSITION)
            store = win.playlist_tab.playlist_store
            store.splice(0, store.get_n_items(), [])
            win.playlist_tab.update_statistics()

    def _handle_playlist_addition(self, file_path, is_folder=False):
        if not file_path or not hasattr(self, "win") or not self.win:
            return False
        was_empty = not self.win.playlist
        if is_folder:
            self.win.add_folder_to_playlist(file_path)
        else:
            self.win.add_to_playlist([file_path])
        if was_empty and self.win.playlist:
            self.win.play_track(0)
        return True

    def on_cleanup_invalid(self, action, param):
        if hasattr(self, "win") and self.win:
            self.win.cleanup_invalid_tracks()

    def on_resize_to_cover_art(self, action, param):
        if hasattr(self.win, "cover_art_widget") and self.win.cover_art_widget:
            self.win.resize_to_cover_art()


def main() -> int:
    level = getattr(logging, os.environ.get("LINAMP_LOG_LEVEL", "INFO").upper(), logging.INFO)
    logging.basicConfig(
        level=level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    app = LinAmpApp()
    return app.run(sys.argv)
