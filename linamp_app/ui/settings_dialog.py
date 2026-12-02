"""Settings dialog for application preferences."""

from __future__ import annotations

from pathlib import Path

from ..deps import Gdk, Gtk


class SettingsDialog(Gtk.Dialog):
    """Modal settings window; edits are applied to ``player.settings`` live."""

    def __init__(self, player):
        super().__init__(
            title="Settings",
            transient_for=player,
            modal=True,
            default_width=380,
            default_height=-1,
        )
        self.player = player
        key_controller = Gtk.EventControllerKey()
        key_controller.connect("key-pressed", self._on_key_pressed)
        self.add_controller(key_controller)
        content = self.get_content_area()
        content.set_spacing(12)
        content.set_margin_top(16)
        content.set_margin_bottom(16)
        content.set_margin_start(16)
        content.set_margin_end(16)

        tab_move_frame = Gtk.Frame(label="Tab move")
        tab_move_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        tab_move_box.set_margin_top(8)
        tab_move_box.set_margin_bottom(8)
        tab_move_box.set_margin_start(12)
        tab_move_box.set_margin_end(12)
        tab_move_frame.set_child(tab_move_box)
        content.append(tab_move_frame)

        self.tab_move_enabled_switch = self._add_switch_row(
            tab_move_box,
            "Allow moving tabs",
            "Let the current tab be moved left/right with "
            "Ctrl+Shift+Arrow keys or the buttons below.",
            "tab_move_enabled",
        )
        self.tab_move_wrap_switch = self._add_switch_row(
            tab_move_box,
            "Wrap around at ends",
            "Moving past the first/last tab wraps to the other end.",
            "tab_move_wrap",
        )

        move_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        move_row.set_halign(Gtk.Align.CENTER)
        tab_move_box.append(move_row)
        self.move_left_button = Gtk.Button(label="Move tab left")
        self.move_left_button.set_tooltip_text("Ctrl+Shift+Left")
        self.move_left_button.connect("clicked", lambda *_: self._move_tab(-1))
        move_row.append(self.move_left_button)
        self.move_right_button = Gtk.Button(label="Move tab right")
        self.move_right_button.set_tooltip_text("Ctrl+Shift+Right")
        self.move_right_button.connect("clicked", lambda *_: self._move_tab(1))
        move_row.append(self.move_right_button)

        visualizer_frame = Gtk.Frame(label="Visualizer")
        visualizer_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        visualizer_box.set_margin_top(8)
        visualizer_box.set_margin_bottom(8)
        visualizer_box.set_margin_start(12)
        visualizer_box.set_margin_end(12)
        visualizer_frame.set_child(visualizer_box)
        content.append(visualizer_frame)

        theme_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        theme_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        theme_text.set_hexpand(True)
        theme_title = Gtk.Label(label="Color theme")
        theme_title.set_halign(Gtk.Align.START)
        theme_title.add_css_class("settings-title")
        theme_subtitle = Gtk.Label(
            label="Swaps the shader palette family and optional tint overlay."
        )
        theme_subtitle.set_halign(Gtk.Align.START)
        theme_subtitle.add_css_class("settings-subtitle")
        theme_subtitle.set_wrap(True)
        theme_subtitle.set_max_width_chars(48)
        theme_text.append(theme_title)
        theme_text.append(theme_subtitle)
        theme_row.append(theme_text)
        self.theme_names = self._load_theme_names()
        self.theme_dropdown = Gtk.DropDown.new_from_strings(self.theme_names)
        self._syncing_theme = False
        self._syncing_switches = False
        self.theme_dropdown.set_valign(Gtk.Align.CENTER)
        self.theme_dropdown.set_tooltip_text("Visualizer color theme")
        self.theme_dropdown.connect(
            "notify::selected", self._on_theme_dropdown_changed
        )
        theme_row.append(self.theme_dropdown)
        visualizer_box.append(theme_row)

        lyrics_frame = Gtk.Frame(label="Lyrics")
        lyrics_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        lyrics_box.set_margin_top(8)
        lyrics_box.set_margin_bottom(8)
        lyrics_box.set_margin_start(12)
        lyrics_box.set_margin_end(12)
        lyrics_frame.set_child(lyrics_box)
        content.append(lyrics_frame)

        self.lyrics_auto_fetch_switch = self._add_switch_row(
            lyrics_box,
            "Fetch lyrics online",
            "Automatically search LRCLIB for lyrics on each track change.",
            "lyrics_auto_fetch",
        )

        about_frame = Gtk.Frame(label="About")
        about_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        about_box.set_margin_top(8)
        about_box.set_margin_bottom(8)
        about_box.set_margin_start(12)
        about_box.set_margin_end(12)
        about_frame.set_child(about_box)
        content.append(about_frame)

        about_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        about_text = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        about_text.set_hexpand(True)
        about_title = Gtk.Label(label="LinAmp")
        about_title.set_halign(Gtk.Align.START)
        about_title.add_css_class("settings-title")
        about_subtitle = Gtk.Label(
            label="GTK4 music player with an evolutionary shader visualizer."
        )
        about_subtitle.set_halign(Gtk.Align.START)
        about_subtitle.add_css_class("settings-subtitle")
        about_subtitle.set_wrap(True)
        about_subtitle.set_max_width_chars(48)
        about_text.append(about_title)
        about_text.append(about_subtitle)
        about_row.append(about_text)
        self.about_button = Gtk.Button(label="About…")
        self.about_button.set_valign(Gtk.Align.CENTER)
        self.about_button.set_tooltip_text("Version, authors, and licence")
        self.about_button.connect("clicked", self._on_about_clicked)
        about_row.append(self.about_button)
        about_box.append(about_row)

        self._sync_switch_states()
        self._sync_theme_selection()

        self.add_button("Close", Gtk.ResponseType.CLOSE)
        self.connect("response", self._on_response)

    def _on_response(self, _dialog, _response_id):
        self.close()

    def _on_key_pressed(self, controller, keyval, keycode, state):
        if keyval == Gdk.KEY_Escape:
            self.close()
            return True
        return False

    def _add_switch_row(self, parent, title, subtitle, setting_name):
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        text_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2)
        text_box.set_hexpand(True)
        title_label = Gtk.Label(label=title)
        title_label.set_halign(Gtk.Align.START)
        title_label.add_css_class("settings-title")
        subtitle_label = Gtk.Label(label=subtitle)
        subtitle_label.set_halign(Gtk.Align.START)
        subtitle_label.add_css_class("settings-subtitle")
        subtitle_label.set_wrap(True)
        subtitle_label.set_max_width_chars(48)
        text_box.append(title_label)
        text_box.append(subtitle_label)
        row.append(text_box)
        switch = Gtk.Switch()
        switch.set_valign(Gtk.Align.CENTER)
        switch.connect("notify::active", self._on_switch_changed, setting_name)
        row.append(switch)
        parent.append(row)
        return switch

    def _on_switch_changed(self, switch, _pspec, setting_name):
        if getattr(self, "_syncing_switches", False):
            return
        settings = getattr(self.player, "settings", None)
        if settings is None:
            return
        setattr(settings, setting_name, bool(switch.get_active()))
        schedule = getattr(self.player, "_schedule_settings_save", None)
        if schedule is not None:
            schedule()
        self._sync_move_buttons()

    def _sync_switch_states(self):
        settings = getattr(self.player, "settings", None)
        if settings is None:
            return
        # Block change notifications while syncing: set_active() emits
        # notify::active for switches whose GTK state differs, which would
        # schedule a pointless settings save on every dialog open.
        self._syncing_switches = True
        try:
            self.tab_move_enabled_switch.set_active(
                bool(getattr(settings, "tab_move_enabled", True))
            )
            self.tab_move_wrap_switch.set_active(
                bool(getattr(settings, "tab_move_wrap", True))
            )
            self.lyrics_auto_fetch_switch.set_active(
                bool(getattr(settings, "lyrics_auto_fetch", True))
            )
        finally:
            self._syncing_switches = False
        self._sync_move_buttons()

    def _sync_move_buttons(self):
        settings = getattr(self.player, "settings", None)
        enabled = bool(getattr(settings, "tab_move_enabled", True)) if settings else True
        self.move_left_button.set_sensitive(enabled)
        self.move_right_button.set_sensitive(enabled)

    def _load_theme_names(self):
        try:
            from .visualizer_tab import VISUAL_THEMES

            names = list(VISUAL_THEMES)
            if names:
                return names
        except Exception:
            pass
        return ["Default"]

    def _sync_theme_selection(self):
        settings = getattr(self.player, "settings", None)
        if settings is None:
            return
        saved = getattr(settings, "visualizer_theme", "Default")
        try:
            idx = self.theme_names.index(saved)
        except ValueError:
            idx = 0
        self._syncing_theme = True
        try:
            self.theme_dropdown.set_selected(idx)
        finally:
            self._syncing_theme = False

    def _on_theme_dropdown_changed(self, dropdown, _pspec):
        if self._syncing_theme:
            return
        idx = dropdown.get_selected()
        if not (0 <= idx < len(self.theme_names)):
            return
        name = self.theme_names[idx]
        settings = getattr(self.player, "settings", None)
        if settings is None:
            return
        settings.visualizer_theme = name
        schedule = getattr(self.player, "_schedule_settings_save", None)
        if schedule is not None:
            schedule()
        viz_tab = getattr(self.player, "visualizer_tab", None)
        apply_theme = getattr(viz_tab, "_apply_theme", None)
        if apply_theme is not None:
            apply_theme(name, persist=False)

    def _move_tab(self, direction):
        move = getattr(self.player, "move_current_tab", None)
        if move is not None:
            move(direction)

    def _on_about_clicked(self, _button):
        dialog = Gtk.AboutDialog()
        dialog.set_transient_for(self)
        dialog.set_program_name("LinAmp")
        dialog.set_version(self._app_version())
        dialog.set_comments(
            "A GTK4 music player with an evolutionary shader "
            "visualizer."
        )
        dialog.set_license_type(Gtk.License.MIT_X11)
        dialog.set_authors(["shadowyfigure"])
        dialog.set_website("https://github.com/kosmonova71/Projects")
        logo_path = Path(__file__).parent / "about" / "logo.png"
        if logo_path.is_file():
            try:
                dialog.set_logo(Gdk.Texture.new_from_filename(str(logo_path)))
            except Exception:
                pass
        dialog.present()

    @staticmethod
    def _app_version():
        try:
            from importlib.metadata import PackageNotFoundError, version

            return version("linamp")
        except (ImportError, PackageNotFoundError):
            return "0.1.0"
