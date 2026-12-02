"""The main application window: widget composition and window state."""

from __future__ import annotations

import logging
import os

from .audio import AudioEngine
from .constants import (
    PERIODIC_SAVE_INTERVAL,
    THEME_CSS_FILE,
    UPDATE_DISPLAY_INTERVAL,
)
from .deps import (
    EVO_AVAILABLE,
    NUMPY_AVAILABLE,
    Gdk,
    Gio,
    GLib,
    Gst,
    Gtk,
    Pango,
)
from .display import DisplayController
from .layout import LayoutController
from .persistence import PersistenceController
from .playlist import PlaylistController
from .settings_model import PlayerSettings
from .ui.equalizer_tab import EqualizerTab
from .ui.lyrics_tab import LyricsTab
from .ui.player_tab import PlayerTab
from .ui.playlist_tab import PlaylistTab
from .ui.podcasts_tab import PodcastsTab
from .ui.radio_tab import RadioTab
from .ui.settings_dialog import SettingsDialog
from .ui.visualizer_tab import EvoVisualizerTab

log = logging.getLogger(__name__)


class WinampWindow(
    PersistenceController,
    DisplayController,
    LayoutController,
    AudioEngine,
    PlaylistController,
    Gtk.ApplicationWindow,
):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.set_title("LinAmp")
        self.add_css_class("linamp-window")
        self.header_bar = Gtk.HeaderBar()
        self.header_bar.add_css_class("app-header")
        self.set_titlebar(self.header_bar)
        title_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        title_box.add_css_class("title-box")
        title_label = Gtk.Label(label="LinAmp")
        title_label.add_css_class("app-title")
        title_label.set_halign(Gtk.Align.START)
        self.header_nowplaying = Gtk.Label(label="Ready")
        self.header_nowplaying.add_css_class("app-subtitle")
        self.header_nowplaying.set_halign(Gtk.Align.START)
        self.header_nowplaying.set_ellipsize(Pango.EllipsizeMode.END)
        title_box.append(title_label)
        title_box.append(self.header_nowplaying)
        self.header_bar.set_title_widget(title_box)
        settings_btn = Gtk.Button()
        settings_btn.set_tooltip_text("Settings")
        settings_btn.add_css_class("icon-button")
        settings_btn.set_child(Gtk.Image.new_from_icon_name("preferences-system-symbolic"))
        settings_btn.connect("clicked", lambda *_: self.on_settings_clicked())
        self.header_bar.pack_end(settings_btn)
        self.set_resizable(True)
        self._active_timers = set()
        self.playlist = []
        self.current_track = -1
        self.shuffled_indices = []
        self.shuffle_position = 0
        self._is_muted = False
        self._previous_volume = 1.0
        self._playback_in_progress = False
        self._is_radio_stream = False
        self._radio_stream_uri = ""
        self._radio_stream_title = ""
        self._radio_start_time = 0
        self._radio_reconnect_pending = False
        self._bus_watch_id = None
        self._main_bus_signal_watch_attached = False
        self.is_compact_mode = False
        self.current_window_width = 650
        self._cleanup_complete = False
        self._podcast_art_generation = 0
        self._cover_executor = None
        self._podcast_persist_gen = {}
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        self.beat_threshold = 0.1
        self.settings = PlayerSettings()
        self.load_settings()
        try:
            from .stats import PlaybackStats

            self._stats = PlaybackStats()
        except Exception:
            self._stats = None
        self.auto_play_next = self.settings.auto_play_next
        if self.settings.window_size[0] > 0 and self.settings.window_size[1] > 0:
            self.set_default_size(*self.settings.window_size)
        self.shuffle_mode = self.settings.shuffle_mode
        self.repeat_mode = self.settings.repeat_mode
        self.beat_aware_enabled = self.settings.beat_aware_enabled
        self.beat_threshold = self.settings.beat_threshold
        self.auto_download_covers = self.settings.auto_download_covers
        self.connect("close-request", self.on_close_request)
        self.connect("destroy", self.on_window_destroy)
        self.connect("notify::default-width", self.on_window_size_changed)
        self.connect("notify::default-height", self.on_window_size_changed)
        self.connect("notify::width", self.on_window_size_changed)
        self.connect("notify::height", self.on_window_size_changed)

        def suppress_source_remove_warning(log_domain, log_level, message, user_data=None):
            # Returning True marks the message handled; anything else
            # propagates to the default handler.
            text = str(message)
            return "Source ID" in text and "was not found" in text

        GLib.log_set_handler(
            "GLib",
            GLib.LogLevelFlags.LEVEL_WARNING | GLib.LogLevelFlags.LEVEL_CRITICAL,
            suppress_source_remove_warning,
            None,
        )

        self.setup_player()
        self.apply_xmms_css()
        self.main_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        self.main_box.add_css_class("main-container")
        self.main_box.set_hexpand(True)
        self.main_box.set_vexpand(True)
        self.main_box.set_halign(Gtk.Align.FILL)
        self.main_box.set_valign(Gtk.Align.FILL)
        self.main_box.set_hexpand_set(True)
        self.main_box.set_vexpand_set(True)
        self.set_child(self.main_box)
        self.notebook = Gtk.Notebook()
        self.notebook.add_css_class("main-notebook")
        self.notebook.set_hexpand(True)
        self.notebook.set_vexpand(True)
        self.notebook.set_halign(Gtk.Align.FILL)
        self.notebook.set_valign(Gtk.Align.FILL)
        self.notebook.set_hexpand_set(True)
        self.notebook.set_vexpand_set(True)
        self.notebook.set_scrollable(False)

        self.main_box.append(self.notebook)
        self.player_tab = PlayerTab(self)
        self.equalizer_tab = EqualizerTab(self)
        self.playlist_tab = PlaylistTab(self)
        if EVO_AVAILABLE and NUMPY_AVAILABLE:
            try:
                self.visualizer_tab = EvoVisualizerTab(self)
            except Exception as e:
                log.error("EvoVisualizerTab creation failed: %s", e)
                self.visualizer_tab = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
                self.visualizer_tab.add_css_class("visualizer-widget")
                error_label = Gtk.Label(label="Visualizer failed to load")
                error_label.add_css_class("placeholder-label")
                self.visualizer_tab.append(error_label)
        else:
            self.visualizer_tab = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
            self.visualizer_tab.add_css_class("visualizer-widget")
            error_label = Gtk.Label(label="Visualizer unavailable")
            error_label.add_css_class("placeholder-label")
            self.visualizer_tab.append(error_label)
        for tab in (self.player_tab, self.equalizer_tab, self.playlist_tab):
            tab.set_hexpand(True)
            tab.set_vexpand(True)
        self.notebook.append_page(
            self.player_tab, self._create_tab_widget("Player", "media-playback-start-symbolic")
        )
        self.notebook.append_page(
            self.equalizer_tab, self._create_tab_widget("Equalizer", "multimedia-volume-control-symbolic")
        )
        self.notebook.append_page(
            self.playlist_tab, self._create_tab_widget("Playlist", "view-list-symbolic")
        )
        self.notebook.append_page(
            self.visualizer_tab,
            self._create_tab_widget("Visualizer", "preferences-desktop-wallpaper-symbolic"),
        )
        self.notebook.set_current_page(0)
        self.notebook.set_hexpand(True)
        self.notebook.set_vexpand(True)
        self.notebook.set_halign(Gtk.Align.FILL)
        self.notebook.set_valign(Gtk.Align.FILL)
        self.notebook.set_hexpand_set(True)
        self.notebook.set_vexpand_set(True)
        self.radio_tab = RadioTab(self)
        self.radio_tab.set_hexpand(True)
        self.radio_tab.set_vexpand(True)
        self.radio_tab.set_halign(Gtk.Align.FILL)
        self.radio_tab.set_valign(Gtk.Align.FILL)
        radio_tab_widget = self._create_tab_widget("Radio", "radio-symbolic")
        self.notebook.append_page(self.radio_tab, radio_tab_widget)
        self.podcasts_tab = PodcastsTab(self)
        self.podcasts_tab.set_hexpand(True)
        self.podcasts_tab.set_vexpand(True)
        self.podcasts_tab.set_halign(Gtk.Align.FILL)
        self.podcasts_tab.set_valign(Gtk.Align.FILL)
        podcasts_tab_widget = self._create_tab_widget("Podcasts", "multimedia-player-symbolic")
        self.notebook.append_page(self.podcasts_tab, podcasts_tab_widget)
        self.lyrics_tab = LyricsTab(self)
        self.lyrics_tab.set_hexpand(True)
        self.lyrics_tab.set_vexpand(True)
        self.lyrics_tab.set_halign(Gtk.Align.FILL)
        self.lyrics_tab.set_valign(Gtk.Align.FILL)
        self.notebook.append_page(
            self.lyrics_tab,
            self._create_tab_widget("Lyrics", "accessories-text-editor-symbolic"),
        )

        def on_switch_page(notebook, page, page_num):
            if page is getattr(self, "visualizer_tab", None):
                ensure = getattr(self.visualizer_tab, "ensure_visualizer", None)
                if ensure is not None:
                    ensure()
            if (
                page is not getattr(self, "visualizer_tab", None)
                and hasattr(self, "visualizer_tab")
                and hasattr(self.visualizer_tab, "cleanup")
            ):
                self.visualizer_tab.cleanup()
            # Radio play-state is owned by RadioTab._sync_play_state, which
            # derives it from the engine every second; mutating it here
            # would desync the now-playing strip from actual playback.

        self.notebook.connect("switch-page", on_switch_page)
        GLib.idle_add(self.apply_responsive_layout)

        # --- Status bar ---
        self.status_bar = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        self.status_bar.set_size_request(-1, 28)
        self.status_bar.add_css_class("statusbar")
        self.status_label = Gtk.Label()
        self.status_label.set_halign(Gtk.Align.START)
        self.status_label.set_hexpand(True)
        self.status_label.set_margin_start(12)
        self.status_label.set_margin_end(12)
        self.status_bar.append(self.status_label)
        self.main_box.append(self.status_bar)

        # Cache UI references for update_display to avoid hasattr lookups
        self._ui_time_label = self.player_tab.time_label if hasattr(self.player_tab, "time_label") else None
        self._ui_progress = self.player_tab.progress if hasattr(self.player_tab, "progress") else None
        self._ui_track_label = self.player_tab.track_label if hasattr(self.player_tab, "track_label") else None
        self._ui_header_nowplaying = self.header_nowplaying

        # Cache last displayed values to avoid redundant updates
        self._last_position_sec = -1
        self._last_duration_sec = -1
        self._last_status_text = ""
        self._last_header_text = ""
        self._progress_css_state = 0  # 0=none, 1=halfway, 2=near-end
        self._status_playing_class = False
        self._last_live_str = ""
        self._playback_snapshot = None  # (player, monotonic_ts, pos, dur)

        # --- Final setup ---
        self.setup_drag_drop()
        timer1 = GLib.timeout_add(500, self._apply_equalizer_settings_delayed)

        # Wayland-safe visualizer hotkeys: window-level CAPTURE controller forwards
        # keys to the visualizer when its tab is active (GLArea often has no focus).
        self._viz_key_controller = Gtk.EventControllerKey()
        try:
            self._viz_key_controller.set_propagation_phase(Gtk.PropagationPhase.CAPTURE)
        except Exception as e:
            log.debug(
                "Failed to set key controller propagation phase: %s", e
            )
        self._viz_key_controller.connect("key-pressed", self._on_window_key_pressed)
        self._viz_key_controller.connect("key-pressed", self._on_transport_key_pressed)
        self.add_controller(self._viz_key_controller)

        def _on_viz_page_focus(notebook, page, page_num):
            try:
                if page is getattr(self, "visualizer_tab", None):
                    GLib.idle_add(self._focus_visualizer)
            except Exception as e:
                log.debug(
                    "Failed to focus visualizer on tab switch: %s", e
                )

        self.notebook.connect("switch-page", _on_viz_page_focus)

        self._active_timers.add(timer1)
        timer2 = GLib.timeout_add(1000, self._apply_ui_settings_delayed)
        self._active_timers.add(timer2)
        timer3 = GLib.timeout_add(UPDATE_DISPLAY_INTERVAL, self.update_display)
        self._active_timers.add(timer3)
        timer4 = GLib.timeout_add(PERIODIC_SAVE_INTERVAL, self.periodic_auto_save)
        self._active_timers.add(timer4)
        self.load_playlist()
        self._resume_last_played()
        self._mpris = None
        GLib.idle_add(self._setup_mpris)
        # load_settings() ran before the player and tabs existed, so its
        # _apply_settings_to_state() skipped the pipeline/widget writes.
        # Re-apply now that everything is constructed: persisted volume and
        # EQ gains must reach the pipeline deterministically — the delayed
        # UI pass only syncs widgets and relies on value-changed signals.
        self._apply_settings_to_state()

    def _setup_mpris(self):
        """Register the MPRIS2 D-Bus interface (media keys / DE integration)."""
        if getattr(self, "_cleanup_in_progress", False) or getattr(
            self, "_cleanup_complete", False
        ):
            # Cleanup already ran; registering now would leak a bus name.
            return False
        if getattr(self, "_mpris", None) is not None:
            return False
        try:
            from .mpris import MprisController

            self._mpris = MprisController(self)
            self._mpris.start()
        except Exception as e:
            log.debug("MPRIS setup failed: %s", e)
            self._mpris = None
        return False

    def _mpris_poll(self):
        mpris = getattr(self, "_mpris", None)
        if mpris is not None:
            try:
                mpris.poll()
            except Exception:
                log.debug(
                    "MPRIS poll failed", exc_info=True
                )

    def set_status_message(self, message):
        self.status_label.set_label(message)

    def _create_tab_widget(self, text, icon_name):
        box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        box.add_css_class("tab-widget")
        box.set_visible(True)
        icon = Gtk.Image.new_from_icon_name(icon_name)
        icon.set_pixel_size(16)
        icon.set_visible(True)
        box.append(icon)
        label = Gtk.Label(label=text)
        label.add_css_class("tab-label")
        box.append(label)
        return box

    def _register_timer(self, interval_ms, callback):
        """Register a GLib timeout tracked for cleanup; returns the source id."""
        timer_id = GLib.timeout_add(interval_ms, callback)
        if not hasattr(self, "_active_timers"):
            self._active_timers = set()
        self._active_timers.add(timer_id)
        return timer_id

    def _register_oneshot_timer(self, interval_ms, callback):
        """Like ``_register_timer`` for one-shot callbacks.

        The source id is removed from ``_active_timers`` as soon as the
        callback returns False, so repeated debounce/filter timers don't
        accumulate dead ids.
        """
        holder = {}

        def _wrapped():
            result = callback()
            if not result:
                timer_id = holder.get("id")
                if timer_id is not None and hasattr(self, "_active_timers"):
                    self._active_timers.discard(timer_id)
            return bool(result)

        timer_id = GLib.timeout_add(interval_ms, _wrapped)
        holder["id"] = timer_id
        if not hasattr(self, "_active_timers"):
            self._active_timers = set()
        self._active_timers.add(timer_id)
        return timer_id

    def _cancel_source(self, timer_id):
        """Remove a GLib source whether it was registered or ad-hoc.

        ``_safe_source_remove`` only knows ids in ``_active_timers``;
        ad-hoc ``GLib.timeout_add`` ids (debounce timers, LIVE readout)
        fall through to a direct ``source_remove``.
        """
        if timer_id is None or timer_id == 0:
            return True
        if self._safe_source_remove(timer_id):
            return True
        try:
            GLib.source_remove(timer_id)
            return True
        except (TypeError, ValueError):
            return False

    def _safe_source_remove(self, timer_id):
        if timer_id is None or timer_id == 0:
            return True
        if not hasattr(self, "_active_timers"):
            self._active_timers = set()
        if timer_id in self._active_timers:
            self._active_timers.discard(timer_id)
            try:
                GLib.source_remove(timer_id)
                return True
            except (TypeError, ValueError):
                return False
        else:
            return False

    def on_window_destroy(self, *args):
        if hasattr(self, "full_cleanup") and not getattr(self, "_cleanup_in_progress", False):
            self.full_cleanup()
        if self.get_application():
            self.get_application().quit()

    def apply_xmms_css(self):
        css_file = str(THEME_CSS_FILE)
        css_provider = Gtk.CssProvider()
        css_provider.load_from_path(css_file)
        display = Gdk.Display.get_default()
        if display is not None:
            Gtk.StyleContext.add_provider_for_display(
                display, css_provider, Gtk.STYLE_PROVIDER_PRIORITY_USER
            )

    def _visualizer_tab_active(self) -> bool:
        """True when the visualizer notebook page is selected."""
        try:
            if not hasattr(self, "notebook") or not hasattr(self, "visualizer_tab"):
                return False
            page = self.notebook.get_nth_page(self.notebook.get_current_page())
            return page is self.visualizer_tab
        except Exception:
            return False

    def _focus_visualizer(self) -> None:
        viz = getattr(getattr(self, "visualizer_tab", None), "visualizer", None)
        if viz is None:
            return
        try:
            viz.grab_focus()
        except Exception as e:
            log.debug("Failed to grab visualizer focus: %s", e)

    def _on_window_key_pressed(self, controller, keyval, keycode, state):
        """Forward key events to the visualizer when its tab is active (Wayland)."""
        if not self._visualizer_tab_active():
            return False
        viz = getattr(getattr(self, "visualizer_tab", None), "visualizer", None)
        if viz is None:
            return False
        # Let entry/search widgets keep their keys
        focus = self.get_focus()
        if focus is not None and not isinstance(focus, Gtk.GLArea):
            # Allow visualizer shortcuts only when focus is GLArea or nothing focusable
            widget_type = type(focus).__name__
            if widget_type in ("Entry", "TextView", "SearchEntry", "SpinButton"):
                return False
        handler = getattr(viz, "handle_keyval", None) or getattr(viz, "on_key_pressed", None)
        if handler is None:
            return False
        try:
            if handler.__name__ == "handle_keyval":
                return bool(handler(keyval, keycode, state))
            return bool(handler(None, keyval, keycode, state))
        except Exception:
            return False

    def on_settings_clicked(self):
        dialog = SettingsDialog(self)
        dialog.present()

    def move_current_tab(self, direction: int) -> bool:
        """Move the current notebook tab left (-1) or right (+1)."""
        settings = getattr(self, "settings", None)
        if settings is not None and not getattr(settings, "tab_move_enabled", True):
            return False
        notebook = getattr(self, "notebook", None)
        if notebook is None:
            return False
        current = notebook.get_current_page()
        page_count = notebook.get_n_pages()
        if current < 0 or page_count <= 1:
            return False
        new_index = current + direction
        if new_index < 0 or new_index >= page_count:
            if settings is None or not getattr(settings, "tab_move_wrap", True):
                return False
            new_index %= page_count
        child = notebook.get_nth_page(current)
        if child is None:
            return False
        notebook.reorder_child(child, new_index)
        notebook.set_current_page(new_index)
        return True

    def _on_transport_key_pressed(self, controller, keyval, keycode, state):
        """Global transport shortcuts: Space, Ctrl+arrows."""
        focus = self.get_focus()
        if focus is not None:
            widget_type = type(focus).__name__
            if widget_type in ("Entry", "TextView", "SearchEntry", "SpinButton"):
                return False
        ctrl = bool(state & Gdk.ModifierType.CONTROL_MASK)
        shift = bool(state & Gdk.ModifierType.SHIFT_MASK)
        if ctrl and shift and keyval == Gdk.KEY_Left:
            return self.move_current_tab(-1)
        if ctrl and shift and keyval == Gdk.KEY_Right:
            return self.move_current_tab(1)
        if keyval in (Gdk.KEY_m, Gdk.KEY_M) and not ctrl:
            self.on_mute_toggle(None)
            return True
        if keyval == Gdk.KEY_space and not (ctrl or shift):
            # Let a focused button keep its normal Space activation.
            if isinstance(focus, Gtk.Button):
                return False
            # setup_player() may have failed before assigning self.playing.
            if getattr(self, "playing", False):
                self.on_pause(None)
            else:
                self.on_play(None)
            return True
        if ctrl and keyval == Gdk.KEY_Right:
            self.play_next_track()
            return True
        if ctrl and keyval == Gdk.KEY_Left:
            self.play_previous_track()
            return True
        if ctrl and keyval in (Gdk.KEY_Up, Gdk.KEY_Down):
            self._adjust_volume(0.05 if keyval == Gdk.KEY_Up else -0.05)
            return True
        return False

    def _adjust_volume(self, delta: float) -> None:
        if not hasattr(self, "player") or not self.player:
            return
        current = self.player.get_property("volume")
        if getattr(self, "_is_muted", False):
            current = getattr(self, "_previous_volume", current)
            self._is_muted = False
        new_volume = max(0.0, min(1.0, current + delta))
        self.player.set_property("volume", new_volume)
        if hasattr(self, "player_tab"):
            pt = self.player_tab
            if hasattr(pt, "volume_scale"):
                pt.volume_scale.set_value(new_volume * 100)
            if hasattr(pt, "volume_label"):
                pt.volume_label.set_text(f"{int(new_volume * 100)}%")
            if hasattr(pt, "_update_volume_button_icon"):
                pt._update_volume_button_icon()
        self.auto_save_settings()

    def full_cleanup(self):
        if getattr(self, "_cleanup_complete", False):
            return
        if hasattr(self, "_cleanup_in_progress") and self._cleanup_in_progress:
            return
        self._cleanup_in_progress = True
        self._cleanup_complete = True
        self.playing = False
        mpris = getattr(self, "_mpris", None)
        if mpris is not None:
            try:
                mpris.shutdown()
            except Exception:
                log.debug(
                    "MPRIS shutdown failed", exc_info=True
                )
            self._mpris = None
        # Persist state before tearing down: the debounced save timers are
        # about to be removed, so flush settings and the playlist now.
        try:
            self._update_settings_from_state()
            self.save_settings()
            self.save_playlist()
        except Exception:
            log.debug(
                "Final settings/playlist save failed", exc_info=True
            )
        if hasattr(self, "podcasts_tab") and self.podcasts_tab is not None:
            try:
                self.podcasts_tab.cleanup()
            except Exception:
                log.debug(
                    "Podcasts tab cleanup failed", exc_info=True
                )
        # The radio tab's LIVE readout reschedules itself via ad-hoc
        # GLib.timeout_add ids that _active_timers never tracked; stop
        # them explicitly or they keep firing on dead widgets.
        radio_tab = getattr(self, "radio_tab", None)
        if radio_tab is not None:
            for attr in ("_live_timer_id", "_radio_buffer_timer"):
                timer_id = getattr(radio_tab, attr, 0)
                if timer_id:
                    try:
                        GLib.source_remove(timer_id)
                    except (TypeError, ValueError):
                        pass
                    setattr(radio_tab, attr, 0)
        viz_tab = getattr(self, "visualizer_tab", None)
        viz_cleanup = getattr(viz_tab, "cleanup", None)
        if viz_cleanup is not None:
            try:
                viz_cleanup()
            except Exception:
                log.debug(
                    "Visualizer cleanup failed", exc_info=True
                )
        # Abort any in-flight crossfade and release the secondary playbin so
        # it can't keep playing (or resurrect the pipeline) after cleanup.
        crossfade = getattr(self, "_crossfade", None)
        if crossfade is not None:
            self._crossfade = None
            xf_timer = crossfade.get("timer")
            if xf_timer:
                try:
                    GLib.source_remove(xf_timer)
                except Exception:
                    pass
        fade = getattr(self, "_fade_player", None)
        if fade is not None:
            try:
                fade.set_state(Gst.State.NULL)
                fade_bus = fade.get_bus()
                if getattr(self, "_fade_bus_watch_id", None) is not None:
                    try:
                        fade_bus.disconnect(self._fade_bus_watch_id)
                    except Exception:
                        pass
                    self._fade_bus_watch_id = None
                if getattr(self, "_fade_song_finished_id", None) is not None:
                    try:
                        fade.disconnect(self._fade_song_finished_id)
                    except Exception:
                        pass
                    self._fade_song_finished_id = None
                if getattr(self, "_fade_bus_watch_attached", False):
                    try:
                        fade_bus.remove_signal_watch()
                    except Exception:
                        pass
                    self._fade_bus_watch_attached = False
            except Exception:
                log.debug(
                    "Fade player cleanup failed", exc_info=True
                )
            self._fade_player = None
            self._fade_equalizer = None
        download_executor = getattr(self, "_download_executor", None)
        if download_executor is not None:
            try:
                download_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._download_executor = None
        if hasattr(self, "_active_timers"):
            for timer_id in list(self._active_timers):
                self._safe_source_remove(timer_id)
            self._active_timers.clear()
        # Each teardown step is individually guarded: a failure in one must
        # not abort the rest or leave the cleanup flags stuck set.
        if hasattr(self, "player") and self.player:
            try:
                self.player.set_state(Gst.State.NULL)
                self.player.get_state(1 * Gst.SECOND)
            except Exception:
                log.debug("Player stop during cleanup failed", exc_info=True)
        if hasattr(self, "player") and self.player:
            try:
                self.cleanup_pipeline(self.player)
            except Exception:
                log.debug("Pipeline cleanup failed", exc_info=True)
            self.player = None
        if hasattr(self, "equalizer") and self.equalizer:
            try:
                self.equalizer.set_state(Gst.State.NULL)
            except Exception:
                pass
            self.equalizer = None
        if hasattr(self, "system_audio_pipeline") and self.system_audio_pipeline:
            try:
                self.system_audio_pipeline.set_state(Gst.State.NULL)
                self.system_audio_pipeline.get_state(1 * Gst.SECOND)
            except Exception:
                log.debug("System audio teardown failed", exc_info=True)
            if hasattr(self, "system_audio_probe_id") and self.system_audio_probe_id is not None:
                try:
                    capsfilter = self.system_audio_pipeline.get_by_name("system_audio_caps")
                    if capsfilter:
                        sink_pad = capsfilter.get_static_pad("src")
                        if sink_pad:
                            sink_pad.remove_probe(self.system_audio_probe_id)
                except Exception:
                    pass
                self.system_audio_probe_id = None
            if hasattr(self, "_system_audio_consume_id") and self._system_audio_consume_id:
                GLib.source_remove(self._system_audio_consume_id)
            self._system_audio_consume_id = None
            self.system_audio_pipeline = None

        if hasattr(self, "player_tab") and hasattr(self.player_tab, "cover_art_widget"):
            try:
                self.player_tab.cover_art_widget.cleanup()
            except Exception:
                log.debug("Cover art cleanup failed", exc_info=True)
        cover_executor = getattr(self, "_cover_executor", None)
        if cover_executor is not None:
            try:
                cover_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._cover_executor = None
        duration_executor = getattr(self, "_duration_executor", None)
        if duration_executor is not None:
            try:
                duration_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._duration_executor = None
        self._crossfade = None
        self._cleanup_in_progress = False

    def on_close_request(self, window):
        self.full_cleanup()
        if self.get_application():
            self.get_application().quit()
        return True

    def setup_drag_drop(self):
        self.dnd = Gtk.DropTarget.new(Gio.File, Gdk.DragAction.COPY)
        self.dnd.connect("drop", self.on_file_dropped)
        self.add_controller(self.dnd)

    def on_file_dropped(self, drop, file, x, y):
        path = file.get_path()
        if not path:
            return True
        try:
            if os.path.isdir(path):
                self.add_folder_to_playlist(path)
                return True
        except OSError:
            pass
        before = len(self.playlist)
        self.add_to_playlist([path])
        if len(self.playlist) > before:
            # add_to_playlist appends, so the new entry is the last item;
            # no need to realpath-scan the whole playlist to find it.
            self.play_track(len(self.playlist) - 1)
        return True

