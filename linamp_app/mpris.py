"""MPRIS2 media-player integration over the session D-Bus.

Exposes LinAmp as ``org.mpris.MediaPlayer2.linamp`` so desktop environments
can show now-playing info and route media keys (play/pause/next/prev, seek)
to the app. All D-Bus callbacks run on the GTK main context, so they can
touch window state directly.
"""

from __future__ import annotations

import logging
import os
import time

from .deps import Gio, GLib, Gst
from .metadata import read_track_tags

log = logging.getLogger(__name__)


def _run_once(func, *args):
    """GLib.idle_add wrapper: run *func* once, then unschedule.

    Callbacks that return a truthy value (e.g. ``play_track`` returning
    ``True``) would otherwise be rescheduled forever by the main loop.
    """
    func(*args)
    return False

BUS_NAME = "org.mpris.MediaPlayer2.linamp"
OBJECT_PATH = "/org/mpris/MediaPlayer2"
ROOT_IFACE = "org.mpris.MediaPlayer2"
PLAYER_IFACE = "org.mpris.MediaPlayer2.Player"
PROPS_IFACE = "org.freedesktop.DBus.Properties"

_INTROSPECTION_XML = """<?xml version="1.0" encoding="UTF-8"?>
<node>
  <interface name="org.mpris.MediaPlayer2">
    <method name="Raise"/>
    <method name="Quit"/>
    <property name="CanQuit" type="b" access="read"/>
    <property name="CanRaise" type="b" access="read"/>
    <property name="HasTrackList" type="b" access="read"/>
    <property name="Identity" type="s" access="read"/>
    <property name="DesktopEntry" type="s" access="read"/>
    <property name="SupportedUriSchemes" type="as" access="read"/>
    <property name="SupportedMimeTypes" type="as" access="read"/>
  </interface>
  <interface name="org.mpris.MediaPlayer2.Player">
    <method name="Play"/>
    <method name="Pause"/>
    <method name="PlayPause"/>
    <method name="Stop"/>
    <method name="Next"/>
    <method name="Previous"/>
    <method name="Seek">
      <arg name="Offset" type="x" direction="in"/>
    </method>
    <method name="SetPosition">
      <arg name="TrackId" type="o" direction="in"/>
      <arg name="Position" type="x" direction="in"/>
    </method>
    <method name="OpenUri">
      <arg name="Uri" type="s" direction="in"/>
      <arg name="Reply" type="b" direction="out"/>
    </method>
    <property name="PlaybackStatus" type="s" access="read"/>
    <property name="LoopStatus" type="s" access="readwrite"/>
    <property name="Rate" type="d" access="readwrite"/>
    <property name="Shuffle" type="b" access="readwrite"/>
    <property name="Metadata" type="a{sv}" access="read"/>
    <property name="Volume" type="d" access="readwrite"/>
    <property name="Position" type="x" access="read"/>
    <property name="MinimumRate" type="d" access="read"/>
    <property name="MaximumRate" type="d" access="read"/>
    <property name="CanGoNext" type="b" access="read"/>
    <property name="CanGoPrevious" type="b" access="read"/>
    <property name="CanPlay" type="b" access="read"/>
    <property name="CanPause" type="b" access="read"/>
    <property name="CanSeek" type="b" access="read"/>
    <property name="CanControl" type="b" access="read"/>
    <signal name="Seeked">
      <arg name="Position" type="x"/>
    </signal>
  </interface>
</node>
"""

_LOOP_STATUS = {"none": "None", "one": "Track", "all": "Playlist"}
_REPEAT_ORDER = ("none", "one", "all")
_REPEAT_TO_LOOP = {v: k for k, v in _LOOP_STATUS.items()}


def _set_repeat_mode(window, mode: str) -> None:
    """Set ``repeat_mode`` directly; ``toggle_repeat_mode`` only steps one
    mode per call, so jumping modes via repeated toggles is racy."""
    if mode in _REPEAT_ORDER and mode != getattr(window, "repeat_mode", "none"):
        window.repeat_mode = mode
        window.update_status_display()
        window.auto_save_settings()

def _read_audio_tags(path: str) -> tuple[str, str, str]:
    """Return (artist, album, title) from file tags via mutagen, cached.

    Delegates to :func:`linamp_app.metadata.read_track_tags`, which keys its
    cache on the file's mtime+size so retagged files don't serve stale
    metadata for the rest of the session.
    """
    tags = read_track_tags(path)
    return (tags.artist, tags.album, tags.title)


class MprisController:
    """Owns the MPRIS2 bus name and object; mirrors window playback state."""

    def __init__(self, window) -> None:
        self._window = window
        self._bus = None
        self._reg_ids: list[int] = []
        self._started = False
        self._last: dict[str, object] = {}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> bool:
        if self._started:
            return True
        try:
            bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        except GLib.Error as e:
            log.info("MPRIS disabled: no session bus (%s)", e.message)
            return False
        name_acquired = False
        try:
            result = bus.call_sync(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "RequestName",
                GLib.Variant("(su)", (BUS_NAME, 4)),  # DO_NOT_QUEUE
                None,
                Gio.DBusCallFlags.NONE,
                -1,
                None,
            )
            owner = result.unpack()[0] if result else 0
            if owner != 1:  # DBUS_REQUEST_NAME_REPLY_PRIMARY_OWNER
                log.info("MPRIS disabled: bus name %s already owned", BUS_NAME)
                return False
            name_acquired = True

            node = Gio.DBusNodeInfo.new_for_xml(_INTROSPECTION_XML)
            for iface in node.interfaces:
                reg_id = bus.register_object(
                    OBJECT_PATH,
                    iface,
                    self._method_call,
                    self._get_property,
                    self._set_property,
                )
                if reg_id == 0:
                    raise GLib.Error("failed to register MPRIS object", 0, "register_object")
                self._reg_ids.append(reg_id)
        except Exception as e:
            log.warning("MPRIS setup failed: %s", e)
            for reg_id in self._reg_ids:
                try:
                    bus.unregister_object(reg_id)
                except Exception:
                    pass
            self._reg_ids.clear()
            if name_acquired:
                # Don't keep the well-known name with no object behind it;
                # that would block retries and other players until exit.
                try:
                    bus.call_sync(
                        "org.freedesktop.DBus",
                        "/org/freedesktop/DBus",
                        "org.freedesktop.DBus",
                        "ReleaseName",
                        GLib.Variant("(s)", (BUS_NAME,)),
                        None,
                        Gio.DBusCallFlags.NONE,
                        -1,
                        None,
                    )
                except Exception:
                    pass
            return False

        self._bus = bus
        self._started = True
        self._last.clear()
        self.poll(force=True)
        log.info("MPRIS2 interface registered as %s", BUS_NAME)
        return True

    def shutdown(self) -> None:
        if not self._started or self._bus is None:
            return
        for reg_id in self._reg_ids:
            try:
                self._bus.unregister_object(reg_id)
            except Exception:
                pass
        self._reg_ids.clear()
        # Release the well-known name so a restarted app (or another player
        # wanting it) isn't blocked by a name we no longer serve.
        try:
            self._bus.call_sync(
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
                "ReleaseName",
                GLib.Variant("(s)", (BUS_NAME,)),
                None,
                Gio.DBusCallFlags.NONE,
                -1,
                None,
            )
        except Exception as e:
            log.debug("MPRIS ReleaseName failed: %s", e)
        self._started = False
        self._last.clear()

    # ------------------------------------------------------------------
    # State snapshot
    # ------------------------------------------------------------------

    def _current_item(self):
        w = self._window
        # Radio streams and podcast episodes don't live in the playlist;
        # current_track may still point at the last file played, which would
        # report that track's stale metadata to the desktop environment.
        if getattr(w, "_is_radio_stream", False):
            return None
        if getattr(w, "_current_podcast_episode", None) is not None:
            return None
        playlist = getattr(w, "playlist", None) or []
        idx = getattr(w, "current_track", -1)
        if 0 <= idx < len(playlist):
            return playlist[idx]
        return None

    def _track_path(self) -> str:
        item = self._current_item()
        if item is None:
            return ""
        return getattr(item, "path", "") or (
            item.get("path", "") if isinstance(item, dict) else ""
        )

    def _track_title(self) -> str:
        item = self._current_item()
        if item is None:
            ep = getattr(self._window, "_current_podcast_episode", None)
            if ep is not None:
                return getattr(ep, "title", "") or "Podcast Episode"
            if getattr(self._window, "_is_radio_stream", False):
                return getattr(self._window, "_radio_stream_title", "") or "Radio"
            return ""
        title = getattr(item, "title", "") or (
            item.get("title", "") if isinstance(item, dict) else ""
        )
        return title or os.path.basename(self._track_path())

    @staticmethod
    def _ns_to_us(ns: int) -> int:
        """GStreamer reports TIME in nanoseconds; MPRIS expects microseconds."""
        return max(0, int(ns) // int(Gst.USECOND))

    def _position_us(self) -> int:
        w = self._window
        player = getattr(w, "player", None)
        if player is not None and getattr(w, "playing", False):
            if getattr(w, "_is_radio_stream", False):
                # Radio pipelines usually can't report a position; keep the
                # direct query so the elapsed-time fallback below still works.
                ok, pos = player.query_position(Gst.Format.TIME)
                if ok and pos >= 0:
                    return self._ns_to_us(pos)
            else:
                # Reuses update_display's per-tick snapshot (0 = unknown,
                # which matches the old query-failure fallthrough to 0).
                helper = getattr(w, "playback_times", None)
                if helper is not None:
                    pos, _dur = helper()
                    return self._ns_to_us(pos)
                ok, pos = player.query_position(Gst.Format.TIME)
                if ok and pos >= 0:
                    return self._ns_to_us(pos)
        if player is not None and getattr(w, "_loaded_uri", None):
            # Paused: the pipeline still reports the position, so media
            # widgets don't see the track jump back to 0:00.
            ok, pos = player.query_position(Gst.Format.TIME)
            if ok and pos >= 0:
                return self._ns_to_us(pos)
        if getattr(w, "_is_radio_stream", False) and getattr(w, "playing", False):
            start = getattr(w, "_radio_start_time", 0) or 0
            return int((time.time() - start) * 1_000_000)
        return 0

    def _duration_us(self) -> int:
        w = self._window
        player = getattr(w, "player", None)
        if player is not None and getattr(w, "playing", False):
            helper = getattr(w, "playback_times", None)
            if helper is not None and not getattr(w, "_is_radio_stream", False):
                _pos, dur = helper()
                return self._ns_to_us(dur) if dur > 0 else 0
            ok, dur = player.query_duration(Gst.Format.TIME)
            if ok and dur > 0:
                return self._ns_to_us(dur)
        if player is not None and getattr(w, "_loaded_uri", None):
            ok, dur = player.query_duration(Gst.Format.TIME)
            if ok and dur > 0:
                return self._ns_to_us(dur)
        return 0

    def _playback_status(self) -> str:
        w = self._window
        if getattr(w, "playing", False):
            return "Playing"
        if getattr(w, "_loaded_uri", None):
            return "Paused"
        return "Stopped"

    def _metadata_cache_key(self):
        """Cheap identity tuple for the current track's metadata."""
        return (
            getattr(self._window, "current_track", -1),
            self._track_path(),
            self._track_title(),
            self._duration_us(),
        )

    def _metadata(self) -> dict:
        # Metadata only changes on track change; poll() calls this ~4x/second
        # so cache the built dict keyed by track identity.
        path = self._track_path()
        title = self._track_title()
        idx = getattr(self._window, "current_track", -1)
        # Duration is part of the key so mpris:length appears once the
        # pipeline reports it, without rebuilding tags/cover lookups.
        cache_key = self._metadata_cache_key()
        cached = getattr(self, "_meta_cache", None)
        if cached is not None and cached[0] == cache_key:
            return cached[1]
        meta: dict[str, GLib.Variant] = {}
        # Only real playlist entries get a trackid; radio/podcast playback
        # leaves current_track pointing at a stale index.
        if 0 <= idx < 100000 and self._current_item() is not None:
            meta["mpris:trackid"] = GLib.Variant.new_object_path(f"{OBJECT_PATH}/Track/{idx}")
        dur = self._duration_us()
        if dur > 0:
            meta["mpris:length"] = GLib.Variant("x", dur)
        if title:
            meta["xesam:title"] = GLib.Variant("s", title)
        artist, album, tag_title = ("", "", "")
        if path and os.path.exists(path):
            artist, album, tag_title = _read_audio_tags(path)
            if not title and tag_title:
                meta["xesam:title"] = GLib.Variant("s", tag_title)
            if artist:
                meta["xesam:artist"] = GLib.Variant("s", artist)
            if album:
                meta["xesam:album"] = GLib.Variant("s", album)
            try:
                from .coverart import CoverArt

                cover = CoverArt.get_cached_cover_path(path)
                if cover is not None and cover.exists():
                    meta["mpris:artUrl"] = GLib.Variant(
                        "s", Gio.File.new_for_path(str(cover)).get_uri()
                    )
            except Exception:
                pass
            meta["xesam:url"] = GLib.Variant("s", Gio.File.new_for_path(path).get_uri())
        self._meta_cache = (cache_key, meta)
        return meta

    # ------------------------------------------------------------------
    # Property getters used by both Get and the change poller
    # ------------------------------------------------------------------

    def _prop_value(self, interface_name: str, prop: str):
        w = self._window
        player = getattr(w, "player", None)
        if interface_name == ROOT_IFACE:
            return {
                "CanQuit": GLib.Variant("b", True),
                "CanRaise": GLib.Variant("b", True),
                "HasTrackList": GLib.Variant("b", True),
                "Identity": GLib.Variant("s", "LinAmp"),
                "DesktopEntry": GLib.Variant("s", "linamp"),
                "SupportedUriSchemes": GLib.Variant("as", ["file"]),
                "SupportedMimeTypes": GLib.Variant("as", []),
            }.get(prop)

        if prop == "PlaybackStatus":
            return GLib.Variant("s", self._playback_status())
        if prop == "LoopStatus":
            return GLib.Variant("s", _LOOP_STATUS.get(getattr(w, "repeat_mode", "none"), "None"))
        if prop == "Rate":
            return GLib.Variant("d", 1.0)
        if prop == "Shuffle":
            return GLib.Variant("b", bool(getattr(w, "shuffle_mode", False)))
        if prop == "Metadata":
            return GLib.Variant("a{sv}", self._metadata())
        if prop == "Volume":
            vol = 1.0
            if player is not None:
                try:
                    vol = float(player.get_property("volume"))
                except Exception:
                    pass
            return GLib.Variant("d", max(0.0, min(1.0, vol)))
        if prop == "Position":
            return GLib.Variant("x", self._position_us())
        if prop == "MinimumRate":
            return GLib.Variant("d", 1.0)
        if prop == "MaximumRate":
            return GLib.Variant("d", 1.0)
        if prop == "CanGoNext":
            nxt_fn = getattr(w, "peek_next_track_index", None) or getattr(
                w, "get_next_track_index", lambda: None
            )
            nxt = nxt_fn()
            return GLib.Variant("b", nxt is not None)
        if prop == "CanGoPrevious":
            prv_fn = getattr(w, "peek_previous_track_index", None) or getattr(
                w, "get_previous_track_index", lambda: None
            )
            prv = prv_fn()
            return GLib.Variant("b", prv is not None)
        if prop == "CanPlay":
            return GLib.Variant("b", True)
        if prop == "CanPause":
            return GLib.Variant("b", bool(getattr(w, "playing", False)))
        if prop == "CanSeek":
            return GLib.Variant(
                "b",
                bool(getattr(w, "player", None))
                and bool(getattr(w, "_loaded_uri", None))
                and not getattr(w, "_is_radio_stream", False),
            )
        if prop == "CanControl":
            return GLib.Variant("b", True)
        return None

    # ------------------------------------------------------------------
    # D-Bus vtable callbacks
    # ------------------------------------------------------------------

    def _method_call(
        self, connection, sender, object_path, interface_name, method_name, parameters, invocation
    ):
        w = self._window
        try:
            if interface_name == ROOT_IFACE:
                if method_name == "Raise":
                    GLib.idle_add(_run_once, w.present)
                elif method_name == "Quit":
                    GLib.idle_add(_run_once, lambda: w.get_application().quit())
                invocation.return_value(None)
                return

            if interface_name != PLAYER_IFACE:
                invocation.return_dbus_error(
                    "org.freedesktop.DBus.Error.UnknownMethod", method_name
                )
                return

            if method_name == "Play":
                GLib.idle_add(_run_once, w.on_play, None)
            elif method_name == "Pause":
                GLib.idle_add(_run_once, w.on_pause, None)
            elif method_name == "PlayPause":
                GLib.idle_add(
                    _run_once, w.on_pause if getattr(w, "playing", False) else w.on_play, None
                )
            elif method_name == "Stop":
                GLib.idle_add(_run_once, w.on_stop, None)
            elif method_name == "Next":
                GLib.idle_add(_run_once, w.play_next_track)
            elif method_name == "Previous":
                GLib.idle_add(_run_once, w.play_previous_track)
            elif method_name == "Seek":
                offset = parameters.unpack()[0] if parameters else 0
                self._seek_relative(offset)
            elif method_name == "SetPosition":
                args = parameters.unpack() if parameters else (None, 0)
                track_id, pos = args[0], args[1]
                expected = f"{OBJECT_PATH}/Track/{getattr(w, 'current_track', -1)}"
                if track_id == expected and self._current_item() is not None:
                    self._seek_absolute(pos)
            elif method_name == "OpenUri":
                uri = parameters.unpack()[0] if parameters else ""
                ok = self._open_uri(uri)
                invocation.return_value(GLib.Variant("(b)", (ok,)))
                return
            else:
                invocation.return_dbus_error(
                    "org.freedesktop.DBus.Error.UnknownMethod", method_name
                )
                return
            invocation.return_value(None)
        except Exception as e:
            log.debug("MPRIS method %s failed: %s", method_name, e)
            try:
                invocation.return_dbus_error("org.freedesktop.DBus.Error.Failed", str(e))
            except Exception:
                pass

    def _get_property(self, connection, sender, object_path, interface_name, property_name):
        if interface_name == PROPS_IFACE:
            return None
        return self._prop_value(interface_name, property_name)

    def _set_property(self, connection, sender, object_path, interface_name, property_name, value):
        w = self._window
        try:
            if interface_name != PLAYER_IFACE:
                return False
            if property_name == "Shuffle":
                want = bool(value.unpack())
                if want != bool(getattr(w, "shuffle_mode", False)):
                    GLib.idle_add(_run_once, w.toggle_shuffle_mode)
                return True
            if property_name == "LoopStatus":
                loop = value.unpack()
                mode = _REPEAT_TO_LOOP.get(loop, "none")
                if mode != getattr(w, "repeat_mode", "none"):
                    GLib.idle_add(_run_once, _set_repeat_mode, w, mode)
                return True
            if property_name == "Volume":
                vol = max(0.0, min(1.0, float(value.unpack())))
                player = getattr(w, "player", None)
                if player is not None:
                    player.set_property("volume", vol)
                    # Keep mute state in sync, mirroring on_volume_changed —
                    # otherwise the volume icon desyncs from the slider.
                    if vol > 0 and getattr(w, "_is_muted", False):
                        w._is_muted = False
                        w._previous_volume = vol
                    pt = getattr(w, "player_tab", None)
                    if pt is not None and hasattr(pt, "volume_scale"):
                        GLib.idle_add(pt.volume_scale.set_value, vol * 100)
                        if hasattr(pt, "volume_label"):
                            GLib.idle_add(pt.volume_label.set_text, f"{int(vol * 100)}%")
                        if hasattr(pt, "_update_volume_button_icon"):
                            GLib.idle_add(pt._update_volume_button_icon)
                return True
            # Rate is fixed at 1.0; accept silently.
            return property_name == "Rate"
        except Exception as e:
            log.debug("MPRIS set_property %s failed: %s", property_name, e)
            return False

    # ------------------------------------------------------------------
    # Transport helpers
    # ------------------------------------------------------------------

    def _seek_relative(self, offset_us: int) -> None:
        w = self._window
        player = getattr(w, "player", None)
        # Seeking is allowed while paused too; only radio (CanSeek=false)
        # and a missing/unloaded pipeline are rejected.
        if (
            player is None
            or getattr(w, "_is_radio_stream", False)
            or not getattr(w, "_loaded_uri", None)
        ):
            return
        ok, pos_ns = player.query_position(Gst.Format.TIME)
        if not ok:
            return
        target_us = max(0, self._ns_to_us(pos_ns) + int(offset_us))
        target_ns = target_us * int(Gst.USECOND)
        player.seek_simple(
            Gst.Format.TIME,
            Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT,
            target_ns,
        )
        self._emit_seeked(target_us)

    def _seek_absolute(self, pos_us: int) -> None:
        w = self._window
        player = getattr(w, "player", None)
        if (
            player is None
            or getattr(w, "_is_radio_stream", False)
            or not getattr(w, "_loaded_uri", None)
        ):
            return
        target_us = max(0, int(pos_us))
        target_ns = target_us * int(Gst.USECOND)
        player.seek_simple(
            Gst.Format.TIME,
            Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT,
            target_ns,
        )
        self._emit_seeked(target_us)

    def _open_uri(self, uri: str) -> bool:
        if not uri.startswith("file://"):
            return False
        path = Gio.File.new_for_uri(uri).get_path()
        if not path or not os.path.isfile(path):
            return False
        # Playlist entries and the URI path can differ by symlinks; compare
        # canonical paths so an already-queued file is found either way.
        real_path = os.path.realpath(path)
        w = self._window
        from .constants import AUDIO_EXTENSIONS

        if os.path.splitext(path)[1].lower() not in AUDIO_EXTENSIONS:
            return False
        playlist = getattr(w, "playlist", []) or []
        # The cached realpath set (invalidated on every playlist mutation)
        # lets us skip the O(n) realpath scan entirely for files that were
        # never queued. Only consult it if already built — building it here
        # would cost the same syscalls we're trying to avoid.
        realpaths = getattr(w, "_playlist_realpaths", None)
        already_queued = real_path in realpaths if realpaths is not None else None
        if already_queued is False:
            pass  # definitely not in the playlist; skip the scan below
        elif already_queued is not False:
            # Play in place if already queued.
            for i, item in enumerate(playlist):
                item_path = getattr(item, "path", "") or (
                    item.get("path", "") if isinstance(item, dict) else ""
                )
                if item_path and os.path.realpath(item_path) == real_path:
                    GLib.idle_add(_run_once, w.play_track, i)
                    return True
        w.add_to_playlist([path])
        playlist = getattr(w, "playlist", []) or []
        # add_to_playlist appends, so the new entry is almost always last;
        # check it before scanning the whole playlist again.
        if playlist:
            last = playlist[-1]
            last_path = getattr(last, "path", "") or (
                last.get("path", "") if isinstance(last, dict) else ""
            )
            if last_path and os.path.realpath(last_path) == real_path:
                GLib.idle_add(_run_once, w.play_track, len(playlist) - 1)
                return True
        for i, item in enumerate(playlist):
            item_path = getattr(item, "path", "") or (
                item.get("path", "") if isinstance(item, dict) else ""
            )
            if item_path and os.path.realpath(item_path) == real_path:
                GLib.idle_add(_run_once, w.play_track, i)
                return True
        return False

    # ------------------------------------------------------------------
    # Change notification
    # ------------------------------------------------------------------

    def _emit(self, interface_name: str, changed: dict[str, GLib.Variant]) -> None:
        if not changed or self._bus is None:
            return
        try:
            # PropertiesChanged is a org.freedesktop.DBus.Properties signal;
            # the payload's first element names the interface that changed.
            self._bus.emit_signal(
                None,
                OBJECT_PATH,
                PROPS_IFACE,
                "PropertiesChanged",
                GLib.Variant(
                    "(sa{sv}as)",
                    (interface_name, changed, list(changed.keys())),
                ),
            )
        except Exception as e:
            log.debug("MPRIS PropertiesChanged emit failed: %s", e)

    def _emit_seeked(self, pos_us: int) -> None:
        if self._bus is None:
            return
        try:
            self._bus.emit_signal(
                None,
                OBJECT_PATH,
                PLAYER_IFACE,
                "Seeked",
                GLib.Variant("(x)", (int(pos_us),)),
            )
        except Exception as e:
            log.debug("MPRIS Seeked emit failed: %s", e)

    def poll(self, force: bool = False) -> None:
        """Diff current state against last emission; call ~4x/second."""
        if not self._started:
            return
        player_changed: dict[str, GLib.Variant] = {}
        position_us = self._position_us()

        meta_key_name = f"{PLAYER_IFACE}.Metadata"
        for prop in (
            "PlaybackStatus",
            "LoopStatus",
            "Shuffle",
            "CanGoNext",
            "CanGoPrevious",
            "CanPause",
            "CanSeek",
        ):
            value = self._prop_value(PLAYER_IFACE, prop)
            key = f"{PLAYER_IFACE}.{prop}"
            current = value.unpack() if value else None
            if force or self._last.get(key) != current:
                self._last[key] = current
                player_changed[prop] = value

        # Metadata is the expensive property (tags, cover lookup, variant
        # build); diff on the cheap identity key and only build the a{sv}
        # variant when it actually changed.
        meta_key = self._metadata_cache_key()
        if force or self._last.get(meta_key_name) != meta_key:
            self._last[meta_key_name] = meta_key
            player_changed["Metadata"] = self._prop_value(PLAYER_IFACE, "Metadata")

        # Position emits at most ~1/second granularity.
        pos_key = f"{PLAYER_IFACE}.Position"
        pos_sec = position_us // 1_000_000
        if force or self._last.get(pos_key) != pos_sec:
            self._last[pos_key] = pos_sec
            player_changed["Position"] = GLib.Variant("x", position_us)

        vol = self._prop_value(PLAYER_IFACE, "Volume")
        vol_key = f"{PLAYER_IFACE}.Volume"
        if force or self._last.get(vol_key) != vol.unpack():
            self._last[vol_key] = vol.unpack()
            player_changed["Volume"] = vol

        if player_changed:
            self._emit(PLAYER_IFACE, player_changed)

