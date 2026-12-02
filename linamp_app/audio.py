"""GStreamer playback engine.

Everything here is UI-free logic that drives ``Gst`` elements and reacts to
bus messages. It is mixed into the window rather than composed with it, so
the engine can reach window state (``self.player``, ``self.playlist``,
``self.player_tab``) without an import cycle. Nothing in this module may
import ``window`` or ``app``.
"""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from collections import deque

from .constants import DEFAULT_VOLUME
from .deps import NUMPY_AVAILABLE, Gio, GLib, Gst, np
from .stations import RadioStation

log = logging.getLogger(__name__)


class AudioEngine:
    """Playback, bus handling, stream recovery, and beat detection."""

    def _set_state_idle(self, state):
        """GLib.idle_add callback: set player state once, then unschedule.

        ``set_state`` returns a truthy ``Gst.StateChangeReturn``, so passing
        it to ``GLib.idle_add`` directly would reschedule forever.
        """
        player = getattr(self, "player", None)
        if player is not None:
            try:
                player.set_state(state)
            except GLib.Error:
                pass
        return False

    def _play_track_idle(self, index):
        """GLib.idle_add callback: play a track once, then unschedule."""
        self.play_track(index)
        return False

    def setup_player(self):
        self.player = Gst.ElementFactory.make("playbin", "player")
        if not self.player:
            GLib.idle_add(self.set_status_message, "GStreamer initialization failed")
            return
        self.playing = False
        self.equalizer = None
        self.audio_sink = None
        self.audio_convert = None
        self.audio_resample = None
        self._audio_sample_rate = 44100.0
        self._audio_channels = 2
        self._rendering_enabled = True
        self._loaded_uri = None
        self._play_gen = 0
        self._user_paused = False
        self.system_audio_pipeline = None
        self.system_audio_probe_id = None
        audio_sink = self._build_visualizer_audio_sink()
        if not audio_sink:
            audio_sink = Gst.ElementFactory.make("autoaudiosink", "audio_sink")
        if not audio_sink:
            audio_sink = Gst.ElementFactory.make("pulsesink", "audio_sink")
        if not audio_sink:
            audio_sink = Gst.ElementFactory.make("alsasink", "audio_sink")
        if audio_sink:
            self.player.set_property("audio-sink", audio_sink)
            self._setup_equalizer()
        self.player.set_property("volume", DEFAULT_VOLUME)
        self._song_finished_id = self.player.connect("about-to-finish", self.on_song_finished)
        self._setup_player_bus()

    def _setup_equalizer(self):
        self.equalizer = Gst.ElementFactory.make("equalizer-10bands", "equalizer")
        if not self.equalizer:
            return False
        self.player.set_property("audio-filter", self.equalizer)
        for i in range(10):
            self.equalizer.set_property(f"band{i}", 0.0)
        return True

    def _make_vis_audio_sink(self):
        """Build the visualizer audio-sink bin without touching instance state.

        Returns ``(bin, convert, resample)`` or ``None``. Shared by the main
        player setup and the crossfade player's setup.
        """
        convert = Gst.ElementFactory.make("audioconvert", "vis_convert")
        resample = Gst.ElementFactory.make("audioresample", "vis_resample")
        capsfilter = Gst.ElementFactory.make("capsfilter", "vis_caps")
        sink = Gst.ElementFactory.make("autoaudiosink", "vis_sink")
        if not (convert and resample and capsfilter and sink):
            return None
        caps = Gst.Caps.from_string(
            "audio/x-raw, format=F32LE, rate=44100, channels=2, layout=interleaved"
        )
        capsfilter.set_property("caps", caps)
        audio_bin = Gst.Bin.new("vis_audio_sink")
        for element in (convert, resample, capsfilter, sink):
            audio_bin.add(element)
        if not (convert.link(resample) and resample.link(capsfilter) and capsfilter.link(sink)):
            return None
        sink_pad = convert.get_static_pad("sink")
        audio_bin.add_pad(Gst.GhostPad.new("sink", sink_pad))
        return audio_bin, convert, resample

    def _build_visualizer_audio_sink(self):
        """Build an audio-sink bin that delivers a known format to the visualizer.
        The visualizer's pad-probe reads buffer bytes as ``np.float32`` and runs
        an FFT to derive bass/mid/treb bands. That assumption only holds if the
        sink actually emits float32 stereo at a known sample rate. A bare
        ``autoaudiosink`` negotiates whatever the system sink wants (often S16LE
        integer PCM), so the float32 reinterpretation produces garbage and the
        visuals stop tracking the music.
        Force ``F32LE, 2ch, 44100 Hz`` so the probe's interpretation is correct.
        Falls back to ``None`` (caller falls back to a plain autoaudiosink) if any
        element is unavailable.
        """
        built = self._make_vis_audio_sink()
        if built is None:
            return None
        audio_bin, convert, resample = built
        self.audio_convert = convert
        self.audio_resample = resample
        self.audio_sink = audio_bin
        self._audio_sample_rate = 44100.0
        self._audio_channels = 2
        return audio_bin

    def _setup_player_bus(self):
        bus = self.player.get_bus()
        if bus:
            if self._main_bus_signal_watch_attached:
                bus.remove_signal_watch()
                self._main_bus_signal_watch_attached = False
            if hasattr(self, "_bus_watch_id") and self._bus_watch_id is not None:
                bus.disconnect(self._bus_watch_id)
                self._bus_watch_id = None
            bus.add_signal_watch()
            self._main_bus_signal_watch_attached = True
            self._bus_watch_id = bus.connect("message", self.on_bus_message)

    def ensure_system_audio_capture(self):
        """Start (or resume) the PulseAudio monitor pipeline on demand.

        The capture converts all system audio continuously, so it is only
        created once the Visualizer tab actually needs it, and paused again
        when the tab is left.
        """
        if not NUMPY_AVAILABLE:
            return
        pipeline = getattr(self, "system_audio_pipeline", None)
        if pipeline is not None:
            try:
                pipeline.set_state(Gst.State.PLAYING)
            except Exception:
                pass
            return
        if getattr(self, "_system_audio_setup_pending", False):
            return
        self._system_audio_setup_pending = True
        GLib.idle_add(self._setup_system_audio_capture)

    def pause_system_audio_capture(self):
        """Pause the monitor pipeline while the Visualizer tab is hidden."""
        pipeline = getattr(self, "system_audio_pipeline", None)
        if pipeline is not None:
            try:
                pipeline.set_state(Gst.State.PAUSED)
            except Exception:
                pass

    def _setup_system_audio_capture(self):
        """Set up system audio capture for real-time visualization.
        Called via GLib.idle_add - must return False.
        """
        self._system_audio_setup_pending = False
        if getattr(self, "system_audio_pipeline", None) is not None:
            return False
        if not self._system_audio_capture_active():
            return False
        if not NUMPY_AVAILABLE:
            return False
        self.system_audio_pipeline = Gst.Pipeline.new("system_audio_capture")
        source = Gst.ElementFactory.make("pulsesrc", "system_audio_source")
        if not source:
            log.info(
                "System Audio: pulsesrc unavailable; continuing without system audio visualization."
            )
            self.system_audio_pipeline = None
            return False
        monitor_device = os.environ.get("LINAMP_PULSE_MONITOR", "default")
        source.set_property("device", monitor_device)
        audioconvert = Gst.ElementFactory.make("audioconvert", "system_audio_convert")
        audioresample = Gst.ElementFactory.make("audioresample", "system_audio_resample")
        capsfilter = Gst.ElementFactory.make("capsfilter", "system_audio_caps")
        capsfilter.set_property(
            "caps", Gst.Caps.from_string("audio/x-raw,format=F32LE,channels=2,rate=44100")
        )
        if not all([audioconvert, audioresample, capsfilter]):
            log.info(
                "System Audio: missing audio processing elements; continuing without system audio visualization."
            )
            self.system_audio_pipeline = None
            return False
        self.system_audio_pipeline.add(source)
        self.system_audio_pipeline.add(audioconvert)
        self.system_audio_pipeline.add(audioresample)
        self.system_audio_pipeline.add(capsfilter)
        if not source.link(audioconvert):
            log.info("System Audio: could not link source to converter")
            self.system_audio_pipeline.set_state(Gst.State.NULL)
            self.system_audio_pipeline = None
            return False
        if not audioconvert.link(audioresample):
            log.info("System Audio: could not link converter to resample")
            self.system_audio_pipeline.set_state(Gst.State.NULL)
            self.system_audio_pipeline = None
            return False
        if not audioresample.link(capsfilter):
            log.info("System Audio: could not link resample to capsfilter")
            self.system_audio_pipeline.set_state(Gst.State.NULL)
            self.system_audio_pipeline = None
            return False
        sink_pad = capsfilter.get_static_pad("src")
        # Chunk queue for the probe callback; drained by _system_audio_consume.
        # Appending per-buffer arrays avoids the old O(n) np.concatenate copy
        # on every audio buffer.
        self._system_audio_chunks = deque()
        self._system_audio_queued = 0
        if sink_pad:
            self.system_audio_probe_id = sink_pad.add_probe(
                Gst.PadProbeType.BUFFER, self._system_audio_probe_callback, None
            )
        state_ret = self.system_audio_pipeline.set_state(Gst.State.PLAYING)
        if state_ret == Gst.StateChangeReturn.FAILURE:
            self.system_audio_pipeline.set_state(Gst.State.NULL)
            self.system_audio_pipeline = None
            self.system_audio_probe_id = None
            log.info(
                "System Audio: capture pipeline unavailable (PulseAudio/monitor device "
                "not present); continuing without system audio visualization."
            )
            return False
        self._system_audio_consume_id = GLib.timeout_add(50, self._system_audio_consume)
        return False

    def _system_audio_capture_active(self) -> bool:
        """True only while the visualizer exists and is consuming levels.

        The capture pipeline runs for the app's lifetime, so without this
        gate the probe would keep converting every system-audio buffer even
        when the Visualizer tab has never been opened.
        """
        tab = getattr(self, "visualizer_tab", None)
        if tab is None or not getattr(tab, "_rendering_enabled", True):
            return False
        return getattr(tab, "visualizer", None) is not None

    def _system_audio_probe_callback(self, pad, info, user_data):
        """Callback for system audio capture - optimized with numpy."""
        if not self._rendering_enabled or not self._system_audio_capture_active():
            return Gst.PadProbeReturn.OK

        buffer = info.get_buffer()
        if buffer:
            success, map_info = buffer.map(Gst.MapFlags.READ)
            if success:
                data = map_info.data
                if data:
                    # Convert directly to numpy array (F32LE stereo -> mono).
                    # Truncate to whole float32 samples; a partial tail would
                    # make np.frombuffer/reshape raise inside the pad probe.
                    usable = len(data) - (len(data) % 4)
                    audio_data = (
                        np.frombuffer(data[:usable], dtype=np.float32)
                        if usable >= 8
                        else np.array([], dtype=np.float32)
                    )
                    # Downmix stereo to mono by averaging channels
                    if audio_data.size >= 2:
                        if audio_data.size % 2:
                            audio_data = audio_data[:-1]
                        audio_data = audio_data.reshape(-1, 2).mean(axis=1)
                    # Limit buffer size
                    if audio_data.size > 4096:
                        audio_data = audio_data[:4096]
                    # Queue the chunk; the 50 ms consumer concatenates once.
                    if audio_data.size:
                        chunks = getattr(self, "_system_audio_chunks", None)
                        if chunks is not None:
                            chunks.append(audio_data)
                            queued = (
                                getattr(self, "_system_audio_queued", 0)
                                + audio_data.size
                            )
                            while queued > 65536 and chunks:
                                queued -= chunks.popleft().size
                            self._system_audio_queued = queued
                buffer.unmap(map_info)
        return Gst.PadProbeReturn.OK

    def _system_audio_consume(self):
        """Process stored system audio samples into frequency bands.
        Runs on the GLib main loop at ~20 Hz (50ms interval).
        """
        if not self._system_audio_capture_active():
            return True
        chunks = getattr(self, "_system_audio_chunks", None)
        if not chunks:
            return True
        if not hasattr(self, "visualizer_tab"):
            return True

        viz = getattr(self.visualizer_tab, "visualizer", None)
        if viz is None or not hasattr(viz, "update_audio"):
            return True

        # Drain the chunk queue into one array for analysis.
        self._system_audio_queued = 0
        x = chunks[0] if len(chunks) == 1 else np.concatenate(list(chunks))
        chunks.clear()

        # Delegate to the visualizer tab's shared analysis (spectral-flux
        # beat detection, adaptive band levels, downsampled spectrum) so
        # system audio reacts identically to file playback.
        compute = getattr(self.visualizer_tab, "_compute_audio_levels", None)
        if NUMPY_AVAILABLE and x.size >= 2 and compute is not None:
            audio_levels = compute(x, 44100.0, 1, 0.05)
            viz.update_audio(
                audio_levels,
                fft_samples=audio_levels.get("spectrum"),
                sample_rate=44100.0,
            )
            return True

        audio_levels = {
            "bass": 0.0,
            "bass_att": 0.0,
            "mid": 0.0,
            "mid_att": 0.0,
            "treb": 0.0,
            "treb_att": 0.0,
            "beat": 0.0,
            "beat_phase": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "dt": 0.0,
            "spectrum": None,
        }
        if x.size > 0:  # crude fallback when shared analysis is unavailable
            avg_level = (
                float(np.mean(np.abs(x)))
                if NUMPY_AVAILABLE
                else sum(abs(s) for s in x) / max(len(x), 1)
            )
            level = min(1.0, avg_level * 2.0)
            fb_beat = min(1.0, avg_level * 3.0)
            # Decaying onset pulse so beat-synced camera/shader responses
            # still fire on this crude path (matches _compute_audio_levels'
            # ~0.32 s release at the fixed 50 ms tick).
            prev_phase = getattr(self, "_fallback_beat_phase", 0.0)
            phase = 1.0 if fb_beat > 0.5 else prev_phase * math.exp(-0.05 / 0.32)
            self._fallback_beat_phase = phase
            audio_levels.update(
                {
                    "bass": level,
                    "bass_att": level,
                    "mid": level,
                    "mid_att": level,
                    "treb": level,
                    "treb_att": level,
                    "beat": fb_beat,
                    "beat_phase": phase,
                    "rms": avg_level,
                    "peak": (
                        float(np.max(np.abs(x)))
                        if NUMPY_AVAILABLE
                        else max(abs(s) for s in x)
                    ),
                }
            )
        viz.update_audio(audio_levels)
        return True

    def cleanup_pipeline(self, player):
        if player is None:
            return
        bus = player.get_bus()
        if bus:
            if getattr(self, "_main_bus_signal_watch_attached", False):
                try:
                    bus.remove_signal_watch()
                except (TypeError, GLib.Error):
                    log.debug(
                        "Failed to remove signal watch: %s", sys.exc_info()[1]
                    )
                self._main_bus_signal_watch_attached = False
            if getattr(self, "_bus_watch_id", None) is not None:
                try:
                    bus.disconnect(self._bus_watch_id)
                except (TypeError, GLib.Error):
                    log.debug(
                        "Failed to disconnect bus watch: %s", sys.exc_info()[1]
                    )
                self._bus_watch_id = None
        if getattr(self, "_song_finished_id", None) is not None:
            try:
                player.disconnect(self._song_finished_id)
            except (TypeError, GLib.Error):
                log.debug(
                    "Failed to disconnect song_finished signal: %s", sys.exc_info()[1]
                )
            self._song_finished_id = None
        # The pad probe lives on visualizer_tab (audio_probe_id/_probe_pad/
        # _probe_sink); its cleanup() removes it — nothing to do here.
        for attr in ("audio_convert", "audio_resample", "audio_sink"):
            elem = getattr(self, attr, None)
            if elem is not None:
                try:
                    elem.set_state(Gst.State.NULL)
                except (AttributeError, GLib.Error):
                    log.debug(
                        "Failed to set %s state to NULL: %s", attr, sys.exc_info()[1]
                    )
                setattr(self, attr, None)
        if getattr(self, "equalizer", None) is not None:
            try:
                self.equalizer.set_state(Gst.State.NULL)
            except (AttributeError, GLib.Error):
                log.debug(
                    "Failed to set equalizer state to NULL: %s", sys.exc_info()[1]
                )
            self.equalizer = None

    def play_file(self, filepath, title=None):
        self._cancel_crossfade()
        if not os.path.exists(filepath):
            return False
        if not hasattr(self, "player") or not self.player:
            return False
        if hasattr(self.player_tab, "track_label"):
            GLib.idle_add(
                self.player_tab.track_label.set_text, f"Loading: {os.path.basename(filepath)}..."
            )
        uri = Gio.File.new_for_path(os.path.abspath(filepath)).get_uri()
        self._is_radio_stream = False
        self._radio_stream_uri = ""
        self._radio_stream_title = ""
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        self._play_gen += 1
        self._user_paused = False
        self.player.set_state(Gst.State.NULL)
        self.player.set_property("uri", uri)
        state_change = self.player.set_state(Gst.State.PLAYING)
        if state_change == Gst.StateChangeReturn.FAILURE:
            self._loaded_uri = None
            GLib.idle_add(self.set_status_message, "Failed to start playback")
            return False
        self._loaded_uri = uri
        GLib.timeout_add(
            100, self._verify_playback_state, filepath, title, 0, self._play_gen
        )
        return True

    def _verify_playback_state(self, stream_id, title, retries=0, gen=None):
        if not hasattr(self, "player") or not self.player:
            return False
        if gen is not None and (
            gen != getattr(self, "_play_gen", 0)
            or getattr(self, "_loaded_uri", None) is None
        ):
            # A newer play_file/play_uri/play_podcast_episode (or a stop)
            # superseded this verification chain; applying its result would
            # overwrite the now-playing label or restart a stopped pipeline.
            return False
        # get_state(0) never blocks; poll while the async transition to
        # PLAYING is still pending (bounded) instead of stalling the main
        # loop with CLOCK_TIME_NONE.
        success, current_state, pending_state = self.player.get_state(0)
        if not success:
            return False
        if pending_state == Gst.State.PLAYING:
            # Slow network streams can buffer well past 5 s; keep polling
            # (get_state(0) is cheap) so ``self.playing`` isn't left False
            # while audio is actually playing.
            if retries < 600:
                GLib.timeout_add(
                    100,
                    self._verify_playback_state,
                    stream_id,
                    title,
                    retries + 1,
                    gen,
                )
            return False
        if current_state == Gst.State.PLAYING:
            self.playing = True
            # A stream that actually reached PLAYING earns a fresh retry budget.
            self._radio_reconnect_attempts = 0
            is_radio = getattr(self, "_is_radio_stream", False)
            if is_radio and self._radio_stream_uri == stream_id:
                track_name = self._radio_stream_title or title or "Radio Stream"
                GLib.idle_add(self.player_tab.track_label.set_text, track_name)
                GLib.idle_add(self.set_title, f"LinAmp - {track_name}")
                GLib.idle_add(self.radio_tab._update_live_indicator)
            else:
                track_name = title or os.path.basename(stream_id)
                GLib.idle_add(self.player_tab.track_label.set_text, track_name)
                GLib.idle_add(self.set_title, f"LinAmp - {track_name}")
            if (
                hasattr(self, "radio_tab")
                and hasattr(self.radio_tab, "_is_playing_radio")
                and self.radio_tab._is_playing_radio
            ):
                if (
                    hasattr(self.radio_tab, "_radio_buffer_timer")
                    and self.radio_tab._radio_buffer_timer
                ):
                    GLib.source_remove(self.radio_tab._radio_buffer_timer)
                    self.radio_tab._radio_buffer_timer = 0
                self.radio_tab._is_playing_radio = False
                self.radio_tab.live_indicator.set_text("")
            if hasattr(self, "visualizer_tab") and self.visualizer_tab is not None:
                self.visualizer_tab.player = self.player
                if hasattr(self.visualizer_tab, "_rendering_enabled"):
                    self.visualizer_tab._rendering_enabled = True
                if hasattr(self.visualizer_tab, "_reconnect_audio_probe"):
                    self.visualizer_tab._reconnect_audio_probe()
            return False
        if current_state in [Gst.State.READY, Gst.State.PAUSED]:
            if getattr(self, "_user_paused", False):
                # The user paused during the verification window; don't
                # silently resume playback.
                return False
            self.player.seek_simple(
                Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0
            )
            GLib.idle_add(self._set_state_idle, Gst.State.PLAYING)
            self.playing = True
        return False

    def play_uri(self, uri, title="Radio Stream"):
        self._cancel_crossfade()
        if not uri or not RadioStation.validate_url(uri):
            GLib.idle_add(self.set_status_message, "Invalid stream URL")
            return False
        if not hasattr(self, "player") or not self.player:
            return False
        self._radio_reconnect_pending = False
        self._radio_reconnect_attempts = 0
        self._is_radio_stream = True
        self._radio_stream_uri = uri
        self._radio_stream_title = title
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        self._radio_start_time = time.time()
        self._play_gen += 1
        self._user_paused = False
        if hasattr(self.player_tab, "track_label"):
            GLib.idle_add(self.player_tab.track_label.set_text, f"Connecting: {title}...")
        self.player.set_state(Gst.State.NULL)
        self.player.set_property("uri", uri)
        state_change = self.player.set_state(Gst.State.PLAYING)
        if state_change == Gst.StateChangeReturn.FAILURE:
            self._is_radio_stream = False
            self._loaded_uri = None
            GLib.idle_add(self.set_status_message, "Failed to connect to stream")
            return False
        self._loaded_uri = uri
        GLib.timeout_add(
            100, self._verify_playback_state, uri, title, 0, self._play_gen
        )
        return True

    def play_podcast_episode(self, episode, feed=None):
        """Stream a podcast episode URL as a regular (non-radio) track."""
        self._cancel_crossfade()
        url = getattr(episode, "audio_url", "") or ""
        if not url or not RadioStation.validate_url(url):
            GLib.idle_add(self.set_status_message, "Invalid episode URL")
            return False
        if not hasattr(self, "player") or not self.player:
            return False
        self._is_radio_stream = False
        self._radio_stream_uri = ""
        self._current_podcast_episode = episode
        self._current_podcast_feed = feed
        title = getattr(episode, "title", "") or "Podcast Episode"
        self._play_gen += 1
        self._user_paused = False
        if hasattr(self.player_tab, "track_label"):
            GLib.idle_add(self.player_tab.track_label.set_text, f"Loading: {title}...")
        header = getattr(self, "_ui_header_nowplaying", None)
        if header is not None:
            GLib.idle_add(header.set_text, title)
            self._last_header_text = title
        self.player.set_state(Gst.State.NULL)
        self.player.set_property("uri", url)
        state_change = self.player.set_state(Gst.State.PLAYING)
        if state_change == Gst.StateChangeReturn.FAILURE:
            self._current_podcast_episode = None
            self._current_podcast_feed = None
            self._loaded_uri = None
            GLib.idle_add(self.set_status_message, "Failed to start playback")
            return False
        self._loaded_uri = url
        gen = self._play_gen
        GLib.timeout_add(
            100, self._verify_playback_state, url, title, 0, gen
        )
        position = getattr(episode, "position", 0.0) or 0.0
        if position > 2.0:
            GLib.timeout_add(1500, self._seek_to_position, position, url, 0)
        return True

    def _mark_podcast_episode_played(self):
        """Flag the finished podcast episode as played and persist state."""
        episode = getattr(self, "_current_podcast_episode", None)
        feed = getattr(self, "_current_podcast_feed", None)
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        if episode is None:
            return
        try:
            episode.played = True
        except Exception:
            pass
        feed_id = getattr(feed, "feed_id", "") if feed is not None else ""
        tab = getattr(self, "podcasts_tab", None)
        if not feed_id or tab is None:
            return
        # The feed may have been removed while the episode was still
        # playing; persisting now would resurrect its episode file.
        known_ids = {
            getattr(f, "feed_id", "") for f in getattr(tab, "feeds", []) or []
        }
        if feed_id not in known_ids:
            return
        try:
            if getattr(tab, "selected_feed", None) is not None and (
                tab.selected_feed.feed_id == feed_id
            ):
                # The playing episode object lives in tab.episodes already.
                tab._persist_episode_state()
                GLib.idle_add(tab._populate_episodes)
                return
            from .podcasts import load_feed_episodes

            episodes = load_feed_episodes(feed_id)
            guid = getattr(episode, "guid", "")
            audio_url = getattr(episode, "audio_url", "")
            for ep in episodes:
                if (guid and ep.guid == guid) or (
                    audio_url and ep.audio_url == audio_url
                ):
                    ep.played = True
                    break
            # Keep the in-memory feed object in sync so unplayed counts in
            # the feeds list stay correct without a resync.
            try:
                feed.episodes = episodes
            except Exception:
                pass
            feeds = []
            for f in getattr(tab, "feeds", []) or []:
                feeds.append(f if f.feed_id != feed_id else feed)
            persist = getattr(self, "_save_podcast_snapshot", None)
            if callable(persist):
                persist(feed_id, episodes, feeds)
        except Exception:
            log.debug(
                "Failed to persist podcast played state", exc_info=True
            )

    # ------------------------------------------------------------------
    # Crossfade: a second playbin mixes the tail of the outgoing track with
    # the head of the incoming one. ``self.player`` always points at the
    # "main" (incoming/latest) player; the demoted one is reused as the next
    # fade-in so only two playbins ever exist.
    # ------------------------------------------------------------------

    def _crossfade_seconds(self) -> float:
        settings = getattr(self, "settings", None)
        return float(getattr(settings, "crossfade_seconds", 0.0) or 0.0)

    def _ensure_fade_player(self):
        """Return the secondary playbin, building it (with a visualizer-ready
        audio sink and its own equalizer) on first use."""
        fade = getattr(self, "_fade_player", None)
        if fade is not None:
            self._attach_fade_watches(fade)
            return fade
        fade = Gst.ElementFactory.make("playbin", "fade_player")
        if fade is None:
            return None
        built = self._make_vis_audio_sink()
        if built is not None:
            fade.set_property("audio-sink", built[0])
        else:
            sink = Gst.ElementFactory.make("autoaudiosink", "fade_audio_sink")
            if sink is not None:
                fade.set_property("audio-sink", sink)
        eq = Gst.ElementFactory.make("equalizer-10bands", "fade_equalizer")
        if eq is not None:
            fade.set_property("audio-filter", eq)
        fade.set_property("volume", 0.0)
        self._attach_fade_watches(fade)
        self._fade_equalizer = eq
        self._fade_player = fade
        return fade

    def _attach_fade_watches(self, fade):
        """Ensure the fade player has a bus watch and about-to-finish hook.

        The demoted main player becomes the next fade player in
        ``_finish_crossfade`` with its watches already detached, so this must
        be idempotent and re-attach them on reuse.
        """
        if getattr(self, "_fade_bus_watch_id", None) is None:
            bus = fade.get_bus()
            bus.add_signal_watch()
            self._fade_bus_watch_id = bus.connect("message", self.on_bus_message)
            self._fade_bus_watch_attached = True
        if getattr(self, "_fade_song_finished_id", None) is None:
            self._fade_song_finished_id = fade.connect(
                "about-to-finish", self.on_song_finished
            )

    def _crossfade_tick(self):
        """Called from the UI update loop; starts a fade when due.

        An in-progress fade is ramped exclusively by the dedicated 50 ms
        timer created in ``_start_crossfade``.
        """
        if getattr(self, "_crossfade", None) is not None:
            return
        secs = self._crossfade_seconds()
        if secs <= 0.05 or not getattr(self, "playing", False):
            return
        if getattr(self, "_is_radio_stream", False):
            return
        if getattr(self, "_current_podcast_episode", None) is not None:
            return
        if not getattr(self, "auto_play_next", True):
            return
        if getattr(self, "repeat_mode", "none") == "one":
            return
        player = getattr(self, "player", None)
        if player is None:
            return
        # Shares update_display's per-tick position/duration snapshot
        # instead of issuing two more pipeline queries every 250 ms.
        pos, dur = self.playback_times()
        if dur <= 0:
            return
        remaining = (dur - pos) / Gst.SECOND
        if remaining > secs or remaining < 0.2:
            return
        # Validate the candidate with the side-effect-free peek first, and
        # only commit the (shuffle-mutating) get_next_track_index once the
        # fade player and target file are known to be usable -- otherwise a
        # failed _start_crossfade would advance the shuffle order every tick.
        peek_index = self.peek_next_track_index()
        if peek_index is None or not (0 <= peek_index < len(self.playlist)):
            return
        item = self.playlist[peek_index]
        path = getattr(item, "path", None) or (
            item.get("path") if isinstance(item, dict) else None
        )
        if not (path and os.path.exists(path)):
            return
        if self._ensure_fade_player() is None:
            return
        next_index = self.get_next_track_index()
        if next_index is None:
            return
        if next_index != peek_index:
            # Shuffle state can diverge from the peek (e.g. an empty
            # shuffled_indices regenerates on the mutating call); resolve
            # the item/path for the committed index instead.
            if not (0 <= next_index < len(self.playlist)):
                return
            item = self.playlist[next_index]
            path = getattr(item, "path", None) or (
                item.get("path") if isinstance(item, dict) else None
            )
            if not (path and os.path.exists(path)):
                return
        self._start_crossfade(next_index, path, item)

    def _start_crossfade(self, index, path, item):
        fade = self._ensure_fade_player()
        if fade is None:
            return
        title = getattr(item, "title", None) or (
            item.get("title") if isinstance(item, dict) else None
        )
        uri = Gio.File.new_for_path(os.path.abspath(path)).get_uri()
        try:
            base_vol = float(self.player.get_property("volume"))
        except Exception:
            base_vol = 1.0
        # Prime the fade-in pipeline BEFORE committing track state: if it
        # can't start, bail out with the outgoing track untouched instead of
        # pointing current_track/now-playing at a song that never plays.
        fade.set_state(Gst.State.NULL)
        fade.set_property("uri", uri)
        fade.set_property("volume", 0.0)
        if fade.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            fade.set_state(Gst.State.NULL)
            return
        prev_index = getattr(self, "current_track", -1)
        prev_uri = getattr(self, "_loaded_uri", None)
        # Advance track state immediately so the UI/now-playing reflect the
        # incoming song while the outgoing tail is still audible.
        self.current_track = index
        self._loaded_uri = uri
        self._is_radio_stream = False
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        if hasattr(self, "playlist_tab") and hasattr(
            self.playlist_tab, "select_track"
        ):
            self.playlist_tab.select_track(index)
        track_name = title or os.path.basename(path)
        if hasattr(self, "player_tab") and hasattr(
            self.player_tab, "track_label"
        ):
            GLib.idle_add(self.player_tab.track_label.set_text, track_name)
        GLib.idle_add(self.set_title, f"LinAmp - {track_name}")
        self._load_cover_art_for_track(item)
        stats = getattr(self, "_stats", None)
        if stats is not None:
            try:
                stats.record_play(path, title or "")
            except Exception:
                pass
        self.save_settings_on_track_change()
        dur = max(0.1, self._crossfade_seconds())
        self._crossfade = {
            "out": self.player,
            "in": fade,
            "start": time.monotonic(),
            "dur": dur,
            "base_vol": base_vol,
            "prev_index": prev_index,
            "prev_uri": prev_uri,
            "timer": GLib.timeout_add(50, self._crossfade_step),
        }
        self.set_status_message(
            f"Crossfade → {title or os.path.basename(path)}"
        )

    def _crossfade_step(self):
        xf = getattr(self, "_crossfade", None)
        if xf is None:
            return False
        t = (time.monotonic() - xf["start"]) / xf["dur"]
        if t >= 1.0:
            self._finish_crossfade()
            return False
        k = max(0.0, min(1.0, t))
        try:
            xf["out"].set_property("volume", xf["base_vol"] * (1.0 - k))
        except Exception:
            pass
        try:
            xf["in"].set_property("volume", xf["base_vol"] * k)
        except Exception:
            pass
        return True

    def _finish_crossfade(self):
        xf = getattr(self, "_crossfade", None)
        if xf is None:
            return
        self._crossfade = None
        out, incoming = xf["out"], xf["in"]
        base_vol = xf["base_vol"]
        try:
            out.set_state(Gst.State.NULL)
        except Exception:
            pass
        # Detach the bus watch that belonged to the outgoing player.
        out_bus = out.get_bus()
        if getattr(self, "_main_bus_signal_watch_attached", False):
            try:
                out_bus.remove_signal_watch()
            except Exception:
                pass
            self._main_bus_signal_watch_attached = False
        if getattr(self, "_bus_watch_id", None) is not None:
            try:
                out_bus.disconnect(self._bus_watch_id)
            except Exception:
                pass
            self._bus_watch_id = None
        old_finished_id = getattr(self, "_song_finished_id", None)
        if old_finished_id is not None:
            try:
                out.disconnect(old_finished_id)
            except Exception:
                pass
        # Promote the incoming player: it already has a watched bus and an
        # about-to-finish hook from _ensure_fade_player.
        self.player = incoming
        self._bus_watch_id = getattr(self, "_fade_bus_watch_id", None)
        self._main_bus_signal_watch_attached = bool(
            getattr(self, "_fade_bus_watch_attached", False)
        )
        self._fade_bus_watch_id = None
        self._fade_bus_watch_attached = False
        self._song_finished_id = getattr(self, "_fade_song_finished_id", None)
        self._fade_song_finished_id = None
        # The demoted player becomes the reusable fade-in for next time.
        self._fade_player = out
        try:
            out.set_property("volume", base_vol)
        except Exception:
            pass
        # The equalizer element is per-pipeline; adopt the fade player's own
        # equalizer (created with it) and re-apply the saved band gains.  The
        # demoted player's equalizer is kept as the fade player's for next
        # time so EQ keeps working across repeated crossfades.
        fade_eq = getattr(self, "_fade_equalizer", None)
        # The demoted player's equalizer stays attached to it and becomes the
        # next fade-in's EQ; keep the reference so the next crossfade can
        # adopt it again.
        self._fade_equalizer = self.equalizer
        if fade_eq is not None:
            self.equalizer = fade_eq
        else:
            self.equalizer = None
            self._setup_equalizer()
        # Re-apply the saved band gains to whichever equalizer is now main;
        # a freshly created one starts flat.
        try:
            bands = getattr(getattr(self, "settings", None),
                            "equalizer_settings", None) or []
            if self.equalizer is not None:
                for i, value in enumerate(bands[:10]):
                    self.equalizer.set_property(f"band{i}", value)
        except Exception:
            pass
        try:
            incoming.set_property("volume", base_vol)
        except Exception:
            pass
        viz = getattr(getattr(self, "visualizer_tab", None), "visualizer", None)
        if viz is not None:
            tab = getattr(self, "visualizer_tab", None)
            reconnect = getattr(tab, "_reconnect_audio_probe", None)
            if reconnect is not None:
                try:
                    reconnect()
                except Exception:
                    pass
        self.save_settings_on_track_change()

    def _cancel_crossfade(self):
        """Abort an in-progress fade, restoring the outgoing track's state."""
        xf = getattr(self, "_crossfade", None)
        if xf is None:
            return
        self._crossfade = None
        timer = xf.get("timer")
        if timer:
            try:
                GLib.source_remove(timer)
            except Exception:
                pass
        for player, vol in ((xf.get("in"), None), (xf.get("out"), xf.get("base_vol"))):
            if player is None:
                continue
            try:
                if vol is None:
                    player.set_state(Gst.State.NULL)
                else:
                    player.set_property("volume", vol)
            except Exception:
                pass
        prev_index = xf.get("prev_index", -1)
        self.current_track = prev_index
        self._loaded_uri = xf.get("prev_uri")
        if hasattr(self, "playlist_tab") and hasattr(
            self.playlist_tab, "select_track"
        ):
            try:
                self.playlist_tab.select_track(prev_index)
            except Exception:
                pass
        if 0 <= prev_index < len(getattr(self, "playlist", []) or []):
            try:
                self._load_cover_art_for_track(self.playlist[prev_index])
            except Exception:
                pass

    def on_pause(self, button):
        self._cancel_crossfade()
        if self.playing:
            GLib.idle_add(self._set_state_idle, Gst.State.PAUSED)
            self.playing = False
            self._user_paused = True

    def on_play(self, button):
        if self.playing:
            self.on_pause(button)
            return
        # Resume the already-loaded stream in place so position is kept;
        # re-calling play_track/play_uri would reload and restart at 0:00.
        loaded_uri = getattr(self, "_loaded_uri", None)
        if (
            loaded_uri
            and hasattr(self, "player")
            and self.player
            and self.player.get_property("uri") == loaded_uri
        ):
            state_change = self.player.set_state(Gst.State.PLAYING)
            if state_change != Gst.StateChangeReturn.FAILURE:
                self.playing = True
                self._user_paused = False
                return
        if self.current_track >= 0 and self.current_track < len(self.playlist):
            self.play_track(self.current_track)
        elif self.playlist:
            self.play_track(0)
        else:
            GLib.idle_add(self.set_status_message, "No tracks in playlist - add files first")

    def stop(self):
        self.on_stop(None)

    def on_stop(self, button):
        if hasattr(self, "_cleanup_in_progress") and self._cleanup_in_progress:
            return
        self._cancel_crossfade()
        self._is_radio_stream = False
        self._radio_stream_uri = ""
        self._radio_reconnect_pending = False
        self._radio_reconnect_attempts = 0
        self._loaded_uri = None
        self._play_gen += 1
        self._user_paused = False
        self._current_podcast_episode = None
        self._current_podcast_feed = None
        radio_tab = getattr(self, "radio_tab", None)
        if radio_tab is not None:
            radio_tab._is_playing_radio = False
            if getattr(radio_tab, "_radio_buffer_timer", 0):
                GLib.source_remove(radio_tab._radio_buffer_timer)
                radio_tab._radio_buffer_timer = 0
            cancel_live = getattr(radio_tab, "_cancel_live_timer", None)
            if cancel_live is not None:
                cancel_live()
            elif getattr(radio_tab, "_live_timer_id", 0):
                GLib.source_remove(radio_tab._live_timer_id)
                radio_tab._live_timer_id = 0
            radio_tab.live_indicator.set_text("")
            radio_tab._playing_station_url = ""
        if hasattr(self, "player") and self.player:
            try:
                if hasattr(self, "_song_finished_id") and self._song_finished_id:
                    self.player.disconnect(self._song_finished_id)
                    self._song_finished_id = None
            except TypeError:
                log.debug(
                    "Failed to disconnect song_finished signal: %s", sys.exc_info()[1]
                )
            self.player.set_state(Gst.State.NULL)
            self.cleanup_pipeline(self.player)
        self.playing = False
        if hasattr(self, "player_tab"):
            self.player_tab.time_label.set_text("0:00 / 0:00")
            self.player_tab.progress.set_value(0)
            self.player_tab.track_label.set_text("No track playing")
            if hasattr(self.player_tab, "cover_art_widget"):
                self.player_tab.cover_art_widget.clear()
        self.set_title("LinAmp - XMMS Style")
        self.save_settings_on_stop()

    def on_volume_changed(self, scale):
        volume = scale.get_value() / 100.0
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "volume_label"):
            self.player_tab.volume_label.set_label(f"{int(scale.get_value())}%")
        if not getattr(self, "player", None):
            return
        self.player.set_property("volume", volume)
        if hasattr(self, "_is_muted") and self._is_muted and volume > 0:
            self._is_muted = False
            self._previous_volume = volume
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "_update_volume_button_icon"):
            self.player_tab._update_volume_button_icon()
        self.auto_save_settings()

    def on_mute_toggle(self, button):
        if not hasattr(self, "player") or not self.player:
            return
        current_volume = self.player.get_property("volume")
        if hasattr(self, "_is_muted") and self._is_muted:
            self.player.set_property("volume", self._previous_volume)
            self._is_muted = False
        elif current_volume > 0:
            self._previous_volume = current_volume
            self.player.set_property("volume", 0.0)
            self._is_muted = True
        else:
            self._previous_volume = 1.0
            self.player.set_property("volume", 1.0)
            self._is_muted = False
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "_update_volume_button_icon"):
            self.player_tab._update_volume_button_icon()
        actual_volume = self.player.get_property("volume")
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "volume_scale"):
            self.player_tab.volume_scale.set_value(actual_volume * 100)

    def on_song_finished(self, element):
        GLib.idle_add(self._reset_pipeline_state)

    def _reset_pipeline_state(self):
        if self.player is None:
            self.playing = False
            return
        try:
            # get_state(0) never blocks the main loop; CLOCK_TIME_NONE can
            # stall it on a stuck pipeline.
            success, current_state, pending_state = self.player.get_state(0)
            if not success:
                return
            if current_state == Gst.State.PLAYING or pending_state == Gst.State.PLAYING:
                return  # Already playing a new track
            self.player.set_state(Gst.State.READY)
        except GLib.Error:
            log.debug(
                "Failed to set player state to READY: %s", sys.exc_info()[1]
            )
        self.playing = False
        if getattr(self, "_is_radio_stream", False):
            GLib.idle_add(self._radio_auto_reconnect)
            return
        if self.auto_play_next:
            next_index = self.get_next_track_index()
            if next_index is not None:
                self.play_next_track()
            else:
                if hasattr(self.player_tab, "cover_art_widget"):
                    self.player_tab.cover_art_widget.clear()

    def on_bus_message(self, bus, message):
        # During a crossfade the outgoing player's EOS is expected (its tail
        # is being faded out); errors on it are also ignorable. Errors on the
        # incoming player are real playback failures.
        xf = getattr(self, "_crossfade", None)
        src = message.src
        fade_out = xf is not None and src is xf.get("out")
        if message.type == Gst.MessageType.ERROR:
            if fade_out:
                return Gst.BusSyncReply.PASS
            if xf is not None and src is xf.get("in"):
                # The incoming track failed mid-fade: abort the fade and
                # keep the outgoing song playing rather than letting the
                # ramp finish and promote a dead pipeline.
                GLib.idle_add(self._cancel_crossfade)
                return Gst.BusSyncReply.PASS
            err, _debug = message.parse_error()
            error_msg = str(err.message).lower()
            if "internal" in error_msg and "stream" in error_msg and not getattr(
                self, "_is_radio_stream", False
            ):
                # Recover the same URI first; _on_playback_failure advances
                # to the next track only if recovery keeps failing.
                GLib.idle_add(self.set_status_message, "Internal stream error - recovering...")
                current_uri = self.player.get_property("uri")
                GLib.idle_add(self._set_state_idle, Gst.State.NULL)
                GLib.timeout_add(100, self._attempt_recovery, current_uri, 0)
            else:
                self._on_playback_failure(str(err.message))
        elif message.type == Gst.MessageType.EOS:
            if fade_out:
                return Gst.BusSyncReply.PASS
            if xf is not None and src is xf.get("in"):
                # Incoming track ended mid-fade (shorter than the fade
                # duration): finish the handoff, then run the normal
                # end-of-track path on the promoted player.
                GLib.idle_add(self._finish_crossfade)
                GLib.idle_add(self._handle_eos)
                return Gst.BusSyncReply.PASS
            if getattr(self, "_is_radio_stream", False):
                GLib.idle_add(self._radio_auto_reconnect)
            else:
                GLib.idle_add(self._handle_eos)
        elif message.type == Gst.MessageType.TAG and getattr(self, "_is_radio_stream", False):
            tag_list = message.parse_tag()
            if tag_list:
                for key in ["title", "StreamTitle", "icy-name", "icy-url"]:
                    success, value = tag_list.get_string(key)
                    if success and value:
                        GLib.idle_add(self._on_radio_tag, key, value)
                        break
        return Gst.BusSyncReply.PASS

    def _handle_eos(self):
        if getattr(self, "_is_radio_stream", False):
            GLib.idle_add(self._radio_auto_reconnect)
            return
        if getattr(self, "_current_podcast_episode", None) is not None:
            self._mark_podcast_episode_played()
            self.on_stop(None)
            return
        self.player.set_state(Gst.State.READY)
        self.playing = False
        if self.auto_play_next:
            if self.repeat_mode == "one":
                self.play_track(self.current_track)
            elif self.repeat_mode == "all":
                self.play_next_track()
            else:
                next_index = self.get_next_track_index()
                if next_index is not None:
                    self.play_track(next_index)
                else:
                    self.on_stop(None)
        else:
            self.on_stop(None)

    _MAX_RECOVERY_ATTEMPTS = 8

    def _attempt_recovery(self, uri, attempt=0):
        if not uri:
            self._on_playback_failure("Recovery failed - no URI")
            return False
        self.player.set_property("uri", uri)
        GLib.idle_add(self._set_state_idle, Gst.State.PLAYING)
        GLib.timeout_add(500, self._check_recovery_success, uri, attempt)
        return False

    def _check_recovery_success(self, uri, attempt):
        if not hasattr(self, "player") or not self.player:
            self._on_playback_failure("No player available")
            return False
        # get_state(0) never blocks the main loop; a timed wait here could
        # stall the UI by up to 100 ms per retry.
        success, current_state, _pending = self.player.get_state(0)
        if not success:
            self._on_playback_failure("Recovery state query failed")
            return False
        if current_state == Gst.State.PLAYING:
            self.playing = True
            return False
        if attempt + 1 >= self._MAX_RECOVERY_ATTEMPTS:
            self._on_playback_failure("Recovery failed - trying next track")
            return False
        GLib.timeout_add(500, self._check_recovery_success, uri, attempt + 1)
        return False

    def _on_playback_failure(self, message=""):
        """Advance past a failed stream: radio reconnect, next track, or stop."""
        if getattr(self, "_current_podcast_episode", None) is not None:
            GLib.idle_add(self.on_stop, None)
            return
        if getattr(self, "_is_radio_stream", False):
            GLib.idle_add(self._radio_auto_reconnect)
        elif self.playlist:
            next_index = self.get_next_track_index()
            if next_index is not None:
                GLib.idle_add(self._play_track_idle, next_index)
            else:
                GLib.idle_add(
                    self.set_status_message,
                    f"Error: {message}" if message else "Playback error",
                )
        else:
            GLib.idle_add(
                self.set_status_message, f"Error: {message}" if message else "Playback error"
            )

    _MAX_RADIO_RECONNECTS = 5

    def _radio_auto_reconnect(self):
        if not getattr(self, "_is_radio_stream", False):
            return False
        if getattr(self, "_radio_reconnect_pending", False):
            return False
        uri = getattr(self, "_radio_stream_uri", None)
        if not uri:
            return False
        attempts = getattr(self, "_radio_reconnect_attempts", 0)
        if attempts >= self._MAX_RADIO_RECONNECTS:
            self._is_radio_stream = False
            self._radio_stream_uri = ""
            GLib.idle_add(
                self.set_status_message, "Stream unavailable - giving up"
            )
            return False
        self._radio_reconnect_attempts = attempts + 1
        self._radio_reconnect_pending = True
        GLib.idle_add(self.set_status_message, "Reconnecting to stream...")

        def _reconnect():
            self._radio_reconnect_pending = False
            # The user may have stopped or switched to a file meanwhile.
            if getattr(self, "_is_radio_stream", False):
                attempts = getattr(self, "_radio_reconnect_attempts", 0)
                self.play_uri(uri, getattr(self, "_radio_stream_title", "Radio Stream"))
                # play_uri resets the counter for user-initiated plays; keep
                # the auto-reconnect tally so dead streams give up.
                self._radio_reconnect_attempts = attempts
            return False

        GLib.timeout_add(2000, _reconnect)
        return False

    def _on_radio_tag(self, key, value):
        display = value
        if key == "StreamTitle" and " - " in value:
            display = value
        elif key == "icy-name" and value:
            display = f"🎙 {value}"
        elif key == "icy-url":
            # icy-url is the station's homepage/stream URL, not a track
            # title — showing it raw in the now-playing label is noise.
            display = getattr(self, "_radio_stream_title", "") or value
        if hasattr(self, "player_tab") and hasattr(self.player_tab, "track_label"):
            GLib.idle_add(self.player_tab.track_label.set_text, display)
            GLib.idle_add(self.set_title, f"LinAmp - {display}")
        if hasattr(self, "header_nowplaying") and self.header_nowplaying:
            GLib.idle_add(self.header_nowplaying.set_text, display)
        return False

    def _resume_last_played(self):
        if not self.settings.last_played_track:
            return
        track_index = None
        for i, item in enumerate(self.playlist):
            item_path = getattr(item, "path", None) or (
                item.get("path") if isinstance(item, dict) else None
            )
            if item_path == self.settings.last_played_track:
                track_index = i
                break
        if (
            track_index is not None
            and self.play_track(track_index)
            and self.settings.last_played_position > 2.0
        ):
            GLib.timeout_add(
                1000,
                self._seek_to_position,
                self.settings.last_played_position,
                getattr(self, "_loaded_uri", None),
                0,
            )

    def _seek_to_position(self, position, expected_uri=None, retries=0):
        player = getattr(self, "player", None)
        if player is None:
            return False
        if (
            expected_uri is not None
            and getattr(self, "_loaded_uri", None) != expected_uri
        ):
            # The delayed seek was scheduled for a track that has since been
            # replaced; seeking now would jump the new track to the old
            # track's position.
            return False
        if self.playing:
            seek_pos = int(position * Gst.SECOND)
            player.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH, seek_pos)
            return False
        # The pipeline may still be buffering when the delayed seek fires
        # (e.g. a podcast resume); retry briefly instead of dropping it.
        if retries < 20:
            GLib.timeout_add(
                500, self._seek_to_position, position, expected_uri, retries + 1
            )
        return False
