"""Shared widgets: the icon button factory and the cover art view."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..coverart import CoverArt
from ..deps import Gdk, GdkPixbuf, GLib, Gtk


def create_icon_button(text: str, icon_name: str | None = None) -> Gtk.Button:
    button = Gtk.Button()
    if icon_name:
        content_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        icon = Gtk.Image.new_from_icon_name(icon_name)
        icon.set_pixel_size(14)
        content_box.append(icon)
        label = Gtk.Label(label=text)
        content_box.append(label)
        button.set_child(content_box)
    else:
        button.set_label(text)
    return button


class CoverArtWidget(Gtk.Box):
    def __init__(self, player: Any, size: int = 150) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL)
        self.player = player
        self.size = size
        self.current_cover_path = None
        self._load_gen = 0
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="CoverArtWidget")
        self.set_size_request(size, size)
        self.set_halign(Gtk.Align.CENTER)
        self.set_valign(Gtk.Align.CENTER)
        self.image = Gtk.Image()
        self.image.set_size_request(size, size)
        self.image.set_halign(Gtk.Align.CENTER)
        self.image.set_valign(Gtk.Align.CENTER)
        self.image.set_icon_size(Gtk.IconSize.LARGE)
        self.append(self.image)
        self.show_placeholder()

    def show_placeholder(self) -> None:
        self.image.set_from_icon_name("folder-music")
        self.image.set_pixel_size(self.size // 2)

    def _texture_from_pixbuf(self, pixbuf) -> Gdk.Texture | None:
        """Upload a pixbuf as a texture, avoiding a PNG encode roundtrip."""
        try:
            return Gdk.Texture.new_for_pixbuf(pixbuf)
        except (AttributeError, TypeError, GLib.Error):
            return None

    @staticmethod
    def _decode_cover_pixbuf(path, bytes_data, audio_path, target):
        """Decode cover art to a GdkPixbuf off the GTK thread.

        Returns ``("path", path, pixbuf_or_None)`` for file art,
        ``("bytes", audio_path, pixbuf)`` for embedded art, or ``None``.
        Must not touch widgets — it runs on the executor.
        """
        if path and os.path.exists(path):
            try:
                pixbuf = GdkPixbuf.Pixbuf.new_from_file_at_size(str(path), target, target)
            except GLib.Error:
                pixbuf = None
            if pixbuf is not None:
                return ("path", str(path), pixbuf)
            return ("path_only", str(path), None)
        if bytes_data:
            try:
                loader = GdkPixbuf.PixbufLoader()
                loader.write(bytes_data)
                loader.close()
                pixbuf = loader.get_pixbuf()
            except GLib.Error:
                return None
            if pixbuf is not None:
                width = pixbuf.get_width()
                height = pixbuf.get_height()
                scale = target / max(width, height)
                if scale < 1.0:
                    pixbuf = pixbuf.scale_simple(
                        max(1, int(width * scale)),
                        max(1, int(height * scale)),
                        GdkPixbuf.InterpType.BILINEAR,
                    )
                return ("bytes", audio_path, pixbuf)
        return None

    def _submit_cover_decode(self, path, bytes_data, audio_path):
        """Queue a decode and apply the result on the GTK thread."""
        self._load_gen += 1
        gen = self._load_gen
        target = self.size * max(1, self.get_scale_factor())
        executor = self.executor
        try:
            if executor is None:
                raise RuntimeError("executor shut down")
            future = executor.submit(
                self._decode_cover_pixbuf, path, bytes_data, audio_path, target
            )
        except RuntimeError:
            result = self._decode_cover_pixbuf(path, bytes_data, audio_path, target)
            self._apply_cover_result(gen, result)
            return
        future.add_done_callback(
            lambda f: GLib.idle_add(self._finish_cover_load, gen, f)
        )

    def _finish_cover_load(self, gen, future):
        try:
            result = future.result()
        except Exception:
            result = None
        self._apply_cover_result(gen, result)
        return False

    def _apply_cover_result(self, gen, result) -> None:
        if gen != self._load_gen:
            return
        texture = None
        key = None
        if result is not None:
            kind, key, pixbuf = result
            if kind == "path_only":
                try:
                    texture = Gdk.Texture.new_from_filename(key)
                except GLib.GError:
                    texture = None
            elif pixbuf is not None:
                texture = self._texture_from_pixbuf(pixbuf)
                if texture is None:
                    # Fallback for GTK builds without Texture.new_for_pixbuf.
                    try:
                        ok, data = pixbuf.save_to_bufferv("png", [], [])
                    except GLib.Error:
                        ok, data = False, None
                    if ok and data:
                        texture = Gdk.Texture.new_from_bytes(GLib.Bytes.new(data))
        if texture is None or key is None:
            self.show_placeholder()
            return
        self.image.set_from_paintable(texture)
        self.image.set_size_request(self.size, self.size)
        self.image.set_halign(Gtk.Align.FILL)
        self.image.set_valign(Gtk.Align.FILL)
        self.current_cover_path = key

    def load_cover(self, cover_art: CoverArt | None, audio_path: str = "") -> None:
        if not cover_art:
            self.show_placeholder()
            return
        self._submit_cover_decode(
            getattr(cover_art, "path", "") or "",
            getattr(cover_art, "bytes_data", None),
            audio_path,
        )

    def update_settings(self) -> None:
        settings = self.player.settings
        if hasattr(settings, "cover_art_shape"):
            self._apply_shape()

    def _apply_shape(self) -> None:
        settings = self.player.settings
        if not hasattr(settings, "cover_art_shape"):
            return
        shape = settings.cover_art_shape.lower()
        for css_class in ["cover-square", "cover-circle", "cover-rounded"]:
            self.remove_css_class(css_class)
        if shape == "circle":
            self.add_css_class("cover-circle")
        elif shape == "rounded":
            self.add_css_class("cover-rounded")
        elif shape == "square":
            self.add_css_class("cover-square")
        self.queue_draw()

    def set_size(self, size: int) -> None:
        if size < 50:
            size = 50
        elif size > 800:
            size = 800
        self.size = size
        self.set_size_request(size, size)
        self.image.set_size_request(size, size)

    def load_cover_from_path(self, cover_path: str | Path) -> None:
        if not cover_path or not os.path.exists(cover_path):
            self.show_placeholder()
            return
        self._submit_cover_decode(str(cover_path), None, str(cover_path))

    def clear(self) -> None:
        self._load_gen += 1  # drop results from in-flight decodes
        self.current_cover_path = None
        self.show_placeholder()

    def cleanup(self) -> None:
        self._load_gen += 1  # drop results from in-flight decodes
        if hasattr(self, "executor") and self.executor:
            if not getattr(self.executor, "_shutdown", False):
                self.executor.shutdown(wait=False, cancel_futures=True)
            self.executor = None
