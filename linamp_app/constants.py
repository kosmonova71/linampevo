"""Filesystem locations and tuning constants shared across the app."""

from __future__ import annotations

import os
from pathlib import Path

from linamp_data import DATA_DIR as APP_DIR

DEFAULT_VOLUME = 0.1
UPDATE_DISPLAY_INTERVAL = 250
AUTO_SAVE_DELAY = 2000
PERIODIC_SAVE_INTERVAL = 30000
AUDIO_EXTENSIONS = {
    ".mp3",
    ".mp4",
    ".flac",
    ".ogg",
    ".wav",
    ".m4a",
    ".wma",
    ".aac",
    ".opus",
}

def _xdg_dir(env_var: str, fallback: str) -> Path:
    """Resolve an XDG base dir, falling back to ``~/<fallback>``."""
    value = os.environ.get(env_var)
    if value:
        return Path(value).expanduser()
    return Path.home() / fallback


CONFIG_DIR = _xdg_dir("XDG_CONFIG_HOME", ".config") / "linamp"
CACHE_DIR = _xdg_dir("XDG_CACHE_HOME", ".cache") / "linamp"

RADIO_STATIONS_FILE = CONFIG_DIR / "radio_stations.json"
RADIO_LOGO_CACHE_DIR = CACHE_DIR / "radio_logos"
COVER_CACHE_DIR = CACHE_DIR / "covers"

SETTINGS_FILE = CONFIG_DIR / "linamp_settings.json"
THEME_CSS_FILE = APP_DIR / "theme" / "gtk.css"
EQ_PRESETS_PATH = APP_DIR / "configs" / "eq_presets.json"
