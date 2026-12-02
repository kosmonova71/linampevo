"""Optional third-party dependency probes and the GTK/GStreamer import surface.

Every other module imports the ``gi`` namespaces and the ``*_AVAILABLE``
flags from here, so the version requirements are declared exactly once.
This module must be imported before any GTK/GStreamer code runs.
"""

from __future__ import annotations

import importlib.util
import locale
import logging
import sys
from io import BytesIO  # noqa: F401  (re-exported for the package)

try:
    import gi

    gi.require_version("Gdk", "4.0")
    gi.require_version("Gtk", "4.0")
    gi.require_version("Gst", "1.0")
except (ImportError, ValueError) as e:
    # ValueError: introspection data missing or wrong version required.
    raise RuntimeError(
        "GTK4 or GStreamer not installed. Please install them to run this application."
    ) from e
# re-exported for the whole package
from gi.repository import (
    Gdk,  # noqa: F401  (re-exported for the package)
    GdkPixbuf,
    Gio,  # noqa: F401
    GLib,  # noqa: F401
    Gst,  # noqa: F401
    Gtk,
    Pango,  # noqa: F401
)

log = logging.getLogger(__name__)

# Apply locale settings programmatically
try:
    locale.setlocale(locale.LC_ALL, "C")
except locale.Error:
    log.warning("Failed to set locale to 'C': %s", sys.exc_info()[1])

def _module_available(name: str) -> bool:
    """Cheap import probe: find_spec locates the module without executing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


# evo_visualizer is heavy (~400 ms: numpy, OpenGL, ecosystem modules) and is
# only needed once the Visualizer tab is opened, so consumers import it
# lazily inside the tab handler instead of eagerly here.
OPENGL_AVAILABLE = _module_available("OpenGL")
EVO_AVAILABLE = _module_available("evo_visualizer") and OPENGL_AVAILABLE
try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    np = None
    NUMPY_AVAILABLE = False

try:
    from metadata_fixer import MetadataFixer

    METADATA_FIXER_AVAILABLE = True
except ImportError:
    MetadataFixer = None
    METADATA_FIXER_AVAILABLE = False

try:
    import requests

    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    requests = None

try:
    import PIL
    from PIL import Image, ImageEnhance

    PIL_AVAILABLE = True
    PIL_VERSION = PIL.__version__
except ImportError:
    PIL_AVAILABLE = False
    PIL_VERSION = None
    Image = None
    ImageEnhance = None

try:
    import mutagen
    from mutagen import File
except ImportError:
    mutagen = None
    File = None


COVER_ART_DEPENDENCIES = {}

COVER_ART_DEPENDENCIES["requests"] = {
    "available": REQUESTS_AVAILABLE,
    "version": getattr(requests, "__version__", None) if requests else None,
}

COVER_ART_DEPENDENCIES["pillow"] = {
    "available": PIL_AVAILABLE,
    "version": PIL_VERSION,
}

if mutagen is not None:
    COVER_ART_DEPENDENCIES["mutagen"] = {
        "available": True,
        "version": getattr(mutagen, "__version__", getattr(mutagen, "version_string", "unknown")),
    }
else:
    COVER_ART_DEPENDENCIES["mutagen"] = {
        "available": False,
        "version": None,
        "error": "mutagen not installed",
    }

COVER_ART_DEPENDENCIES["gtk"] = {
    "available": True,
    "version": getattr(Gtk, "get_major_version", lambda: 4)(),
}

COVER_ART_DEPENDENCIES["gdkpixbuf"] = {
    "available": True,
    "version": getattr(GdkPixbuf, "get_major_version", lambda: 0)(),
}

COVER_DOWNLOAD_AVAILABLE = REQUESTS_AVAILABLE and PIL_AVAILABLE

