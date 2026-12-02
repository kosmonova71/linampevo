"""Shared resolution for runtime asset directories.

Assets ship inside the ``linamp_data`` package (included as wheel package
data). When ``linamp_data`` is unavailable — e.g. an extracted source
tree — fall back to the repo-root layout next to this package.
"""

from __future__ import annotations

from pathlib import Path

_PACKAGE_PARENT = Path(__file__).resolve().parent.parent


def asset_dir(name: str) -> Path:
    """Return the directory holding asset bundle ``name`` (e.g. ``effects``)."""
    try:
        from linamp_data import DATA_DIR
    except ImportError:
        return _PACKAGE_PARENT / name
    return DATA_DIR / name
