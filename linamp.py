#!/usr/bin/env python3

"""LinAmp GTK4 music player launcher."""

from __future__ import annotations

import importlib
import sys


def _import_or_die(module: str, label: str):
    """Import ``module`` and report a fatal error with context on failure."""
    try:
        return importlib.import_module(module)
    except Exception as exc:
        print(f"LinAmp: failed to {label}: {exc}", file=sys.stderr)
        raise


def main() -> int:
    """Console-script entry point; all heavy imports happen here so that
    ``import linamp`` has no side effects."""
    try:
        _import_or_die("linamp_app.deps", "import dependency checker")
        _app_main = _import_or_die("linamp_app.app", "import application").main
    except Exception:
        return 1

    try:
        return _app_main()
    except KeyboardInterrupt:
        print("\nLinAmp: interrupted.", file=sys.stderr)
        return 130
    except Exception:
        # Deliberately preserve the complete traceback during development.
        print("LinAmp: fatal application error:", file=sys.stderr)
        raise


if __name__ == "__main__":
    sys.exit(main())
