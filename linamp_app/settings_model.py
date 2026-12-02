"""Persisted player settings."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

_REPEAT_MODES = ("none", "one", "all")
_COVER_ART_SHAPES = ("square", "circle", "rounded")


def _as_bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _as_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, result))


def _as_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, result))


def _as_str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _as_pair(value: Any, default: tuple[int, int], lo: int, hi: int) -> tuple[int, int]:
    """Coerce a 2-number sequence into an int tuple clamped to [*lo*, *hi*]."""
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return (
                max(lo, min(hi, int(value[0]))),
                max(lo, min(hi, int(value[1]))),
            )
        except (TypeError, ValueError, OverflowError):
            pass
    return default


def _as_eq_bands(value: Any) -> list[float]:
    """Coerce persisted EQ gains into exactly 10 floats clamped to -24/+12 dB."""
    if not isinstance(value, list):
        return [0.0] * 10
    bands = []
    for item in value[:10]:
        try:
            bands.append(max(-24.0, min(12.0, float(item))))
        except (TypeError, ValueError, OverflowError):
            bands.append(0.0)
    bands.extend([0.0] * (10 - len(bands)))
    return bands


@dataclass
class PlayerSettings:
    auto_play_next: bool = True
    shuffle_mode: bool = False
    repeat_mode: str = "none"
    beat_aware_enabled: bool = True
    beat_threshold: float = 0.1
    auto_download_covers: bool = False
    volume: float = 1.0
    position: float = 0.0
    window_size: tuple[int, int] = (600, 450)
    window_position: tuple[int, int] = (100, 100)
    equalizer_settings: list[float] = field(default_factory=lambda: [0.0] * 10)
    last_played_track: str = ""
    last_played_position: float = 0.0
    show_cover_art: bool = False
    cover_art_size: int = 650
    cover_art_shape: str = "square"
    lyrics_auto_fetch: bool = True
    crossfade_seconds: float = 0.0
    visualizer_theme: str = "Default"
    tab_move_enabled: bool = True
    tab_move_wrap: bool = True

    def __post_init__(self) -> None:
        if self.equalizer_settings is None:
            self.equalizer_settings = [0.0] * 10

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict (compatible with ``json.dump``)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlayerSettings:
        if not isinstance(data, dict):
            data = {}
        repeat_mode = data.get("repeat_mode", "none")
        cover_art_shape = data.get("cover_art_shape", "square")
        return cls(
            auto_play_next=_as_bool(data.get("auto_play_next"), True),
            shuffle_mode=_as_bool(data.get("shuffle_mode"), False),
            repeat_mode=repeat_mode if repeat_mode in _REPEAT_MODES else "none",
            beat_aware_enabled=_as_bool(data.get("beat_aware_enabled"), True),
            beat_threshold=_as_float(data.get("beat_threshold"), 0.1, 0.0, 1.0),
            auto_download_covers=_as_bool(data.get("auto_download_covers"), False),
            volume=_as_float(data.get("volume"), 1.0, 0.0, 1.0),
            position=_as_float(data.get("position"), 0.0, 0.0, float("inf")),
            window_size=_as_pair(data.get("window_size"), (600, 450), 100, 16384),
            window_position=_as_pair(data.get("window_position"), (100, 100), -16384, 16384),
            equalizer_settings=_as_eq_bands(data.get("equalizer_settings")),
            last_played_track=_as_str(data.get("last_played_track")),
            last_played_position=_as_float(
                data.get("last_played_position"), 0.0, 0.0, float("inf")
            ),
            show_cover_art=_as_bool(data.get("show_cover_art"), False),
            cover_art_size=_as_int(data.get("cover_art_size"), 650, 50, 800),
            cover_art_shape=(
                cover_art_shape if cover_art_shape in _COVER_ART_SHAPES else "square"
            ),
            lyrics_auto_fetch=_as_bool(data.get("lyrics_auto_fetch"), True),
            crossfade_seconds=_as_float(data.get("crossfade_seconds"), 0.0, 0.0, 30.0),
            visualizer_theme=_as_str(data.get("visualizer_theme"), "Default"),
            tab_move_enabled=_as_bool(data.get("tab_move_enabled"), True),
            tab_move_wrap=_as_bool(data.get("tab_move_wrap"), True),
        )
