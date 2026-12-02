#!/usr/bin/env python3
"""6D coordinate system for trait-to-visual mapping.

A :class:`Coord6D` represents a point in a six-dimensional space:

    dim 0  x            spatial position X   (0..1 normalised)
    dim 1  y            spatial position Y   (0..1 normalised)
    dim 2  z            spatial position Z / depth (0..1 normalised)
    dim 3  color        hue / colour parameter (0..1)
    dim 4  intensity    brightness / energy   (0..1)
    dim 5  transparency alpha / opacity       (0..1)

The first three dimensions are spatial; the last three are visual
properties.  Other subsystems (renderer, ecosystem, shader graph) can
query a ``Coord6D`` to obtain position, colour, intensity and
transparency without knowing the underlying representation.

Colour is stored as a single scalar (hue 0..1).  Converter methods
(:meth:`Coord6D.to_rgb`, :meth:`Coord6D.to_rgba`,
:meth:`Coord6D.to_hsv`, :meth:`Coord6D.to_glsl`) translate it into the
representation a consumer needs.

Usage
-----
    from evo_visualizer.coords6d import Coord6D

    c = Coord6D(x=0.5, y=0.3, z=0.7, color=0.2, intensity=0.8, transparency=0.9)
    rgba = c.to_rgba()          # (r, g, b, a) floats 0..1
    glsl = c.to_glsl()          # "vec4(0.123, 0.456, 0.789, 0.900)"
    flat = c.to_ssbo_floats()   # 16-float SSBO row for GPU upload
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Number of dimensions in the coordinate system.
NDIM = 6

#: Human-readable names for each dimension (index order).
DIM_NAMES: tuple[str, ...] = ("x", "y", "z", "color", "intensity", "transparency")

#: Per-dimension valid ranges.  Spatial dims are 0..1 normalised; visual
#: dims are also 0..1.  ``None`` means unbounded (not used currently).
DIM_RANGES: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),  # x
    (0.0, 1.0),  # y
    (0.0, 1.0),  # z
    (0.0, 1.0),  # color (hue)
    (0.0, 1.0),  # intensity
    (0.0, 1.0),  # transparency
)


# ---------------------------------------------------------------------------
# Colour conversion helpers (module-level, reusable)
# ---------------------------------------------------------------------------


def hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    """Convert HSV (h in 0..360, s/v in 0..1) to RGB (0..1).

    Standard algorithm; h is wrapped into [0, 360).
    """
    h = (h % 360.0) / 60.0
    i = int(h)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    i_mod = i % 6
    if i_mod == 0:
        return v, t, p
    if i_mod == 1:
        return q, v, p
    if i_mod == 2:
        return p, v, t
    if i_mod == 3:
        return p, q, v
    if i_mod == 4:
        return t, p, v
    return v, p, q


def rgb_to_hsv(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert RGB (0..1) to HSV (h 0..360, s/v 0..1)."""
    mx = max(r, g, b)
    mn = min(r, g, b)
    diff = mx - mn
    s = 0.0 if mx == 0.0 else diff / mx
    if diff == 0.0:
        h = 0.0
    elif mx == r:
        h = 60.0 * ((g - b) / diff % 6.0)
    elif mx == g:
        h = 60.0 * ((b - r) / diff + 2.0)
    else:
        h = 60.0 * ((r - g) / diff + 4.0)
    h = h % 360.0
    return h, s, mx


# ---------------------------------------------------------------------------
# Coord6D
# ---------------------------------------------------------------------------


@dataclass
class Coord6D:
    """A point in 6D trait space: position (x,y,z) + visual (color,intensity,alpha).

    All components are plain floats.  Spatial dims are 0..1 normalised;
    visual dims are also 0..1.  Use :meth:`clamp` to enforce ranges.
    """

    x: float = 0.5
    y: float = 0.5
    z: float = 0.5
    color: float = 0.0
    intensity: float = 1.0
    transparency: float = 1.0

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------

    @classmethod
    def random(cls, rng: random.Random | None = None) -> Coord6D:
        """Return a Coord6D with all dims uniformly random in 0..1."""
        r = rng or random
        return cls(
            x=r.random(),
            y=r.random(),
            z=r.random(),
            color=r.random(),
            intensity=r.random(),
            transparency=r.random(),
        )

    @classmethod
    def from_sequence(cls, seq: Any) -> Coord6D:
        """Build from any sequence of >=6 numbers (extra ignored, missing -> 0.5)."""
        vals = list(seq)[:NDIM]
        while len(vals) < NDIM:
            vals.append(0.5)
        return cls(
            x=float(vals[0]),
            y=float(vals[1]),
            z=float(vals[2]),
            color=float(vals[3]),
            intensity=float(vals[4]),
            transparency=float(vals[5]),
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Coord6D:
        """Reconstruct from a serialised dict (tolerant of missing keys)."""
        return cls(
            x=float(d.get("x", 0.5)),
            y=float(d.get("y", 0.5)),
            z=float(d.get("z", 0.5)),
            color=float(d.get("color", 0.0)),
            intensity=float(d.get("intensity", 1.0)),
            transparency=float(d.get("transparency", 1.0)),
        )

    # ------------------------------------------------------------------
    # Sequence / dict access
    # ------------------------------------------------------------------

    def to_list(self) -> list[float]:
        """Return the 6 components as a plain list."""
        return [self.x, self.y, self.z, self.color, self.intensity, self.transparency]

    def to_tuple(self) -> tuple[float, float, float, float, float, float]:
        return (self.x, self.y, self.z, self.color, self.intensity, self.transparency)

    def __getitem__(self, idx: int) -> float:
        return self.to_list()[idx]

    def __setitem__(self, idx: int, value: float) -> None:
        vals = self.to_list()
        vals[idx] = float(value)
        self.x, self.y, self.z, self.color, self.intensity, self.transparency = vals

    def __len__(self) -> int:
        return NDIM

    # ------------------------------------------------------------------
    # Spatial accessors (convenience)
    # ------------------------------------------------------------------

    @property
    def pos(self) -> tuple[float, float, float]:
        """Spatial position as (x, y, z)."""
        return (self.x, self.y, self.z)

    @property
    def visual(self) -> tuple[float, float, float]:
        """Visual properties as (color, intensity, transparency)."""
        return (self.color, self.intensity, self.transparency)

    # ------------------------------------------------------------------
    # Colour conversion
    # ------------------------------------------------------------------

    def to_hsv(self) -> tuple[float, float, float]:
        """Return (hue_deg, saturation, value) for the colour dimension.

        Hue is derived from ``self.color`` (0..1 -> 0..360 deg).
        Saturation is fixed at 0.75; value is ``self.intensity``.
        """
        hue = self.color * 360.0
        sat = 0.75
        val = max(0.0, min(1.0, self.intensity))
        return hue, sat, val

    def to_rgb(self) -> tuple[float, float, float]:
        """Return (r, g, b) in 0..1 for the colour+intensity dimensions."""
        h, s, v = self.to_hsv()
        return hsv_to_rgb(h, s, v)

    def to_rgba(self) -> tuple[float, float, float, float]:
        """Return (r, g, b, a) in 0..1 including transparency."""
        r, g, b = self.to_rgb()
        a = max(0.0, min(1.0, self.transparency))
        return r, g, b, a

    def to_glsl(self) -> str:
        """Return a GLSL ``vec4(r, g, b, a)`` literal string."""
        r, g, b, a = self.to_rgba()
        return f"vec4({r:.6f}, {g:.6f}, {b:.6f}, {a:.6f})"

    def to_glsl_vec3(self) -> str:
        """Return a GLSL ``vec3(r, g, b)`` literal string (no alpha)."""
        r, g, b = self.to_rgb()
        return f"vec3({r:.6f}, {g:.6f}, {b:.6f})"

    # ------------------------------------------------------------------
    # GPU / SSBO helpers
    # ------------------------------------------------------------------

    def to_ssbo_floats(self) -> list[float]:
        """Return 16 floats for the Scene3D SSBO layout.

        Layout (matches ``Scene3DRenderer._upload_organisms``):
            [x, y, z, radius,
             vel_x, vel_y, vel_z, r,
             g, b, intensity, complexity,
             alive, species, pad0, pad1]

        For a bare Coord6D (no organism context) radius/vel/alive/species
        are zeroed; callers should overwrite them when organism data is
        available.  The colour dims map to r/g/b via :meth:`to_rgb`.
        """
        r, g, b = self.to_rgb()
        return [
            self.x, self.y, self.z, 0.0,          # pos + radius (caller fills)
            0.0, 0.0, 0.0, r,                      # vel + colour.r
            g, b, self.intensity, 0.0,            # colour.g/b + intensity + complexity
            1.0, 0.0, 0.0, 0.0,                    # alive + species + pads
        ]

    def to_ssbo_vec4s(self) -> tuple[tuple[float, ...], ...]:
        """Return the 16 floats grouped as 4 vec4 tuples (SSBO layout)."""
        f = self.to_ssbo_floats()
        return (
            tuple(f[0:4]),
            tuple(f[4:8]),
            tuple(f[8:12]),
            tuple(f[12:16]),
        )

    # ------------------------------------------------------------------
    # Math operations
    # ------------------------------------------------------------------

    def distance(self, other: Coord6D, dims: tuple[int, ...] | None = None) -> float:
        """Euclidean distance in the selected dimensions (default: all 6)."""
        if dims is None:
            dims = range(NDIM)
        a = self.to_list()
        b = other.to_list()
        return math.sqrt(sum((a[i] - b[i]) ** 2 for i in dims))

    def distance_spatial(self, other: Coord6D) -> float:
        """3D spatial distance (x, y, z only)."""
        return self.distance(other, dims=(0, 1, 2))

    def distance_visual(self, other: Coord6D) -> float:
        """3D visual distance (color, intensity, transparency)."""
        return self.distance(other, dims=(3, 4, 5))

    @staticmethod
    def lerp(a: Coord6D, b: Coord6D, t: float) -> Coord6D:
        """Linear interpolation between two Coord6D points."""
        t = max(0.0, min(1.0, float(t)))
        return Coord6D(
            x=a.x + (b.x - a.x) * t,
            y=a.y + (b.y - a.y) * t,
            z=a.z + (b.z - a.z) * t,
            color=a.color + (b.color - a.color) * t,
            intensity=a.intensity + (b.intensity - a.intensity) * t,
            transparency=a.transparency + (b.transparency - a.transparency) * t,
        )

    def clamp(self) -> Coord6D:
        """Clamp all dims to their valid ranges (in place)."""
        self.x = max(0.0, min(1.0, self.x))
        self.y = max(0.0, min(1.0, self.y))
        self.z = max(0.0, min(1.0, self.z))
        self.color = max(0.0, min(1.0, self.color))
        self.intensity = max(0.0, min(1.0, self.intensity))
        self.transparency = max(0.0, min(1.0, self.transparency))
        return self

    def normalized(self) -> Coord6D:
        """Return a new Coord6D with all dims clamped to 0..1."""
        return Coord6D(
            x=max(0.0, min(1.0, self.x)),
            y=max(0.0, min(1.0, self.y)),
            z=max(0.0, min(1.0, self.z)),
            color=max(0.0, min(1.0, self.color)),
            intensity=max(0.0, min(1.0, self.intensity)),
            transparency=max(0.0, min(1.0, self.transparency)),
        )

    # ------------------------------------------------------------------
    # Evolution support
    # ------------------------------------------------------------------

    def clone(self) -> Coord6D:
        """Deep copy."""
        return Coord6D(
            x=self.x,
            y=self.y,
            z=self.z,
            color=self.color,
            intensity=self.intensity,
            transparency=self.transparency,
        )

    def mutate(
        self,
        strength: float = 0.1,
        dims: tuple[int, ...] | None = None,
        rng: random.Random | None = None,
    ) -> Coord6D:
        """Randomly perturb dims by up to ``strength`` (in place).

        Parameters
        ----------
        strength : float
            Maximum absolute change per dim (0..1 scale).
        dims : tuple[int, ...] | None
            Which dims to mutate (default: all 6).
        rng : random.Random | None
            Random source (defaults to module ``random``).
        """
        r = rng or random
        if dims is None:
            dims = range(NDIM)
        names = [DIM_NAMES[i] for i in dims]
        for name in names:
            lo, hi = DIM_RANGES[DIM_NAMES.index(name)]
            v = getattr(self, name) + r.uniform(-strength, strength) * (hi - lo)
            setattr(self, name, max(lo, min(hi, v)))
        return self

    def crossover(self, other: Coord6D, rng: random.Random | None = None) -> Coord6D:
        """Uniform crossover: pick each dim from self or other (50/50)."""
        r = rng or random
        a, b = self.to_list(), other.to_list()
        child = [a[i] if r.random() < 0.5 else b[i] for i in range(NDIM)]
        return Coord6D.from_sequence(child)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, float]:
        return {
            "x": self.x,
            "y": self.y,
            "z": self.z,
            "color": self.color,
            "intensity": self.intensity,
            "transparency": self.transparency,
        }

    def __repr__(self) -> str:
        return (
            f"Coord6D(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f}, "
            f"color={self.color:.3f}, intensity={self.intensity:.3f}, "
            f"transparency={self.transparency:.3f})"
        )
