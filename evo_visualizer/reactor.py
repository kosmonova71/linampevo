#!/usr/bin/env python3
"""MilkDrop-style 3D reactor visualizer.

A hybrid MilkDrop/projectM-style audio reactive renderer built on raw
OpenGL 3.3 inside a ``Gtk.GLArea``.  Every band of the spectrum drives a
different subsystem so the scene stays independently alive:

* **Core** — a liquid-metal sphere whose surface is displaced by the bass
  band (vertex-shader noise) and flashed by the beat envelope.
* **Orbitals** — three emissive torus rings whose spin, tilt wobble and
  spectral banding are driven by mid-range energy (and per-ring slices of
  the spectrum texture).
* **Particles** — a few thousand GPU point sprites whose orbit radius,
  speed and jitter are excited by the treble band; beats kick them outward.
* **Shockwaves** — screen-space expanding rings spawned on beat onsets in
  the trail/composite pass (the MilkDrop way: cheap, bright, punchy).
* **Environment** — per-fragment exponential fog toward a reactive fog
  colour, HDR bloom (bright-pass + separable blur), volumetric-style
  centre glow and a feedback trail buffer for motion persistence.
* **Camera** — slow orbital drift with beat-driven dolly punches.
* **Presets** — several mood presets whose parameters (palette, trail
  amount, fog, bloom, camera distance, particle energy) are smoothly
  lerped into each other on a timer, so transitions never reset the
  scene.

Public surface mirrors :class:`evo_visualizer.renderer.EvoRenderer` so the
LinAmp visualizer tab can host either backend interchangeably:
``update_audio()``, ``queue_render_once()``, ``build_heatmap_overlay()``.
"""

from __future__ import annotations

import logging
import math
import time

import gi
import numpy as np
from OpenGL import GL

try:
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gdk, GLib, Gtk
except Exception:  # pragma: no cover - gi is a hard dep of the app anyway
    Gdk = None  # type: ignore[assignment]
    Gtk = None  # type: ignore[assignment]
    GLib = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GLSL sources (GLSL 330 core, matching the rest of evo_visualizer)
# ---------------------------------------------------------------------------

_QUAD_VS = """#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_NOISE_GLSL = """
float hash13(vec3 p) {
    p = fract(p * 0.3183099 + vec3(0.11, 0.17, 0.23));
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
    vec3 i = floor(x);
    vec3 f = fract(x);
    f = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(mix(hash13(i), hash13(i + vec3(1,0,0)), f.x),
            mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), f.x), f.y),
        mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), f.x),
            mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), f.x), f.y),
        f.z);
}
"""

_SPHERE_VS = (
    """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_bass;
uniform float u_beat;
out vec3 v_wn;
out vec3 v_wp;
out vec3 v_local;
"""
    + _NOISE_GLSL
    + """
void main() {
    v_local = a_pos;
    float amp = 0.08 + u_bass * 0.55 + u_beat * 0.22;
    float n  = vnoise(a_pos * 2.6 + vec3(0.0, 0.0, u_time * 0.55));
    float n2 = vnoise(a_pos * 5.5 - vec3(u_time * 0.35, u_time * 0.2, 0.0));
    float d  = (n * 0.72 + n2 * 0.28 - 0.5) * 2.0 * amp;
    vec3 p = a_pos * (1.0 + u_bass * 0.14 + u_beat * 0.05) + a_norm * d;
    vec4 wp = u_model * vec4(p, 1.0);
    v_wp = wp.xyz;
    v_wn = mat3(u_model) * a_norm;
    gl_Position = u_proj * u_view * wp;
}
"""
)

_SPHERE_FS = """#version 330 core
in vec3 v_wn;
in vec3 v_wp;
in vec3 v_local;
uniform vec3 u_cam_pos;
uniform vec3 u_col_a;
uniform vec3 u_col_b;
uniform vec3 u_col_c;
uniform vec3 u_light_dir;
uniform float u_time;
uniform float u_bass;
uniform float u_beat;
uniform vec3 u_fog_color;
uniform float u_fog_density;
out vec4 fragColor;
void main() {
    vec3 N = normalize(v_wn);
    vec3 V = normalize(u_cam_pos - v_wp);
    float ndv = max(dot(N, V), 0.0);
    float fres = pow(1.0 - ndv, 3.0);
    float band = 0.5 + 0.5 * sin(v_local.y * 5.0 + u_time * 0.8)
               + 0.3 * sin(v_local.x * 7.0 - u_time * 0.5);
    vec3 col = mix(u_col_a, u_col_b, clamp(band * 0.5, 0.0, 1.0));
    float spec = pow(max(dot(reflect(-u_light_dir, N), V), 0.0), 90.0);
    col *= 0.30 + 0.70 * fres;
    col += u_col_c * fres * 0.85;
    col += vec3(1.0) * spec * (0.6 + u_bass * 1.6 + u_beat * 0.8);
    col += u_col_b * smoothstep(0.55, 1.0, u_beat) * 0.22
         * (0.5 + 0.5 * sin(v_local.x * 22.0 + u_time * 9.0));
    float dist = length(u_cam_pos - v_wp);
    float f = 1.0 - exp(-u_fog_density * u_fog_density * dist * dist);
    col = mix(col, u_fog_color, clamp(f, 0.0, 1.0));
    fragColor = vec4(col, 1.0);
}
"""

_RING_VS = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_norm;
layout(location = 2) in vec2 a_uv;
uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
out vec3 v_wn;
out vec3 v_wp;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_wp = wp.xyz;
    v_wn = mat3(u_model) * a_norm;
    gl_Position = u_proj * u_view * wp;
}
"""

_RING_FS = """#version 330 core
in vec3 v_wn;
in vec3 v_wp;
in vec2 v_uv;
uniform vec3 u_cam_pos;
uniform vec3 u_col_a;
uniform vec3 u_col_b;
uniform vec3 u_col_c;
uniform sampler2D u_spectrum;
uniform float u_time;
uniform float u_mid;
uniform float u_dir;
uniform vec3 u_fog_color;
uniform float u_fog_density;
out vec4 fragColor;
void main() {
    // Travelling spectral bands around the ring circumference.
    float band = texture(u_spectrum, vec2(fract(v_uv.x * 3.0 + u_time * 0.04 * u_dir), 0.5)).r;
    float tube = mix(0.35, 1.0, v_uv.y);
    vec3 col = mix(u_col_a, u_col_c, tube);
    col = mix(col, u_col_b, band * 0.7);
    float energy = 0.30 + band * (0.45 + u_mid * 1.9);
    vec3 N = normalize(v_wn);
    vec3 V = normalize(u_cam_pos - v_wp);
    float fres = pow(1.0 - max(dot(N, V), 0.0), 2.0);
    col *= energy * (0.55 + 0.65 * fres);
    float dist = length(u_cam_pos - v_wp);
    float f = 1.0 - exp(-u_fog_density * u_fog_density * dist * dist);
    col = mix(col, u_fog_color, clamp(f, 0.0, 1.0));
    fragColor = vec4(col, energy * (0.45 + u_mid * 0.55));
}
"""

_GLOW_VS = """#version 330 core
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_scale;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    // Billboard centred on the world origin, axes aligned to the camera:
    // take the view-space position of the origin and offset in view XY.
    vec4 c = u_view * vec4(0.0, 0.0, 0.0, 1.0);
    vec4 vp = vec4(c.xy + a_pos * u_scale, c.z, 1.0);
    gl_Position = u_proj * vp;
}
"""

_GLOW_FS = """#version 330 core
in vec2 v_uv;
uniform vec3 u_col_a;
uniform vec3 u_col_c;
uniform float u_intensity;
uniform float u_beat;
out vec4 fragColor;
void main() {
    vec2 c = v_uv - 0.5;
    float d = length(c) * 2.0;
    float g = exp(-d * d * 4.5);
    g += exp(-d * d * 1.2) * 0.35;
    vec3 col = mix(u_col_a, u_col_c, clamp(d, 0.0, 1.0));
    fragColor = vec4(col * g * u_intensity * (1.0 + u_beat * 0.9), 1.0);
}
"""

_PARTICLE_VS = """#version 330 core
layout(location = 0) in vec4 a_seed;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_treb;
uniform float u_mid;
uniform float u_beat;
uniform float u_pulse;
out vec4 v_seed;
out float v_dist;
void main() {
    v_seed = a_seed;
    float speed = (0.25 + a_seed.y * 1.1) * (0.45 + u_treb * 1.9 + u_mid * 0.5);
    float ang = a_seed.z * 6.2831853 + u_time * speed;
    float rad = (1.0 + a_seed.x * 2.9)
              * (1.0 + u_treb * 0.85 + u_pulse * 0.38 * a_seed.w);
    vec3 p = vec3(
        cos(ang) * rad,
        sin(ang * 2.0 + a_seed.z * 6.2831853) * 0.38 * rad * (0.35 + a_seed.y),
        sin(ang) * rad
    );
    p += vec3(
        sin(u_time * 7.1 + a_seed.z * 40.0),
        cos(u_time * 6.3 + a_seed.x * 40.0),
        sin(u_time * 8.2 + a_seed.y * 40.0)
    ) * (0.03 + u_treb * 0.10);
    vec4 vp = u_view * vec4(p, 1.0);
    v_dist = max(0.1, -vp.z);
    gl_Position = u_proj * vp;
    gl_PointSize = a_seed.w * (150.0 / v_dist) * (0.65 + u_treb * 1.3 + u_beat * 0.7);
}
"""

_PARTICLE_FS = """#version 330 core
in vec4 v_seed;
in float v_dist;
uniform vec3 u_col_a;
uniform vec3 u_col_b;
uniform vec3 u_col_c;
uniform float u_treb;
out vec4 fragColor;
void main() {
    vec2 c = gl_PointCoord - 0.5;
    float d = length(c) * 2.0;
    float a = smoothstep(1.0, 0.05, d);
    if (a <= 0.001) discard;
    vec3 col = mix(u_col_a, u_col_c, clamp(v_seed.x + v_seed.y * 0.6, 0.0, 1.0));
    col = mix(col, u_col_b, v_seed.z);
    float fade = clamp(1.6 - v_dist * 0.10, 0.15, 1.0);
    fragColor = vec4(col * a * fade * (0.55 + u_treb * 0.9), 1.0);
}
"""

_TRAIL_VS = _QUAD_VS

_TRAIL_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_prev;
uniform vec2 u_res;
uniform float u_time;
uniform float u_trail;
uniform float u_pulse;
uniform float u_beat;
uniform vec4 u_waves[12];
uniform vec3 u_wave_cols[12];
uniform vec3 u_col_b;
uniform vec3 u_col_c;
uniform vec3 u_fog_color;
out vec4 fragColor;
void main() {
    vec2 c = v_uv - 0.5;
    // Slight rotational feedback warp so trails swirl on beats.
    float ang = u_pulse * 0.03 * sin(u_time * 2.2);
    float ca = cos(ang), sa = sin(ang);
    vec2 ruv = vec2(c.x * ca - c.y * sa, c.y * ca + c.x * sa) + 0.5;
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec4 prev  = texture(u_prev, ruv);
    vec3 col = scene * (1.0 - u_trail * 0.55) + prev.rgb * u_trail;

    // Shockwave rings (aspect-corrected screen space).
    float aspect = u_res.x / max(u_res.y, 1.0);
    float wave_cov = 0.0;
    for (int i = 0; i < 12; i++) {
        float a = u_waves[i].w;
        if (a <= 0.001) continue;
        vec2 dp = (v_uv - u_waves[i].xy) * vec2(aspect, 1.0);
        float d = length(dp);
        float w = u_waves[i].z;
        float ring = smoothstep(w, w - 0.012, d) * smoothstep(w - 0.30, w - 0.02, d) * a;
        col += u_wave_cols[i] * ring * 1.7;
        wave_cov += ring;
    }

    // Vignette.
    float vig = 1.0 - 0.45 * dot(c * vec2(1.25, 1.0), c * vec2(1.25, 1.0));
    col *= clamp(vig, 0.0, 1.0);

    // Volumetric-style centre glow + beat flash.
    float centre = 1.0 - smoothstep(0.0, 0.75, length(c));
    col += u_col_c * centre * (0.06 + u_pulse * 0.22);
    col += u_col_b * u_pulse * 0.10 * (0.35 + 0.65 * centre);

    // Coverage alpha: how far the pixel sits from the fog colour. This is
    // what lets the renderer overlay onto another scene ("all" mode) —
    // fog/background stays transparent while reactor content is opaque.
    float cov = smoothstep(0.05, 0.55, length(col - u_fog_color));
    float alpha = cov * (1.0 - u_trail * 0.55) + prev.a * u_trail
                + wave_cov * 0.9;
    fragColor = vec4(col, clamp(alpha, 0.0, 1.0));
}
"""

_BRIGHT_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_threshold;
out vec4 fragColor;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb;
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    float k = smoothstep(u_threshold, u_threshold + 0.7, l);
    fragColor = vec4(c * k, k);
}
"""

_BLUR_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_tex;
uniform vec2 u_dir;
out vec4 fragColor;
void main() {
    vec3 c = texture(u_tex, v_uv).rgb * 0.227027;
    vec2 o1 = u_dir * 1.3846154;
    vec2 o2 = u_dir * 3.2307692;
    c += texture(u_tex, v_uv + o1).rgb * 0.3162162;
    c += texture(u_tex, v_uv - o1).rgb * 0.3162162;
    c += texture(u_tex, v_uv + o2).rgb * 0.0702703;
    c += texture(u_tex, v_uv - o2).rgb * 0.0702703;
    float a = texture(u_tex, v_uv).a * 0.227027
            + texture(u_tex, v_uv + o1).a * 0.3162162
            + texture(u_tex, v_uv - o1).a * 0.3162162
            + texture(u_tex, v_uv + o2).a * 0.0702703
            + texture(u_tex, v_uv - o2).a * 0.0702703;
    fragColor = vec4(c, a);
}
"""

_FINAL_FS = """#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float u_bloom_intensity;
uniform float u_overlay;
out vec4 fragColor;
vec3 aces(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
    vec4 s = texture(u_scene, v_uv);
    vec4 b = texture(u_bloom, v_uv);
    vec3 c = s.rgb + b.rgb * u_bloom_intensity;
    c = aces(c);
    vec3 rgb = pow(max(c, vec3(0.0)), vec3(1.0 / 2.2));
    // Overlay mode: alpha carries scene coverage so GTK can composite the
    // reactor over another visualizer; otherwise stay fully opaque.
    float alpha = 1.0;
    if (u_overlay > 0.5) {
        alpha = clamp(s.a + b.a * u_bloom_intensity * 0.9, 0.0, 1.0);
        alpha = pow(alpha, 0.85);
    }
    fragColor = vec4(rgb, alpha);
}
"""

# ---------------------------------------------------------------------------
# Small CPU helpers
# ---------------------------------------------------------------------------


def _perspective(fovy: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(fovy * 0.5)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def _look_at(eye, target, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    eye = np.asarray(eye, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    f = target - eye
    f /= np.linalg.norm(f) + 1e-12
    s = np.cross(f, up)
    s /= np.linalg.norm(s) + 1e-12
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[1, 1], m[1, 2] = c, -s
    m[2, 1], m[2, 2] = s, c
    return m


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 1] = c, -s
    m[1, 0], m[1, 1] = s, c
    return m


def _scale(s) -> np.ndarray:
    m = np.eye(4)
    m[0, 0], m[1, 1], m[2, 2] = (s, s, s) if np.isscalar(s) else s
    return m


def _gl_mat(m: np.ndarray) -> np.ndarray:
    """Row-major math matrix -> column-major float32 for glUniformMatrix4fv."""
    return np.ascontiguousarray(m.T, dtype=np.float32)


# ---------------------------------------------------------------------------
# Presets — smoothly morphed between each other
# ---------------------------------------------------------------------------

_PRESETS = [
    {
        "name": "nebula",
        "col_a": (0.10, 0.35, 0.95),
        "col_b": (0.75, 0.25, 0.90),
        "col_c": (0.15, 0.85, 0.70),
        "trail": 0.62,
        "bloom": 1.05,
        "fog_density": 0.055,
        "fog_color": (0.015, 0.025, 0.070),
        "core_amp_note": 0.0,  # placeholder keeps dicts uniform
        "cam_dist": 4.6,
        "cam_orbit": 1.0,
        "ring_speed": 1.0,
        "part_energy": 1.0,
        "wave_col": (0.45, 0.75, 1.00),
        "morph_dwell": 36.0,
    },
    {
        "name": "ember",
        "col_a": (0.95, 0.30, 0.08),
        "col_b": (0.90, 0.65, 0.15),
        "col_c": (1.00, 0.90, 0.60),
        "trail": 0.72,
        "bloom": 1.25,
        "fog_density": 0.075,
        "fog_color": (0.070, 0.020, 0.008),
        "cam_dist": 4.0,
        "cam_orbit": 0.7,
        "ring_speed": 0.65,
        "part_energy": 0.8,
        "wave_col": (1.00, 0.55, 0.20),
        "morph_dwell": 30.0,
    },
    {
        "name": "ghost",
        "col_a": (0.10, 0.90, 0.80),
        "col_b": (0.20, 0.40, 1.00),
        "col_c": (0.85, 0.30, 0.95),
        "trail": 0.50,
        "bloom": 0.85,
        "fog_density": 0.040,
        "fog_color": (0.010, 0.045, 0.055),
        "cam_dist": 5.4,
        "cam_orbit": 1.35,
        "ring_speed": 1.5,
        "part_energy": 1.3,
        "wave_col": (0.35, 1.00, 0.85),
        "morph_dwell": 42.0,
    },
    {
        "name": "ultraviolet",
        "col_a": (0.55, 0.15, 0.95),
        "col_b": (0.15, 0.45, 1.00),
        "col_c": (1.00, 0.35, 0.75),
        "trail": 0.80,
        "bloom": 1.45,
        "fog_density": 0.090,
        "fog_color": (0.045, 0.012, 0.075),
        "cam_dist": 3.7,
        "cam_orbit": 1.15,
        "ring_speed": 1.9,
        "part_energy": 1.6,
        "wave_col": (0.80, 0.40, 1.00),
        "morph_dwell": 33.0,
    },
]

_MORPH_KEYS = (
    "trail",
    "bloom",
    "fog_density",
    "cam_dist",
    "cam_orbit",
    "ring_speed",
    "part_energy",
    # Per-band response gains — the "genome" an evolving reactor selects on.
    "core_gain",
    "ring_gain",
    "part_gain",
)
_MORPH_VEC_KEYS = ("col_a", "col_b", "col_c", "fog_color", "wave_col")

# Clamp ranges for evolution (presets always sit well inside these).
_PARAM_BOUNDS = {
    "trail": (0.28, 0.94),
    "bloom": (0.35, 2.00),
    "fog_density": (0.012, 0.17),
    "cam_dist": (2.8, 7.0),
    "cam_orbit": (0.30, 2.10),
    "ring_speed": (0.20, 2.80),
    "part_energy": (0.30, 2.60),
    "core_gain": (0.25, 2.80),
    "ring_gain": (0.25, 2.80),
    "part_gain": (0.25, 2.80),
}

_GENOME_POP = 6
_EVO_EVAL_SECS = 2.0
_EVO_PRESET_SECS = 34.0

# Ring orbital parameters: (radius, base tilt X, precession tilt Y, speed sign)
_RING_DEFS = (
    (1.55, 0.42, 0.30, 1.0),
    (2.05, -0.85, 0.75, -0.7),
    (2.60, 1.25, -0.55, 0.5),
)

_MAX_WAVES = 12


class _Target:
    """A colour (+ optional depth) render target."""

    __slots__ = ("fbo", "h", "rb", "tex", "w")

    def __init__(self, w: int, h: int, with_depth: bool = False) -> None:
        self.w = 0
        self.h = 0
        self.fbo = 0
        self.tex = 0
        self.rb = 0
        self.resize(w, h, with_depth)

    def resize(self, w: int, h: int, with_depth: bool = False) -> None:
        # Targets are (re)created lazily inside the render callback, where a
        # foreign framebuffer (the GTK GLArea's) is bound. Restore whatever
        # was bound on entry — binding 0 here corrupts the caller's state.
        prev_fbo = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
        self._delete()
        self.w, self.h = w, h
        self.fbo = GL.glGenFramebuffers(1)
        self.tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D,
            0,
            GL.GL_RGBA16F,
            w,
            h,
            0,
            GL.GL_RGBA,
            GL.GL_HALF_FLOAT,
            None,
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.tex, 0
        )
        if with_depth:
            self.rb = GL.glGenRenderbuffers(1)
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.rb)
            GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
            GL.glFramebufferRenderbuffer(
                GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.rb
            )
            GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, 0)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError(f"Reactor FBO incomplete: {hex(status)}")

    def _delete(self) -> None:
        if self.fbo:
            GL.glDeleteFramebuffers(1, [self.fbo])
        if self.tex:
            GL.glDeleteTextures(1, [self.tex])
        if self.rb:
            GL.glDeleteRenderbuffers(1, [self.rb])
        self.fbo = self.tex = self.rb = 0


class ReactorRenderer(Gtk.GLArea if Gtk is not None else object):
    """Audio-reactive MilkDrop + 3D reactor renderer.

    Drop-in replacement for :class:`evo_visualizer.renderer.EvoRenderer`
    from the visualizer tab's point of view.
    """

    PARTICLE_COUNT = 2200
    SPECTRUM_BINS = 256

    def __init__(self, evolve: bool = False, overlay: bool = False) -> None:
        super().__init__()
        self.set_hexpand(True)
        self.set_vexpand(True)
        self.set_hexpand_set(True)
        self.set_vexpand_set(True)
        self.set_halign(Gtk.Align.FILL)
        self.set_valign(Gtk.Align.FILL)
        self.set_required_version(3, 3)
        self.set_has_depth_buffer(False)
        self.set_has_stencil_buffer(False)
        self.set_auto_render(True)
        self.set_visible(True)

        # --- audio state -------------------------------------------------
        self._bass = self._mid = self._treb = self._beat = 0.0
        self._beat_phase = 0.0
        self._pulse = 0.0  # beat envelope for camera/waves/flash
        self._last_beat_phase = 0.0
        self._ring_drive = np.zeros(3, dtype=np.float32)
        self._spectrum_pending: np.ndarray | None = None
        self._spectrum_tex_ready = False

        # --- waves -------------------------------------------------------
        self._waves: list[dict] = []
        self._wave_rng = np.random.default_rng(0x5EED)

        # --- presets -----------------------------------------------------
        self._preset_idx = 0
        self._preset_t = 0.0  # seconds in current preset
        self._cur = self._preset_snapshot(_PRESETS[0])
        self._tgt = self._preset_snapshot(_PRESETS[0])
        self._morph_t = 1.0  # 0..1 morph progress
        self._morph_from = self._cur.copy()
        self._next_preset_idx = 1 % len(_PRESETS)

        # --- evolution ("hybrid" mode) ------------------------------------
        # A small population of parameter genomes; fitness rewards genomes
        # whose per-band gains match the currently dominant audio band, so
        # the reactor evolves toward whatever the music is doing.
        self._evolve = False
        # Overlay mode emits per-pixel coverage alpha so the renderer can be
        # composited over another visualizer ("all" mode in LinAmp).
        self._overlay = bool(overlay)
        self._genomes: list[dict] | None = None
        self._evo_timer = 0.0
        self._evo_preset_t = 0.0

        # --- camera ------------------------------------------------------
        self._cam_yaw = 0.6
        self._cam_dist = 4.6

        # --- render bookkeeping ------------------------------------------
        self._last_ts = 0.0
        self._prev_frame_ts = time.monotonic()
        self._time = 0.0
        self.gl_ready = False
        self._render_pending = False

        self._programs: dict[str, int] = {}
        self._uniform_locs: dict[int, dict[str, int]] = {}
        self._quad_vao = 0
        self._sphere_vao = 0
        self._ring_vao = 0
        self._glow_vao = 0
        self._particle_vao = 0
        self._particle_vbo = 0
        self._spectrum_tex = 0
        self._scene: _Target | None = None
        self._accum: list[_Target] = []
        self._accum_read = 0
        self._bloom_a: _Target | None = None
        self._bloom_b: _Target | None = None
        self._present: _Target | None = None
        self._tick_id = None

        self.connect("realize", self._on_realize)
        self.connect("unrealize", self._on_unrealize)
        self.connect("render", self._on_render)

        if evolve:
            self.set_evolve(True)

    # ------------------------------------------------------------------
    # Public interface (mirrors EvoRenderer)
    # ------------------------------------------------------------------

    def update_audio(
        self,
        audio_levels: dict,
        fft_samples=None,
        sample_rate: float = 44100.0,
    ) -> None:
        """Receive band levels + optional spectrum from the visualizer tab."""
        bass = float(audio_levels.get("bass", 0.0) or 0.0)
        mid = float(audio_levels.get("mid", 0.0) or 0.0)
        treb = float(audio_levels.get("treb", 0.0) or 0.0)
        beat = float(audio_levels.get("beat", 0.0) or 0.0)
        beat_phase = float(audio_levels.get("beat_phase", 0.0) or 0.0)
        # Attack/release envelopes so shader params never pop.
        now = time.monotonic()
        dt = min(0.25, max(0.004, now - self._last_ts)) if self._last_ts else 0.033
        self._last_ts = now

        def env(prev, target, tau_a, tau_r):
            tau = tau_a if target >= prev else tau_r
            a = 1.0 - math.exp(-dt / tau)
            return prev + (target - prev) * a

        self._bass = env(self._bass, bass, 0.045, 0.28)
        self._mid = env(self._mid, mid, 0.045, 0.28)
        self._treb = env(self._treb, treb, 0.045, 0.28)
        self._beat = env(self._beat, beat, 0.02, 0.22)
        self._beat_phase = beat_phase

        # Beat pulse envelope: snap up on onset, exponential release.
        self._pulse = max(self._pulse * math.exp(-dt / 0.30), beat_phase, self._beat * 0.6)

        # Per-ring mid drive from spectrum slices.
        spec = audio_levels.get("spectrum")
        if spec is not None:
            try:
                arr = np.asarray(spec, dtype=np.float32).ravel()
                if arr.size >= 24:
                    n = arr.size
                    for i in range(3):
                        seg = arr[int(i * n / 3) : int((i + 1) * n / 3)]
                        if seg.size:
                            self._ring_drive[i] += (
                                float(seg.mean()) - self._ring_drive[i]
                            ) * 0.25
                    self._spectrum_pending = arr[: self.SPECTRUM_BINS]
            except Exception:
                pass

    def queue_render_once(self) -> None:
        if self._render_pending:
            return
        self._render_pending = True
        self.queue_render()

    def build_heatmap_overlay(self) -> Gtk.Widget:
        """Wrap this GLArea in an overlay (no heatmap for the reactor)."""
        overlay = Gtk.Overlay()
        overlay.set_hexpand(self.get_hexpand())
        overlay.set_vexpand(self.get_vexpand())
        overlay.set_halign(self.get_halign())
        overlay.set_valign(self.get_valign())
        overlay.set_hexpand_set(self.get_hexpand_set())
        overlay.set_vexpand_set(self.get_vexpand_set())
        overlay.set_child(self)
        return overlay

    def next_preset(self) -> None:
        """Jump the morph to the next preset (manual trigger)."""
        self._begin_morph((self._preset_idx + 1) % len(_PRESETS))

    def set_evolve(self, on: bool) -> None:
        """Enable/disable the evolving-genome mode ("hybrid")."""
        self._evolve = bool(on)
        if on and not self._genomes:
            base = self._clone_snapshot(self._cur)
            self._genomes = [base] + [
                self._mutate_genome(base, 0.20) for _ in range(_GENOME_POP - 1)
            ]
            self._evo_timer = 0.0
            self._evo_preset_t = 0.0

    @staticmethod
    def _clone_snapshot(snap: dict) -> dict:
        return {
            k: (v.copy() if isinstance(v, np.ndarray) else v)
            for k, v in snap.items()
        }

    def handle_keyval(self, keyval, keycode, state) -> bool:
        """Window-level key forwarding hook (see LinAmp window.py).

        ``n``/space cycles to the next preset, ``e`` toggles the evolving
        genome mode; everything else is left for the app.
        """
        if Gdk is None:
            return False
        if keyval in (Gdk.KEY_n, Gdk.KEY_N, Gdk.KEY_space):
            self.next_preset()
            return True
        if keyval in (Gdk.KEY_e, Gdk.KEY_E):
            self.set_evolve(not self._evolve)
            return True
        return False

    def cleanup(self) -> None:
        if self._tick_id is not None:
            try:
                self.remove_tick_callback(self._tick_id)
            except Exception:
                pass
            self._tick_id = None

    # ------------------------------------------------------------------
    # Preset morphing
    # ------------------------------------------------------------------

    @staticmethod
    def _preset_snapshot(p: dict) -> dict:
        snap = {k: float(p.get(k, 1.0)) for k in _MORPH_KEYS}
        for k in _MORPH_VEC_KEYS:
            snap[k] = np.asarray(p[k], dtype=np.float64)
        return snap

    def _begin_morph(self, idx: int) -> None:
        if idx == self._preset_idx and self._morph_t >= 1.0:
            return
        self._preset_idx = idx
        self._next_preset_idx = (idx + 1) % len(_PRESETS)
        self._preset_t = 0.0
        self._start_morph(self._preset_snapshot(_PRESETS[idx]))

    def _start_morph(self, snap: dict) -> None:
        """Begin lerping ``_cur`` toward an arbitrary parameter snapshot."""
        self._morph_from = self._clone_snapshot(self._cur)
        self._tgt = snap
        self._morph_t = 0.0

    # -- evolution ---------------------------------------------------------

    def _mutate_genome(self, src: dict, sigma: float = 0.08) -> dict:
        """Gaussian-jitter a genome snapshot, clamped to sane ranges."""
        g = self._clone_snapshot(src)
        rng = self._wave_rng
        for k in _MORPH_KEYS:
            lo, hi = _PARAM_BOUNDS[k]
            g[k] = float(np.clip(g[k] + rng.normal(0.0, sigma * (hi - lo) * 0.18), lo, hi))
        for k in _MORPH_VEC_KEYS:
            g[k] = np.clip(g[k] + rng.normal(0.0, sigma * 0.6, 3), 0.0, 1.0)
        return g

    def _fitness(self, genome: dict) -> float:
        """Score a genome by how well its band gains match the music.

        Each genome maps to a (bass, mid, treb) emphasis vector; genomes
        emphasizing whichever band is currently loudest score highest, so
        selection pressure follows the track.
        """
        bands = np.array([self._bass, self._mid, self._treb], dtype=np.float64)
        total = float(bands.sum())
        bands = np.full(3, 1.0 / 3.0) if total < 1e-3 else bands / total
        emph = np.array(
            [
                genome["core_gain"],
                genome["ring_speed"] * genome["ring_gain"],
                genome["part_energy"] * genome["part_gain"],
            ],
            dtype=np.float64,
        )
        emph = emph / (emph.sum() + 1e-6)
        # Small noise term keeps selection from stalling on ties.
        return float(np.dot(bands, emph)) + float(self._wave_rng.random()) * 0.03

    def _advance_evolution(self, dt: float) -> None:
        """Selection + breeding tick for the genome population."""
        self._evo_preset_t += dt
        # Periodic preset immigrant keeps fresh material in the pool.
        if self._evo_preset_t >= _EVO_PRESET_SECS:
            self._evo_preset_t = 0.0
            self._preset_idx = self._next_preset_idx
            self._next_preset_idx = (self._preset_idx + 1) % len(_PRESETS)
            immigrant = self._preset_snapshot(_PRESETS[self._preset_idx])
            if self._genomes:
                fits = [self._fitness(g) for g in self._genomes]
                self._genomes[int(np.argmin(fits))] = immigrant

        self._evo_timer += dt
        if self._evo_timer < _EVO_EVAL_SECS:
            return
        self._evo_timer = 0.0
        if not self._genomes:
            return

        fits = np.array([self._fitness(g) for g in self._genomes])
        order = np.argsort(fits)[::-1]
        best = self._genomes[int(order[0])]
        worst_i = int(order[-1])

        # Breed: occasional preset immigrant, otherwise a mutant of the best.
        if self._wave_rng.random() < 0.12:
            child = self._preset_snapshot(_PRESETS[self._preset_idx])
        else:
            child = self._mutate_genome(best, sigma=0.10)
        self._genomes[worst_i] = child

        # Retarget the renderer at a lightly mutated copy of the winner so
        # the visuals keep drifting even between selection events.
        self._start_morph(self._mutate_genome(best, sigma=0.05))

    def _advance_preset(self, dt: float) -> None:
        self._preset_t += dt
        if self._evolve:
            self._advance_evolution(dt)
        else:
            dwell = _PRESETS[self._preset_idx].get("morph_dwell", 36.0)
            if self._preset_t >= dwell:
                self._begin_morph(self._next_preset_idx)
                return
        if self._morph_t < 1.0:
            # ~2.2 s smoothstep morph
            self._morph_t = min(1.0, self._morph_t + dt / 2.2)
            s = self._morph_t * self._morph_t * (3.0 - 2.0 * self._morph_t)
            for k in _MORPH_KEYS:
                a, b = self._morph_from[k], self._tgt[k]
                self._cur[k] = a + (b - a) * s
            for k in _MORPH_VEC_KEYS:
                self._cur[k] = self._morph_from[k] + (self._tgt[k] - self._morph_from[k]) * s

    # ------------------------------------------------------------------
    # GTK / GL lifecycle
    # ------------------------------------------------------------------

    def _on_tick(self, widget, frame_clock) -> bool:
        self.queue_render()
        return True

    def _on_realize(self, area) -> None:
        try:
            self.make_current()
            self._init_gl()
            self.gl_ready = True
            self._tick_id = self.add_tick_callback(self._on_tick)
            logger.info("Reactor renderer GL initialized")
        except Exception as e:
            logger.error("Reactor GL init failed: %s", e)
            self.gl_ready = False

    def _on_unrealize(self, area) -> None:
        self.gl_ready = False
        try:
            self.make_current()
            self._cleanup_gl()
        except Exception as e:
            logger.debug("Reactor GL cleanup failed: %s", e)

    # ------------------------------------------------------------------
    # GL setup helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compile(vs_src: str, fs_src: str) -> int:
        def _shader(stype, src):
            sh = GL.glCreateShader(stype)
            GL.glShaderSource(sh, src)
            GL.glCompileShader(sh)
            ok = GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS)
            if not ok:
                log = GL.glGetShaderInfoLog(sh)
                GL.glDeleteShader(sh)
                raise RuntimeError(f"shader compile failed: {log}")
            return sh

        prog = GL.glCreateProgram()
        GL.glAttachShader(prog, _shader(GL.GL_VERTEX_SHADER, vs_src))
        GL.glAttachShader(prog, _shader(GL.GL_FRAGMENT_SHADER, fs_src))
        GL.glLinkProgram(prog)
        if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
            log = GL.glGetProgramInfoLog(prog)
            GL.glDeleteProgram(prog)
            raise RuntimeError(f"program link failed: {log}")
        return prog

    @staticmethod
    def _locs(prog: int, names) -> dict[str, int]:
        out = {}
        for n in names:
            loc = GL.glGetUniformLocation(prog, n)
            if loc >= 0:
                out[n] = int(loc)
        return out

    def _init_gl(self) -> None:
        specs = {
            "sphere": (_SPHERE_VS, _SPHERE_FS),
            "ring": (_RING_VS, _RING_FS),
            "glow": (_GLOW_VS, _GLOW_FS),
            "particle": (_PARTICLE_VS, _PARTICLE_FS),
            "trail": (_TRAIL_VS, _TRAIL_FS),
            "bright": (_QUAD_VS, _BRIGHT_FS),
            "blur": (_QUAD_VS, _BLUR_FS),
            "final": (_QUAD_VS, _FINAL_FS),
        }
        for key, (vs, fs) in specs.items():
            self._programs[key] = self._compile(vs, fs)

        self._uniform_locs = {
            pid: self._locs(
                pid,
                (
                    "u_model", "u_view", "u_proj", "u_time", "u_bass", "u_mid",
                    "u_treb", "u_beat", "u_pulse", "u_cam_pos", "u_col_a",
                    "u_col_b", "u_col_c", "u_light_dir", "u_fog_color",
                    "u_fog_density", "u_spectrum", "u_dir", "u_scale",
                    "u_intensity", "u_scene", "u_prev", "u_res", "u_trail",
                    "u_waves", "u_wave_cols", "u_tex", "u_threshold",
                    "u_bloom", "u_bloom_intensity",
                ),
            )
            for pid in self._programs.values()
        }

        self._build_meshes()
        self._build_particles()

        # Spectrum texture: 256x1 R16F.
        self._spectrum_tex = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._spectrum_tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_R16F, self.SPECTRUM_BINS, 1, 0,
            GL.GL_RED, GL.GL_HALF_FLOAT, None,
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        self._spectrum_tex_ready = True

    def _make_vao(self, attribs: list[tuple[int, int, np.ndarray]]) -> int:
        """attribs: (location, components, float32 data)."""
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        for loc, ncomp, data in attribs:
            vbo = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(
                GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW
            )
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, ncomp, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        GL.glBindVertexArray(0)
        return vao

    def _build_meshes(self) -> None:
        # Fullscreen quad: pos + uv, two triangles.
        quad = np.array(
            [
                -1, -1, 0, 0,
                1, -1, 1, 0,
                1, 1, 1, 1,
                -1, -1, 0, 0,
                1, 1, 1, 1,
                -1, 1, 0, 1,
            ],
            dtype=np.float32,
        ).reshape(-1, 4)
        pos = quad[:, :2].copy()
        uv = quad[:, 2:].copy()
        self._quad_vao = self._make_vao(
            [(0, 2, pos), (1, 2, uv)]
        )

        # UV sphere for the core.
        stacks, slices = 42, 84
        verts, norms = [], []
        for i in range(stacks + 1):
            phi = math.pi * i / stacks
            for j in range(slices):
                theta = 2.0 * math.pi * j / slices
                x = math.sin(phi) * math.cos(theta)
                y = math.cos(phi)
                z = math.sin(phi) * math.sin(theta)
                verts.append((x, y, z))
                norms.append((x, y, z))
        idx = []
        for i in range(stacks):
            for j in range(slices):
                a = i * slices + j
                b = i * slices + (j + 1) % slices
                c = (i + 1) * slices + j
                d = (i + 1) * slices + (j + 1) % slices
                idx.extend((a, c, b, b, c, d))
        self._sphere_vao = self._make_indexed_vao(
            np.asarray(verts, dtype=np.float32),
            np.asarray(norms, dtype=np.float32),
            np.asarray(idx, dtype=np.uint32),
        )
        self._sphere_index_count = len(idx)

        # Torus for orbitals: (major radius 1, tube 0.16 baked into mesh via
        # model scale on Y? keep tube radius parametric).
        major, minor = 56, 20
        tube = 0.14
        verts, norms, uvs, idx = [], [], [], []
        for i in range(major):
            u = 2.0 * math.pi * i / major
            for j in range(minor):
                v = 2.0 * math.pi * j / minor
                cx, cy = math.cos(u), math.sin(u)
                # point on tube centre circle in XY plane
                px = cx + tube * math.cos(v) * cx
                py = cy + tube * math.cos(v) * cy
                pz = tube * math.sin(v)
                # approximate normal: radial from tube centre
                nx, ny, nz = math.cos(v) * cx, math.cos(v) * cy, math.sin(v)
                verts.append((px, py, pz))
                norms.append((nx, ny, nz))
                uvs.append((i / major, j / minor))
        for i in range(major):
            for j in range(minor):
                a = i * minor + j
                b = i * minor + (j + 1) % minor
                c = ((i + 1) % major) * minor + j
                d = ((i + 1) % major) * minor + (j + 1) % minor
                idx.extend((a, b, c, b, d, c))
        self._ring_vao = self._make_indexed_vao3(
            np.asarray(verts, dtype=np.float32),
            np.asarray(norms, dtype=np.float32),
            np.asarray(uvs, dtype=np.float32),
            np.asarray(idx, dtype=np.uint32),
        )
        self._ring_index_count = len(idx)

        # Glow billboard quad (XY, centred).
        g = 0.5
        glow = np.array(
            [-g, -g, 0, 0, g, -g, 1, 0, g, g, 1, 1, -g, -g, 0, 0, g, g, 1, 1, -g, g, 0, 1],
            dtype=np.float32,
        ).reshape(-1, 4)
        self._glow_vao = self._make_vao(
            [(0, 2, glow[:, :2].copy()), (1, 2, glow[:, 2:].copy())]
        )

    def _make_indexed_vao(
        self, pos: np.ndarray, norm: np.ndarray, idx: np.ndarray
    ) -> int:
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        for loc, ncomp, data in ((0, 3, pos), (1, 3, norm)):
            vbo = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, ncomp, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        ibo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ibo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)
        return vao

    def _make_indexed_vao3(
        self, pos, norm, uv, idx
    ) -> int:
        vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(vao)
        for loc, ncomp, data in ((0, 3, pos), (1, 3, norm), (2, 2, uv)):
            vbo = GL.glGenBuffers(1)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(loc)
            GL.glVertexAttribPointer(loc, ncomp, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        ibo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ibo)
        GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
        GL.glBindVertexArray(0)
        return vao

    def _build_particles(self) -> None:
        rng = self._wave_rng
        n = self.PARTICLE_COUNT
        seeds = np.empty((n, 4), dtype=np.float32)
        seeds[:, 0] = rng.random(n)          # radial spread
        seeds[:, 1] = rng.random(n)          # speed / size mix
        seeds[:, 2] = rng.random(n)          # phase
        seeds[:, 3] = 0.5 + rng.random(n) * 1.6  # point size
        self._particle_vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._particle_vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER, seeds.nbytes, seeds, GL.GL_STATIC_DRAW
        )
        self._particle_vao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self._particle_vao)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 4, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
        GL.glBindVertexArray(0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def _cleanup_gl(self) -> None:
        for pid in self._programs.values():
            try:
                GL.glDeleteProgram(pid)
            except Exception:
                pass
        self._programs.clear()
        self._uniform_locs.clear()
        for vao_name in (
            "_quad_vao", "_sphere_vao", "_ring_vao", "_glow_vao",
            "_particle_vao",
        ):
            obj = getattr(self, vao_name)
            try:
                GL.glDeleteVertexArrays(1, [obj])
            except Exception:
                pass
            setattr(self, vao_name, 0)
        try:
            GL.glDeleteBuffers(1, [self._particle_vbo])
        except Exception:
            pass
        self._particle_vbo = 0
        if self._spectrum_tex:
            try:
                GL.glDeleteTextures(1, [self._spectrum_tex])
            except Exception:
                pass
            self._spectrum_tex = 0
        for t in [self._scene, self._bloom_a, self._bloom_b, self._present, *self._accum]:
            if t is not None:
                t._delete()
        self._scene = self._bloom_a = self._bloom_b = self._present = None
        self._accum = []
        self._spectrum_tex_ready = False

    # ------------------------------------------------------------------
    # Uniform helpers
    # ------------------------------------------------------------------

    def _use(self, key: str) -> tuple[int, dict[str, int]]:
        pid = self._programs[key]
        GL.glUseProgram(pid)
        return pid, self._uniform_locs[pid]

    @staticmethod
    def _u1f(locs, name, val):
        loc = locs.get(name)
        if loc is not None:
            GL.glUniform1f(loc, float(val))

    @staticmethod
    def _u2f(locs, name, x, y):
        loc = locs.get(name)
        if loc is not None:
            GL.glUniform2f(loc, float(x), float(y))

    @staticmethod
    def _u3f(locs, name, rgb):
        loc = locs.get(name)
        if loc is not None:
            GL.glUniform3f(loc, float(rgb[0]), float(rgb[1]), float(rgb[2]))

    @staticmethod
    def _u1i(locs, name, val):
        loc = locs.get(name)
        if loc is not None:
            GL.glUniform1i(loc, int(val))

    @staticmethod
    def _umat(locs, name, mat):
        loc = locs.get(name)
        if loc is not None:
            GL.glUniformMatrix4fv(loc, 1, GL.GL_FALSE, _gl_mat(mat))

    # ------------------------------------------------------------------
    # Frame update
    # ------------------------------------------------------------------

    def _update_waves(self, dt: float) -> None:
        # Spawn on beat-phase rising edge.
        if self._beat_phase > 0.55 and self._beat_phase > self._last_beat_phase + 0.25:
            strength = min(1.0, 0.45 + self._bass * 0.8 + self._beat * 0.5)
            ang = float(self._wave_rng.random() * 2.0 * math.pi)
            rad = 0.12 + float(self._wave_rng.random()) * 0.30
            speed = 0.55 + float(self._wave_rng.random()) * 0.65
            life = 1.5
            hue_shift = float(self._wave_rng.random()) * 0.25 - 0.12
            col = self._cur["wave_col"]
            wave_col = tuple(
                min(1.0, max(0.0, c + hue_shift * (1.0 - c))) for c in col
            )
            self._waves.append(
                {
                    "x": 0.5 + math.cos(ang) * rad * 0.5,
                    "y": 0.5 + math.sin(ang) * rad * 0.5,
                    "r": 0.02,
                    "vr": speed,
                    "age": 0.0,
                    "life": life,
                    "alpha": 0.85 * strength,
                    "col": wave_col,
                }
            )
            if len(self._waves) > _MAX_WAVES:
                self._waves.pop(0)
        self._last_beat_phase = self._beat_phase

        for w in self._waves:
            w["age"] += dt
            w["r"] += w["vr"] * dt
        self._waves = [w for w in self._waves if w["age"] < w["life"] and w["r"] < 1.4]

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def _ensure_targets(self, w: int, h: int) -> None:
        need_scene = self._scene is None or self._scene.w != w or self._scene.h != h
        if need_scene:
            for t in [self._scene, self._bloom_a, self._bloom_b, self._present, *self._accum]:
                if t is not None:
                    t._delete()
            self._scene = _Target(w, h, with_depth=True)
            self._accum = [_Target(w, h), _Target(w, h)]
            self._accum_read = 0
            # Feedback buffers start undefined; clear once so the first
            # frames don't trail garbage (rgb and coverage alpha alike).
            prev_fbo = int(GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING))
            for t in self._accum:
                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.fbo)
                GL.glViewport(0, 0, t.w, t.h)
                GL.glClearColor(0.0, 0.0, 0.0, 0.0)
                GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, prev_fbo)
            self._present = _Target(w, h)
        hw, hh = max(2, w // 2), max(2, h // 2)
        if self._bloom_a is None or self._bloom_a.w != hw or self._bloom_a.h != hh:
            if self._bloom_a is not None:
                self._bloom_a._delete()
                self._bloom_b._delete()
            self._bloom_a = _Target(hw, hh)
            self._bloom_b = _Target(hw, hh)

    def _on_render(self, area: Gtk.GLArea, ctx) -> bool:
        self._render_pending = False
        if not self.gl_ready or not self._programs:
            return True
        try:
            w = max(2, area.get_width())
            h = max(2, area.get_height())
            if w < 8 or h < 8:
                return True
            now = time.monotonic()
            dt = min(0.1, max(0.001, now - self._prev_frame_ts))
            self._prev_frame_ts = now
            self._time += dt

            entry_fbo = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)
            self._advance_preset(dt)
            self._update_waves(dt)
            self._ensure_targets(w, h)
            self._upload_spectrum()

            default_fbo = entry_fbo
            for stage, fn in (
                ("scene", self._render_scene),
                ("trail", self._render_trail),
                ("bloom", self._render_bloom),
                ("final", lambda w, h: self._render_final(w, h, default_fbo)),
            ):
                try:
                    fn(w, h)
                except Exception as e:
                    logger.warning("Reactor %s pass failed: %s", stage, e)
                    break
        except Exception as e:
            logger.warning("Reactor render failed: %s", e)
        return True

    def _upload_spectrum(self) -> None:
        arr = self._spectrum_pending
        if arr is None or not self._spectrum_tex_ready:
            return
        self._spectrum_pending = None
        try:
            spec = np.zeros(self.SPECTRUM_BINS, dtype=np.float32)
            # Resample to exactly SPECTRUM_BINS.
            if arr.size != self.SPECTRUM_BINS:
                idx = (np.arange(self.SPECTRUM_BINS) * arr.size / self.SPECTRUM_BINS).astype(int)
                idx = np.clip(idx, 0, arr.size - 1)
                spec = arr[idx]
            else:
                spec = arr
            spec = np.clip(spec * 1.6, 0.0, 1.0).astype(np.float16)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._spectrum_tex)
            GL.glTexSubImage2D(
                GL.GL_TEXTURE_2D, 0, 0, 0, self.SPECTRUM_BINS, 1,
                GL.GL_RED, GL.GL_HALF_FLOAT, spec,
            )
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        except Exception as e:
            logger.debug("Spectrum upload failed: %s", e)

    # -- scene -----------------------------------------------------------

    def _render_scene(self, w: int, h: int) -> None:
        t = self._scene
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, t.fbo)
        GL.glViewport(0, 0, w, h)
        fog = self._cur["fog_color"]
        # Clear to the fog colour itself so fragment fog blends seamlessly
        # into the background (no horizon line).
        GL.glClearColor(float(fog[0]), float(fog[1]), float(fog[2]), 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LEQUAL)

        aspect = w / h
        proj = _perspective(math.radians(55.0), aspect, 0.1, 60.0)

        # Camera: slow orbit + beat-driven dolly.
        cur = self._cur
        self._cam_yaw += 0.016 * float(cur["cam_orbit"]) * (0.4 + self._mid * 0.8)
        dist = float(cur["cam_dist"]) * (1.0 - self._pulse * 0.16)
        cy = math.sin(self._time * 0.11) * 0.7 + self._mid * 0.4
        eye = np.array(
            [math.cos(self._cam_yaw) * dist, cy, math.sin(self._cam_yaw) * dist]
        )
        target = np.array([0.0, self._mid * 0.15, 0.0])
        view = _look_at(eye, target)
        cam_pos = eye

        col_a = cur["col_a"]
        col_b = cur["col_b"]
        col_c = cur["col_c"]
        light_dir = np.array([0.4, 0.8, 0.6])
        light_dir /= np.linalg.norm(light_dir)
        fog_col = cur["fog_color"]
        fog_d = float(cur["fog_density"])

        def common_3d(locs):
            self._umat(locs, "u_view", view)
            self._umat(locs, "u_proj", proj)
            self._u3f(locs, "u_cam_pos", cam_pos)
            self._u1f(locs, "u_time", self._time)
            self._u1f(locs, "u_bass", self._bass)
            self._u1f(locs, "u_mid", self._mid)
            self._u1f(locs, "u_treb", self._treb)
            self._u1f(locs, "u_beat", self._beat)
            self._u1f(locs, "u_pulse", self._pulse)
            self._u3f(locs, "u_col_a", col_a)
            self._u3f(locs, "u_col_b", col_b)
            self._u3f(locs, "u_col_c", col_c)
            self._u3f(locs, "u_fog_color", fog_col)
            self._u1f(locs, "u_fog_density", fog_d)

        # --- additive glow sprite behind everything ----------------------
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glDepthMask(GL.GL_FALSE)
        _pid, locs = self._use("glow")
        common_3d(locs)
        self._umat(locs, "u_view", view)
        self._umat(locs, "u_proj", proj)
        self._u1f(locs, "u_scale", 3.4 + self._bass * 0.8 + self._pulse * 0.5)
        self._u1f(locs, "u_intensity", 0.5 + self._mid * 0.5)
        self._u1f(locs, "u_beat", self._beat)
        GL.glBindVertexArray(self._glow_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        # --- core sphere (opaque-ish, writes depth) ----------------------
        GL.glDepthMask(GL.GL_TRUE)
        GL.glDisable(GL.GL_BLEND)
        _pid, locs = self._use("sphere")
        common_3d(locs)
        # Genome gain: bass→core coupling (1.0 in plain preset mode).
        self._u1f(locs, "u_bass", self._bass * float(cur["core_gain"]))
        self._umat(locs, "u_model", np.eye(4))
        self._u3f(locs, "u_light_dir", light_dir)
        GL.glBindVertexArray(self._sphere_vao)
        GL.glDrawElements(GL.GL_TRIANGLES, self._sphere_index_count, GL.GL_UNSIGNED_INT, None)

        # --- orbital rings (additive, depth-tested) ----------------------
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glDepthMask(GL.GL_FALSE)
        _pid, locs = self._use("ring")
        common_3d(locs)
        ring_gain = float(cur["ring_gain"])
        self._u1f(locs, "u_mid", self._mid * ring_gain)
        self._u1i(locs, "u_spectrum", 1)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._spectrum_tex)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        for i, (radius, tilt_x, tilt_y, direction) in enumerate(_RING_DEFS):
            drive = float(self._ring_drive[i])
            spin = (
                self._time
                * (0.35 + drive * 1.4)
                * float(cur["ring_speed"])
                * ring_gain
                * direction
            )
            precess = self._time * 0.11 * direction * float(cur["cam_orbit"])
            wobble = math.sin(self._time * 0.7 + i * 2.1) * 0.10 * (0.4 + self._mid)
            model = (
                _rot_y(precess)
                @ _rot_x(tilt_x + wobble)
                @ _rot_y(tilt_y)
                @ _rot_z(spin)
                @ _scale(radius)
            )
            self._umat(locs, "u_model", model)
            self._u1f(locs, "u_dir", direction)
            GL.glBindVertexArray(self._ring_vao)
            GL.glDrawElements(GL.GL_TRIANGLES, self._ring_index_count, GL.GL_UNSIGNED_INT, None)

        # --- GPU particles ------------------------------------------------
        _pid, locs = self._use("particle")
        self._umat(locs, "u_view", view)
        self._umat(locs, "u_proj", proj)
        self._u1f(locs, "u_time", self._time)
        self._u1f(
            locs, "u_treb",
            self._treb * float(cur["part_energy"]) * float(cur["part_gain"]),
        )
        self._u1f(locs, "u_mid", self._mid)
        self._u1f(locs, "u_beat", self._beat)
        self._u1f(locs, "u_pulse", self._pulse)
        self._u3f(locs, "u_col_a", col_a)
        self._u3f(locs, "u_col_b", col_b)
        self._u3f(locs, "u_col_c", col_c)
        GL.glBindVertexArray(self._particle_vao)
        GL.glDrawArrays(GL.GL_POINTS, 0, self.PARTICLE_COUNT)

        GL.glBindVertexArray(0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)

    # -- trail / composite -------------------------------------------------

    def _render_trail(self, w: int, h: int) -> None:
        read = self._accum[self._accum_read]
        write = self._accum[1 - self._accum_read]
        cur = self._cur
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, write.fbo)
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_DEPTH_TEST)
        _pid, locs = self._use("trail")
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._scene.tex)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, read.tex)
        self._u1i(locs, "u_scene", 0)
        self._u1i(locs, "u_prev", 1)
        self._u2f(locs, "u_res", w, h)
        self._u1f(locs, "u_time", self._time)
        self._u1f(locs, "u_trail", float(cur["trail"]))
        self._u1f(locs, "u_pulse", self._pulse)
        self._u1f(locs, "u_beat", self._beat)
        self._u3f(locs, "u_col_b", cur["col_b"])
        self._u3f(locs, "u_col_c", cur["col_c"])
        self._u3f(locs, "u_fog_color", cur["fog_color"])

        wave_pos = np.zeros((_MAX_WAVES, 4), dtype=np.float32)
        wave_cols = np.zeros((_MAX_WAVES, 3), dtype=np.float32)
        for i, wv in enumerate(self._waves[:_MAX_WAVES]):
            fade = 1.0 - wv["age"] / wv["life"]
            alpha = wv["alpha"] * fade * fade
            wave_pos[i] = (wv["x"], wv["y"], wv["r"], alpha)
            wave_cols[i] = wv["col"]
        loc = locs.get("u_waves")
        if loc is not None:
            GL.glUniform4fv(loc, _MAX_WAVES, wave_pos.reshape(-1))
        loc = locs.get("u_wave_cols")
        if loc is not None:
            GL.glUniform3fv(loc, _MAX_WAVES, wave_cols.reshape(-1))

        GL.glBindVertexArray(self._quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)
        self._accum_read = 1 - self._accum_read
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    # -- bloom --------------------------------------------------------------

    def _run_blur(self, src_tex: int, dst: _Target, dx: float, dy: float) -> None:
        _pid, locs = self._use("blur")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, dst.fbo)
        GL.glViewport(0, 0, dst.w, dst.h)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, src_tex)
        self._u1i(locs, "u_tex", 0)
        self._u2f(locs, "u_dir", dx / dst.w, dy / dst.h)
        GL.glBindVertexArray(self._quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)

    def _render_bloom(self, w: int, h: int) -> None:
        accum = self._accum[self._accum_read]
        # Bright-pass + downsample into bloom_a.
        _pid, locs = self._use("bright")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._bloom_a.fbo)
        GL.glViewport(0, 0, self._bloom_a.w, self._bloom_a.h)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, accum.tex)
        self._u1i(locs, "u_tex", 0)
        self._u1f(locs, "u_threshold", 0.55)
        GL.glBindVertexArray(self._quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)

        # Separable blur: H then V.
        self._run_blur(self._bloom_a.tex, self._bloom_b, 1.0, 0.0)
        self._run_blur(self._bloom_b.tex, self._bloom_a, 0.0, 1.0)

    # -- final ---------------------------------------------------------------

    def _render_final(self, w: int, h: int, default_fbo: int) -> None:
        # Composite into our own present target, then blit to the GTK
        # framebuffer — the same pattern effects._blit_to uses, since some
        # drivers reject direct draws into the GLArea's default FBO.
        accum = self._accum[self._accum_read]
        _pid, locs = self._use("final")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._present.fbo)
        GL.glViewport(0, 0, w, h)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, accum.tex)
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._bloom_a.tex)
        self._u1i(locs, "u_scene", 0)
        self._u1i(locs, "u_bloom", 1)
        self._u1f(locs, "u_bloom_intensity", float(self._cur["bloom"]))
        self._u1f(locs, "u_overlay", 1.0 if self._overlay else 0.0)
        GL.glBindVertexArray(self._quad_vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glBindVertexArray(0)

        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._present.fbo)
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, int(default_fbo))
        GL.glBlitFramebuffer(
            0, 0, w, h, 0, 0, w, h,
            GL.GL_COLOR_BUFFER_BIT, GL.GL_LINEAR,
        )
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(default_fbo))
        GL.glActiveTexture(GL.GL_TEXTURE0)


if Gtk is None:  # pragma: no cover
    ReactorRenderer = object  # type: ignore[assignment,misc]
