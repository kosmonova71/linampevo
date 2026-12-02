#!/usr/bin/env python3
"""3D Ecosystem Scene Renderer.

Renders the spatial ecosystem organisms as instanced billboards in a true
3D perspective scene, driven by the emergent camera population.  The scene
is rendered to its own FBO and composited over (or blended with) the main
evolved shader output by audio energy.

Design notes
------------
* Organisms are uploaded to a GPU SSBO (16 floats each):
    [pos.x, pos.y, pos.z, radius, vel.x, vel.y, vel.z,
     r, g, b, energy, complexity, alive, species, pad0, pad1]
* The emergent camera provides the view/projection matrices.  When no
  camera population is active, a default orbiting camera is used.
* Billboards are camera-facing quads in clip space, depth-tested against
  each other so nearer organisms occlude farther ones.

Future shader-graph integration
-------------------------------
The scene FBO texture (``Scene3DRenderer.tex``) can be fed as a custom
sampler into the shader-graph compiler.  A new node category
``"organism3d"`` could be added to ``evo_visualizer.shader_graph.NODE_LIBRARY`` that:
  1. Declares a ``uniform sampler2D u_scene3d;`` in the compiled fragment
     shader.
  2. Samples the 3D scene texture and blends it with the 2D graph output
     using the same energy-reactive blend factor used by
     ``Scene3DRenderer.blend_with_main``.
  3. Optionally applies per-organism post effects (glow, distortion,
     colour grading) driven by the organism's energy/complexity genes.

The integration point is ``EvoRenderer.on_render``: after
``Scene3DRenderer.render`` produces the scene texture, the texture ID
can be bound to a known texture unit and the shader-graph program can
sample it.  The shader-graph compiler would need a new node type
``"sample_scene3d"`` that emits the appropriate GLSL.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from OpenGL import GL

if TYPE_CHECKING:
    from evo_visualizer.config import EvoConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# GLSL shaders
# ---------------------------------------------------------------------------

# Vertex shader: instanced billboards.  Each instance reads one organism from
# the SSBO (16 floats) and expands into a camera-facing quad in clip space.
# The quad corners are provided via a per-vertex attribute (unit quad).
_BILLBOARD_VS = """#version 430 core

// Per-vertex: corner of the unit quad (-1..1)
layout(location = 0) in vec2 corner;

// Per-instance: SSBO index (gl_InstanceID is used directly, no attribute)
// 256 vec4 = 64 organisms * 4 vec4 (16 floats) per organism
layout(std430, binding = 0) buffer Organisms {
    vec4 org_data[256];
};

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_billboard_size;
uniform float u_time;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform vec3 u_cam_forward;
uniform int u_org_count;

out vec2 v_uv;
out vec4 v_color;
out float v_depth;
out float v_energy;
out float v_transparency;

void main() {
    int idx = gl_InstanceID;
    if (idx >= u_org_count) {
        // Degenerate: collapse to a point behind the camera
        gl_Position = vec4(0.0, 0.0, -10.0, 1.0);
        v_uv = vec2(0.0);
        v_color = vec4(0.0);
        v_depth = 1.0;
        v_energy = 0.0;
        v_transparency = 0.0;
        return;
    }

    // Unpack organism data (16 floats = 4 vec4)
    vec4 d0 = org_data[idx * 4 + 0];  // pos.xyz, radius
    vec4 d1 = org_data[idx * 4 + 1];  // vel.xyz, r
    vec4 d2 = org_data[idx * 4 + 2];  // g, b, energy, complexity
    vec4 d3 = org_data[idx * 4 + 3];  // alive, species, transparency, pad

    vec3 pos = d0.xyz;
    float radius = max(0.001, d0.w);
    vec3 color = vec3(d1.w, d2.x, d2.y);
    float energy = clamp(d2.z, 0.0, 1.0);
    float complexity = clamp(d2.w, 0.0, 1.0);
    float alive = step(0.5, d3.x);
    float transparency = clamp(d3.z, 0.0, 1.0);

    // World position -> view space
    vec4 view_pos = u_view * vec4(pos, 1.0);

    // Billboard offset in view space (camera-facing)
    float size = u_billboard_size * radius * (0.5 + 0.5 * energy);
    // Slight pulse with time and energy
    float pulse = 0.85 + 0.15 * sin(u_time * 2.0 + float(idx) * 0.7);
    size *= pulse;

    vec3 offset_view = (u_cam_right * corner.x + u_cam_up * corner.y) * size;
    view_pos.xyz += offset_view;

    // Project to clip space
    gl_Position = u_proj * view_pos;

    v_uv = corner * 0.5 + 0.5;
    v_color = vec4(color, alive);
    v_depth = -view_pos.z;  // positive depth in front of camera
    v_energy = energy * (0.5 + 0.5 * complexity);
    v_transparency = transparency * alive;
}
"""

_BILLBOARD_FS = """#version 430 core

in vec2 v_uv;
in vec4 v_color;
in float v_depth;
in float v_energy;
in float v_transparency;
out vec4 fragColor;

uniform float u_time;
uniform float u_max_depth;
uniform float u_fog_density;
uniform float u_glow;

void main() {
    vec2 c = v_uv * 2.0 - 1.0;
    float r2 = dot(c, c);
    if (r2 > 1.0) discard;

    // Soft radial falloff (gaussian-ish)
    float falloff = exp(-r2 * 3.0);
    falloff = smoothstep(0.0, 1.0, falloff);

    // Depth-based attenuation (farther = dimmer)
    float depth_norm = clamp(v_depth / max(0.001, u_max_depth), 0.0, 1.0);
    float depth_fade = 1.0 - depth_norm * 0.6;

    // Fog
    float fog = exp(-u_fog_density * depth_norm);

    // Energy glow
    float glow = u_glow * v_energy;

    vec3 col = v_color.rgb * (0.4 + 0.6 * v_energy);
    col += vec3(0.3, 0.5, 0.8) * glow * 0.3;

    // Transparency from coord6d (0=transparent, 1=opaque -> used directly as alpha)
    float alpha = v_color.a * v_transparency * falloff * depth_fade * fog;
    alpha = clamp(alpha, 0.0, 1.0);

    fragColor = vec4(col * (0.5 + 0.5 * v_energy), alpha);
}
"""

# ---------------------------------------------------------------------------
# Mesh layer shaders: organisms rendered as real 3D primitives instead of
# billboards.  Four shapes (sphere / torus / cube / octahedron) share one
# instanced draw path; the instance's species id selects the shape, so each
# species evolves its own silhouette.  Audio bands drive scale pulse,
# rotation speed and beat kicks.
# ---------------------------------------------------------------------------

_MESH_VS = """#version 430 core

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;

layout(std430, binding = 0) buffer Organisms {
    vec4 org_data[256];
};

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_time;
uniform float u_mesh_size;
uniform float u_bass;
uniform float u_beat_phase;
uniform float u_energy;
uniform int u_org_count;
uniform int u_shape;

out vec3 v_normal;
out vec3 v_color;
out vec3 v_view_pos;
out float v_energy;
out float v_depth;

void main() {
    int idx = gl_InstanceID;
    if (idx >= u_org_count) {
        gl_Position = vec4(0.0, 0.0, -10.0, 1.0);
        v_normal = vec3(0.0, 1.0, 0.0);
        v_color = vec3(0.0);
        v_view_pos = vec3(0.0);
        v_energy = 0.0;
        v_depth = 1.0;
        return;
    }

    vec4 d0 = org_data[idx * 4 + 0];
    vec4 d1 = org_data[idx * 4 + 1];
    vec4 d2 = org_data[idx * 4 + 2];
    vec4 d3 = org_data[idx * 4 + 3];

    int shape = int(d3.y + 0.5) % 4;
    if (shape != u_shape) {
        // Not this draw's shape: collapse off-screen
        gl_Position = vec4(0.0, 0.0, -10.0, 1.0);
        v_normal = vec3(0.0, 1.0, 0.0);
        v_color = vec3(0.0);
        v_view_pos = vec3(0.0);
        v_energy = 0.0;
        v_depth = 1.0;
        return;
    }

    float radius = max(0.001, d0.w);
    vec3 color = vec3(d1.w, d2.x, d2.y);
    float energy = clamp(d2.z, 0.0, 1.0);
    float complexity = clamp(d2.w, 0.0, 1.0);

    // Spin: complexity sets base speed, beat_phase adds a kick per hit
    float speed = 0.25 + complexity * 1.75;
    float ang = u_time * speed + u_beat_phase * 1.2;
    float cy = cos(ang), sy = sin(ang);
    float cx = cos(ang * 0.6), sx = sin(ang * 0.6);

    vec3 p = a_pos;
    p = vec3(p.x * cy + p.z * sy, p.y, -p.x * sy + p.z * cy);
    p = vec3(p.x, p.y * cx - p.z * sx, p.y * sx + p.z * cx);

    vec3 nrm = a_normal;
    nrm = vec3(nrm.x * cy + nrm.z * sy, nrm.y, -nrm.x * sy + nrm.z * cy);
    nrm = vec3(nrm.x, nrm.y * cx - nrm.z * sx, nrm.y * sx + nrm.z * cx);

    // Audio-reactive scale: bass swells, beat kicks punch, energy modulates
    float pulse = 1.0 + u_bass * 0.30 + u_beat_phase * u_energy * 0.45;
    float size = u_mesh_size * radius * pulse;
    vec3 world = d0.xyz + p * size;

    vec4 view_pos = u_view * vec4(world, 1.0);
    gl_Position = u_proj * view_pos;

    v_normal = mat3(u_view) * nrm;
    v_color = color;
    v_view_pos = view_pos.xyz;
    v_energy = energy * (0.5 + 0.5 * complexity);
    v_depth = -view_pos.z;
}
"""

_MESH_FS = """#version 430 core

in vec3 v_normal;
in vec3 v_color;
in vec3 v_view_pos;
in float v_energy;
in float v_depth;
out vec4 fragColor;

uniform float u_fog_density;
uniform float u_glow;
uniform float u_max_depth;

void main() {
    vec3 n = normalize(v_normal);
    vec3 l = normalize(vec3(0.4, 0.75, 0.55));
    vec3 v = normalize(-v_view_pos);

    float diff = max(dot(n, l), 0.0);
    vec3 h = normalize(l + v);
    float spec = pow(max(dot(n, h), 0.0), 48.0) * (0.25 + 0.55 * v_energy);
    float rim = pow(1.0 - abs(dot(n, v)), 3.0) * u_glow * (0.3 + 0.7 * v_energy);

    vec3 col = v_color * (0.22 + 0.78 * diff);
    col += vec3(1.0) * spec;
    col += vec3(0.45, 0.65, 1.0) * rim;

    float depth_norm = clamp(v_depth / max(0.001, u_max_depth), 0.0, 1.0);
    float fog = exp(-u_fog_density * depth_norm);

    fragColor = vec4(col * fog, 1.0);
}
"""

# Blend shader: composite the 3D scene over the main shader output.
# Samples both textures and mixes by a uniform blend factor.
_BLEND_VS = """#version 330 core
layout(location = 0) in vec2 position;
out vec2 v_uv;
void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    v_uv = position * 0.5 + 0.5;
}
"""

_BLEND_FS = """#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform sampler2D u_main_tex;
uniform sampler2D u_scene3d_tex;
uniform float u_blend;      // 0 = main only, 1 = scene3d only
uniform float u_energy;     // audio energy modulates blend
uniform float u_time;

void main() {
    vec4 main_col = texture(u_main_tex, v_uv);
    vec4 scene_col = texture(u_scene3d_tex, v_uv);

    // Energy-reactive blend: higher energy -> more 3D scene visible
    float effective_blend = clamp(u_blend * (0.5 + 0.5 * u_energy), 0.0, 1.0);

    // Additive-ish blend for the 3D scene (billboards glow)
    vec3 blended = mix(main_col.rgb, main_col.rgb + scene_col.rgb * effective_blend, effective_blend);
    blended = mix(blended, scene_col.rgb, effective_blend * 0.3);

    float alpha = max(main_col.a, scene_col.a * effective_blend);
    fragColor = vec4(blended, alpha);
}
"""


# ---------------------------------------------------------------------------
# Scene3DRenderer
# ---------------------------------------------------------------------------


class Scene3DRenderer:
    """Renders the spatial ecosystem as a 3D billboard scene.

    Owns its own FBO, SSBO, VAO, and GL programs.  The renderer calls
    :meth:`render` each frame after the ecosystem and camera populations
    have been stepped.  The output FBO texture can be blended with the main
    shader output via :meth:`blend_with_main`.
    """

    # Floats per organism in the SSBO (16 floats = 4 vec4)
    FLOATS_PER_ORG = 16
    MAX_ORGANISMS = 64

    def __init__(self, config: EvoConfig, logger_: logging.Logger | None = None):
        self.config = config
        self.log = logger_ or logger

        # GL resources (allocated lazily once GL context is current)
        self._fbo: int = 0
        self._tex: int = 0
        self._w: int = 0
        self._h: int = 0
        self._ssbo: int = 0
        self._vao: int = 0
        self._vbo: int = 0
        self._program: int = 0
        self._locs: dict[str, int] = {}
        self._blend_program: int = 0
        self._blend_locs: dict[str, int] = {}
        self._depth_tex: int = 0
        self._mesh_program: int = 0
        self._mesh_locs: dict[str, int] = {}
        self._meshes: dict[int, tuple[int, int, int]] = {}  # shape -> (vao, vbo, nverts)

        self._enabled = bool(getattr(config, "enable_3d_scene", True))
        self._billboard_size = float(getattr(config, "scene3d_billboard_size", 0.08))
        self._blend_factor = float(getattr(config, "scene3d_blend", 0.6))
        self._fog_density = float(getattr(config, "scene3d_fog", 0.3))
        self._glow = float(getattr(config, "scene3d_glow", 0.4))
        self._mesh_enabled = bool(getattr(config, "enable_scene3d_meshes", True))
        self._mesh_size = float(getattr(config, "scene3d_mesh_size", 0.10))

        self._compiled = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def fbo(self) -> int:
        return self._fbo

    @property
    def tex(self) -> int:
        return self._tex

    def ensure_size(self, w: int, h: int) -> None:
        """Allocate / resize the scene FBO and depth buffer."""
        w, h = max(1, int(w)), max(1, int(h))
        if self._w == w and self._h == h and self._fbo:
            return
        self._alloc_targets(w, h)

    def init_gl(self, compile_fn) -> None:
        """Compile shaders and create VAO/VBO/SSBO.

        ``compile_fn(vs_src, fs_src, cache_key) -> int`` is injected by the
        renderer so the scene uses the same shader disk cache.
        """
        if self._compiled:
            return
        try:
            self._program = int(
                compile_fn(_BILLBOARD_VS, _BILLBOARD_FS, "scene3d:billboard")
            )
            self._locs = self._get_uniform_locs(self._program, _BILLBOARD_VS, _BILLBOARD_FS)

            self._blend_program = int(
                compile_fn(_BLEND_VS, _BLEND_FS, "scene3d:blend")
            )
            self._blend_locs = self._get_uniform_locs(self._blend_program, _BLEND_VS, _BLEND_FS)

            # Fullscreen quad VAO for the blend pass
            self._vao, self._vbo = self._create_quad_vao()

            # SSBO for organism data
            nbytes = self.MAX_ORGANISMS * self.FLOATS_PER_ORG * 4
            self._ssbo = int(GL.glGenBuffers(1))
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._ssbo)
            GL.glBufferData(
                GL.GL_SHADER_STORAGE_BUFFER, nbytes, None, GL.GL_DYNAMIC_DRAW
            )
            GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)

            # Mesh layer: real geometry pass sharing the same SSBO/camera.
            # Failure here disables only the mesh pass, not the whole scene.
            if self._mesh_enabled:
                try:
                    self._mesh_program = int(
                        compile_fn(_MESH_VS, _MESH_FS, "scene3d:mesh")
                    )
                    self._mesh_locs = self._get_uniform_locs(
                        self._mesh_program, _MESH_VS, _MESH_FS
                    )
                    self._meshes = self._build_meshes()
                except Exception as exc:
                    self.log.warning("Scene3D mesh init failed: %s", exc)
                    self._mesh_program = 0
                    self._mesh_enabled = False
                    self._release_meshes()

            self._compiled = True
            self.log.info("Scene3D: shaders compiled, SSBO allocated")
        except Exception as exc:
            self.log.warning("Scene3D init failed: %s", exc)
            self._enabled = False
            self._cleanup_gl()

    def render(
        self,
        ecosystem: Any,
        camera: Any,
        w: int,
        h: int,
        *,
        t: float,
        bass: float,
        mid: float,
        treb: float,
        energy: float,
        beat: float = 0.0,
        beat_phase: float = 0.0,
    ) -> bool:
        """Render the 3D organism scene to this renderer's FBO.

        Returns True on success, False if rendering is unavailable.
        """
        if not self._enabled or not self._compiled or not self._program:
            return False
        if ecosystem is None:
            return False

        orgs = ecosystem.alive_organisms()
        if not orgs:
            # Clear to transparent black so blend is a no-op
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glViewport(0, 0, w, h)
            GL.glClearColor(0.0, 0.0, 0.0, 0.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            return True

        # Build camera matrices from the emergent camera
        view, proj, cam_right, cam_up, _cam_forward = self._build_camera(camera, w, h)

        # Upload organism data to SSBO
        org_count = self._upload_organisms(orgs, ecosystem)

        # Render billboards
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glViewport(0, 0, w, h)
        GL.glClearColor(0.0, 0.0, 0.0, 0.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)

        # Mesh pass first: opaque geometry writes colour + depth so the
        # additive billboards glow on top and occlude correctly.
        if self._mesh_enabled and self._mesh_program and self._meshes:
            self._render_meshes(
                view, proj, org_count, t=t, bass=bass, energy=energy,
                beat_phase=beat_phase,
            )

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)  # additive glow

        GL.glUseProgram(self._program)
        GL.glUniformMatrix4fv(self._locs.get("u_view", -1), 1, GL.GL_FALSE, view)
        GL.glUniformMatrix4fv(self._locs.get("u_proj", -1), 1, GL.GL_FALSE, proj)
        GL.glUniform3fv(self._locs.get("u_cam_right", -1), 1, cam_right)
        GL.glUniform3fv(self._locs.get("u_cam_up", -1), 1, cam_up)
        GL.glUniform1f(self._locs.get("u_billboard_size", -1), self._billboard_size)
        GL.glUniform1f(self._locs.get("u_time", -1), t)
        GL.glUniform1i(self._locs.get("u_org_count", -1), org_count)

        # Bind SSBO
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._ssbo)

        # Bind the unit quad VAO (4 verts, 2 triangles = 6 indices via glDrawArrays)
        # We use a simple unit quad with 4 corners; gl_InstanceID drives organism index
        GL.glBindVertexArray(self._vao)

        # Draw instanced billboards: 6 vertices per instance (2 triangles), N instances
        GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, 6, org_count)

        GL.glBindVertexArray(0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, 0)
        GL.glDisable(GL.GL_BLEND)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(0)

        return True

    def blend_with_main(
        self,
        main_tex: int,
        dst_fbo: int,
        w: int,
        h: int,
        *,
        energy: float,
        blend: float | None = None,
    ) -> bool:
        """Composite the 3D scene over the main shader output.

        ``main_tex`` is the texture containing the main evolved shader output
        (e.g. the feedback buffer or effects scene).  The result is drawn to
        ``dst_fbo``.
        """
        if not self._enabled or not self._compiled or not self._blend_program:
            return False
        if not self._tex or not main_tex:
            return False

        b = self._blend_factor if blend is None else float(blend)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(dst_fbo))
        GL.glViewport(0, 0, w, h)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(self._blend_program)
        GL.glBindVertexArray(self._vao)

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(main_tex))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(self._tex))

        locs = self._blend_locs
        GL.glUniform1i(locs.get("u_main_tex", -1), 0)
        GL.glUniform1i(locs.get("u_scene3d_tex", -1), 1)
        GL.glUniform1f(locs.get("u_blend", -1), b)
        GL.glUniform1f(locs.get("u_energy", -1), max(0.0, min(1.0, energy)))
        GL.glUniform1f(locs.get("u_time", -1), 0.0)

        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glUseProgram(0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(dst_fbo))
        return True

    def render_overlay(
        self,
        dst_fbo: int,
        w: int,
        h: int,
        *,
        energy: float,
        blend: float | None = None,
    ) -> bool:
        """Draw the 3D scene as an additive overlay on the current framebuffer.

        This is used when the main shader output is already on screen (no
        effects FBO to blend with).  The scene texture is drawn with
        additive blending so organisms glow over the visuals.
        """
        if not self._enabled or not self._compiled or not self._tex:
            return False

        b = self._blend_factor if blend is None else float(blend)
        # Energy-reactive: higher energy -> more visible
        alpha = b * (0.4 + 0.6 * max(0.0, min(1.0, energy)))

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(dst_fbo))
        GL.glViewport(0, 0, w, h)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE)
        GL.glUseProgram(self._blend_program)
        GL.glBindVertexArray(self._vao)

        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(self._tex))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, int(self._tex))

        locs = self._blend_locs
        GL.glUniform1i(locs.get("u_main_tex", -1), 0)
        GL.glUniform1i(locs.get("u_scene3d_tex", -1), 1)
        GL.glUniform1f(locs.get("u_blend", -1), alpha)
        GL.glUniform1f(locs.get("u_energy", -1), max(0.0, min(1.0, energy)))
        GL.glUniform1f(locs.get("u_time", -1), 0.0)

        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

        GL.glBindVertexArray(0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, int(dst_fbo))
        return True

    def cleanup(self) -> None:
        """Release all GL resources."""
        self._cleanup_gl()
        self._compiled = False
        self._enabled = False

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _alloc_targets(self, w: int, h: int) -> None:
        """Allocate the scene color FBO and depth texture."""
        self._release_targets()

        # Color target
        self._fbo = int(GL.glGenFramebuffers(1))
        self._tex = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0,
            GL.GL_RGBA, GL.GL_HALF_FLOAT, None,
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

        # Depth target (attached to _fbo below; no separate FBO needed)
        self._depth_tex = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._depth_tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, w, h, 0,
            GL.GL_DEPTH_COMPONENT, GL.GL_UNSIGNED_INT, None,
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

        # Attach both to the FBO
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._tex, 0
        )
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._depth_tex, 0
        )
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            self.log.warning("Scene3D FBO incomplete: %s", hex(status))
            self._release_targets()
            return

        self._w, self._h = w, h
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

    def _release_targets(self) -> None:
        for attr in ("_fbo", "_tex", "_depth_tex"):
            val = getattr(self, attr, 0)
            if val:
                try:
                    if attr == "_fbo":
                        GL.glDeleteFramebuffers(1, [int(val)])
                    else:
                        GL.glDeleteTextures(1, [int(val)])
                except Exception:
                    pass
                setattr(self, attr, 0)
        self._w = self._h = 0

    def _cleanup_gl(self) -> None:
        self._release_meshes()
        self._release_targets()
        if self._ssbo:
            try:
                GL.glDeleteBuffers(1, [self._ssbo])
            except Exception:
                pass
            self._ssbo = 0
        if self._vao:
            try:
                GL.glDeleteVertexArrays(1, [self._vao])
            except Exception:
                pass
            self._vao = 0
        if self._vbo:
            try:
                GL.glDeleteBuffers(1, [self._vbo])
            except Exception:
                pass
            self._vbo = 0
        for prog in (self._program, self._blend_program):
            if prog:
                try:
                    GL.glDeleteProgram(int(prog))
                except Exception:
                    pass
        self._program = 0
        self._blend_program = 0
        self._locs.clear()
        self._blend_locs.clear()

    def _create_quad_vao(self) -> tuple[int, int]:
        """Create a VAO with a unit quad (4 corners) for instanced billboards.

        The quad has 4 vertices, each with a 2D corner coordinate (-1..1).
        We draw 6 vertices per instance using glDrawArraysInstanced with
        GL_TRIANGLES, so we need 6 corner positions.  Actually, for
        billboards we want each instance to expand into a quad, so we use
        6 vertices per instance where corner is one of the 4 corners.
        """
        # 6 vertices forming 2 triangles covering the unit quad
        # corners: (-1,-1), (1,-1), (1,1), (-1,-1), (1,1), (-1,1)
        corners = np.array(
            [
                -1.0, -1.0,
                1.0, -1.0,
                1.0, 1.0,
                -1.0, -1.0,
                1.0, 1.0,
                -1.0, 1.0,
            ],
            dtype=np.float32,
        )
        vao = int(GL.glGenVertexArrays(1))
        vbo = int(GL.glGenBuffers(1))
        GL.glBindVertexArray(vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(
            GL.GL_ARRAY_BUFFER, corners.nbytes, corners, GL.GL_STATIC_DRAW
        )
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 8, GL.ctypes.c_void_p(0))
        # Per-instance data comes from the SSBO via gl_InstanceID, no divisor needed
        GL.glBindVertexArray(0)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        return vao, vbo

    def _release_meshes(self) -> None:
        """Delete mesh VAOs/VBOs."""
        for vao, vbo, _nv in self._meshes.values():
            try:
                GL.glDeleteVertexArrays(1, [vao])
            except Exception:
                pass
            try:
                GL.glDeleteBuffers(1, [vbo])
            except Exception:
                pass
        self._meshes.clear()
        if self._mesh_program:
            try:
                GL.glDeleteProgram(int(self._mesh_program))
            except Exception:
                pass
            self._mesh_program = 0
        self._mesh_locs.clear()

    def _render_meshes(
        self,
        view: np.ndarray,
        proj: np.ndarray,
        org_count: int,
        *,
        t: float,
        bass: float,
        energy: float,
        beat_phase: float,
    ) -> None:
        """Draw organisms as instanced primitives (one pass per shape)."""
        GL.glDisable(GL.GL_BLEND)
        GL.glUseProgram(self._mesh_program)
        locs = self._mesh_locs
        GL.glUniformMatrix4fv(locs.get("u_view", -1), 1, GL.GL_FALSE, view)
        GL.glUniformMatrix4fv(locs.get("u_proj", -1), 1, GL.GL_FALSE, proj)
        GL.glUniform1f(locs.get("u_time", -1), t)
        GL.glUniform1f(locs.get("u_mesh_size", -1), self._mesh_size)
        GL.glUniform1f(locs.get("u_bass", -1), max(0.0, min(1.5, bass)))
        GL.glUniform1f(locs.get("u_energy", -1), max(0.0, min(1.5, energy)))
        GL.glUniform1f(locs.get("u_beat_phase", -1), max(0.0, min(1.5, beat_phase)))
        GL.glUniform1i(locs.get("u_org_count", -1), org_count)
        GL.glUniform1f(locs.get("u_fog_density", -1), self._fog_density)
        GL.glUniform1f(locs.get("u_glow", -1), self._glow)
        GL.glUniform1f(locs.get("u_max_depth", -1), 20.0)

        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, self._ssbo)

        for shape_idx, (vao, _vbo, nverts) in self._meshes.items():
            GL.glUniform1i(locs.get("u_shape", -1), shape_idx)
            GL.glBindVertexArray(vao)
            GL.glDrawArraysInstanced(GL.GL_TRIANGLES, 0, nverts, org_count)

        GL.glBindVertexArray(0)
        GL.glBindBufferBase(GL.GL_SHADER_STORAGE_BUFFER, 0, 0)
        GL.glUseProgram(0)

    # Shape ids consumed by the mesh vertex shader (species % 4)
    _MESH_SHAPES = ("sphere", "torus", "cube", "octahedron")

    def _build_meshes(self) -> dict[int, tuple[int, int, int]]:
        """Build VAO/VBO pairs for the four primitive shapes.

        Returns ``{shape_id: (vao, vbo, vertex_count)}`` where each VBO holds
        interleaved ``[pos.xyz, normal.xyz]`` float32 triples.
        """
        meshes: dict[int, tuple[int, int, int]] = {}
        gens = (
            self._gen_sphere,
            self._gen_torus,
            self._gen_cube,
            self._gen_octahedron,
        )
        for shape_id, gen in enumerate(gens):
            try:
                data = gen()
                if data.size == 0:
                    continue
                vao = int(GL.glGenVertexArrays(1))
                vbo = int(GL.glGenBuffers(1))
                GL.glBindVertexArray(vao)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
                GL.glBufferData(
                    GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW
                )
                stride = 6 * 4
                GL.glEnableVertexAttribArray(0)
                GL.glVertexAttribPointer(
                    0, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(0)
                )
                GL.glEnableVertexAttribArray(1)
                GL.glVertexAttribPointer(
                    1, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(12)
                )
                GL.glBindVertexArray(0)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                meshes[shape_id] = (vao, vbo, int(data.shape[0]))
            except Exception as exc:
                self.log.warning("Scene3D mesh %s build failed: %s", shape_id, exc)
        self.log.info(
            "Scene3D meshes: %s", ", ".join(self._MESH_SHAPES[i] for i in meshes)
        )
        return meshes

    @staticmethod
    def _pack_triangles(positions: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """Interleave positions and normals into (N, 6) float32."""
        return np.concatenate([positions, normals], axis=1).astype(np.float32)

    @staticmethod
    def _gen_sphere(stacks: int = 10, slices: int = 20) -> np.ndarray:
        """UV sphere, radius 1, smooth normals."""
        pos_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        for i in range(stacks):
            t0 = math.pi * i / stacks
            t1 = math.pi * (i + 1) / stacks
            for j in range(slices):
                p0 = 2.0 * math.pi * j / slices
                p1 = 2.0 * math.pi * (j + 1) / slices
                quad = []
                for t, p in ((t0, p0), (t1, p0), (t1, p1), (t0, p1)):
                    x = math.sin(t) * math.cos(p)
                    y = math.cos(t)
                    z = math.sin(t) * math.sin(p)
                    quad.append((x, y, z))
                for a, b, c in ((0, 1, 2), (0, 2, 3)):
                    tri = [quad[a], quad[b], quad[c]]
                    pos_list.extend(np.array(tri, dtype=np.float32))
                    nrm_list.extend(
                        np.array(tri, dtype=np.float32)
                    )  # sphere centred at origin: normal == position
        pos = np.array(pos_list, dtype=np.float32)
        nrm = np.array(nrm_list, dtype=np.float32)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        return Scene3DRenderer._pack_triangles(pos, nrm)

    @staticmethod
    def _gen_torus(major: int = 16, minor: int = 8, r_tube: float = 0.42) -> np.ndarray:
        """Torus in the XZ plane, major radius 1, smooth normals."""
        pos_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        for i in range(major):
            u0 = 2.0 * math.pi * i / major
            u1 = 2.0 * math.pi * (i + 1) / major
            for j in range(minor):
                v0 = 2.0 * math.pi * j / minor
                v1 = 2.0 * math.pi * (j + 1) / minor

                def pt(u, v):
                    cu, su = math.cos(u), math.sin(u)
                    cv, sv = math.cos(v), math.sin(v)
                    x = (1.0 + r_tube * cv) * cu
                    y = r_tube * sv
                    z = (1.0 + r_tube * cv) * su
                    # normal points from tube centre to surface
                    nx, ny, nz = cv * cu, sv, cv * su
                    return (x, y, z), (nx, ny, nz)

                corners = [pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)]
                for a, b, c in ((0, 1, 2), (0, 2, 3)):
                    pos_list.extend(np.array([corners[a][0], corners[b][0], corners[c][0]], dtype=np.float32))
                    nrm_list.extend(np.array([corners[a][1], corners[b][1], corners[c][1]], dtype=np.float32))
        pos = np.array(pos_list, dtype=np.float32)
        nrm = np.array(nrm_list, dtype=np.float32)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
        return Scene3DRenderer._pack_triangles(pos, nrm)

    @staticmethod
    def _gen_cube() -> np.ndarray:
        """Axis-aligned cube, flat face normals."""
        faces = [
            ((1, 0, 0), [(1, -1, -1), (1, 1, -1), (1, 1, 1), (1, -1, 1)]),
            ((-1, 0, 0), [(-1, -1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, -1)]),
            ((0, 1, 0), [(-1, 1, -1), (-1, 1, 1), (1, 1, 1), (1, 1, -1)]),
            ((0, -1, 0), [(-1, -1, 1), (-1, -1, -1), (1, -1, -1), (1, -1, 1)]),
            ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]),
            ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)]),
        ]
        pos_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        for normal, verts in faces:
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                tri = [verts[a], verts[b], verts[c]]
                pos_list.extend(np.array(tri, dtype=np.float32) * 0.9)
                nrm_list.extend(
                    np.tile(np.array(normal, dtype=np.float32), (3, 1))
                )
        return Scene3DRenderer._pack_triangles(
            np.array(pos_list, dtype=np.float32), np.array(nrm_list, dtype=np.float32)
        )

    @staticmethod
    def _gen_octahedron() -> np.ndarray:
        """Octahedron, flat face normals."""
        v = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
        tris = [
            (0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4),
            (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5),
        ]
        pos_list: list[np.ndarray] = []
        nrm_list: list[np.ndarray] = []
        for a, b, c in tris:
            pa, pb, pc = (
                np.array(v[a], dtype=np.float32),
                np.array(v[b], dtype=np.float32),
                np.array(v[c], dtype=np.float32),
            )
            n = np.cross(pb - pa, pc - pa)
            n /= np.linalg.norm(n) + 1e-9
            tri = np.array([pa, pb, pc], dtype=np.float32) * 0.9
            pos_list.extend(tri)
            nrm_list.extend(np.tile(n, (3, 1)))
        return Scene3DRenderer._pack_triangles(
            np.array(pos_list, dtype=np.float32), np.array(nrm_list, dtype=np.float32)
        )

    def _upload_organisms(self, orgs: list, ecosystem: Any) -> int:
        """Pack organism data into the SSBO and upload.

        Uses each organism's ``coord6d`` (6D trait vector) for colour,
        intensity and transparency when available, falling back to
        species colour and energy otherwise.

        Returns the number of organisms uploaded.
        """
        n = min(len(orgs), self.MAX_ORGANISMS)
        if n == 0:
            return 0

        max_energy = getattr(ecosystem, "max_energy", 3.0) or 3.0

        # Build flat float array: n * 16 floats
        data = np.zeros(n * self.FLOATS_PER_ORG, dtype=np.float32)

        for i, org in enumerate(orgs[:n]):
            base = i * self.FLOATS_PER_ORG
            pos = getattr(org, "pos", [0.5, 0.5, 0.5])
            vel = getattr(org, "vel", [0.0, 0.0, 0.0])
            radius = getattr(org, "radius", 0.08)
            energy = getattr(org, "energy", 0.5)
            alive = 1.0 if getattr(org, "alive", True) else 0.0
            species = getattr(org, "species", 0)
            complexity = getattr(org, "complexity_level", 0)
            coord6d = getattr(org, "coord6d", None)

            # Colour: prefer coord6d.to_rgb() (hue+intensity -> RGB);
            # fall back to species colour.
            if coord6d is not None:
                try:
                    r6, g6, b6 = coord6d.to_rgb()
                    color = (float(r6), float(g6), float(b6))
                except Exception:
                    color = self._species_color(org, ecosystem)
            else:
                color = self._species_color(org, ecosystem)

            # Intensity / energy: coord6d.intensity overrides raw energy
            # when present (it already encodes brightness).
            if coord6d is not None:
                en = max(0.0, min(1.0, float(coord6d.intensity)))
            else:
                en = max(0.0, min(1.0, energy / max_energy))

            # Transparency: coord6d.transparency (0..1) -> alpha.
            # Stored in SSBO field 14 (d3.z) for the shader to read.
            transparency = (
                max(0.0, min(1.0, float(coord6d.transparency)))
                if coord6d is not None
                else 1.0
            )

            cx = max(0.0, min(1.0, complexity / 5.0)) if complexity else 0.0

            # Layout: 16 floats per organism
            # [pos.x, pos.y, pos.z, radius,
            #  vel.x, vel.y, vel.z, r,
            #  g, b, intensity, complexity,
            #  alive, species, transparency, pad]
            # Ecosystem coords are normalised [0,1]; the camera orbits a
            # [-1,1] world cube, so positions/radii are scaled to match.
            data[base + 0] = (float(pos[0]) - 0.5) * 2.0 if len(pos) > 0 else 0.0
            data[base + 1] = (float(pos[1]) - 0.5) * 2.0 if len(pos) > 1 else 0.0
            data[base + 2] = (float(pos[2]) - 0.5) * 2.0 if len(pos) > 2 else 0.0
            data[base + 3] = float(radius) * 2.0
            data[base + 4] = (float(vel[0]) * 2.0) if len(vel) > 0 else 0.0
            data[base + 5] = (float(vel[1]) * 2.0) if len(vel) > 1 else 0.0
            data[base + 6] = (float(vel[2]) * 2.0) if len(vel) > 2 else 0.0
            data[base + 7] = float(color[0]) if len(color) > 0 else 1.0
            data[base + 8] = float(color[1]) if len(color) > 1 else 1.0
            data[base + 9] = float(color[2]) if len(color) > 2 else 1.0
            data[base + 10] = en
            data[base + 11] = cx
            data[base + 12] = alive
            data[base + 13] = float(species)
            data[base + 14] = transparency
            data[base + 15] = 0.0

        # Upload to SSBO
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, self._ssbo)
        GL.glBufferSubData(
            GL.GL_SHADER_STORAGE_BUFFER,
            0,
            data.nbytes,
            data,
        )
        GL.glBindBuffer(GL.GL_SHADER_STORAGE_BUFFER, 0)
        return n

    @staticmethod
    def _species_color(org: Any, ecosystem: Any) -> tuple[float, float, float]:
        """Return the species colour for an organism, or white fallback."""
        species = getattr(org, "species", 0)
        species_dict = getattr(ecosystem, "species", {})
        if species in species_dict:
            return species_dict[species].color
        return (1.0, 1.0, 1.0)

    def _build_camera(
        self, camera: Any, w: int, h: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Build view and projection matrices from the emergent camera.

        Returns (view, proj, cam_right, cam_up, cam_forward) as numpy arrays.
        """
        # Camera position: use the camera organism's pos or a default orbit
        if camera is not None:
            pos = getattr(camera, "pos", [0.5, 0.5, 0.0])
            orbit = getattr(camera, "orbit", 1.0)
            zoom = getattr(camera, "zoom", 1.0)
            fov = getattr(camera, "fov", 1.5)
            roll = getattr(camera, "roll", 0.0)
        else:
            pos = [0.5, 0.5, 0.0]
            orbit = 1.0
            zoom = 1.0
            fov = 1.5
            roll = 0.0

        # Map normalised ecosystem coords [0,1] to world coords [-1,1]
        # The ecosystem lives in a unit cube centred at origin
        cam_x = (pos[0] - 0.5) * 2.0 if len(pos) > 0 else 0.0
        cam_y = (pos[1] - 0.5) * 2.0 if len(pos) > 1 else 0.0
        cam_z = (pos[2] - 0.5) * 2.0 if len(pos) > 2 else 0.0

        # Camera orbits around the origin (ecosystem centre)
        angle = orbit * 2.0 * math.pi
        radius = 2.5 - zoom * 1.5  # zoom 0..1 -> radius 2.5..1.0
        radius = max(0.5, radius)

        # Camera position on a sphere around the origin
        eye = np.array(
            [
                cam_x + math.cos(angle) * radius,
                cam_y + math.sin(angle) * radius * 0.6,
                cam_z + 1.5 + math.sin(angle * 0.7) * 0.5,
            ],
            dtype=np.float32,
        )

        # Look at the centre of the ecosystem (slightly offset by camera pos)
        target = np.array([cam_x * 0.3, cam_y * 0.3, 0.0], dtype=np.float32)

        # Up vector (with roll applied)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        # Build view matrix (lookAt)
        forward = target - eye
        forward_len = np.linalg.norm(forward)
        if forward_len < 1e-6:
            forward = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            forward = forward / forward_len

        # Roll: rotate up vector around forward axis
        if abs(roll) > 1e-4:
            # Rodrigues rotation of up around forward
            up = world_up - np.dot(world_up, forward) * forward
            up_len = np.linalg.norm(up)
            if up_len > 1e-6:
                up = up / up_len
                # Rotate up by roll around forward
                cos_r = math.cos(roll)
                sin_r = math.sin(roll)
                up = up * cos_r + np.cross(forward, up) * sin_r
            else:
                up = world_up
        else:
            up = world_up - np.dot(world_up, forward) * forward
            up_len = np.linalg.norm(up)
            up = up / up_len if up_len > 1e-6 else np.array([0.0, 1.0, 0.0], dtype=np.float32)

        right = np.cross(forward, up)
        right = right / (np.linalg.norm(right) + 1e-8)
        up = np.cross(right, forward)
        up = up / (np.linalg.norm(up) + 1e-8)

        # View matrix (camera at eye, looking at target)
        view = np.eye(4, dtype=np.float32)
        view[0, :3] = right
        view[1, :3] = up
        view[2, :3] = -forward  # OpenGL looks down -Z
        view[0, 3] = -np.dot(right, eye)
        view[1, 3] = -np.dot(up, eye)
        view[2, 3] = np.dot(forward, eye)

        # Projection matrix (perspective)
        aspect = w / max(1, h)
        fov_rad = max(0.1, min(3.0, fov)) * math.pi / 3.0  # scale fov
        near = 0.1
        far = 20.0
        f = 1.0 / math.tan(fov_rad * 0.5)

        proj = np.zeros((4, 4), dtype=np.float32)
        proj[0, 0] = f / aspect
        proj[1, 1] = f
        proj[2, 2] = (far + near) / (near - far)
        proj[2, 3] = (2.0 * far * near) / (near - far)
        proj[3, 2] = -1.0

        return (
            view.T.flatten(),  # column-major for glUniformMatrix4fv
            proj.T.flatten(),
            right.astype(np.float32),
            up.astype(np.float32),
            forward.astype(np.float32),
        )

    @staticmethod
    def _get_uniform_locs(program: int, vs_src: str, fs_src: str) -> dict[str, int]:
        """Extract uniform locations by parsing the shader sources."""
        import re

        locs: dict[str, int] = {}
        for src in (vs_src, fs_src):
            for m in re.finditer(
                r"uniform\s+(?:\w+\s+)*?(\w+)\s+(\w+)\s*;", src
            ):
                name = m.group(2)
                if name not in locs:
                    loc = GL.glGetUniformLocation(program, name)
                    if loc >= 0:
                        locs[name] = int(loc)
        return locs
