#!/usr/bin/env python3
"""GL state snapshot/restore helpers.

Extracted from :class:`evo_visualizer.renderer.EvoRenderer` so the offscreen
fitness-scoring passes can save and restore GL state without depending on the
renderer class.  Uses explicit attribute queries (never ``glPushAttrib``) so
the behaviour is identical on a core-profile GL 3.3 context.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from OpenGL import GL

logger = logging.getLogger(__name__)


def _gl_get_int(enum: int) -> int | list[int] | None:
    """Safely get an integer GL state value.

    Returns a scalar ``int`` for single-value queries (e.g.
    ``GL_DEPTH_FUNC``) and a ``list[int]`` for multi-value queries
    (e.g. ``GL_VIEWPORT`` which yields four values).  Returns ``None``
    on any GL or conversion error so callers can degrade gracefully.

    PyOpenGL's ``glGetIntegerv`` frequently returns a one-element numpy
    array even for scalar queries, so we unwrap those here.
    """
    try:
        value = GL.glGetIntegerv(enum)
    except (GL.error.GLError, TypeError, ValueError):
        return None
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            # 0-d array, e.g. array(5)
            return int(value.item())
        flat = value.ravel()
        if flat.size == 0:
            return None
        if flat.size == 1:
            # 1-element array, e.g. array([5]) — unwrap to scalar
            return int(flat[0])
        # multi-element array, e.g. array([0, 0, 800, 600])
        try:
            return [int(v) for v in flat.tolist()]
        except (TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)):
        try:
            ints = [int(v) for v in value]
            return ints[0] if len(ints) == 1 else ints
        except (TypeError, ValueError):
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _gl_get_bools(enum: int) -> list[bool] | None:
    """Safely get a boolean GL state value."""
    try:
        value = GL.glGetBooleanv(enum)
    except (GL.error.GLError, TypeError, ValueError):
        return None
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        if flat.size == 0:
            return None
        return [bool(v) for v in flat.tolist()]
    if isinstance(value, (list, tuple)):
        return [bool(v) for v in value]
    return [bool(value)]


def _gl_get_flag(enum: int) -> bool | None:
    """Safely check if a GL capability is enabled."""
    try:
        return bool(GL.glIsEnabled(enum))
    except (GL.error.GLError, TypeError, ValueError):
        return None


def snapshot_gl_state() -> dict[str, Any]:
    """Capture every GL state item an offscreen scoring pass mutates.

    Restore with :func:`restore_gl_state`.
    """
    state: dict[str, Any] = {}

    for key, enum in (
        ("framebuffer", GL.GL_FRAMEBUFFER_BINDING),
        ("draw_fbo", GL.GL_DRAW_FRAMEBUFFER_BINDING),
        ("read_fbo", GL.GL_READ_FRAMEBUFFER_BINDING),
        ("viewport", GL.GL_VIEWPORT),
        ("scissor_box", GL.GL_SCISSOR_BOX),
        ("depth_func", GL.GL_DEPTH_FUNC),
        ("blend_src_rgb", GL.GL_BLEND_SRC_RGB),
        ("blend_dst_rgb", GL.GL_BLEND_DST_RGB),
        ("blend_src_alpha", GL.GL_BLEND_SRC_ALPHA),
        ("blend_dst_alpha", GL.GL_BLEND_DST_ALPHA),
        ("blend_equation_rgb", GL.GL_BLEND_EQUATION_RGB),
        ("blend_equation_alpha", GL.GL_BLEND_EQUATION_ALPHA),
        ("program", GL.GL_CURRENT_PROGRAM),
        ("vao", GL.GL_VERTEX_ARRAY_BINDING),
        ("array_buffer", GL.GL_ARRAY_BUFFER_BINDING),
        ("element_array_buffer", GL.GL_ELEMENT_ARRAY_BUFFER_BINDING),
        ("pixel_pack_buffer", GL.GL_PIXEL_PACK_BUFFER_BINDING),
        ("pixel_unpack_buffer", GL.GL_PIXEL_UNPACK_BUFFER_BINDING),
        ("read_buffer", GL.GL_READ_BUFFER),
        ("draw_buffer", GL.GL_DRAW_BUFFER),
    ):
        state[key] = _gl_get_int(enum)
    state["color_writemask"] = _gl_get_bools(GL.GL_COLOR_WRITEMASK)
    for key, enum in (
        ("scissor_test", GL.GL_SCISSOR_TEST),
        ("blend", GL.GL_BLEND),
        ("depth_test", GL.GL_DEPTH_TEST),
        ("cull_face", GL.GL_CULL_FACE),
        ("polygon_offset_fill", GL.GL_POLYGON_OFFSET_FILL),
        ("sample_alpha_to_coverage", GL.GL_SAMPLE_ALPHA_TO_COVERAGE),
        ("framebuffer_srgb", GL.GL_FRAMEBUFFER_SRGB),
        ("dither", GL.GL_DITHER),
    ):
        state[key] = _gl_get_flag(enum)
    # glIsEnabled only accepts capability enums, so the depth write mask
    # must be queried with glGetBooleanv instead.
    try:
        mask = GL.glGetBooleanv(GL.GL_DEPTH_WRITEMASK)
        if isinstance(mask, np.ndarray):
            flat = mask.ravel()
            mask = flat[0] if flat.size > 0 else False
        elif isinstance(mask, (list, tuple)):
            mask = mask[0] if len(mask) > 0 else False
        state["depth_write"] = bool(mask)
    except (GL.error.GLError, TypeError, ValueError, IndexError) as e:
        logger.debug("Failed to query depth write mask: %s", e)
        state["depth_write"] = None

    active = _gl_get_int(GL.GL_ACTIVE_TEXTURE)
    state["active_texture"] = active
    # Only snapshot the texture units actually touched by the fitness pass
    # (binding 0 = current frame tex, binding 1 = previous frame tex) instead
    # of iterating over every GL_MAX_TEXTURE_IMAGE_UNITS slot, which is
    # expensive on Mesa (often 32+) and is wasted work every frame.
    fitness_tex_units = 2
    bindings: dict[int, Any] = {}
    for unit_index in range(fitness_tex_units):
        unit = GL.GL_TEXTURE0 + unit_index
        try:
            GL.glActiveTexture(unit)
            bindings[unit] = _gl_get_int(GL.GL_TEXTURE_BINDING_2D)
        except (GL.error.GLError, TypeError, ValueError):
            bindings[unit] = None
    try:
        if active:
            GL.glActiveTexture(gl_safe_int(active) or 0)
    except (GL.error.GLError, TypeError, ValueError) as e:
        logger.debug("Failed to restore active texture: %s", e)
    state["texture_bindings"] = bindings
    return state


def gl_safe_int(value: Any) -> int | None:
    """Coerce a GL state value to a scalar ``int``.

    Handles numpy arrays, lists, and tuples that may slip through by
    taking the first element when the container holds exactly one value.
    Returns ``None`` when the value is missing or cannot be coerced.
    """
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        flat = value.ravel()
        if flat.size == 0:
            return None
        if flat.size == 1:
            value = flat[0]
        else:
            return None
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            value = value[0]
        else:
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def restore_gl_state(state: dict[str, Any] | None) -> None:
    """Restore the state captured by :func:`snapshot_gl_state`."""
    if not state:
        return

    framebuffer = gl_safe_int(state.get("framebuffer"))
    if framebuffer is not None:
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, framebuffer)
    draw_fbo = gl_safe_int(state.get("draw_fbo"))
    if draw_fbo is not None:
        GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, draw_fbo)
    read_fbo = gl_safe_int(state.get("read_fbo"))
    if read_fbo is not None:
        GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, read_fbo)

    viewport = state.get("viewport")
    if isinstance(viewport, list) and len(viewport) == 4:
        GL.glViewport(int(viewport[0]), int(viewport[1]), int(viewport[2]), int(viewport[3]))
    scissor_box = state.get("scissor_box")
    if isinstance(scissor_box, list) and len(scissor_box) == 4:
        GL.glScissor(
            int(scissor_box[0]), int(scissor_box[1]), int(scissor_box[2]), int(scissor_box[3])
        )

    color_mask = state.get("color_writemask")
    if isinstance(color_mask, list) and len(color_mask) >= 4:
        GL.glColorMask(*(bool(value) for value in color_mask[:4]))

    scissor_test = state.get("scissor_test")
    if scissor_test is not None:
        (GL.glEnable if scissor_test else GL.glDisable)(GL.GL_SCISSOR_TEST)
    blend = state.get("blend")
    if blend is not None:
        (GL.glEnable if blend else GL.glDisable)(GL.GL_BLEND)
        if blend:
            try:
                GL.glBlendFuncSeparate(
                    gl_safe_int(state["blend_src_rgb"]) or 0,
                    gl_safe_int(state["blend_dst_rgb"]) or 0,
                    gl_safe_int(state["blend_src_alpha"]) or 0,
                    gl_safe_int(state["blend_dst_alpha"]) or 0,
                )
                GL.glBlendEquationSeparate(
                    gl_safe_int(state["blend_equation_rgb"]) or 0,
                    gl_safe_int(state["blend_equation_alpha"]) or 0,
                )
            except (TypeError, ValueError, KeyError, GL.error.GLError) as e:
                logger.debug("Failed to restore blend state: %s", e)

    depth_test = state.get("depth_test")
    if depth_test is not None:
        (GL.glEnable if depth_test else GL.glDisable)(GL.GL_DEPTH_TEST)
    depth_write = state.get("depth_write")
    if depth_write is not None:
        GL.glDepthMask(bool(depth_write))
    depth_func = gl_safe_int(state.get("depth_func"))
    if depth_func is not None:
        GL.glDepthFunc(depth_func)

    for key, capability in (
        ("cull_face", GL.GL_CULL_FACE),
        ("polygon_offset_fill", GL.GL_POLYGON_OFFSET_FILL),
        ("sample_alpha_to_coverage", GL.GL_SAMPLE_ALPHA_TO_COVERAGE),
        ("framebuffer_srgb", GL.GL_FRAMEBUFFER_SRGB),
        ("dither", GL.GL_DITHER),
    ):
        enabled = state.get(key)
        if enabled is not None:
            (GL.glEnable if enabled else GL.glDisable)(capability)

    for unit, tex in (state.get("texture_bindings") or {}).items():
        safe_tex = gl_safe_int(tex)
        if safe_tex is None:
            continue
        GL.glActiveTexture(int(unit))
        GL.glBindTexture(GL.GL_TEXTURE_2D, safe_tex)
    active = gl_safe_int(state.get("active_texture"))
    if active is not None:
        GL.glActiveTexture(active)

    array_buffer = gl_safe_int(state.get("array_buffer"))
    if array_buffer is not None:
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, array_buffer)
    element_array_buffer = gl_safe_int(state.get("element_array_buffer"))
    if element_array_buffer is not None:
        GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, element_array_buffer)
    pixel_pack_buffer = gl_safe_int(state.get("pixel_pack_buffer"))
    if pixel_pack_buffer is not None:
        GL.glBindBuffer(GL.GL_PIXEL_PACK_BUFFER, pixel_pack_buffer)
    pixel_unpack_buffer = gl_safe_int(state.get("pixel_unpack_buffer"))
    if pixel_unpack_buffer is not None:
        GL.glBindBuffer(GL.GL_PIXEL_UNPACK_BUFFER, pixel_unpack_buffer)

    read_buffer = gl_safe_int(state.get("read_buffer"))
    if read_buffer is not None:
        try:
            GL.glReadBuffer(read_buffer)
        except (GL.error.GLError, TypeError, ValueError) as e:
            logger.debug("Failed to restore read buffer: %s", e)
    draw_buffer = gl_safe_int(state.get("draw_buffer"))
    if draw_buffer is not None:
        try:
            GL.glDrawBuffer(draw_buffer)
        except (GL.error.GLError, TypeError, ValueError) as e:
            logger.debug("Failed to restore draw buffer: %s", e)

    vao = gl_safe_int(state.get("vao"))
    if vao is not None:
        GL.glBindVertexArray(vao)
    program = gl_safe_int(state.get("program"))
    if program is not None:
        GL.glUseProgram(program)
