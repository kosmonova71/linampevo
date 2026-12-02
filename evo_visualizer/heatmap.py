#!/usr/bin/env python3
"""Mutation heatmap overlay rendering.

Draws the explainable-evolution panel (per-gene mutation counts, fitness
gain, acceptance rate) onto a Cairo context.  Extracted from
:class:`evo_visualizer.renderer.EvoRenderer`; pure drawing code with no GL
state.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def round_rect(ctx, x: float, y: float, w: float, h: float, r: float) -> None:
    """Add a rounded-rectangle path to the Cairo context (does not fill)."""
    r = min(r, w / 2.0, h / 2.0)
    ctx.new_path()
    ctx.move_to(x + r, y)
    ctx.arc(x + w - r, y + r, r, -1.5708, 0.0)
    ctx.arc(x + w - r, y + h - r, r, 0.0, 1.5708)
    ctx.arc(x + r, y + h - r, r, 1.5708, 3.14159)
    ctx.arc(x + r, y + r, r, 3.14159, -1.5708)
    ctx.close_path()


def draw_heatmap(ctx, heatmap, audio_bands: dict, log: logging.Logger | None = None) -> None:
    """Render the mutation heatmap as horizontal bars onto a Cairo context.

    Layout mirrors the spec:

        warp     ███████    +0.42   41x  82%
        glow     ██         +0.07    9x  55%
        feedback  ███████████ ...

    Each row shows the parameter name, a bar scaled by ``times_mutated``,
    the accumulated fitness gain (signed), how many times the gene was
    mutated, and its acceptance rate. Evolution becomes explainable.
    """
    log = log or logger
    try:
        import gi

        gi.require_version("Gtk", "4.0")
        from gi.repository import Pango, PangoCairo
    except Exception as e:
        log.debug(f"Heatmap text backend unavailable: {e}")
        return

    rows = heatmap.snapshot()
    if not rows:
        return

    total_mut, total_acc = heatmap.totals()
    max_count = max(r.times_mutated for r in rows) or 1

    pulse = min(
        1.0,
        0.65 * float(audio_bands.get("beat", 0.0))
        + 0.35 * float(audio_bands.get("bass", 0.0)),
    )

    pad = 14.0
    line_h = 18.0
    label_w = 96.0
    bar_w = 150.0
    stats_w = 200.0
    width = pad * 2 + label_w + bar_w + stats_w
    height = pad * 2 + line_h * (len(rows) + 1)

    # Panel background.
    ctx.set_source_rgba(0.05, 0.06, 0.10, 0.82)
    round_rect(ctx, pad * 0.5, pad * 0.5, width, height, 8.0)
    ctx.fill()

    layout = PangoCairo.create_layout(ctx)
    layout.set_font_description(Pango.font_description_from_string("Monospace 11"))
    header = (
        f"MUTATION HEATMAP   "
        f"{total_mut} mutations  "
        f"{100.0 * total_acc / max(total_mut, 1):.0f}% accepted"
    )
    layout.set_text(header)
    ctx.set_source_rgba(0.7, 0.85, 1.0, 0.75 + 0.25 * pulse)
    ctx.move_to(pad, pad)
    PangoCairo.show_layout(ctx, layout)

    y = pad + line_h
    bar_h = (line_h - 6.0) * (0.85 + 0.3 * pulse)
    bar_alpha = 0.7 + 0.3 * pulse
    for r in rows:
        acc = heatmap.acceptance(r.param)
        frac = r.times_mutated / max_count
        # Bar colour: green (high acceptance) -> red (low acceptance).
        ctx.set_source_rgba(1.0 - acc, 0.4 + acc * 0.6, 0.35 * (1.0 - acc), bar_alpha)
        round_rect(
            ctx,
            pad + label_w,
            y + 2.0 + (line_h - 6.0 - bar_h) / 2.0,
            max(2.0, bar_w * frac),
            bar_h,
            3.0,
        )
        ctx.fill()

        layout.set_text(f"{r.param[:14]:<14}")
        ctx.set_source_rgba(0.9, 0.95, 1.0, 0.95)
        ctx.move_to(pad, y)
        PangoCairo.show_layout(ctx, layout)

        stats = f"{r.fitness_gain:+.2f}   {r.times_mutated}x   {100.0 * acc:.0f}%"
        layout.set_text(stats)
        ctx.set_source_rgba(0.8, 0.85, 0.9, 0.9)
        ctx.move_to(pad + label_w + bar_w + 8.0, y)
        PangoCairo.show_layout(ctx, layout)

        y += line_h
