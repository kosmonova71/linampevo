"""EvoRenderer mixin: Competition/population/region/multi-res/heatmap views."""

from __future__ import annotations

import logging
import math
from typing import Any

from gi.repository import Gtk
from OpenGL import GL

from evo_visualizer.constants import QUAD_VERTEX_COUNT
from evo_visualizer.ecosystem import (
    NicheDefinition,
)
from evo_visualizer.genome_params import (
    flat_genome_params,
    write_genome_params,
)
from evo_visualizer.gpu_pool import (
    apply_adaptive_trims,
)
from evo_visualizer.heatmap import draw_heatmap
from evo_visualizer.multi_pass import (
    CompetitionRenderer,
    RegionBasedRenderer,
    RegionLayout,
)

logger = logging.getLogger("evo_visualizer.renderer")



class ViewModesMixin:
    def _render_competition(
        self, t: float, bass: float, mid: float, treb: float, w: int, h: int, default_fbo: int = 0
    ) -> bool:
        """Render the competition: Population -> Top N -> Blend -> Compete -> Replace.

        1. Select top N organisms by fitness.
        2. Render each organism into its own tile on a shared grid FBO.
        3. Blend all tiles fitness-weighted into a composite view.
        4. Compete: evaluate each organism's tile fitness.
        5. Replace: promote the winner to champion if better.
        """
        organisms = self.population.organisms
        n = len(organisms)
        if n < 2:
            return True
        n_comp = min(self._competition_n, n)
        scored = []
        for org in organisms:
            try:
                s = float(getattr(org, "fitness", 0.0))
            except (AttributeError, TypeError, ValueError):
                s = 0.0
            scored.append((s, org))
        scored.sort(key=lambda x: -x[0])
        top = [org for _, org in scored[:n_comp]]

        if self._competition_renderer is None:
            self._competition_renderer = CompetitionRenderer(pool=self._fbo_pool)
        cr = self._competition_renderer
        cr.n = n_comp
        cr.resize(w, h)

        programs = []
        uniforms_list = []
        for org in top:
            try:
                prog = self._get_program(org, allow_async=False)
                programs.append(int(prog) if prog else 0)
            except (GL.error.GLError, TypeError, ValueError, AttributeError, RuntimeError) as e:
                self._logger.debug("Competition program compile failed: %s", e)
                programs.append(0)
            uniforms_list.append({})

        cr.render_tiles(
            vao=self._vao,
            organisms=top,
            programs=programs,
            uniforms_list=uniforms_list,
            time=t,
            bass=bass,
            mid=mid,
            treb=treb,
            previous_frame_tex=self.feedback.src_tex() if self.feedback else 0,
        )

        fits = []
        for org in top:
            try:
                f = max(0.01, float(getattr(org, "fitness", 0.0)))
            except (AttributeError, TypeError, ValueError):
                f = 0.01
            fits.append(f)
        total_f = sum(fits) or 1.0
        weights = [f / total_f for f in fits]

        winner_idx = int(max(range(len(fits)), key=lambda i: fits[i]))
        blend_tex = cr.render_blend(
            vao=self._vao,
            weights=weights,
        )

        try:
            GL.glBindFramebuffer(
                GL.GL_FRAMEBUFFER,
                default_fbo if default_fbo else GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING),
            )
            self._logger.debug("glViewport: competition restore %dx%d", w, h)
            GL.glViewport(0, 0, w, h)
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)

            if blend_tex:
                GL.glUseProgram(cr._blend_prog)
                GL.glBindVertexArray(self._vao)
                for i in range(len(top)):
                    if i >= 8:
                        break
                    loc = cr._blend_locs["u_tiles"][i]
                    if loc >= 0:
                        GL.glActiveTexture(GL.GL_TEXTURE0 + i)
                        GL.glBindTexture(GL.GL_TEXTURE_2D, cr.tile_tex(i))
                        GL.glUniform1i(loc, i)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
                GL.glBindVertexArray(0)
                GL.glUseProgram(0)
        except GL.error.GLError as e:
            self._logger.debug(f"Screen blit skipped: {e}")

        winner = top[winner_idx]
        current = self.genome
        try:
            wf = float(getattr(winner, "fitness", 0.0))
            cf = float(getattr(current, "fitness", 0.0))
        except (AttributeError, TypeError, ValueError):
            wf = cf = 0.0
        if wf > cf:
            self._set_program(self._get_program(winner))
            self.genome = winner
            self.population.organisms[0] = self.genome
            if self._config.enable_lineage:
                try:
                    self.memory_dna.record(self.genome)
                except (AttributeError, TypeError, ValueError) as e:
                    self._logger.debug("Memory DNA record failed: %s", e)

        return True

    def _render_population_grid(
        self, t: float, bass: float, mid: float, treb: float, w: int, h: int
    ) -> bool:
        """Draw every organism in the population into a tiled grid.
        Used by the population visualization mode so the whole ecosystem is
        visible at once. The champion is promoted automatically based on
        fitness.
        """
        organisms = self.population.organisms
        n = max(1, len(organisms))
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        tile_w = w / cols
        tile_h = h / rows
        GL.glUseProgram(self._program)
        GL.glBindVertexArray(self._vao)
        for idx, org in enumerate(organisms):
            r = idx // cols
            c = idx % cols
            x0 = c * tile_w
            y0 = h - (r + 1) * tile_h  # GL viewport origin is bottom-left
            GL.glViewport(int(x0), int(y0), int(tile_w), int(tile_h))
            self._set_program(self._get_program(org))
            self._apply_render_uniforms(
                bass=bass,
                mid=mid,
                treb=treb,
                t=t,
                device_w=int(tile_w),
                device_h=int(tile_h),
                feedback_res=self.feedback.res,
                previous_frame_tex=self.feedback.src_tex(),
            )
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)
        self._logger.debug("glViewport: population grid restore %dx%d", w, h)
        GL.glViewport(0, 0, w, h)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        return True

    def _ensure_region_renderer(self, w: int, h: int) -> None:
        if self._region_renderer is None:
            self._region_renderer = RegionBasedRenderer(
                pool=self._fbo_pool,
                n=getattr(self._config, "region_count", 5),
            )
            self._region_renderer.resize(w, h)
            layout_name = getattr(self._config, "region_layout", "split_left_right")
            if layout_name == "split_top_bottom":
                regions = RegionLayout.split_top_bottom(self._region_renderer.n)
            elif layout_name == "split_quadrants":
                regions = RegionLayout.split_quadrants(self._region_renderer.n)
            elif layout_name == "split_grid":
                regions = RegionLayout.split_grid(self._region_renderer.n)
            else:
                regions = RegionLayout.split_left_right(self._region_renderer.n)
            if self._niche_manager is not None:
                self._niche_manager.update_regions(
                    [{"x": r.x, "y": r.y, "w": r.w, "h": r.h} for r in regions]
                )
            self._region_renderer.set_regions(regions)

    def _render_region_view(
        self, t: float, bass: float, mid: float, treb: float, w: int, h: int, default_fbo: int = 0
    ) -> bool:
        """Render the population into named screen regions with
        environmental niche overlays. Each region is tinted by its
        niche colour and organisms receive niche-based gene bias
        so that genes favoured by the local environment thrive.

        Each organism paints its own region of the screen; a composite
        pass blends them together with soft edges so the ecosystem literally
        paints the screen as one collaborative piece.
        """
        organisms = self.population.organisms
        n = len(organisms)
        if n < 2:
            return True
        self._ensure_region_renderer(w, h)
        rr = self._region_renderer
        rr.resize(w, h)

        n_use = min(rr.n, n)
        top = organisms[:n_use]

        # Build region bounds and niche colours for the composite pass.
        region_bounds: list[dict[str, float]] = []
        niche_colours: list[tuple[float, float, float]] = []
        niche_opacity = float(getattr(self._config, "niche_overlay_opacity", 0.08))
        for i, region in enumerate(rr._regions):
            region_bounds.append(
                {
                    "x": region.x,
                    "y": region.y,
                    "w": region.w,
                    "h": region.h,
                }
            )
            if self._niche_manager is not None:
                niche_colours.append(self._niche_manager.region_colour(i))
            else:
                niche_colours.append((0.5, 0.5, 0.5))

        # Apply niche-based gene bias to each organism in its region.
        for i, org in enumerate(top):
            if self._niche_manager is not None and i < len(region_bounds):
                niche = self._niche_manager.niches[i % len(self._niche_manager.niches)]
                self._apply_niche_gene_bias(org, niche)

        programs = []
        uniforms_list = []
        for idx, org in enumerate(top):
            try:
                prog = self._get_program(org, allow_async=False)
                programs.append(int(prog) if prog else 0)
            except (GL.error.GLError, TypeError, ValueError, AttributeError, RuntimeError) as e:
                self._logger.debug("Region program compile failed: %s", e)
                programs.append(0)
            unis = {}
            if self._niche_manager is not None and idx < len(niche_colours):
                c = niche_colours[idx]
                unis["u_niche_colour"] = {
                    "kind": "float",
                    "value": c[0],
                    "value_g": c[1],
                    "value_b": c[2],
                }
                unis["u_niche_opacity"] = {
                    "kind": "float",
                    "value": niche_opacity,
                }
            uniforms_list.append(unis)

        rr.render_regions(
            vao=self._vao,
            organisms=top,
            programs=programs,
            uniforms_list=uniforms_list,
            time=t,
            bass=bass,
            mid=mid,
            treb=treb,
            previous_frame_tex=self.feedback.src_tex() if self.feedback else 0,
            feedback_tex=self.feedback.src_tex() if self.feedback else 0,
        )

        try:
            GL.glBindFramebuffer(
                GL.GL_FRAMEBUFFER,
                default_fbo if default_fbo else GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING),
            )
            self._logger.debug("glViewport: region composite restore %dx%d", w, h)
            GL.glViewport(0, 0, w, h)
            GL.glClearColor(0.0, 0.0, 0.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT)
            rr.composite(
                vao=self._vao,
                default_fbo=default_fbo
                if default_fbo
                else GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING),
            )
        except Exception as e:
            self._logger.debug(f"Region composite blit failed: {e}")

        return True

    def _apply_niche_gene_bias(self, organism: Any, niche: NicheDefinition) -> None:
        """Bias organism gene expression toward niche-favoured parameters.

        For genes that the niche favours, we nudge the genome parameter
        toward the niche-preferred range, making organisms in matching
        regions express their niche-adapted traits more strongly.

        Accepts either an organism wrapper exposing ``.genome`` (e.g.
        :class:`SpatialOrganism`) or a bare genome (``ShaderGraphGenome`` /
        ``VisualGenome``) as produced by ``self.population.organisms``.
        """
        g = getattr(organism, "genome", None) or organism
        if g is None:
            return
        niche_scale = float(getattr(self._config, "niche_fitness_scale", 0.3))
        step = 0.02
        biased: dict[str, float] = {}
        current = flat_genome_params(g)
        for gene_key, weight in niche.favours.items():
            cur = current.get(gene_key, 0.0)
            target = weight * niche_scale
            biased[gene_key] = cur + (target - cur) * step
        for gene_key, weight in niche.penalises.items():
            cur = current.get(gene_key, 0.0)
            target = -weight * niche_scale
            biased[gene_key] = cur + (target - cur) * step
        if biased:
            write_genome_params(g, biased)

    def _render_multi_res_pyramid(
        self, t: float, bass: float, mid: float, treb: float, w: int, h: int
    ) -> bool:
        """Draw the best organism from each multi-resolution tier in a rowed grid."""
        multi = getattr(self, "_multi_res", None)
        if multi is None:
            return True
        tiers = multi.tiers
        n = len(tiers)
        row_h = h // n
        GL.glUseProgram(self._program)
        GL.glBindVertexArray(self._vao)
        for idx, tier in enumerate(tiers):
            pop = multi.populations.get(tier.name)
            if not pop:
                continue
            org = pop.best()
            if org is None:
                continue
            prog = self._get_program(org, allow_async=False)
            if not prog:
                continue
            y0 = h - (idx + 1) * row_h
            GL.glViewport(0, y0, w, row_h)
            self._set_program(int(prog))
            self._apply_render_uniforms(
                bass=bass,
                mid=mid,
                treb=treb,
                t=t,
                device_w=w,
                device_h=row_h,
                feedback_res=self.feedback.res,
                previous_frame_tex=self.feedback.src_tex(),
            )
            GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)
        self._logger.debug("glViewport: multi-res pyramid restore %dx%d", w, h)
        GL.glViewport(0, 0, w, h)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)
        return True

    def toggle_multi_res_view(self) -> None:
        """Toggle the multi-resolution pyramid overlay."""
        self._multi_res_pyramid_view = not self._multi_res_pyramid_view
        self._logger.info(
            f"Multi-res pyramid view {'on' if self._multi_res_pyramid_view else 'off'}"
        )
        self.queue_render_once()

    def _memory_watchdog(self) -> None:
        """Proactively trim GPU/process memory when RSS approaches the budget.

        This is the OOM-mitigation tripwire from the post-mortem, upgraded from
        *log only* to *act*:

          * samples RSS at a low cadence (psutil -> /proc/self -> resource);
          * computes ``pressure`` = RSS / budget (0..1);
          * feeds the pressure into :class:`AdaptiveHistoryController` to shrink
            the feedback history, replay ring, lineage log and novelty history
            toward their floors;
          * proportionally trims the LRU shader cache (the biggest single GPU
            allocation) once pressure passes 50%.

        All of this is throttled via the budget's sampling interval and only
        *acts* when pressure is meaningful, so it costs almost nothing in the
        render loop and fires *before* the kernel OOM killer does.
        """
        if not getattr(self._config, "memory_trim_enabled", True):
            return
        budget = getattr(self, "_memory_budget", None)
        if budget is None:
            return
        # The budget self-throttles its RSS sampling; call it every frame cheaply.
        pressure = budget.pressure()
        if pressure < 0.5:
            # Below half budget there is nothing to reclaim; skip the trim work.
            return

        try:
            action = apply_adaptive_trims(self, budget, self._adaptive_history)
        except Exception as e:
            self._logger.debug("Memory watchdog trim failed: %s", e)
            return

        if action:
            stats = budget.stats()
            self._logger.warning(
                "MEMORY WATCHDOG: RSS %.0f MB / %.0f MB (pressure %.2f) -> trimmed %s "
                "(gen=%d, cached_programs=%d, lineage_records=%d)",
                stats["rss_mb"],
                stats["threshold_mb"],
                pressure,
                ", ".join(f"{k}={v}" for k, v in action.items()),
                self._generation,
                len(self.shader_cache.cache),
                len(self.memory_dna._records),
            )

    def toggle_population_view(self) -> None:
        """Toggle the population visualization grid on/off."""
        self._population_view = not self._population_view
        self._logger.info(f"Population view {'on' if self._population_view else 'off'}")
        self.queue_render_once()

    def toggle_competition_view(self) -> None:
        """Toggle the competition renderer (Top 8 -> Blend -> Compete -> Replace)."""
        self._competition_view = not self._competition_view
        if not self._competition_view and self._competition_renderer is not None:
            try:
                self._competition_renderer.cleanup()
            except (AttributeError, TypeError, ValueError, GL.error.GLError) as e:
                self._logger.debug("Competition renderer cleanup failed: %s", e)
            self._competition_renderer = None
        self._logger.info(f"Competition view {'on' if self._competition_view else 'off'}")
        self.queue_render_once()

    def toggle_heatmap_view(self) -> None:
        """Toggle the on-screen mutation heatmap overlay on/off."""
        self._heatmap_view = not self._heatmap_view
        self._logger.info(f"Mutation heatmap {'on' if self._heatmap_view else 'off'}")
        # Repaint the overlay immediately; on_render() only keeps it in sync
        # while the heatmap is enabled.
        self._queue_heatmap_overlay_draw()
        self.queue_render_once()

    def toggle_region_view(self) -> None:
        """Toggle the region-based renderer (ecosystem paints the screen together)."""
        self._region_view = not self._region_view
        if not self._region_view and self._region_renderer is not None:
            try:
                self._region_renderer.cleanup()
            except (AttributeError, TypeError, ValueError, GL.error.GLError) as e:
                self._logger.debug("Region renderer cleanup failed: %s", e)
            self._region_renderer = None
        self._logger.info(f"Region view {'on' if self._region_view else 'off'}")
        self.queue_render_once()

    def build_heatmap_overlay(self) -> Gtk.Widget:
        """Return this renderer wrapped in an overlay that paints the heatmap.

        ``Gtk.GLArea`` cannot host Cairo children and its ``render`` signal
        hands the handler a ``GdkGLContext`` (which has no Cairo drawing API),
        so the mutation heatmap is drawn by a transparent
        :class:`Gtk.DrawingArea` stacked on top of the GL surface inside a
        :class:`Gtk.Overlay`.

        The drawing area is input-transparent (``set_can_target(False)``) so it
        never swallows pointer/keyboard events aimed at the renderer. Hosts that
        simply append the renderer directly still work; they just get no
        heatmap overlay.

        Returns:
            A ``Gtk.Overlay`` whose child is this renderer.
        """
        overlay = Gtk.Overlay()
        overlay.set_hexpand(self.get_hexpand())
        overlay.set_vexpand(self.get_vexpand())
        overlay.set_halign(self.get_halign())
        overlay.set_valign(self.get_valign())
        overlay.set_hexpand_set(self.get_hexpand_set())
        overlay.set_vexpand_set(self.get_vexpand_set())
        overlay.set_child(self)

        drawing = Gtk.DrawingArea()
        drawing.set_can_target(False)
        drawing.set_hexpand(True)
        drawing.set_vexpand(True)
        drawing.set_halign(Gtk.Align.FILL)
        drawing.set_valign(Gtk.Align.FILL)
        drawing.set_draw_func(self._on_heatmap_draw)
        overlay.add_overlay(drawing)

        self._heatmap_drawing_area = drawing
        self._logger.debug("Heatmap overlay attached (Gtk.Overlay + Gtk.DrawingArea)")
        return overlay

    def _queue_heatmap_overlay_draw(self) -> None:
        """Request a repaint of the heatmap overlay, if one is attached."""
        if not self._heatmap_view:
            return
        drawing = self._heatmap_drawing_area
        if drawing is None:
            if not self._heatmap_ctx_warned:
                self._heatmap_ctx_warned = True
                self._logger.warning(
                    "Mutation heatmap view is on but no overlay is attached; the "
                    "host must use EvoRenderer.build_heatmap_overlay(). "
                    "Gtk.GLArea cannot draw Cairo content by itself."
                )
            return
        # queue_draw() is a no-op if a frame is already pending, so this does
        # not add render pressure beyond the renderer's own auto_render cadence.
        drawing.queue_draw()

    def _on_heatmap_draw(self, _drawing_area: Gtk.DrawingArea, ctx, _w: int, _h: int) -> None:
        """``Gtk.DrawingArea`` draw callback: paint the heatmap onto ``ctx``."""
        if not self._heatmap_view:
            return
        try:
            self._draw_heatmap(ctx)
        except Exception as e:
            self._logger.debug(f"Heatmap overlay failed: {e}")

    def _draw_heatmap(self, ctx) -> None:
        """Render the mutation heatmap onto a Cairo context."""
        bands = getattr(getattr(self, "audio", None), "audio", {}) or {}
        draw_heatmap(ctx, self.mutation_heatmap, bands, self._logger)

