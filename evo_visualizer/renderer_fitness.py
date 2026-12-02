"""EvoRenderer mixin: Fitness evaluation, FBO capture, scoring, and diversity."""

from __future__ import annotations

import copy
import hashlib
import logging
import time
from typing import Any

from OpenGL import GL

from evo_bio.pareto import Objectives
from evo_visualizer.constants import QUAD_VERTEX_COUNT
from evo_visualizer.gl_state import restore_gl_state, snapshot_gl_state
from evo_visualizer.perf import AsyncReadback

logger = logging.getLogger("evo_visualizer.renderer")



class FitnessMixin:
    def _init_fitness_fbo(self) -> None:
        """Initialize FBOs and textures for fitness evaluation.

        Allocates the rendering FBO/texture (``_fitness_fbo`` / ``_fitness_tex``)
        and a second texture (``_previous_fitness_tex``) used as the
        motion-comparison reference for GPU compute analysis.  The previous
        texture is *not* attached to its own FBO; it is filled each frame via
        :meth:`_copy_fitness_to_previous` so the compute shader can compare
        consecutive frames.
        """
        res = self._config.fitness_image_res
        try:
            self._fitness_tex = GL.glGenTextures(1)
            self._fitness_fbo = GL.glGenFramebuffers(1)

            GL.glBindTexture(GL.GL_TEXTURE_2D, self._fitness_tex)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA16F,
                res,
                res,
                0,
                GL.GL_RGBA,
                GL.GL_HALF_FLOAT,
                None,
            )
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fitness_fbo)
            GL.glFramebufferTexture2D(
                GL.GL_FRAMEBUFFER,
                GL.GL_COLOR_ATTACHMENT0,
                GL.GL_TEXTURE_2D,
                self._fitness_tex,
                0,
            )

            status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
            if status != GL.GL_FRAMEBUFFER_COMPLETE:
                # Clear the FBO ID so downstream guards (e.g. the fitness
                # capture path) see ``None`` and skip it instead of blitting
                # into an incomplete FBO, which raises
                # GL_INVALID_FRAME_BUFFER_OPERATION (0x0506).
                try:
                    GL.glDeleteFramebuffers(1, [self._fitness_fbo])
                except Exception:
                    pass
                self._fitness_fbo = None
                raise RuntimeError(f"Fitness FBO incomplete: {hex(status)}")

            # Previous-frame texture for GPU motion/novelty comparison.
            self._previous_fitness_tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._previous_fitness_tex)
            GL.glTexImage2D(
                GL.GL_TEXTURE_2D,
                0,
                GL.GL_RGBA16F,
                res,
                res,
                0,
                GL.GL_RGBA,
                GL.GL_HALF_FLOAT,
                None,
            )
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

            self._fitness_readback = AsyncReadback(res)
            self._fitness_readback.init_gl()

            self._logger.debug(f"Fitness FBO initialized: {res}x{res}")
        except Exception as e:
            self._logger.warning(f"Fitness FBO init failed: {e}")

    def _apply_camera_to_genome(self) -> None:
        """Copy emergent camera state into the active genome's camera genes."""
        if not self._config.enable_emergent_camera or self.camera_population is None:
            return
        try:
            best = self.camera_population.best()
            g = self.genome
            cam_genome = getattr(best, "genome", None)
            if hasattr(g, "camera"):
                g.camera.camera_orbit = best.orbit * 6.28
                g.camera.camera_fov = best.fov
                g.camera.camera_roll = best.roll
                g.camera.camera_depth = 3.0 - best.zoom * 2.0
                g.camera.camera_focus = best.focus
                g.camera.camera_aperture = best.aperture
                g.camera.camera_exposure = best.exposure
                g.camera.camera_autoexp = getattr(cam_genome, "auto_exposure", 0.4)
                g.camera.camera_shake = best.shake
                g.camera.camera_shake_freq = getattr(cam_genome, "shake_frequency", 0.5)
                g.camera.camera_tracking = best.tracking
                g.camera.camera_framing = best.framing
                g.camera.camera_headroom = best.headroom
                g.camera.camera_school = getattr(cam_genome, "cinemat_school", 0)
                g.camera.camera_crane = getattr(cam_genome, "crane", 0.0)
                g.camera.camera_drift = getattr(cam_genome, "drift", 0.0)
                g.camera.camera_parallax = getattr(cam_genome, "parallax", 0.3)
                g.camera.camera_dolly = getattr(cam_genome, "dolly", 0.5)
                g.camera.camera_pan = best.pan
                g.camera.camera_tilt = best.tilt
                g.camera.camera_shot_length = getattr(cam_genome, "shot_length", 1.0)
                g.camera.camera_transition = getattr(cam_genome, "transition", 0.3)
                g.camera.camera_focus_pull = getattr(cam_genome, "focus_pull", 0.3)
                g.camera.camera_handheld = getattr(cam_genome, "handheld", 0.2)
            elif hasattr(g, "global_params"):
                g.global_params["camera_orbit"] = best.orbit * 6.28
                g.global_params["camera_fov"] = best.fov
                g.global_params["camera_roll"] = best.roll
                g.global_params["camera_depth"] = 3.0 - best.zoom * 2.0
                g.global_params["camera_focus"] = best.focus
                g.global_params["camera_aperture"] = best.aperture
                g.global_params["camera_exposure"] = best.exposure
                g.global_params["camera_autoexp"] = getattr(cam_genome, "auto_exposure", 0.4)
                g.global_params["camera_shake"] = best.shake
                g.global_params["camera_shake_freq"] = getattr(cam_genome, "shake_frequency", 0.5)
                g.global_params["camera_tracking"] = best.tracking
                g.global_params["camera_framing"] = best.framing
                g.global_params["camera_headroom"] = best.headroom
                g.global_params["camera_school"] = getattr(cam_genome, "cinemat_school", 0)
                g.global_params["camera_crane"] = getattr(cam_genome, "crane", 0.0)
                g.global_params["camera_drift"] = getattr(cam_genome, "drift", 0.0)
                g.global_params["camera_parallax"] = getattr(cam_genome, "parallax", 0.3)
                g.global_params["camera_dolly"] = getattr(cam_genome, "dolly", 0.5)
                g.global_params["camera_pan"] = best.pan
                g.global_params["camera_tilt"] = best.tilt
                g.global_params["camera_shot_length"] = getattr(cam_genome, "shot_length", 1.0)
                g.global_params["camera_transition"] = getattr(cam_genome, "transition", 0.3)
                g.global_params["camera_focus_pull"] = getattr(cam_genome, "focus_pull", 0.3)
                g.global_params["camera_handheld"] = getattr(cam_genome, "handheld", 0.2)
            cam_species = getattr(best, "species_id", 0)
            cam_fit = getattr(
                best, "selection_score", getattr(best, "fitness", 0.0)
            )
            if hasattr(self, "_camera_species_log_ts"):
                if time.time() - self._camera_species_log_ts > 12.0:
                    self._camera_species_log_ts = time.time()
                    sp_names = getattr(self.camera_population, "species", {})
                    sp_info = sp_names.get(cam_species, None)
                    sp_name = getattr(sp_info, "name", f"species_{cam_species}")
                    self._logger.debug(
                        f"Camera species: {sp_name} | "
                        f"fitness={cam_fit:.3f} | "
                        f"cuts={len(getattr(best, 'cut_log', []))}"
                    )
            else:
                self._camera_species_log_ts = time.time()
        except Exception as e:
            self._logger.debug(f"Camera-to-genome sync failed: {e}")

    def _render_fitness_fbo(self, genome=None, source_fbo=None, src_w=0, src_h=0) -> bool:
        """Render or blit the current phenotype into the fitness FBO.

        In the normal (non-spatial) path the genome's shader is drawn into the
        small fitness FBO so the compute/capture pass has fresh pixel data.

        In spatial mode (*source_fbo* is set) the already-composited screen
        framebuffer is *blitted* into the fitness FBO instead, so fitness measures
        the emergent ecosystem image (all organisms, territories, species blending)
        rather than re-rendering the active genome in isolation.

        Returns ``True`` on success, ``False`` on failure.  Does not manage GL
        state; callers must snapshot/restore via :meth:`_snapshot_gl_state` and
        :meth:`_restore_gl_state`.
        """
        if self._fitness_fbo is None or self._fitness_tex is None:
            return False
        if genome is None:
            genome = self.genome
        res = self._config.fitness_image_res
        try:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fitness_fbo)
            GL.glViewport(0, 0, res, res)

            if source_fbo is not None:
                # Spatial mode: copy the composited screen into the fitness FBO.
                sw = max(1, src_w or getattr(self, "_last_glarea_w", res))
                sh = max(1, src_h or getattr(self, "_last_glarea_h", res))
                # FBO 0 is the default framebuffer; blitting *from* it into an
                # offscreen FBO is undefined on some drivers and raises
                # GL_INVALID_FRAME_BUFFER_OPERATION (0x0506). Skip the blit
                # rather than risking a context error mid-frame.
                if int(source_fbo) != 0:
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, int(source_fbo))
                    GL.glBindFramebuffer(GL.GL_DRAW_FRAMEBUFFER, self._fitness_fbo)
                    GL.glBlitFramebuffer(
                        0,
                        0,
                        sw,
                        sh,
                        0,
                        0,
                        res,
                        res,
                        GL.GL_COLOR_BUFFER_BIT,
                        GL.GL_LINEAR,
                    )
                    GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, 0)
            else:
                # Normal path: render the genome via its shader.
                score_program = self._program
                score_loc_time = self._loc_time
                score_loc_res = self._loc_res
                score_loc_bass = self._loc_bass
                score_loc_mid = self._loc_mid
                score_loc_treble = self._loc_treble
                score_loc_beat = self._loc_beat
                score_loc_beat_phase = self._loc_beat_phase
                score_loc_energy = self._loc_energy
                score_loc_prev = self._loc_previous_frame
                score_loc_quality = getattr(self, "_loc_quality", -1)
                # Resolve the requested genome's own program whenever it is
                # not the currently-bound one: without this, scoring a
                # candidate/organism on a renderer with no quality controller
                # silently measured the champion's shader instead.
                if self.quality_controller is not None or genome is not self.genome:
                    prev_force = self._force_full_lod
                    self._force_full_lod = True
                    try:
                        full_prog = self._get_program(genome, allow_async=False)
                    finally:
                        self._force_full_lod = prev_force
                    if full_prog:
                        score_program = int(full_prog)
                        self.shader_cache.protect(score_program)
                        score_locs = self._uniform_locations(score_program)
                        score_loc_time = score_locs["u_time"]
                        score_loc_res = score_locs["u_resolution"]
                        score_loc_bass = score_locs["bass"]
                        score_loc_mid = score_locs["mid"]
                        score_loc_treble = score_locs["treble"]
                        score_loc_beat = score_locs["beat"]
                        score_loc_beat_phase = score_locs["beat_phase"]
                        score_loc_energy = score_locs["energy"]
                        score_loc_prev = score_locs["previous_frame"]
                        score_loc_quality = score_locs["u_quality"]

                GL.glUseProgram(score_program)
                GL.glBindVertexArray(self._vao)

                bass, mid, treb, beat = self.audio.uvec()
                if score_loc_time >= 0:
                    GL.glUniform1f(score_loc_time, float(time.time() - self._start_time))
                if score_loc_res >= 0:
                    GL.glUniform2f(score_loc_res, float(res), float(res))

                if score_loc_bass >= 0:
                    GL.glUniform1f(score_loc_bass, bass)
                if score_loc_mid >= 0:
                    GL.glUniform1f(score_loc_mid, mid)
                if score_loc_treble >= 0:
                    GL.glUniform1f(score_loc_treble, treb)
                if score_loc_beat >= 0:
                    GL.glUniform1f(score_loc_beat, beat)
                if score_loc_beat_phase >= 0:
                    GL.glUniform1f(
                        score_loc_beat_phase,
                        float(self.audio.audio.get("beat_phase", 0.0)),
                    )
                if score_loc_energy >= 0:
                    GL.glUniform1f(score_loc_energy, float(self.audio.energy))

                # Force full fidelity for scoring so the measured image is
                # tier-independent (modular shaders bake the tier and ignore
                # this uniform).
                if score_loc_quality >= 0:
                    GL.glUniform1f(score_loc_quality, 1.0)

                GL.glActiveTexture(GL.GL_TEXTURE0)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self.feedback.src_tex())
                if score_loc_prev >= 0:
                    GL.glUniform1i(score_loc_prev, 0)

                GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)

            return True
        except Exception as e:
            self._logger.debug(f"Fitness FBO render failed: {e}")
            return False

    def _copy_fitness_to_previous(self) -> None:
        """Copy the current fitness texture into the previous-frame texture.

        Called after a successful GPU dispatch so the next frame has a valid
        previous-frame reference for motion / novelty analysis.
        """
        if self._previous_fitness_tex is None:
            return
        res = self._config.fitness_image_res
        try:
            gl_state = self._snapshot_gl_state()
            try:
                GL.glBindFramebuffer(GL.GL_READ_FRAMEBUFFER, self._fitness_fbo)
                GL.glBindTexture(GL.GL_TEXTURE_2D, self._previous_fitness_tex)
                GL.glCopyTexSubImage2D(
                    GL.GL_TEXTURE_2D,
                    0,
                    0,
                    0,
                    0,
                    0,
                    res,
                    res,
                )
                GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            finally:
                self._restore_gl_state(gl_state)
        except Exception as e:
            self._logger.debug(f"Fitness-to-previous copy failed: {e}")

    def _gpu_compute_fitness(self, source_fbo=None, src_w=0, src_h=0) -> None:
        """Dispatch GPU compute shader for fitness evaluation instead of CPU readback.

        Renders (or blits, in spatial mode) the current phenotype into the
        fitness FBO first, then dispatches the compute analysis and copies the
        result into the previous-frame texture for the next iteration.
        """
        if self.gpu_compute is None or not self.gpu_compute.available:
            self._capture_and_score(source_fbo=source_fbo, src_w=src_w, src_h=src_h)
            return
        if self._fitness_fbo is None or self._fitness_tex is None:
            self._capture_and_score()
            return
        old_fbo = None
        gl_state = None
        rendered = False
        try:
            gl_state = self._snapshot_gl_state()
            old_fbo = gl_state.get("framebuffer") if gl_state else None
            novelty = getattr(self, "_last_novelty", 0.0)
            # Render/copy the current phenotype into the fitness texture so the
            # compute shader analyses fresh pixel data instead of a stale or
            # never-written texture.
            rendered = self._render_fitness_fbo(
                genome=self.genome,
                source_fbo=source_fbo,
                src_w=src_w,
                src_h=src_h,
            )

            if rendered:
                # Dispatch compute analysis on the freshly rendered fitness texture.
                previous = self._previous_fitness_tex or 0
                if previous == 0:
                    # First frame: no previous, fall back to self so motion reads 0.
                    previous = self._fitness_tex
                success = self.gpu_compute.dispatch_analysis(self._fitness_tex, previous, novelty)
                if success:
                    metrics = self.gpu_compute.read_output(block=False)
                    if metrics:
                        beauty = float(metrics[self.OUT_FITNESS]) * 0.1
                        self.genome.objectives.beauty = beauty
                        if not hasattr(self, "_last_scene_entropy"):
                            self._last_scene_entropy = 0.0
                        self._last_scene_entropy = float(metrics[self.OUT_ENTROPY]) / 4.0
                        self._last_scene_motion = float(metrics[self.OUT_MOTION])
                        self._last_novelty = float(metrics[self.OUT_NOVELTY])
                        self.genome.objectives.novelty = self._last_novelty
                        # Persist current frame as previous for motion detection.
                        self._copy_fitness_to_previous()
                        return
        except Exception as e:
            self._logger.debug(f"GPU compute fitness failed: {e}")
        finally:
            if old_fbo is not None:
                self._restore_gl_state(gl_state)
        # CPU fallback: render failed, dispatch failed, or no metrics.
        self._capture_and_score(source_fbo=source_fbo, src_w=src_w, src_h=src_h)

    def _run_visual_fitness_capture(self) -> None:
        """Score the current phenotype into the fitness FBO.

        Shared by every presentation mode (feedback, population, competition,
        region, multi-resolution *and* spatial) so visual fitness never depends
        on which view happens to be on screen.
        """
        if not self._config.enable_visual_fitness or self._fitness_fbo is None:
            return
        # In spatial mode the screen already contains the composited ecosystem
        # scene (all organisms, territories, species blending).  Blit it into
        # the fitness FBO so the GPU compute shader and CPU readback analyse
        # what the viewer actually sees, rather than re-rendering the active
        # genome in isolation.
        source_fbo = None
        src_w = 0
        src_h = 0
        if getattr(self, "_spatial_active", False):
            source_fbo = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)
            src_w = max(1, getattr(self, "_last_glarea_w", 0))
            src_h = max(1, getattr(self, "_last_glarea_h", 0))
        try:
            if (
                self._config.enable_gpu_compute
                and self.gpu_compute is not None
                and self.gpu_compute.available
            ):
                self._gpu_compute_fitness(
                    source_fbo=source_fbo,
                    src_w=src_w,
                    src_h=src_h,
                )
            else:
                self._capture_and_score(
                    source_fbo=source_fbo,
                    src_w=src_w,
                    src_h=src_h,
                )
        except Exception as e:
            self._logger.debug(f"Fitness capture failed: {e}")

    @staticmethod
    def _snapshot_gl_state() -> dict[str, Any]:
        """Capture GL state mutated by offscreen scoring passes."""
        return snapshot_gl_state()

    def _restore_gl_state(self, state: dict[str, Any] | None) -> None:
        """Restore the state captured by :meth:`_snapshot_gl_state`."""
        restore_gl_state(state)

    def _capture_and_score(self, genome=None, source_fbo=None, src_w=0, src_h=0) -> Objectives:
        """Capture current frame and score objectives.

        Args:
            genome: Genome to score. Defaults to self.genome.
            source_fbo: When set (spatial mode) the composited screen framebuffer
                is blitted into the fitness FBO instead of re-rendering the
                genome, so fitness measures the full ecosystem image.
            src_w, src_h: Pixel dimensions of *source_fbo* for the blit.

        Returns:
            Objectives vector
        """

        if genome is None:
            genome = self.genome
        if self._fitness_fbo is None or self._fitness_tex is None:
            objectives = self.fitness_evaluator.score_from_genome(genome)
            self._assign_objectives(genome, objectives)
            return objectives

        res = self._config.fitness_image_res
        readback = self._fitness_readback
        async_path = genome is self.genome and readback is not None and readback.gl_ready
        old_fbo = None
        gl_state = None
        try:
            gl_state = self._snapshot_gl_state()
            old_fbo = gl_state.get("framebuffer") if gl_state else None
            if not self._render_fitness_fbo(
                genome=genome,
                source_fbo=source_fbo,
                src_w=src_w,
                src_h=src_h,
            ):
                objectives = self.fitness_evaluator.score_from_genome(genome)
                self._assign_objectives(genome, objectives)
                return objectives

            if async_path:
                readback.read_into_pbo()
                image_data = readback.collect()
            else:
                image_data = GL.glReadPixels(0, 0, res, res, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE)
                image_data = (
                    bytes(bytearray(image_data))
                    if not isinstance(image_data, bytes)
                    else image_data
                )

            if image_data is None:
                objectives = self.fitness_evaluator.score_from_genome(genome)
                self._assign_objectives(genome, objectives)
                return objectives

            current_fitness = self.fitness_evaluator.evaluate(
                genome,
                image_data,
                self._previous_image,
                audio_data=self.audio.audio,
                previous_frames=list(self._previous_frames),
                ecosystem=getattr(self, "ecosystem", None)
                if getattr(self, "_spatial_active", False)
                else None,
            )

            self._previous_frames.append(self._previous_image)
            self._previous_image = image_data
            self._assign_objectives(genome, current_fitness)

            return current_fitness
        except Exception as e:
            self._logger.debug(f"Fitness capture failed: {e}")
            objectives = self.fitness_evaluator.score_from_genome(genome)
            self._assign_objectives(genome, objectives)
            return objectives
        finally:
            if old_fbo is not None:
                self._restore_gl_state(gl_state)

    def _assign_objectives(self, genome, objectives) -> None:
        """Store objectives after folding in the performance-aware penalty."""
        try:
            if getattr(self._config, "enable_perf_aware_evolution", True):
                self._apply_perf_objective(genome, objectives)
        except Exception:
            pass
        genome.objectives = objectives

    def _apply_perf_objective(self, genome, objectives) -> None:
        """Score the genome's estimated render cost on the performance axis.

        ``ShaderGraphGenome.fps_contribution()`` sums per-node ``fps_cost``
        estimates. When measured FPS is at/above target the penalty relaxes to
        ~1.0 for every genome; only when the renderer is missing its budget do
        expensive graphs start losing Pareto dominance on ``performance``.
        """
        fps_contrib = getattr(genome, "fps_contribution", None)
        if not callable(fps_contrib):
            return
        try:
            cost = float(fps_contrib())
        except Exception:
            return
        perf = 1.0 / (1.0 + cost / 40.0)
        ema = float(getattr(self, "_ema_fps", 60.0) or 60.0)
        target = float(self._config_get("perf_target_fps", 60.0, float) or 60.0)
        fps_ratio = min(1.0, ema / max(1.0, target))
        weight = 1.0 - fps_ratio
        blended = 1.0 - weight * (1.0 - perf)
        try:
            objectives.performance = max(0.0, min(1.0, blended))
        except Exception:
            pass

    def score(self, candidate: Any) -> float:
        """Score a genome. Returns scalar for backward compatibility."""
        if hasattr(candidate, "objectives"):
            return candidate.objectives.scalar()
        return 0.5

    def _score_genome(self, genome) -> Objectives:
        """Render a genome to the fitness FBO and return its objectives."""
        current_genome = self.genome
        program = self._get_program(genome, allow_async=False)
        self._set_program(program)
        score = self._capture_and_score(genome)
        self._set_program(self._get_program(current_genome, allow_async=False))
        return score

    def _fitness_program_cached(self, genome: Any) -> bool:
        """True when ``genome``'s full-LOD fitness program is already compiled.

        Gates visual fitness scoring inside the evolution loop: genomes whose
        shader source is new (e.g. structural graph mutations) would otherwise
        force a synchronous compile in the middle of the update path.  Those
        fall back to the parameter heuristic until their program exists anyway
        (async compile, disk cache, or a previous display).
        """
        try:
            if genome is self.genome and getattr(self, "_program", None):
                return True
            cache = getattr(self, "shader_cache", None)
            if cache is None or genome is None:
                return False
            prev_force = getattr(self, "_force_full_lod", False)
            self._force_full_lod = True
            try:
                lod = self._current_lod()
            finally:
                self._force_full_lod = prev_force
            base_key = cache.key(genome)
            if lod is not None:
                lod_tuple = tuple(sorted(lod.items()))
                combined = (base_key, lod_tuple)
                key = int(hashlib.md5(str(combined).encode()).hexdigest(), 16) & 0x7FFFFFFF
            else:
                key = base_key
            return cache.get(key) is not None
        except Exception:
            return False

    def _snapshot_fitness_eval_state(self):
        """Capture mutable fitness-evaluator state.

        Scoring an arbitrary genome through ``evaluate()`` advances the
        evaluator's temporal history (previous frame, beat sync, stability
        signature).  Snapshotting lets callers score candidates/organisms
        without corrupting the champion's motion and audio-sync axes.
        """
        fe = getattr(self, "fitness_evaluator", None)
        prev_frames = getattr(self, "_previous_frames", None)
        return (
            getattr(self, "_previous_image", None),
            list(prev_frames) if prev_frames is not None else [],
            getattr(fe, "_prev_beat", 0.0),
            list(getattr(fe, "_beat_sync_history", None) or ()),
            getattr(fe, "_temporal_stable_score", 1.0),
            getattr(fe, "_prev_frame_sig", None),
        )

    def _restore_fitness_eval_state(self, state) -> None:
        """Restore state captured by :meth:`_snapshot_fitness_eval_state`."""
        if state is None:
            return
        prev_image, prev_frames, prev_beat, beat_hist, temp_stable, prev_sig = state
        self._previous_image = prev_image
        frames = getattr(self, "_previous_frames", None)
        if frames is not None:
            frames.clear()
            frames.extend(prev_frames)
        fe = getattr(self, "fitness_evaluator", None)
        if fe is not None:
            fe._prev_beat = prev_beat
            fe._beat_sync_history.clear()
            fe._beat_sync_history.extend(beat_hist)
            fe._temporal_stable_score = temp_stable
            fe._prev_frame_sig = prev_sig

    def _visual_score_genome(self, genome, warm_compile: bool = False) -> Objectives | None:
        """Score ``genome`` through the pixel fitness path without side effects.

        Returns the measured :class:`Objectives` (also assigned onto the
        genome), or ``None`` when visual scoring is unavailable or the genome's
        program is not already compiled.  Temporal evaluator state is preserved
        so the champion's motion/audio history is untouched; phenotype
        signatures still enter the novelty archive, which is desirable.

        With ``warm_compile`` a missing program is queued on the async shader
        compiler (full-LOD key, matching the fitness render) instead of scored
        synchronously — the organism is measured on a later rescore round once
        its program lands in the cache, so evolution never pays a synchronous
        compile inside the update loop.
        """
        if (
            not self._config.enable_visual_fitness
            or getattr(self, "_fitness_fbo", None) is None
            or genome is None
        ):
            return None
        if not self._fitness_program_cached(genome):
            if warm_compile:
                self._warm_fitness_program(genome)
            return None
        try:
            state = self._snapshot_fitness_eval_state()
            try:
                return self._capture_and_score(genome)
            finally:
                self._restore_fitness_eval_state(state)
        except Exception as e:
            self._logger.debug("Visual fitness scoring failed: %s", e)
            return None

    def _warm_fitness_program(self, genome: Any) -> None:
        """Queue an async compile for ``genome``'s full-LOD fitness program.

        ``_get_program`` keys the shader cache by the active LOD tier, but the
        fitness FBO always renders at forced-full LOD — so the warm request
        must run under ``_force_full_lod`` or the compiled program lands under
        a key the fitness path never looks up.
        """
        if getattr(self, "async_shader_compiler", None) is None:
            return
        try:
            prev_force = getattr(self, "_force_full_lod", False)
            self._force_full_lod = True
            try:
                self._get_program(genome, allow_async=True)
            finally:
                self._force_full_lod = prev_force
        except Exception as e:
            self._logger.debug("Fitness program warm-up failed: %s", e)

    def _copy_phenotype(self, target, source) -> None:
        # Shader-graph genomes carry their phenotype in ``graph``; without
        # this branch the copy below is a no-op for them and accepted mutants
        # never actually enter the population.
        src_graph = getattr(source, "graph", None)
        if (
            src_graph is not None
            and hasattr(src_graph, "clone")
            and getattr(target, "graph", None) is not None
        ):
            try:
                target.graph = src_graph.clone()
            except (AttributeError, TypeError, ValueError) as e:
                self._logger.debug("Graph phenotype copy failed: %s", e)
            for attr in (
                "mutations",
                "_strength",
                "_recent_accepts",
                "_usage_tracker",
                "_prune_every",
                "_generations_since_prune",
                "last_event",
                "generation",
                "parent_id",
            ):
                if hasattr(source, attr) and hasattr(target, attr):
                    try:
                        setattr(target, attr, copy.deepcopy(getattr(source, attr)))
                    except (AttributeError, TypeError, ValueError) as e:
                        self._logger.debug("Genome attr copy %s failed: %s", attr, e)
        if hasattr(target, "params") and isinstance(target.params, dict):
            target.params = copy.deepcopy(source.params)
        else:
            for attr in (
                "field_type",
                "warp",
                "palette",
                "feedback_mode",
                "post",
                "field_params",
                "warp_params",
                "palette_params",
                "post_params",
            ):
                if hasattr(source, attr):
                    setattr(target, attr, copy.deepcopy(getattr(source, attr)))
            try:
                from evo.pipeline_genome import PipelineGenome

                if isinstance(source, PipelineGenome) and not isinstance(target, PipelineGenome):
                    field_mod = self._get_field_genome(source)
                    for attr in (
                        "field_type",
                        "warp",
                        "palette",
                        "feedback_mode",
                        "post",
                        "field_params",
                        "warp_params",
                        "palette_params",
                        "post_params",
                    ):
                        if hasattr(field_mod, attr):
                            setattr(target, attr, copy.deepcopy(getattr(field_mod, attr)))
            except ImportError:
                logging.getLogger(__name__).debug(
                    "PipelineGenome import unavailable, skipping field module copy"
                )
        if hasattr(source, "objectives") and hasattr(target, "objectives"):
            target.objectives = (
                source.objectives if isinstance(source.objectives, Objectives) else Objectives()
            )

    def _pop_distance(self, a: Any, b: Any) -> float | None:
        """Pairwise phenotype distance, memoized until the next invalidation.

        ``distance()`` on shader-graph genomes rebuilds node/edge histograms
        on every call, and tournament selection, crossover partner choice,
        niching and the diversity sweep ask for the same organism pairs
        dozens of times per frame.  Cached entries verify object identity so
        a recycled ``id()`` can never return a stale distance.  Distances
        computed before an accepted replacement may be one frame stale for
        the remainder of that frame — acceptable for these heuristics.
        Returns ``None`` when no distance metric is available.
        """
        if a is b:
            return 0.0
        cache = self._pairwise_dist
        if cache is None:
            cache = self._pairwise_dist = {}
        key = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
        entry = cache.get(key)
        if entry is not None and (
            (entry[0] is a and entry[1] is b)
            or (entry[0] is b and entry[1] is a)
        ):
            return entry[2]
        try:
            d = float(a.distance(b))
        except (AttributeError, TypeError, ValueError):
            return None
        lo, hi = (a, b) if id(a) < id(b) else (b, a)
        cache[key] = (lo, hi, d)
        return d

    def _population_diversity(self) -> float:
        """Mean pairwise 0..1 phenotypic distance across the population.

        Used as the diversity driver for the dynamic mutation scheduler:
        a converged (low-diversity) population gets fewer mutations because
        small tweaks are unlikely to escape the local basin, while a diverse
        population can absorb more exploratory mutations.

        Throttled: the O(n²) pairwise ``distance()`` sweep is only recomputed
        every ``diversity_recompute_interval`` frames.  The result feeds the
        EMA-smoothed mutation rate in ``_compute_mutation_rate()``, so the
        intermediate frames reuse the cached value without perceptible lag.
        """
        if self._diversity_cache is not None:
            self._diversity_frame_counter += 1
            if self._diversity_frame_counter < self._config.diversity_recompute_interval:
                return self._diversity_cache
        self._diversity_frame_counter = 0
        self._species_cache = None  # stay in sync with diversity recompute
        organisms = getattr(self.population, "organisms", None)
        if not organisms or len(organisms) <= 1:
            self._diversity_cache = 0.0
            return 0.0
        total = 0.0
        count = 0
        for i in range(len(organisms)):
            for j in range(i + 1, len(organisms)):
                d = self._pop_distance(organisms[i], organisms[j])
                if d is None:
                    continue
                total += d
                count += 1
        if count == 0:
            self._diversity_cache = 0.0
            return 0.0
        result = min(total / count, 1.0)
        self._diversity_cache = result
        return result

    def _invalidate_population_cache(self) -> None:
        """Drop cached diversity / species values so the next read recomputes."""
        self._diversity_cache = None
        self._species_cache = None
        self._diversity_frame_counter = 0
        self._pairwise_dist = None

