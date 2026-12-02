"""EvoRenderer mixin: Per-frame uniform upload helpers."""

from __future__ import annotations

import logging

from OpenGL import GL

from evo.pipeline_genome import PipelineGenome
from evo_visualizer.multi_pass import (
    MultiPassPipeline,
)

logger = logging.getLogger("evo_visualizer.renderer")



class RenderUniformsMixin:
    @staticmethod
    def _audio_response(v: float) -> float:
        """Perceptual lift for shader uniforms: expands quiet levels so
        visuals stay alive between transients, gentle roll-off up top."""
        v = max(0.0, min(1.5, float(v)))
        return v**0.85 if v > 0.0 else 0.0

    def _apply_render_uniforms(
        self,
        *,
        bass: float,
        mid: float,
        treb: float,
        t: float,
        device_w: int,
        device_h: int,
        feedback_res: int,
        previous_frame_tex: int,
        beat: float = 0.0,
        resolution_only: bool = False,
    ) -> None:
        """Apply the uniforms shared by the feedback and screen passes.

        ``resolution_only`` re-uploads just ``u_resolution`` for the second
        pass of a frame. The feedback pass and the screen pass draw the same
        program with the same audio/time/quality state and differ only in
        target size, so the screen pass does not need the other ~20 uploads.
        """
        if self._program is None:
            return

        if self._loc_res >= 0:
            GL.glUniform2f(self._loc_res, float(device_w), float(device_h))

        if resolution_only:
            return

        if self._loc_time >= 0:
            GL.glUniform1f(self._loc_time, float(t))

        ctrl = getattr(self, "quality_controller", None)

        # Adaptive renderer complexity: upload runtime quality scalar so the
        # fallback ShaderFactory shaders scale their loops live. Modular shaders
        # bake the tier at compile time instead and simply ignore these uniforms.
        if self._loc_quality >= 0:
            q = float(getattr(ctrl, "quality", 1.0)) if ctrl is not None else 1.0
            GL.glUniform1f(self._loc_quality, max(0.0, min(1.0, q)))

        if self._loc_particle_count >= 0:
            GL.glUniform1i(self._loc_particle_count, int(getattr(ctrl, "particle_count", 8)))
        if self._loc_blur_taps >= 0:
            GL.glUniform1i(self._loc_blur_taps, int(getattr(ctrl, "blur_taps", 4)))
        if self._loc_lighting_samples >= 0:
            GL.glUniform1i(self._loc_lighting_samples, int(getattr(ctrl, "lighting_samples", 8)))
        if self._loc_shadow_samples >= 0:
            GL.glUniform1i(self._loc_shadow_samples, int(getattr(ctrl, "shadow_samples", 4)))
        if self._loc_bloom_passes >= 0:
            GL.glUniform1i(self._loc_bloom_passes, int(getattr(ctrl, "bloom_passes", 1)))
        if self._loc_dof_samples >= 0:
            GL.glUniform1i(self._loc_dof_samples, int(getattr(ctrl, "dof_samples", 8)))
        if self._loc_feedback_history >= 0:
            GL.glUniform1i(self._loc_feedback_history, int(getattr(ctrl, "feedback_history", 0)))

        if self._loc_bass >= 0:
            GL.glUniform1f(self._loc_bass, self._audio_response(bass))
        if self._loc_mid >= 0:
            GL.glUniform1f(self._loc_mid, self._audio_response(mid))
        if self._loc_treble >= 0:
            GL.glUniform1f(self._loc_treble, self._audio_response(treb))
        if self._loc_beat >= 0:
            GL.glUniform1f(self._loc_beat, self._audio_response(beat))
        if self._loc_beat_phase >= 0:
            GL.glUniform1f(
                self._loc_beat_phase,
                self._audio_response(self.audio.audio.get("beat_phase", 0.0)),
            )
        if self._loc_energy >= 0:
            GL.glUniform1f(self._loc_energy, self._audio_response(self.audio.energy))
        if self._loc_audio >= 0:
            GL.glUniform4f(
                self._loc_audio,
                self._audio_response(bass),
                self._audio_response(mid),
                self._audio_response(treb),
                self._audio_response(beat),
            )

        if self._loc_fb_alpha >= 0:
            GL.glUniform1f(self._loc_fb_alpha, float(self._config.feedback_alpha))
        if self._loc_brightness >= 0:
            GL.glUniform1f(self._loc_brightness, float(self._config.brightness_base))

        if self._loc_previous_frame >= 0 or self._loc_prev >= 0:
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, previous_frame_tex)
            if self._loc_previous_frame >= 0:
                GL.glUniform1i(self._loc_previous_frame, 0)
            if self._loc_prev >= 0:
                GL.glUniform1i(self._loc_prev, 0)

        # Music DNA uniforms
        self._apply_music_dna_uniforms()

        # Camera organism uniforms (dynamic per-frame camera state)
        self._apply_camera_uniforms()

        # Animation uniforms (Milkdrop-style per-frame animation)
        self._apply_animation_uniforms()

    def _apply_animation_uniforms(self) -> None:
        """Apply Milkdrop-style animation uniforms from genome."""
        if not self._anim_uniform_locs or not hasattr(self.genome, "get_animation_uniforms"):
            return
        anim_values = self.genome.get_animation_uniforms()
        for name, loc in self._anim_uniform_locs.items():
            if name in anim_values:
                GL.glUniform1f(loc, float(anim_values[name]))

    def _apply_camera_uniforms(self) -> None:
        """Upload the dominant camera organism's state as shader uniforms.

        When an emergent camera population is active, the best camera's
        genome and current behavioural state drive the viewport.  When the
        camera system is off, the genome's own camera genes are used as
        static defaults.
        """
        if not self._camera_uniform_locs:
            return
        best = None
        cam_genome = None
        if self.camera_population is not None:
            try:
                best = self.camera_population.best()
                cam_genome = getattr(best, "genome", None)
            except (AttributeError, TypeError, ValueError) as e:
                self._logger.debug("Camera population best() failed: %s", e)
        g = self.genome
        if hasattr(g, "camera") and g.camera is not None:
            cg = g.camera

            def gv(key, default):
                try:
                    return float(getattr(cg, key, default))
                except (AttributeError, TypeError, ValueError):
                    return float(default)
        elif hasattr(g, "params") and isinstance(g.params, dict):
            cparams = g.params

            def gv(key, default):
                try:
                    return float(cparams.get(key, default))
                except (TypeError, ValueError):
                    return float(default)
        else:

            def gv(key, default):
                return float(default)

        if best is not None:
            bpos = [*getattr(best, "pos", [0.5, 0.5, 0.0]), 0.0, 0.0, 0.0]
            bvel = [*getattr(best, "vel", [0.0, 0.0, 0.0]), 0.0, 0.0, 0.0]
            vals = {
                "k_camera_speed": getattr(cam_genome, "orbit_speed", gv("camera_speed", 1.0)),
                "k_camera_orbit": best.orbit * 6.28318,
                "k_camera_depth": 3.0 - best.zoom * 2.0,
                "k_camera_roll": best.roll,
                "k_camera_fov": best.fov,
                "k_depth_scale": gv("depth_scale", 1.0),
                "k_ray_steps": int(gv("ray_steps", 32)),
                "k_fog_density": gv("fog_density", 1.0),
                "k_dimension": gv("dimension", 0.0),
                "k_camera_focus": best.focus,
                "k_camera_aperture": best.aperture,
                "k_camera_exposure": best.exposure,
                "k_camera_autoexp": getattr(
                    cam_genome, "auto_exposure", gv("camera_autoexp", 0.4)
                ),
                "k_camera_shake": best.shake,
                "k_camera_shake_freq": getattr(
                    cam_genome, "shake_frequency", gv("camera_shake_freq", 0.5)
                ),
                "k_camera_tracking": best.tracking,
                "k_camera_framing": best.framing,
                "k_camera_headroom": best.headroom,
                "k_camera_school": float(
                    getattr(cam_genome, "cinemat_school", gv("camera_school", 0)) % 10
                ),
                "k_camera_shot_length": getattr(
                    cam_genome, "shot_length", gv("camera_shot_length", 1.0)
                ),
                "k_camera_transition": getattr(
                    cam_genome, "transition", gv("camera_transition", 0.3)
                ),
                "k_camera_crane": getattr(cam_genome, "crane", gv("camera_crane", 0.0)),
                "k_camera_parallax": getattr(cam_genome, "parallax", gv("camera_parallax", 0.3)),
                "k_camera_drift": getattr(cam_genome, "drift", gv("camera_drift", 0.0)),
                "k_camera_focus_pull": getattr(
                    cam_genome, "focus_pull", gv("camera_focus_pull", 0.3)
                ),
                "k_camera_handheld": getattr(cam_genome, "handheld", gv("camera_handheld", 0.2)),
                "k_camera_dolly": getattr(cam_genome, "dolly", gv("camera_dolly", 0.5)),
                "k_camera_pan": best.pan,
                "k_camera_tilt": best.tilt,
                "k_camera_x": float(bpos[0]),
                "k_camera_y": float(bpos[1]),
                "k_camera_z": float(bpos[2]),
                "k_camera_vx": float(bvel[0]),
                "k_camera_vy": float(bvel[1]),
                "k_camera_vz": float(bvel[2]),
            }
        else:
            vals = {
                "k_camera_speed": gv("camera_speed", 1.0),
                "k_camera_orbit": gv("camera_orbit", 1.0),
                "k_camera_depth": gv("camera_depth", 3.0),
                "k_camera_roll": gv("camera_roll", 0.0),
                "k_camera_fov": gv("camera_fov", 1.5),
                "k_depth_scale": gv("depth_scale", 1.0),
                "k_ray_steps": int(gv("ray_steps", 32)),
                "k_fog_density": gv("fog_density", 1.0),
                "k_dimension": gv("dimension", 0.0),
                "k_camera_focus": gv("camera_focus", 0.5),
                "k_camera_aperture": gv("camera_aperture", 0.2),
                "k_camera_exposure": gv("camera_exposure", 0.5),
                "k_camera_autoexp": gv("camera_autoexp", 0.4),
                "k_camera_shake": gv("camera_shake", 0.15),
                "k_camera_shake_freq": gv("camera_shake_freq", 0.5),
                "k_camera_tracking": gv("camera_tracking", 0.5),
                "k_camera_framing": gv("camera_framing", 0.5),
                "k_camera_headroom": gv("camera_headroom", 0.5),
                "k_camera_school": float(int(gv("camera_school", 0)) % 10),
                "k_camera_shot_length": gv("camera_shot_length", 1.0),
                "k_camera_transition": gv("camera_transition", 0.3),
                "k_camera_crane": gv("camera_crane", 0.0),
                "k_camera_parallax": gv("camera_parallax", 0.3),
                "k_camera_drift": gv("camera_drift", 0.0),
                "k_camera_focus_pull": gv("camera_focus_pull", 0.3),
                "k_camera_handheld": gv("camera_handheld", 0.2),
                "k_camera_dolly": gv("camera_dolly", 0.5),
                "k_camera_pan": gv("camera_pan", 0.3),
                "k_camera_tilt": gv("camera_tilt", 0.3),
                "k_camera_x": gv("camera_x", 0.5),
                "k_camera_y": gv("camera_y", 0.5),
                "k_camera_z": gv("camera_z", 0.0),
                "k_camera_vx": gv("camera_vx", 0.0),
                "k_camera_vy": gv("camera_vy", 0.0),
                "k_camera_vz": gv("camera_vz", 0.0),
            }

        for name, val in vals.items():
            loc = self._camera_uniform_locs.get(name)
            if loc is None:
                continue
            if name == "k_ray_steps" or name == "k_camera_school":
                GL.glUniform1i(loc, int(val))
            else:
                GL.glUniform1f(loc, float(val))

    def _apply_music_dna_uniforms(self) -> None:
        """Apply optional MusicDNA uniforms to the current shader program."""
        if (
            self._program is None
            or not hasattr(self, "_current_music_dna")
            or self._current_music_dna is None
        ):
            return
        dna = self._current_music_dna
        if self._loc_md_bpm >= 0:
            GL.glUniform1f(self._loc_md_bpm, float(dna.bpm))
        if self._loc_md_energy >= 0:
            GL.glUniform1f(self._loc_md_energy, float(dna.energy))
        if self._loc_md_danceability >= 0:
            GL.glUniform1f(self._loc_md_danceability, float(dna.danceability))
        if self._loc_md_beat_strength >= 0:
            GL.glUniform1f(self._loc_md_beat_strength, float(dna.beat_strength))
        if self._loc_md_spectral_centroid >= 0:
            GL.glUniform1f(self._loc_md_spectral_centroid, float(dna.spectral_centroid))
        if self._loc_md_harmonic_complexity >= 0:
            GL.glUniform1f(self._loc_md_harmonic_complexity, float(dna.harmonic_complexity))

    def _mp_topology_key(self) -> str:
        """Return a stable topology key for the active PipelineGenome so the
        multi-pass pipeline is only recompiled when the pass graph changes."""
        try:
            parts = [
                (
                    p.pass_type,
                    p.blend_mode,
                    p.feedback_route,
                    p.modules.field_type,
                    tuple(p.modules.post),
                )
                for p in self.genome.passes
            ]
            return str(tuple(parts))
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("MP topology key failed: %s", e)
            return ""

    def _ensure_mp_pipeline(self) -> None:
        """Rebuild the multi-pass pipeline if the genome topology changed."""

        if not isinstance(self.genome, PipelineGenome):
            self._mp_pipeline = None
            return
        key = self._mp_topology_key()
        if getattr(self, "_mp_last_topology", None) == key:
            return
        self._mp_last_topology = key
        try:
            if self._mp_pipeline is None:
                self._mp_pipeline = MultiPassPipeline(
                    factory=self.shader_factory,
                    pool=self._fbo_pool,
                    disk_cache=self.disk_cache,
                )
            self._mp_pipeline.rebuild(self.genome)
        except Exception as exc:
            self._logger.debug(f"Multi-pass pipeline ensure failed: {exc}")
            self._mp_pipeline = None

