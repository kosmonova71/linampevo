"""EvoRenderer mixin: Shader compilation, program cache, and async uploads."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from typing import Any

import numpy as np
from OpenGL import GL

from evo.gl.shader_disk_cache import _hash
from evo.pipeline_genome import PipelineGenome
from evo_visualizer.constants import FULLSCREEN_QUAD_VERTICES, QUAD_STRIDE_BYTES
from evo_visualizer.shader_graph import ShaderGraphGenome

logger = logging.getLogger("evo_visualizer.renderer")



class ShaderProgramMixin:
    def _gen_frag_source(self, genome: Any, lod: dict[str, int] | None = None) -> str:

        if isinstance(genome, PipelineGenome):
            return self.shader_factory.generate_pipeline(genome)[0]
        try:
            if isinstance(genome, ShaderGraphGenome):
                return self._graph_compiler_for_thread().compile(genome.graph)
        except (ImportError, AttributeError):
            logging.getLogger(__name__).debug(
                "Shader graph compilation unavailable, falling back to LOD path"
            )
        if lod is not None:
            # Adaptive renderer complexity: bake the active LOD tier's loop
            # bounds (ray steps / fractal layers) into this variant. Each
            # discrete tier compiles once and is cached, so switching quality
            # is a cheap program swap, not a per-frame recompile.
            return self.shader_factory.generate(
                genome,
                raymarch_steps=lod.get("raymarch_steps"),
                fractal_layers=lod.get("fractal_layers"),
            )[0]
        return self.shader_factory.generate(genome)[0]

    def _graph_compiler_for_thread(self):
        """Return a ShaderGraphCompiler private to the calling thread.

        ``ShaderGraphCompiler.compile`` stores per-call state on the instance
        (``self.graph`` / ``self._func_cache``), so the worker thread that does
        async source generation must not share the render thread's compiler.
        Each thread lazily gets its own instance.
        """
        import threading as _threading

        tls = getattr(self, "_graph_compiler_tls", None)
        if tls is None:
            tls = _threading.local()
            self._graph_compiler_tls = tls
        compiler = getattr(tls, "compiler", None)
        if compiler is None:
            # Reuse the eagerly-created compiler on the render/main thread; give
            # every other thread (the async worker) a fresh one.
            main_compiler = self.shader_graph_compiler
            if (
                main_compiler is not None
                and _threading.current_thread() is _threading.main_thread()
            ):
                compiler = main_compiler
            else:
                from evo_visualizer.shader_graph import ShaderGraphCompiler

                compiler = ShaderGraphCompiler()
            tls.compiler = compiler
        return compiler

    def _create_fullscreen_quad(self) -> None:
        """Create a fullscreen quad for rendering.

        Raises:
            RuntimeError: If numpy is not available or GL operations fail
        """
        if np is None:
            raise RuntimeError("EvoRenderer requires numpy for the fullscreen quad")

        data = np.asarray(FULLSCREEN_QUAD_VERTICES, dtype=np.float32)

        try:
            self._vao = GL.glGenVertexArrays(1)
            self._vbo = GL.glGenBuffers(1)

            GL.glBindVertexArray(self._vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, len(data) * 4, data, GL.GL_STATIC_DRAW)

            # Vertex layout: position (2 floats) + texcoord (2 floats)
            stride = QUAD_STRIDE_BYTES
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, GL.ctypes.c_void_p(8))

            GL.glBindVertexArray(0)
            self._logger.debug(f"Fullscreen quad created: VAO={self._vao}, VBO={self._vbo}")

        except Exception as e:
            self._logger.error(f"Failed to create fullscreen quad: {e}")
            raise

    def _compile_program(self, vs_source: str, fs_source: str, cache_key: str = "") -> int:
        """Compile and link a complete GL program.

        Args:
            vs_source: Vertex shader source code
            fs_source: Fragment shader source code
            cache_key: If supplied and the disk cache is available, the compiled
                binary is stored and future restores skip the compile step.

        Returns:
            Program object ID

        Raises:
            RuntimeError: If compilation or linking fails
        """
        # Shader binary cache: try restoring a previously extracted binary
        # before falling back to full recompilation.  This is a fast path on
        # drivers that support ARB_get_program_binary.
        if cache_key and self.disk_cache is not None:
            try:
                prog = GL.glCreateProgram()
                if self.disk_cache.try_load_binary(prog, cache_key):
                    return int(prog)
                # A failed glProgramBinary likely left the program in a dead
                # state; discard it and fall through to the normal path.
                GL.glDeleteProgram(prog)
            except (GL.error.GLError, TypeError, ValueError, AttributeError) as e:
                self._logger.debug("Shader binary cache load failed: %s", e)

        try:
            vs = self._compile_shader(GL.GL_VERTEX_SHADER, vs_source)
            fs = self._compile_shader(GL.GL_FRAGMENT_SHADER, fs_source)

            prog = GL.glCreateProgram()
            GL.glAttachShader(prog, vs)
            GL.glAttachShader(prog, fs)
            GL.glLinkProgram(prog)

            GL.glDeleteShader(vs)
            GL.glDeleteShader(fs)

            if not GL.glGetProgramiv(prog, GL.GL_LINK_STATUS):
                err = GL.glGetProgramInfoLog(prog)
                if isinstance(err, bytes):
                    err = err.decode("utf-8", errors="ignore")
                GL.glDeleteProgram(prog)
                raise RuntimeError(f"Program link failed: {err}")

            # Persist the compiled binary for next session / same process.
            if cache_key and self.disk_cache is not None:
                try:
                    binary = self.disk_cache.extract_binary(prog)
                    if binary:
                        self.disk_cache.put_binary(cache_key, binary[1], binary[0])
                except (GL.error.GLError, TypeError, ValueError, AttributeError) as e:
                    self._logger.debug("Shader binary cache store failed: %s", e)

            return int(prog)

        except Exception as e:
            try:
                GL.glDeleteProgram(prog)
            except (GL.error.GLError, TypeError, ValueError):
                pass
            self._logger.error(f"Program compilation failed: {e}")
            raise

    def _compile_cached(
        self, vs_source: str, fs_source: str, genome: Any = None, lod: dict[str, int] | None = None
    ) -> int:
        """Compile with both source- and binary-level disk caching.

        Derives a stable cache key from ``genome.shader_signature()`` (or the
        genome's ``to_dict()`` if no signature method exists) layers it with
        the LOD tier so each quality variant is independently cached.
        """
        if self.disk_cache is not None and genome is not None:
            try:
                sig_factory = getattr(genome, "shader_signature", None)
                sig = sig_factory() if sig_factory else getattr(genome, "to_dict", dict)()
                driver_id = self.disk_cache.driver._id if self.disk_cache.driver else ""
                fs_hash = _hash(sig)
                src_key = self.disk_cache._source_key(
                    fs_hash,
                    GL.GL_FRAGMENT_SHADER,
                    specialization=str(lod.get("tier", "")) if lod else "",
                    driver_id=driver_id,
                )
                # Try binary first (fastest path)
                prog = GL.glCreateProgram()
                if self.disk_cache.try_load_binary(prog, src_key):
                    return int(prog)
                GL.glDeleteProgram(prog)
                # Fall back to normal compilation, keyed for binary storage.
                return self._compile_program(vs_source, fs_source, cache_key=src_key)
            except (GL.error.GLError, TypeError, ValueError, AttributeError) as e:
                self._logger.debug("Shader binary cache operation failed: %s", e)
        return self._compile_program(vs_source, fs_source)

    def _compile_shader(self, shader_type: int, source: str) -> int:
        """Compile a single shader.

        Args:
            shader_type: GL.GL_VERTEX_SHADER or GL.GL_FRAGMENT_SHADER
            source: Shader source code

        Returns:
            Shader object ID

        Raises:
            RuntimeError: If compilation fails
        """
        try:
            sh = GL.glCreateShader(shader_type)
            GL.glShaderSource(sh, source)
            GL.glCompileShader(sh)

            if not GL.glGetShaderiv(sh, GL.GL_COMPILE_STATUS):
                err = GL.glGetShaderInfoLog(sh)
                if isinstance(err, bytes):
                    err = err.decode("utf-8", errors="ignore")
                raise RuntimeError(f"Shader compile failed: {err}")

            return int(sh)

        except Exception as e:
            self._logger.error(f"Shader compilation error: {e}")
            raise

    def _recompile_fragment_shader(self, new_frag_source: str, genome: Any = None) -> None:
        """Recompile fragment shader and refresh uniform locations.

        Args:
            new_frag_source: New fragment shader source code.
            genome: Optional genome to associate with the compiled program in
                the shader cache. When provided the program is cached so future
                scoring of an identical genome reuses it.

        Raises:
            RuntimeError: If compilation fails
        """
        try:
            new_prog = self._compile_program(self.VERTEX_SHADER, new_frag_source)

            # Never delete a program still referenced by the cache (it may be
            # bound by another organism's scored program).
            if self._program is not None and self._program not in self.shader_cache.programs():
                GL.glDeleteProgram(self._program)

            self._set_program(new_prog)

            if genome is not None:
                self.shader_cache.store(self.shader_cache.key(genome), new_prog)

            self._logger.debug(f"Fragment shader recompiled: program={self._program}")

        except Exception as e:
            self._logger.error(f"Fragment shader recompilation failed: {e}")
            raise

    def _get_program(self, genome: Any, allow_async: bool = True) -> int | None:
        """Return a compiled program for ``genome``, compiling + caching on
        first use. Falls back to the current program if compilation fails.

        When async compilation is enabled and ``allow_async`` is True the
        expensive GLSL source generation is queued on a worker thread instead of
        run inline: this call returns immediately with the best program already
        available (a previous program or the current one) so the render loop
        never stalls waiting on a mutation. The freshly compiled program is
        swapped in a later frame by :meth:`_drain_async_shaders`.

        Set ``allow_async=False`` when the caller needs this genome's *own*
        program right now (e.g. fitness scoring), so it compiles synchronously
        instead of returning some other genome's currently-bound program.
        """
        # Module fingerprint: if the currently-bound program's modules match
        # the requested genome, reuse it without any cache lookup or GL work.
        new_fp = self._compute_module_fingerprint(genome)
        if (
            self._program is not None
            and self._last_module_fingerprint == new_fp
            and new_fp is not None
        ):
            return self._program
        self._last_module_fingerprint = new_fp

        # Adaptive renderer complexity: the active LOD tier bakes loop bounds
        # (ray steps / fractal layers / feedback history) into the shader, so
        # the cache key must fold in the tier -- otherwise a low-quality variant
        # would masquerade as the full-fidelity one (or vice-versa).
        lod = self._current_lod()
        base_key = self.shader_cache.key(genome)
        if lod is not None:
            # Combine base_key with LOD parameters into a stable integer key.
            # Use a deterministic hash that works across Python runs (no PYTHONHASHSEED).
            lod_tuple = tuple(sorted(lod.items()))
            # Use a simple but stable combination: hash the tuple of (base_key, lod_tuple)
            # with a fixed algorithm that doesn't depend on PYTHONHASHSEED
            combined = (base_key, lod_tuple)
            key = int(hashlib.md5(str(combined).encode()).hexdigest(), 16) & 0x7FFFFFFF
        else:
            key = base_key
        program = self.shader_cache.get(key)
        if program is not None:
            return program

        # Shader disk cache: check if the generated source for this genome +
        # LOD tier is already persisted on disk.  A hit skips both the CPU-
        # heavy source generation AND the async round-trip.
        if self.disk_cache is not None and genome is not None:
            try:
                sig_factory = getattr(genome, "shader_signature", None)
                sig = sig_factory() if sig_factory else getattr(genome, "to_dict", dict)()
                driver_id = self.disk_cache.driver._id if self.disk_cache.driver else ""
                sig_hash = _hash(sig)
                src_key = self.disk_cache._source_key(
                    sig_hash,
                    GL.GL_FRAGMENT_SHADER,
                    specialization=str(lod.get("tier", "")) if lod else "",
                    driver_id=driver_id,
                )
                cached_src = self.disk_cache.get_source(src_key)
                if cached_src is not None:
                    try:
                        prog = self._compile_cached(
                            self.VERTEX_SHADER, cached_src, genome=genome, lod=lod
                        )
                        self.shader_cache.store(key, prog)
                        return prog
                    except (
                        GL.error.GLError,
                        TypeError,
                        ValueError,
                        AttributeError,
                        RuntimeError,
                    ) as e:
                        self._logger.debug("Disk cache shader compile failed: %s", e)
            except (GL.error.GLError, TypeError, ValueError, AttributeError) as e:
                self._logger.debug("Disk cache source lookup failed: %s", e)

        compiler = self.async_shader_compiler
        if compiler is not None and allow_async:
            # Queue the source build off-thread (deduplicated by key) and return
            # a program to keep drawing with in the meantime. Only snapshot the
            # genome when the key is not already queued -- request() would drop a
            # duplicate anyway, so cloning it every frame is wasted work. Snapshot
            # so the worker reads an immutable copy: the live genome may be
            # mutated in-place by the evolution loop while the worker runs.
            if not compiler.is_pending(key):
                snapshot = self._snapshot_genome(genome)
                compiler.request(
                    key, lambda g=snapshot, lod_level=lod: self._gen_frag_source(g, lod_level)
                )
            # Keep drawing the currently-bound program until the fresh one is
            # uploaded (next frame at the latest, by _drain_async_shaders).
            # If no program is bound yet (first frame / gl_ready just flipped),
            # fall through to synchronous compilation so we never return None
            # and leave the screen black.
            if self._program is not None:
                return self._program

        # Synchronous compile (async disabled, caller requires this genome's
        # own program immediately, or the async path had no existing program).
        try:
            frag = self._gen_frag_source(genome, lod)
            program = self._compile_cached(self.VERTEX_SHADER, frag, genome=genome, lod=lod)
        except Exception as e:
            self._logger.error(
                f"Shader compile failed for genome {getattr(genome, 'lineage', '?')}: {e}"
            )
            # Last resort: a simple passthrough shader so the screen is never
            # black even when the evolutionary genome fails to compile.
            fallback_prog = self._program
            if fallback_prog is None:
                try:
                    fallback_frag = (
                        "#version 330 core\nin vec2 v_uv;\nout vec4 fragColor;\n"
                        "uniform float u_time;\nvoid main(){\n"
                        "    vec3 c = 0.5 + 0.5*cos(u_time + v_uv.xyx + vec3(0,2,4));\n"
                        "    fragColor = vec4(c, 1.0);\n"
                        "}"
                    )
                    fallback_prog = self._compile_program(self.VERTEX_SHADER, fallback_frag)
                except (GL.error.GLError, TypeError, ValueError, RuntimeError) as e:
                    fallback_prog = None
                    self._logger.critical("Even fallback shader failed to compile: %s", e)
            return fallback_prog
        self.shader_cache.store(key, program)
        return program

    def _current_lod(self) -> dict[str, int] | None:
        """Snapshot the active adaptive-complexity LOD tier as loop bounds.

        Returns ``None`` when adaptive complexity is disabled so the renderer
        falls back to full-fidelity behaviour (identical to the pre-adaptive
        code path). Otherwise returns the ray-march / fractal-layer counts
        derived from the quality controller's current tier.

        When ``self._force_full_lod`` is set (fitness scoring), the maximum-tier
        bounds are returned instead of the live tier so evolution is always
        scored on a consistent, full-fidelity image regardless of the current
        frame-time budget.
        """
        ctrl = getattr(self, "quality_controller", None)
        if ctrl is None:
            return None
        cfg = self._config
        if getattr(self, "_force_full_lod", False):
            return {
                "tier": int(ctrl.LOD_TIERS - 1),
                "raymarch_steps": int(cfg.perf_max_raymarch_steps),
                "fractal_layers": int(cfg.perf_max_fractal_layers),
                "particle_count": int(cfg.perf_max_particle_count),
                "blur_taps": int(cfg.perf_max_blur_taps),
                "lighting_samples": int(cfg.perf_max_lighting_samples),
                "shadow_samples": int(cfg.perf_max_shadow_samples),
                "bloom_passes": int(cfg.perf_max_bloom_passes),
                "dof_samples": int(cfg.perf_max_dof_samples),
                "feedback_history": int(cfg.perf_max_feedback_history),
            }
        return {
            "tier": int(ctrl.lod_tier),
            "raymarch_steps": int(ctrl.raymarch_steps),
            "fractal_layers": int(ctrl.fractal_layers),
            "particle_count": int(ctrl.particle_count),
            "blur_taps": int(ctrl.blur_taps),
            "lighting_samples": int(ctrl.lighting_samples),
            "shadow_samples": int(ctrl.shadow_samples),
            "bloom_passes": int(ctrl.bloom_passes),
            "dof_samples": int(ctrl.dof_samples),
            "feedback_history": int(ctrl.feedback_history),
        }

    def _compute_module_fingerprint(self, genome: Any) -> str | None:
        """Compute a compact fingerprint from the genome's module selections.

        This is a no-GL fast path: it hashes the genome's module identity
        (field type, warp, palette, feedback, post list, and all params) to
        decide whether the currently-bound program already matches.  If so,
        the renderer skips source generation, compilation and linking.
        """
        try:
            sig_factory = getattr(genome, "shader_signature", None)
            sig = sig_factory() if sig_factory is not None else {}
            material = json.dumps(sig, sort_keys=True, default=str).encode()
            return hashlib.sha256(material).hexdigest()[:16]
        except (TypeError, ValueError, AttributeError, json.JSONDecodeError) as e:
            self._logger.debug("Module fingerprint failed: %s", e)
            return None

    def _snapshot_genome(self, genome: Any) -> Any:
        """Return a copy of ``genome`` for the async worker to read.

        Source generation only touches the phenotype (params / graph / modules),
        so a clone decouples the worker from any in-place mutation the evolution
        loop performs on the live genome while the worker runs. Falls back to
        the original genome if it cannot be copied.

        Returns:
            A copy of the genome, or the original if copying fails
        """
        try:
            clone = getattr(genome, "clone", None)
            if callable(clone):
                return clone()
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("Genome clone failed: %s", e)
        try:
            return copy.deepcopy(genome)
        except (TypeError, ValueError):
            return genome

    def _drain_async_shaders(self) -> None:
        """Upload any shaders whose source finished generating off-thread.

        Runs once per frame on the render thread (which owns the GL context).
        The GL compile/link is fast; the slow source generation already happened
        on the worker thread. Newly built programs are stored in the shader
        cache so the next lookup for that genome swaps to the fresh program.
        """
        compiler = self.async_shader_compiler
        if compiler is None:
            return

        def upload_fn(src: str) -> int:
            try:
                prog = self._compile_program(self.VERTEX_SHADER, src)
                if self.disk_cache is not None and prog:
                    try:
                        src_hash = _hash(src)
                        driver_id = self.disk_cache.driver._id if self.disk_cache.driver else ""
                        src_key = self.disk_cache._source_key(
                            src_hash, GL.GL_FRAGMENT_SHADER, driver_id=driver_id
                        )
                        self.disk_cache.put_source(
                            src_key,
                            src,
                            shader_type=GL.GL_FRAGMENT_SHADER,
                        )
                        binary = self.disk_cache.extract_binary(prog)
                        if binary:
                            bin_key = self.disk_cache._binary_key(src_hash, driver_id)
                            self.disk_cache.put_binary(bin_key, binary[1], binary[0])
                    except (GL.error.GLError, TypeError, ValueError, AttributeError) as e:
                        self._logger.debug("Disk cache store in async upload failed: %s", e)
                return prog
            except (GL.error.GLError, TypeError, ValueError, AttributeError, RuntimeError):
                return 0

        try:
            uploads = compiler.poll_ready(
                upload_fn,
                max_uploads=int(getattr(self._config, "async_shader_uploads_per_frame", 4)),
            )
        except Exception as e:
            self._logger.debug(f"Async shader drain failed: {e}")
            return
        for key, program in uploads:
            # If a program for this key already landed (e.g. a synchronous
            # score-time compile happened while the async build was in flight),
            # keep the existing one and drop this freshly-built duplicate rather
            # than churning the cache (allocate + immediate evict). Deletion is
            # deferred to the pending-delete queue so it runs in a valid context.
            existing = self.shader_cache.get(key)
            if existing is not None and existing != program:
                self.pending_delete.append(int(program))
                continue
            self.shader_cache.store(key, program)

    def _uniform_locations(self, program: int) -> dict[str, int]:
        """Return every uniform location this renderer uses for ``program``.

        ``glGetUniformLocation`` is a driver round-trip, and this renderer
        asks for the same ~60 names on every program switch (mutation, LOD
        change, fitness scoring). Locations are stable for the lifetime of a
        program object, so they are memoized per program id. Entries are
        dropped in :meth:`_delete_program` because GL recycles program names:
        a stale entry would otherwise hand back locations belonging to the
        program that inherits the id next.
        """
        cached = self._uniform_loc_cache.get(program)
        if cached is None:
            cached = {name: GL.glGetUniformLocation(program, name) for name in self.UNIFORM_NAMES}
            # Programs are bounded by the shader cache, but the cache can be
            # cleared and rebuilt repeatedly; keep a hard ceiling so a long
            # session cannot grow this dict without bound.
            if len(self._uniform_loc_cache) >= self.UNIFORM_LOC_CACHE_MAX:
                self._uniform_loc_cache.clear()
            self._uniform_loc_cache[program] = cached
        return cached

    def _set_program(self, program: int | None) -> None:
        """Bind ``program`` as the active program and refresh uniform locations.

        Programs are cached so the GL program object is reused; only the
        uniform-location lookups need refreshing when switching programs. The
        active program is "protected" so the cache never evicts/deletes it
        while it is bound.
        """
        if program is None or program == self._program:
            return
        self._program = int(program)
        self.shader_cache.protect(self._program)
        locs = self._uniform_locations(self._program)

        self._loc_time = locs["u_time"]
        self._loc_res = locs["u_resolution"]
        # Adaptive renderer complexity: runtime quality scalar (0..1). Present
        # in the fallback ShaderFactory shaders that scale their loops live.
        self._loc_quality = locs["u_quality"]
        # Adaptive renderer complexity: explicit loop bounds for all quality knobs.
        self._loc_particle_count = locs["u_particle_count"]
        self._loc_blur_taps = locs["u_blur_taps"]
        self._loc_lighting_samples = locs["u_lighting_samples"]
        self._loc_shadow_samples = locs["u_shadow_samples"]
        self._loc_bloom_passes = locs["u_bloom_passes"]
        self._loc_dof_samples = locs["u_dof_samples"]
        self._loc_feedback_history = locs["u_feedback_history"]

        # ModularShaderFactory uniforms
        self._loc_bass = locs["bass"]
        self._loc_mid = locs["mid"]
        self._loc_treble = locs["treble"]
        self._loc_beat = locs["beat"]
        self._loc_beat_phase = locs["beat_phase"]
        self._loc_energy = locs["energy"]
        self._loc_previous_frame = locs["previous_frame"]

        # Legacy uniforms (may not exist in modular shaders)
        self._loc_audio = locs["u_audio"]
        self._loc_prev = locs["u_prev_frame"]
        self._loc_fb_alpha = locs["u_feedback_alpha"]
        self._loc_brightness = locs["u_brightness"]

        # Camera organism uniforms (dynamic per-frame camera state)
        self._camera_uniform_locs.clear()
        for name in self.CAMERA_UNIFORM_NAMES:
            loc = locs[name]
            if loc >= 0:
                self._camera_uniform_locs[name] = loc

        # Music DNA uniforms (optional)
        self._loc_md_bpm = locs["md_bpm"]
        self._loc_md_energy = locs["md_energy"]
        self._loc_md_danceability = locs["md_danceability"]
        self._loc_md_beat_strength = locs["md_beat_strength"]
        self._loc_md_spectral_centroid = locs["md_spectral_centroid"]
        self._loc_md_harmonic_complexity = locs["md_harmonic_complexity"]
        self._loc_md_dynamic_range = locs["md_dynamic_range"]
        self._loc_md_key = locs["md_key"]
        self._loc_md_mood = locs["md_mood"]

        # Animation uniforms (Milkdrop-style per-frame animation)
        self._anim_uniform_locs = {}
        anim_names = [
            "anim_zoom",
            "anim_rot",
            "anim_cx",
            "anim_cy",
            "anim_dx",
            "anim_dy",
            "anim_sx",
            "anim_sy",
            "anim_warp",
            "anim_wave_r",
            "anim_wave_g",
            "anim_wave_b",
            "anim_wave_x",
            "anim_wave_y",
            "anim_ob_size",
            "anim_ob_r",
            "anim_ob_g",
            "anim_ob_b",
            "anim_ob_a",
            "anim_ib_size",
            "anim_ib_r",
            "anim_ib_g",
            "anim_ib_b",
            "anim_ib_a",
            "anim_mv_x",
            "anim_mv_y",
            "anim_mv_l",
            "anim_mv_r",
            "anim_mv_g",
            "anim_mv_b",
            "anim_mv_a",
        ]
        for name in anim_names:
            loc = locs.get(name, -1)
            if loc >= 0:
                self._anim_uniform_locs[name] = loc

    def _delete_program(self, program: int | None) -> None:
        """Queue a compiled GL program for deletion during the next render.

        Used as the :class:`ShaderCache` ``on_evict`` callback. Deferring
        deletion avoids ``GLError: invalid operation`` when the cache evicts
        outside an active GTK GLArea context.
        """
        if not program:
            return
        self.pending_delete.append(int(program))
        # Drop memoized locations: GL recycles program names, so keeping them
        # would return locations that belong to whatever program is created
        # with this id next.
        self._uniform_loc_cache.pop(int(program), None)

