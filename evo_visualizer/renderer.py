#!/usr/bin/env python3
from __future__ import annotations

import logging
import random
import sys
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gi

gi.require_version("Gtk", "4.0")

from gi.repository import Gtk  # noqa: E402
from OpenGL import GL  # noqa: E402

from engine.systems.audio_system import AudioSystem  # noqa: E402
from evo.genome_base import ShaderCache  # noqa: E402
from evo.gl.shader_disk_cache import ShaderDiskCache  # noqa: E402
from evo.modular_shader_factory import ModularShaderFactory  # noqa: E402
from evo.modules.module_source_cache import ModuleSourceCache  # noqa: E402
from evo.pipeline_genome import PipelineGenome  # noqa: E402
from evo_bio.gene_usage_tracking import GeneUsageTracker, MutationOperatorTracker  # noqa: E402
from evo_bio.music_pressure import MusicPressure, MusicSignature  # noqa: E402
from evo_renderer.evolution_memory import EvolutionMemory  # noqa: E402
from evo_visualizer.config import EvoConfig  # noqa: E402
from evo_visualizer.constants import (  # noqa: E402
    QUAD_VERTEX_COUNT,
)
from evo_visualizer.ecosystem import (  # noqa: E402
    EnhancedSpatialEcosystem,
    NicheManager,
)
from evo_visualizer.effects import EffectManager  # noqa: E402
from evo_visualizer.folder_visualizer import FolderVisualizer  # noqa: E402
from evo_visualizer.genome_params import (  # noqa: E402
    get_field_genome,
)
from evo_visualizer.gpu_pool import (  # noqa: E402
    AdaptiveHistoryController,
    FboPool,
    GpuMemoryBudget,
    ReplayRingBuffer,
)
from evo_visualizer.gpu_primitives import (  # noqa: E402
    FrustumCuller,
    GpuTimerQuery,
    PersistentSSBO,
    ShaderBinaryCache,
    TextureAtlasPacker,
)
from evo_visualizer.multi_pass import (  # noqa: E402
    CompetitionRenderer,
    MultiPassPipeline,
    RegionBasedRenderer,
)
from evo_visualizer.multi_res import MultiResolutionEvolution  # noqa: E402
from evo_visualizer.perf import AsyncReadback, AsyncShaderCompiler  # noqa: E402
from evo_visualizer.population import MemoryDNA, Population  # noqa: E402
from evo_visualizer.renderer_evolution import EvolutionMixin  # noqa: E402
from evo_visualizer.renderer_fitness import FitnessMixin  # noqa: E402
from evo_visualizer.renderer_shaders import ShaderProgramMixin  # noqa: E402
from evo_visualizer.renderer_spatial import SpatialRenderMixin  # noqa: E402
from evo_visualizer.renderer_support import (  # noqa: E402
    AudioState,
    FeedbackBuffer,
    FitnessEvaluator,
    GeneFitnessTracker,
    MutationHeatmap,
)
from evo_visualizer.renderer_uniforms import RenderUniformsMixin  # noqa: E402
from evo_visualizer.renderer_views import ViewModesMixin  # noqa: E402
from evo_visualizer.scene3d import Scene3DRenderer  # noqa: E402
from evo_visualizer.shader_graph import ShaderGraphGenome  # noqa: E402

logger = logging.getLogger(__name__)



class EvoRenderer(
    Gtk.GLArea,
    FitnessMixin,
    EvolutionMixin,
    SpatialRenderMixin,
    ShaderProgramMixin,
    RenderUniformsMixin,
    ViewModesMixin,
):
    """Real-time evolutionary visual renderer using OpenGL and GTK.

    Features:
      - Real-time shader generation from evolving genome parameters
      - Feedback-based rendering with ping-pong buffers
      - Audio-reactive effects
      - Human feedback steering (like/dislike)
      - Automatic view toggling driven by system state
    """

    VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 position;
layout(location = 1) in vec2 texcoord;
out vec2 v_uv;
void main(){
    v_uv = texcoord;
    gl_Position = vec4(position, 0.0, 1.0);
}
"""

    CAMERA_ORGANISM_FRAG = """
#version 330 core
in vec2 v_uv;
out vec4 fragColor;
uniform float u_time;
uniform vec2 u_resolution;
uniform vec3 u_tint;
uniform float u_energy;
uniform vec2 u_territory_min;
uniform vec2 u_territory_size;

void main(){
    vec2 uv = v_uv;
    float aspect = u_resolution.x / max(u_resolution.y, 1.0);
    vec2 p = (uv - 0.5) * vec2(aspect, 1.0);

    float b = 0.0;
    float cl = 0.12;
    float th = 0.0025;

    vec2 corners[4];
    corners[0] = vec2(-0.35,  0.28);
    corners[1] = vec2( 0.35,  0.28);
    corners[2] = vec2(-0.35, -0.28);
    corners[3] = vec2( 0.35, -0.28);

    vec2 dirs[4];
    dirs[0] = vec2( 1.0, -1.0);
    dirs[1] = vec2(-1.0, -1.0);
    dirs[2] = vec2( 1.0,  1.0);
    dirs[3] = vec2(-1.0,  1.0);

    for (int i = 0; i < 4; i++) {
        vec2 d = (p - corners[i]) * dirs[i];
        float h = step(abs(d.x), th) * step(0.0, d.y) * step(d.y, cl);
        float v = step(abs(d.y), th) * step(0.0, d.x) * step(d.x, cl);
        b = max(b, max(h, v));
    }

    float focus = 1.0 - smoothstep(0.0, 0.015, length(p));
    float track = step(abs(p.y), 0.0015) * step(abs(p.x), 0.25);

    float pulse = 0.7 + 0.3 * sin(u_time * 3.0);
    vec3 col = u_tint * (b * 0.9 + focus * 0.6 * pulse + track * 0.35);
    float alpha = max(b * 0.85, max(focus * 0.6 * pulse, track * 0.45));
    alpha *= 0.4 + 0.6 * u_energy;

    fragColor = vec4(col, alpha);
}
"""

    CAMERA_UNIFORM_NAMES = (
        "k_camera_speed",
        "k_camera_orbit",
        "k_camera_depth",
        "k_camera_roll",
        "k_camera_fov",
        "k_depth_scale",
        "k_ray_steps",
        "k_fog_density",
        "k_dimension",
        "k_camera_focus",
        "k_camera_aperture",
        "k_camera_exposure",
        "k_camera_autoexp",
        "k_camera_shake",
        "k_camera_shake_freq",
        "k_camera_tracking",
        "k_camera_framing",
        "k_camera_headroom",
        "k_camera_school",
        "k_camera_shot_length",
        "k_camera_transition",
        "k_camera_crane",
        "k_camera_parallax",
        "k_camera_drift",
        "k_camera_focus_pull",
        "k_camera_handheld",
        "k_camera_dolly",
        "k_camera_pan",
        "k_camera_tilt",
        "k_camera_x",
        "k_camera_y",
        "k_camera_z",
        "k_camera_vx",
        "k_camera_vy",
        "k_camera_vz",
    )

    UNIFORM_NAMES = (
        "u_time",
        "u_resolution",
        "u_quality",
        "u_particle_count",
        "u_blur_taps",
        "u_lighting_samples",
        "u_shadow_samples",
        "u_bloom_passes",
        "u_dof_samples",
        "u_feedback_history",
        "bass",
        "mid",
        "treble",
        "beat",
        "beat_phase",
        "energy",
        "previous_frame",
        "u_audio",
        "u_prev_frame",
        "u_feedback_alpha",
        "u_brightness",
        "md_bpm",
        "md_energy",
        "md_danceability",
        "md_beat_strength",
        "md_spectral_centroid",
        "md_harmonic_complexity",
        "md_dynamic_range",
        "md_key",
        "md_mood",
        *CAMERA_UNIFORM_NAMES,
    )

    # Ceiling for the per-program uniform-location memo. Programs are already
    # bounded by the shader cache, so this only guards against a cache that is
    # repeatedly cleared and rebuilt.
    UNIFORM_LOC_CACHE_MAX = 512

    def __init__(self, config: EvoConfig):
        """Initialize renderer.

        Args:
            config: EvoConfig instance with renderer parameters
        """
        super().__init__()

        self._config = config
        self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        # Cache for frequently accessed config values to avoid repeated getattr calls
        self._config_cache: dict[str, Any] = {}
        # Performance timing for debugging
        # Values are ring buffers (deque(maxlen=100)) so the per-frame
        # _perf_timer finally-block never reallocates or slices a list.
        self._perf_timers: dict[str, deque[float]] = {}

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

        self.genome = ShaderGraphGenome()
        self.module_source_cache = ModuleSourceCache()
        self.shader_factory = ModularShaderFactory()
        self.shader_factory.source_cache = self.module_source_cache
        # on_evict releases the GL program so evicted entries do not leak on the
        # GPU (the root cause of the OOM). The cache never evicts the program
        # currently bound because _set_program calls shader_cache.protect().
        cfg = self._config
        self.shader_cache = ShaderCache(
            max_size=int(getattr(cfg, "shader_cache_max_size", 128)),
            on_evict=self._delete_program,
        )

        try:
            # Constructed only; init_gl() is deferred to on_realize() after the
            # GL context is current. Calling it here would run without a
            # context and silently disable the cache.
            self.disk_cache = ShaderDiskCache(Path(".shader_cache"), max_size=256)
            self._disk_cache_needs_init = True
        except (OSError, PermissionError, RuntimeError) as exc:
            self._logger.debug("Shader disk cache unavailable: %s", exc)
            self.disk_cache = None
            self._disk_cache_needs_init = False
        except Exception as exc:
            self._logger.warning("Unexpected error initializing shader disk cache: %s", exc)
            self.disk_cache = None
            self._disk_cache_needs_init = False

        # Spec 6: asynchronous shader compilation. The CPU-heavy GLSL source
        # generation runs on a worker thread; the fast GL upload + swap happens
        # on the render thread once the source is ready (see _get_program /
        # _drain_async_shaders). While a program is still compiling the caller
        # keeps rendering the organism's previous program, so live mutations
        # never freeze the visuals.
        self.async_shader_compiler: AsyncShaderCompiler | None = None
        if self._config_get("enable_async_shader_compile", True, bool):
            self.async_shader_compiler = AsyncShaderCompiler(
                max_pending=self._config_get("async_shader_max_pending", 64, int),
            )

        self.audio = AudioState()
        self._audio_system = AudioSystem()
        self._preference_bias = 0.0

        self._population_view = False
        self._heatmap_view = False
        # Set by build_heatmap_overlay(): the Cairo drawing area stacked on top
        # of this GLArea. Gtk.GLArea cannot host Cairo children, so the mutation
        # heatmap is only drawn when the host wraps the renderer.
        self._heatmap_drawing_area: Gtk.DrawingArea | None = None
        self._heatmap_ctx_warned = False
        self._competition_view = False
        self._multi_res_pyramid_view = False

        self._vao: int | None = None
        self._vbo: int | None = None
        self._program: int | None = None
        self._last_module_fingerprint: str | None = None
        # deque, not list: on_render() drains this every frame with popleft()
        # (O(1)); a list + pop(0) would make the drain O(n^2) when shader
        # evolution queues bursts of program deletions.
        self.pending_delete: deque = deque()
        # Memoized uniform locations per GL program id; see _uniform_locations.
        self._uniform_loc_cache: dict[int, dict[str, int]] = {}
        self.gl_ready = False
        self._tick_id: int | None = None
        # Set while a render is queued but not yet emitted; lets callers
        # coalesce queue_render() requests into at most one per frame.
        self._render_pending: bool = False
        self._last_glarea_w: int = 0
        self._last_glarea_h: int = 0

        self._vein_vbo: int | None = None
        self._vein_vao: int | None = None
        self._vein_topo_version: int = -1
        self._vein_draw_groups: list[tuple[int, int, tuple[float, float, float]]] = []

        self._loc_time = -1
        self._loc_res = -1
        self._loc_audio = -1  # legacy (unused in modular)
        self._loc_prev = -1  # legacy (unused in modular)
        self._loc_fb_alpha = -1  # legacy (unused in modular)
        self._loc_brightness = -1  # legacy (unused in modular)

        self._loc_bass = -1
        self._loc_mid = -1
        self._loc_treble = -1
        self._loc_beat = -1
        self._loc_beat_phase = -1
        self._loc_energy = -1
        self._loc_previous_frame = -1

        # Music DNA uniforms
        self._loc_md_bpm = -1
        self._loc_md_energy = -1
        self._loc_md_danceability = -1
        self._loc_md_beat_strength = -1
        self._loc_md_spectral_centroid = -1
        self._loc_md_harmonic_complexity = -1
        self._loc_md_dynamic_range = -1
        self._loc_md_key = -1
        self._loc_md_mood = -1

        # Shared GPU object pool (texture + framebuffer pooling). A single
        # bounded pool backs the feedback ping-pong pair, the persistent-world
        # textures and any replay passes, so resize storms and new organisms
        # reuse GL objects instead of leaking a fresh pair each time.
        self._fbo_pool: FboPool | None = None
        if self._config_get("enable_fbo_pool", True, bool):
            try:
                self._fbo_pool = FboPool()
            except (RuntimeError, MemoryError, OSError) as e:
                self._logger.warning("FBO pool unavailable, using direct alloc: %s", e)
                self._fbo_pool = None
            except Exception as e:
                self._logger.warning("Unexpected error initializing FBO pool: %s", e)
                self._fbo_pool = None

        self.feedback = FeedbackBuffer(
            self._config.feedback_res,
            history=self._config.feedback_history,
            pool=self._fbo_pool,
        )
        self._start_time = time.time()
        self._generation = 0  # renderer-level evolution step counter (logging only)

        # Multi-pass render pass pipeline (adaptive render passes).
        self._mp_pipeline: MultiPassPipeline | None = None
        # Competition rendering: render top N organisms, blend, compete, replace.
        self._competition_renderer: CompetitionRenderer | None = None
        self._competition_n: int = 8
        # Region-based rendering: ecosystem paints the screen together.
        self._region_renderer: RegionBasedRenderer | None = None
        self._region_view: bool = self._config_get("enable_region_rendering", False, bool)

        # Environmental niche manager
        self._niche_manager: NicheManager | None = None
        if self._config_get("enable_niches", True, bool) and self._config_get(
            "enable_region_rendering", False, bool
        ):
            self._niche_manager = NicheManager(
                count=self._config_get("region_count", 5, int),
                layout=self._config_get("niche_layout", "stripes", str),
            )

        # Population system
        self.population = Population(
            size=self._config.population_size,
            crossover_rate=self._config.crossover_rate,
            genome_factory=lambda: type(self.genome)(),
            elite_fraction=self._config.elite_fraction,
            tournament_size=self._config.tournament_size,
            immigration_rate=getattr(self._config, "immigration_rate", 0.02),
            speciation_mate_rate=getattr(
                self._config, "speciation_mate_rate", 0.5
            ),
        )
        # Keep Population[0] in sync with the renderer's current genome.
        self.population.organisms[0] = self.genome

        # Multi-resolution evolution (optional faster pyramid).
        self._multi_res: MultiResolutionEvolution | None = None
        if self._config_get("enable_multi_resolution_evolution", False, bool):
            try:
                self._multi_res = MultiResolutionEvolution(self, init_gl=False)
                self._logger.info("Multi-resolution evolution enabled")
            except (ImportError, AttributeError, RuntimeError) as exc:
                self._logger.warning("Multi-res init failed: %s", exc)
            except Exception as exc:
                self._logger.warning(
                    "Unexpected error initializing multi-resolution evolution: %s", exc
                )

        # Fitness and lineage
        self.fitness_evaluator = FitnessEvaluator(res=self._config.fitness_image_res)
        self.gene_fitness_tracker = GeneFitnessTracker()
        self.mutation_heatmap = MutationHeatmap()
        self.gene_usage_tracker = GeneUsageTracker()
        self.mutation_op_tracker = MutationOperatorTracker()
        self.memory_dna = MemoryDNA(
            preset_dir=self._config.preset_dir / "lineage" if self._config.preset_dir else None
        )
        self._previous_image: bytes | None = None
        self._previous_frames: deque = deque(maxlen=8)
        self._previous_fitness_tex: int | None = None
        # Spec 28: replay events stored in a *bounded* ring so a long session
        # cannot accumulate an unbounded list of encoded replay frames. The
        # adaptive controller shrinks this ring under memory pressure.
        self._replay = ReplayRingBuffer(maxlen=self._config_get("replay_max_frames", 256, int))
        self._fitness_readback: AsyncReadback | None = None
        self._fitness_fbo: int | None = None
        self._fitness_tex: int | None = None

        # Ecosystem memory
        self.ecosystem_memory: EvolutionMemory | None = None
        self._music_pattern_interval_secs = 15.0
        self._last_music_pattern_ts = time.time()
        self._dream_active = False
        self._current_music_sig: MusicSignature | None = None
        self._current_music_dna: Any | None = None
        self._music_pressure: MusicPressure | None = None
        self._last_beat_mutation_ts: float = 0.0
        self._last_beat_transition_ts: float = 0.0
        self._last_beat_evolution_ts: float = 0.0
        self._beat_evolution_cooldown: float = 2.0
        self._last_micro_evolution_ts: float = 0.0
        self._micro_evolution_interval: float = 0.05
        self._last_migration_ts: float = 0.0
        self._last_full_fitness_ts: float = 0.0
        # Automatic toggle state (replaces keyboard controls)
        self._auto_toggle_step: int = 0
        self._last_auto_mode_ts: float = 0.0
        self._last_auto_blend_ts: float = 0.0
        self._last_auto_toggle_ts: float = 0.0
        # Throttle for the spatial champion -> visual genome gene sync (the
        # copy can invalidate the active shader, so it must not run per frame).
        self._last_spatial_sync_ts: float = 0.0
        self._auto_toggle_interval: float = 15.0
        self._full_fitness_interval: float = 5.0
        self._last_scene_entropy: float = 0.5
        self._last_scene_motion: float = 0.0
        self._last_novelty: float = 0.0
        self._recent_births: list[tuple[float, float, float]] = []

        # Beat-driven smooth transitions
        self._beat_transition_target: Any = None
        self._beat_transition_progress: float = 0.0
        self._beat_transition_duration: float = 0.5  # seconds
        self._beat_transition_start_ts: float = 0.0

        # Dynamic mutation scheduling (spec 13) runtime state.
        self._ema_fps: float = self._config_get("schedule_fps_target", 60.0, float)
        self._ema_gpu_load: float = 0.4
        self._ema_audio_energy: float = 0.0
        self._best_fitness_ema: float = 0.0
        self._fitness_stagnation: float = 0.0  # 0..1, 1 == fully stalled
        self._last_best_fitness: float = 0.0
        self._scheduled_mutations_per_frame: float = self._config_get(
            "steady_state_mutations_per_frame", 2.0, float
        )

        # Throttled diversity / species signals for the dynamic mutation
        # scheduler.  _population_diversity() is O(n²) and _species_count() is
        # O(n), but their output feeds the EMA-smoothed mutation rate, so
        # recomputing every frame is pure overhead.  The cache is invalidated
        # whenever the population is structurally modified (see
        # _invalidate_evolution_cache).
        self._diversity_cache: float | None = None
        self._species_cache: int | None = None
        self._diversity_frame_counter: int = 0
        # Per-frame memo of organism-pair phenotype distances. Selection asks
        # for the same pairs dozens of times per frame while ``distance()``
        # rebuilds node/edge histograms on every call. Entries hold strong
        # references and verify identity, so a recycled ``id()`` can never
        # return a stale value. Cleared by ``_invalidate_population_cache``.
        self._pairwise_dist: dict | None = None

        # Round-robin visual fitness rescore: one population organism per
        # ``fitness_visual_rescore_interval`` frames is re-measured through
        # the pixel fitness path so stored objectives converge to the same
        # scale the champion is scored on every frame.
        self._visual_rescore_tick: int = 0
        self._visual_rescore_idx: int = 0

        # Adaptive renderer complexity: one controller drives every expensive
        # knob (ray steps, FBM layers, particles, bloom, DoF, feedback,
        # internal scale) together from a single measured-frame-time budget.
        self.quality_controller: Any | None = None
        if self._config_get("enable_adaptive_complexity", True, bool):
            try:
                from evo_visualizer.perf import AdaptiveQualityController

                self.quality_controller = AdaptiveQualityController(self._config)
                self._logger.info("Adaptive renderer complexity enabled")
            except (ImportError, AttributeError, RuntimeError) as e:
                self._logger.warning("Adaptive complexity init failed: %s", e)
                self.quality_controller = None
            except Exception as e:
                self._logger.warning("Unexpected error initializing adaptive complexity: %s", e)
                self.quality_controller = None
        # Uniform location cache for the shared quality uniform (per program).
        self._loc_quality: int = -1
        # Adaptive-complexity loop-bound uniforms; refreshed by _set_program.
        self._loc_particle_count: int = -1
        self._loc_blur_taps: int = -1
        self._loc_lighting_samples: int = -1
        self._loc_shadow_samples: int = -1
        self._loc_bloom_passes: int = -1
        self._loc_dof_samples: int = -1
        self._loc_feedback_history: int = -1
        # When True, _current_lod / _get_program force the maximum LOD tier so
        # fitness scoring is not biased by the live frame-time quality budget.
        self._force_full_lod: bool = False

        if self._config_get("enable_ecosystem_memory", False, bool):
            self.ecosystem_memory = EvolutionMemory(db_path=self._config.memory_db_path)
            self.ecosystem_memory.load_world_dna()
            self._logger.info("Ecosystem memory enabled")

        # Connect GTK signals
        self.connect("realize", self.on_realize)
        self.connect("unrealize", self.on_unrealize)
        self.connect("render", self.on_render)
        self.connect("resize", self._on_glarea_resize)
        self._glarea_w = 0
        self._glarea_h = 0

        # Spatial ecosystem (specs 46-60)
        # The ecosystem is created when either the 2D territorial spatial
        # renderer OR the 3D scene renderer needs organism data.  The
        # ``_spatial_active`` flag controls only the 2D territorial rendering
        # path; the 3D scene uses the same ecosystem but renders organisms as
        # instanced billboards in a perspective scene.
        self.ecosystem: EnhancedSpatialEcosystem | None = None
        self._spatial_active = self._config_get("enable_spatial_ecosystem", False, bool)
        _need_ecosystem = self._spatial_active or self._config_get(
            "enable_3d_scene", True, bool
        )
        if _need_ecosystem:
            try:
                self.ecosystem = EnhancedSpatialEcosystem(self._config)
                self._logger.info(
                    "Spatial ecosystem enabled: %d organisms, %d species",
                    len(self.ecosystem.organisms),
                    len(self.ecosystem.species),
                )
            except (ImportError, AttributeError, RuntimeError, MemoryError) as e:
                self._logger.error("Spatial ecosystem init failed: %s", e)
                self.ecosystem = None
                self._spatial_active = False
            except Exception as e:
                self._logger.error("Unexpected error initializing spatial ecosystem: %s", e)
                self.ecosystem = None
                self._spatial_active = False
        self._eco_programs: dict[str, int] = {}
        self._eco_loc: dict[int, dict[str, int]] = {}
        self._eco_used: dict[str, int] = {}
        self._resource_tex: int | None = None
        self._resource_tex_size: tuple[int, int] = (0, 0)
        # True 3D resource volume (GL_TEXTURE_3D) sampled at organism depth.
        self._resource_vol_tex: int | None = None
        self._resource_vol_size: tuple[int, int, int] = (0, 0, 0)
        # 31 per-organism map atlas (food/pheromone/danger/territory).
        self._org_map_tex: int | None = None
        self._org_map_size: tuple[int, int] = (0, 0)
        self._last_frame_ts = time.time()
        self._cur_eco_prog: int | None = None

        # Frustum culler for spatial culling.  Uses an explicit identity MVP
        # since the 2D evolutionary renderer has no camera projection matrix.
        # Avoids deprecated GL_MODELVIEW_PROJECTION_MATRIX queries.
        self.frustum = FrustumCuller()
        self.frustum.set_mvp([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # fmt: skip

        # Voronoi cache for spatial layout computation
        self._voronoi_cache: dict[tuple, list] = {}

        # ------------------------------------------------------------------
        # Evolving post-effects (``effects/*.frag`` shaders).  The manager
        # owns its own scene + ping-pong targets; the final screen pass is
        # routed through it so effects composite over whatever the genome
        # produced, without touching the genome's own feedback buffer.
        # ------------------------------------------------------------------
        self._effects: EffectManager | None = None

        # ------------------------------------------------------------------
        # Folder visualiser (``shaders/`` + ``effects/`` + ``textures/``).
        # Opt-in mode: a full-screen shader pool from ``shaders/`` forms the
        # base layer and the EffectManager composites the evolving
        # ``effects/`` post chain on top.
        # ------------------------------------------------------------------
        self._folder_viz: FolderVisualizer | None = None

        # ------------------------------------------------------------------
        # Performance optimizations (spec items)
        # ------------------------------------------------------------------
        # Shader binary cache: fast path for programs already extracted by a
        # previous session / earlier in this process.  The per-organism
        # `_get_eco_program` consults it before falling back to source compile.
        self._perf_shader_bin_cache = ShaderBinaryCache(max_entries=512)
        # Persistent SSBO for per-organism parameters (probe only; the direct
        # render loop in _render_spatial binds it when available).
        self._perf_org_ssbo = PersistentSSBO(max_organisms=64, floats_per_org=16)
        # GPU timer queries for per-organism cost measurement.
        self._perf_gpu_timer = GpuTimerQuery(max_queries=128)
        # Texture atlas packer for the per-organism map atlas (food/pheromone/
        # danger/territory).  Initialized in on_realize() and reused for the
        # life of the GL context.
        self._perf_atlas_packer = TextureAtlasPacker(max_tiles=256, tile_res=16)

        # Feature 6: Multi-species extensions
        self.multi_species: Any | None = None
        self._parasite_system: Any | None = None
        if self._config_get("enable_multi_species", False, bool) and self.ecosystem is not None:
            try:
                from evo_visualizer.multi_species import MultiSpeciesEcosystem, ParasiteSystem

                self.multi_species = MultiSpeciesEcosystem(self.ecosystem, self._config)
                self._parasite_system = ParasiteSystem(self.ecosystem)
                self._logger.info("Multi-species renderer enabled")
            except (ImportError, AttributeError, RuntimeError) as e:
                self._logger.warning("Multi-species init failed: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing multi-species: %s", e)

        # Feature 7: GPU compute fitness
        self.gpu_compute: Any | None = None
        if self._config_get("enable_gpu_compute", False, bool):
            try:
                from evo_visualizer.gpu_compute import (
                    OUT_ENTROPY,
                    OUT_FITNESS,
                    OUT_MOTION,
                    OUT_NOVELTY,
                    ComputeShaderManager,
                )

                self.gpu_compute = ComputeShaderManager(res=self._config.fitness_image_res)
                self.OUT_FITNESS = OUT_FITNESS
                self.OUT_ENTROPY = OUT_ENTROPY
                self.OUT_MOTION = OUT_MOTION
                self.OUT_NOVELTY = OUT_NOVELTY
                self._logger.info("GPU compute fitness enabled")
            except (ImportError, AttributeError, RuntimeError, MemoryError) as e:
                self._logger.warning("GPU compute init failed: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing GPU compute: %s", e)

        # Feature 9: Dynamic shader graph (always enabled as primary renderer)
        self.shader_graph_genome: Any | None = None
        self.shader_graph_compiler: Any | None = None
        try:
            from evo_visualizer.shader_graph import ShaderGraphCompiler

            self.shader_graph_compiler = ShaderGraphCompiler()
            self._logger.info("Shader graph renderer enabled")
        except (ImportError, AttributeError, RuntimeError) as e:
            self._logger.warning("Shader graph init failed: %s", e)
        except Exception as e:
            self._logger.warning("Unexpected error initializing shader graph: %s", e)

        # Feature 10: Emergent camera
        self.camera_population: Any | None = None
        self._camera_uniform_locs: dict[str, int] = {}
        if self._config_get("enable_emergent_camera", False, bool):
            try:
                from evo_visualizer.camera import CameraPopulation

                self.camera_population = CameraPopulation(
                    size=self._config_get("camera_population_size", 16, int)
                )
                if self.ecosystem is not None:
                    for cam in self.camera_population.cameras:
                        cam.pos = [random.random(), random.random(), 0.0]
                        self.ecosystem.organisms.append(cam)
                    self._logger.info(
                        "Camera organisms added to ecosystem: %d cameras",
                        len(self.camera_population.cameras),
                    )
                self._logger.info("Emergent camera enabled")
            except (ImportError, AttributeError, RuntimeError) as e:
                self._logger.warning("Emergent camera init failed: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing emergent camera: %s", e)

        # 3D Ecosystem Scene: renders spatial organisms as instanced
        # billboards in a true 3D perspective scene driven by the emergent
        # camera.  Blended with the main shader output by audio energy.
        self.scene3d: Scene3DRenderer | None = None
        if self._config_get("enable_3d_scene", True, bool) and self.ecosystem is not None:
            try:
                self.scene3d = Scene3DRenderer(self._config, self._logger)
                self._logger.info("3D ecosystem scene enabled")
            except (ImportError, AttributeError, RuntimeError) as e:
                self._logger.warning("Scene3D init failed: %s", e)
                self.scene3d = None
            except Exception as e:
                self._logger.warning("Unexpected error initializing Scene3D: %s", e)
                self.scene3d = None

        # Adaptive history-length controller + proactive memory budget. These
        # drive the OOM-mitigation trims: when RSS climbs toward the budget the
        # history rings and lineage log shrink toward their floors, and the
        # shader cache is trimmed proportionally.
        self._adaptive_history = AdaptiveHistoryController()
        feedback_min = self._config_get("feedback_history_min", 0, int)
        feedback_max = self._config_get("feedback_history", 0, int)
        self._adaptive_history.add(
            "feedback_history",
            feedback_min,
            max(feedback_min, feedback_max),
        )
        self._adaptive_history.add(
            "replay",
            self._config_get("replay_max_frames_min", 32, int),
            self._config_get("replay_max_frames", 256, int),
        )
        self._adaptive_history.add(
            "lineage",
            self._config_get("lineage_max_records_min", 250, int),
            self._config_get("lineage_max_records", 2000, int),
        )
        self._adaptive_history.add(
            "novelty",
            self._config_get("novelty_history_min", 32, int),
            self._config_get("novelty_history_max", 200, int),
        )
        self._memory_budget = GpuMemoryBudget(
            threshold_mb=self._config_get("memory_budget_mb", 4096.0, float),
        )
        self._watchdog_ts = 0.0

        self._logger.info("EvoRenderer initialized with config: %s", asdict(config))

    def _config_get(
        self,
        key: str,
        default: Any = None,
        expected_type: type[Any] | None = None,
        use_cache: bool = True,
    ) -> Any:
        """Get a config value with optional type conversion and caching.

        This is a performance optimization to avoid repeated getattr calls
        and provides a single point for config access with type safety.

        Args:
            key: Configuration key name
            default: Default value if key not found
            expected_type: Optional type to convert the value to
            use_cache: Whether to cache the result (default True for frequently accessed values)

        Returns:
            The configuration value, converted to expected_type if provided
        """
        if use_cache and key in self._config_cache:
            return self._config_cache[key]

        value = getattr(self._config, key, default)
        if expected_type is not None and value is not None:
            try:
                if expected_type is bool:
                    value = bool(value)
                elif expected_type is int:
                    value = int(value)
                elif expected_type is float:
                    value = float(value)
                elif expected_type is str:
                    value = str(value)
            except (ValueError, TypeError):
                value = default

        if use_cache:
            self._config_cache[key] = value
        return value

    @contextmanager
    def _perf_timer(self, name: str, log_threshold_ms: float = 5.0):
        """Context manager for timing critical sections for performance debugging.

        Args:
            name: Name of the timed section
            log_threshold_ms: Only log if execution time exceeds this threshold (ms)

        Yields:
            None
        """
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            # deque(maxlen=100) evicts the oldest sample automatically on every
            # append, so this is a single O(1) operation with no per-frame list
            # reallocation or [-100:] slicing -- critical because _perf_timer
            # wraps nearly every block in the per-frame on_render() hot path.
            self._perf_timers.setdefault(name, deque(maxlen=100)).append(elapsed_ms)
            if elapsed_ms > log_threshold_ms:
                self._logger.debug("[PERF] %s took %.2f ms", name, elapsed_ms)

    def _get_perf_stats(self) -> dict[str, dict[str, float]]:
        """Get performance statistics for all tracked timers.

        Returns:
            Dictionary mapping timer names to stats (min, max, avg, count)
        """
        stats = {}
        for name, times in self._perf_timers.items():
            if not times:
                continue
            stats[name] = {
                "min_ms": min(times),
                "max_ms": max(times),
                "avg_ms": sum(times) / len(times),
                "count": len(times),
            }
        return stats

    def _log_perf_stats(self) -> None:
        """Log current performance statistics for debugging."""
        stats = self._get_perf_stats()
        if not stats:
            return
        self._logger.info("Performance statistics:")
        for name, data in sorted(stats.items()):
            self._logger.info(
                "  %s: avg=%.2fms min=%.2fms max=%.2fms count=%d",
                name,
                data["avg_ms"],
                data["min_ms"],
                data["max_ms"],
                data["count"],
            )

    def _clear_config_cache(self) -> None:
        """Clear the config cache. Call this when config values change dynamically."""
        self._config_cache.clear()
        self._logger.debug("Config cache cleared")

    def _get_field_genome(self, genome: Any = None) -> Any:
        """Return the primary field-pass ModularGenome from a PipelineGenome,
        or the genome itself if it's already a ModularGenome."""
        return get_field_genome(self.genome if genome is None else genome)

    def update_audio(
        self,
        audio_levels: dict[str, float],
        fft_samples: Any | None = None,
        sample_rate: float = 44100.0,
    ) -> None:
        """Update audio levels for reactive effects.

        Args:
            audio_levels: Dict with 'bass', 'mid', 'treb', 'beat' keys
            fft_samples: Optional numpy array of raw FFT / waveform data
                for deeper audio DNA analysis.
            sample_rate: Sampling rate of the raw audio (Hz).
        """
        self.audio.update_with_audio(audio_levels, fft_samples, sample_rate)
        if self._audio_system is not None:
            self._audio_system.update(
                {
                    "bass": float(audio_levels.get("bass", 0.0)),
                    "mid": float(audio_levels.get("mid", 0.0)),
                    "treble": float(audio_levels.get("treb", 0.0)),
                    "beat": float(audio_levels.get("beat", 0.0)),
                }
            )

    def on_realize(self, area: Gtk.GLArea) -> None:
        """Handle widget realization and GL initialization.

        Args:
            area: The GLArea widget
        """
        try:
            self.make_current()

            self._logger.info("OpenGL context made current")

            # The GL context is current here, so this is the safe place to
            # initialise the disk cache (constructor only built the object).
            if getattr(self, "disk_cache", None) is not None and getattr(
                self, "_disk_cache_needs_init", False
            ):
                try:
                    self.disk_cache.init_gl()
                except (RuntimeError, OSError, GL.error.GLError) as exc:
                    self._logger.debug("Shader disk cache unavailable: %s", exc)
                    self.disk_cache = None
                except Exception as exc:
                    self._logger.warning(
                        "Unexpected error initializing shader disk cache: %s", exc
                    )
                    self.disk_cache = None
                finally:
                    self._disk_cache_needs_init = False
            try:
                self._create_fullscreen_quad()
                self._logger.debug("Fullscreen quad created")
            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                self._logger.error("Failed to build fullscreen quad: %s", e)
                raise
            except Exception as e:
                self._logger.error("Unexpected error building fullscreen quad: %s", e)
                raise

            try:
                self.feedback.init_gl()
                self._logger.debug("Feedback buffer initialized")
            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                self._logger.error("Failed to init feedback buffer: %s", e)
                raise
            except Exception as e:
                self._logger.error("Unexpected error initializing feedback buffer: %s", e)
                raise

            try:
                if self._config_get("enable_effects", True, bool):
                    mgr = EffectManager(self._config, self._logger)
                    mgr.bind_compiler(
                        lambda vs, fs, key: self._compile_program(
                            vs, fs, cache_key=key
                        )
                    )
                    if mgr.enabled:
                        self._effects = mgr
                        self._logger.info("Evolving effects enabled: %s", mgr.status())
            except Exception as e:
                self._logger.warning("Effects init failed: %s", e)
                self._effects = None

            try:
                if self._config_get("enable_folder_visualizer", False, bool):
                    fv = FolderVisualizer(self._config, self._effects, self._logger)
                    fv.bind_compiler(
                        lambda vs, fs, key: self._compile_program(
                            vs, fs, cache_key=key
                        )
                    )
                    if fv.enabled:
                        self._folder_viz = fv
                        self._logger.info(
                            "Folder visualizer enabled: %s", fv.status()
                        )
            except Exception as e:
                self._logger.warning("Folder visualizer init failed: %s", e)
                self._folder_viz = None

            # 3D Ecosystem Scene: compile shaders, create SSBO/VAO/FBO.
            try:
                if self.scene3d is not None:
                    self.scene3d.init_gl(
                        lambda vs, fs, key: self._compile_program(
                            vs, fs, cache_key=key
                        )
                    )
                    if self.scene3d.enabled:
                        self._logger.info("Scene3D GL initialized")
            except Exception as e:
                self._logger.warning("Scene3D GL init failed: %s", e)
                self.scene3d = None

            try:
                if self._config_get("enable_visual_fitness", False, bool):
                    self._init_fitness_fbo()
            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                self._logger.warning("Fitness FBO init skipped: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing fitness FBO: %s", e)

            try:
                if self.gpu_compute is not None:
                    self.gpu_compute.init_gl()
                    self._logger.info("GPU compute fitness initialized")
            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                self._logger.warning("GPU compute init skipped: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing GPU compute: %s", e)

            try:
                if getattr(self, "_multi_res", None) is not None:
                    self._multi_res.init_gl()
                    self._logger.info("Multi-resolution evolution GL initialized")
            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                self._logger.warning("Multi-res GL init skipped: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing multi-res GL: %s", e)

            try:
                frag = self._gen_frag_source(self.genome)
                self._recompile_fragment_shader(frag, self.genome)
                self._logger.info("Initial shader compiled successfully")
            except (GL.error.GLError, RuntimeError, ValueError) as e:
                self._logger.error("Failed to compile initial shader: %s", e)
                raise
            except Exception as e:
                self._logger.error("Unexpected error compiling initial shader: %s", e)
                raise

            try:
                self._ensure_mp_pipeline()
            except (RuntimeError, AttributeError) as e:
                self._logger.warning("Multi-pass init skipped: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error initializing multi-pass: %s", e)

            # Spec 6: start the async shader-compilation worker now that the GL
            # context exists. Subsequent mutations queue their GLSL source build
            # here instead of stalling the render thread.
            if self.async_shader_compiler is not None:
                try:
                    self.async_shader_compiler.start()
                    self._logger.info("Async shader compiler started")
                except (RuntimeError, OSError) as e:
                    self._logger.warning("Async shader compiler start failed: %s", e)
                    self.async_shader_compiler = None
                except Exception as e:
                    self._logger.warning("Unexpected error starting async shader compiler: %s", e)
                    self.async_shader_compiler = None

            try:
                if self.ecosystem is not None:
                    self._init_resource_texture()
                    # Initialise the per-organism map atlas so _upload_org_map_atlas
                    # can pack tiles instead of allocating a fresh texture each
                    # frame.  The packer is a persistent GL object; init it
                    # once here and reuse it for the life of the context.
                    if getattr(self, "_perf_atlas_packer", None) is not None:
                        try:
                            self._perf_atlas_packer.init_gl()
                            self._atlas_packer = self._perf_atlas_packer
                            self._logger.debug("Organism map atlas packer initialized")
                        except (GL.error.GLError, RuntimeError, MemoryError) as e:
                            self._logger.debug("Atlas packer init failed: %s", e)
                        except Exception as e:
                            self._logger.debug("Unexpected error initializing atlas packer: %s", e)
            except Exception as e:
                self._logger.warning(f"Resource texture init skipped: {e}")

            self.gl_ready = True

            if self._tick_id is None:
                self._tick_id = self.add_tick_callback(self._on_tick)
                self._logger.debug("Tick callback registered")

            self.queue_render_once()

        except Exception as e:
            self._logger.critical(f"Realization failed: {e}")
            self.gl_ready = False

    def queue_render_once(self) -> None:
        """Queue a render only if one isn't already pending.

        GTK coalesces repeated ``queue_render()`` calls anyway, but going
        through this flag keeps the bookkeeping explicit and avoids
        scheduling work when a frame is already on its way — which is what
        produced the occasional duplicate-present frame-timing warning.
        """
        if self._render_pending:
            return
        self._render_pending = True
        self.queue_render()

    def _on_tick(self, widget: Gtk.GLArea, frame_clock) -> bool:
        """Tick callback to request continuous redraws.

        Without this GTK only repaints on resize/realize, freezing the output.

        Args:
            widget: The GLArea widget
            frame_clock: Frame clock (unused)

        Returns:
            True to continue receiving ticks
        """
        # Call queue_render() directly rather than queue_render_once():
        # _render_pending is only cleared inside on_render(), so if GTK drops
        # a queued frame (realize/map race, unmapped widget) the flag wedges
        # True and every later queue_render_once() is suppressed forever —
        # the visualizer freezes after at most one frame. GTK already
        # coalesces queue_render() calls internally, so the extra flag buys
        # nothing here.
        self.queue_render()
        return True

    # ------------------------------------------------------------------
    # Spatial ecosystem rendering (specs 46-60)
    # ------------------------------------------------------------------

    def toggle_gpu_compute(self) -> None:
        self._config.enable_gpu_compute = not self._config.enable_gpu_compute
        self._logger.info(f"GPU compute {'on' if self._config.enable_gpu_compute else 'off'}")
        self.queue_render_once()

    def toggle_dynamic_shader(self) -> None:
        self._config.enable_dynamic_shader_graph = not self._config.enable_dynamic_shader_graph
        self._logger.info(
            f"Dynamic shader graph {'on' if self._config.enable_dynamic_shader_graph else 'off'}"
        )
        self.queue_render_once()

    def toggle_multi_species(self) -> None:
        self._config.enable_multi_species = not self._config.enable_multi_species
        self._logger.info(
            f"Multi-species renderer {'on' if self._config.enable_multi_species else 'off'}"
        )
        self.queue_render_once()

    def toggle_effects(self) -> bool:
        """Toggle the evolving post-effects layer on/off.

        Returns the new enabled state (False when no manager exists).
        """
        fx = self._effects
        if fx is None:
            return False
        fx.enabled = not fx.enabled
        self._config.enable_effects = fx.enabled
        self._logger.info(f"Evolving effects {'on' if fx.enabled else 'off'}")
        self.queue_render_once()
        return fx.enabled

    def next_effect(self) -> bool:
        """Force the effect pool to evolve to a new shader now."""
        fx = self._effects
        if fx is None or not fx.enabled:
            return False
        ok = fx.evolve_now()
        self.queue_render_once()
        return ok

    def effects_status(self) -> dict:
        """Snapshot of the evolving-effects state for UI/debug display."""
        fx = self._effects
        if fx is None:
            return {"enabled": False, "active": None}
        return fx.status()

    def folder_viz_status(self) -> dict:
        """Snapshot of the folder visualiser (shaders/+effects/+textures/)."""
        fv = self._folder_viz
        if fv is None:
            return {"enabled": False, "active": None}
        return fv.status()

    def toggle_folder_visualizer(self) -> bool:
        """Toggle the folder visualiser on/off at runtime.

        Returns the new enabled state.  Disabling falls back to the genome
        renderer; enabling requires the manager to have been initialised.
        """
        fv = self._folder_viz
        if fv is None:
            return False
        fv.enabled = not fv.enabled
        self._config.enable_folder_visualizer = fv.enabled
        self._logger.info(
            "Folder visualizer %s", "on" if fv.enabled else "off"
        )
        return fv.enabled

    def on_unrealize(self, area: Gtk.GLArea) -> None:
        """Handle widget unrealization and GL cleanup.

        Args:
            area: The GLArea widget
        """
        try:
            if self._tick_id is not None:
                self.remove_tick_callback(self._tick_id)
                self._tick_id = None
        except Exception as e:
            self._logger.warning(f"Error removing tick callback: {e}")

        # Spec 6: stop the async shader worker before tearing down GL so no
        # source generation is queued while the context is being destroyed.
        try:
            if getattr(self, "async_shader_compiler", None) is not None:
                self.async_shader_compiler.stop()
        except Exception as e:
            self._logger.warning(f"Error stopping async shader compiler: {e}")

        # Clean up GL resources
        try:
            if getattr(self, "_fitness_readback", None) is not None:
                self._fitness_readback.cleanup()
                self._fitness_readback = None
        except Exception as e:
            self._logger.warning(f"Error deleting fitness readback: {e}")

        try:
            for attr in (
                "_program",
                "_vbo",
                "_vao",
                "_fitness_fbo",
                "_fitness_tex",
                "_previous_fitness_tex",
            ):
                obj = getattr(self, attr, None)
                if obj:
                    try:
                        if attr == "_program":
                            GL.glDeleteProgram(obj)
                        elif attr == "_vbo":
                            GL.glDeleteBuffers(1, [obj])
                        elif attr == "_vao":
                            GL.glDeleteVertexArrays(1, [obj])
                        elif attr in ("_fitness_fbo",):
                            GL.glDeleteFramebuffers(1, [obj])
                        elif attr in ("_fitness_tex", "_previous_fitness_tex"):
                            GL.glDeleteTextures(1, [obj])
                    except Exception as e:
                        self._logger.warning(f"Error deleting {attr}: {e}")
                    finally:
                        setattr(self, attr, None)

            for attr in ("_vein_vbo", "_vein_vao"):
                obj = getattr(self, attr, None)
                if obj:
                    try:
                        if attr == "_vein_vbo":
                            GL.glDeleteBuffers(1, [obj])
                        elif attr == "_vein_vao":
                            GL.glDeleteVertexArrays(1, [obj])
                    except Exception as e:
                        self._logger.warning(f"Error deleting {attr}: {e}")
                    finally:
                        setattr(self, attr, None)

            # Clean up feedback buffer
            if hasattr(self, "feedback") and self.feedback:
                self.feedback.cleanup()

            # Clean up evolving post-effects (programs + ping-pong targets)
            if getattr(self, "_effects", None) is not None:
                try:
                    self._effects.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning effects manager: {e}")
                self._effects = None

            # Clean up the folder visualiser (its own targets/programs/pool;
            # the shared EffectManager was already cleaned above).
            if getattr(self, "_folder_viz", None) is not None:
                try:
                    self._folder_viz.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning folder visualizer: {e}")
                self._folder_viz = None

            # Clean up 3D ecosystem scene (SSBO, FBO, programs, VAO).
            if getattr(self, "scene3d", None) is not None:
                try:
                    self.scene3d.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning scene3d: {e}")
                self.scene3d = None

            # Clean up multi-pass pipeline
            if getattr(self, "_mp_pipeline", None) is not None:
                try:
                    self._mp_pipeline.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning multi-pass pipeline: {e}")
                self._mp_pipeline = None
                self._mp_last_topology = None

            # Clean up competition renderer
            if getattr(self, "_competition_renderer", None) is not None:
                try:
                    self._competition_renderer.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning competition renderer: {e}")
                self._competition_renderer = None

            # Clean up multi-resolution evolution resources.
            if getattr(self, "_multi_res", None) is not None:
                try:
                    self._multi_res.cleanup()
                except Exception as e:
                    self._logger.debug(f"Error cleaning multi-res: {e}")
                self._multi_res = None

            # Clean up spatial ecosystem GPU resources (specs 46-60).
            for prog in getattr(self, "_eco_programs", {}).values():
                try:
                    GL.glDeleteProgram(prog)
                except Exception as e:
                    logger.debug("Failed to delete eco GL program: %s", e)
            self._eco_programs = {}
            self._eco_loc = {}
            self._eco_used = {}
            self._cur_eco_prog = None
            if getattr(self, "_resource_tex", None):
                try:
                    GL.glDeleteTextures(1, [self._resource_tex])
                except Exception as e:
                    logger.debug("Failed to delete resource texture: %s", e)
                self._resource_tex = None
            if getattr(self, "_resource_vol_tex", None):
                try:
                    GL.glDeleteTextures(1, [self._resource_vol_tex])
                except Exception as e:
                    logger.debug("Failed to delete resource volume texture: %s", e)
                self._resource_vol_tex = None
                self._resource_vol_size = (0, 0, 0)
            if getattr(self, "_org_map_tex", None):
                try:
                    GL.glDeleteTextures(1, [self._org_map_tex])
                except Exception as e:
                    logger.debug("Failed to delete organism map atlas texture: %s", e)
                self._org_map_tex = None
                self._org_map_size = (0, 0)
            if hasattr(self, "ecosystem") and self.ecosystem is not None:
                wt = getattr(self.ecosystem, "world_tex", None)
                if wt is not None:
                    wt.cleanup()

            # Clean up cached compiled programs (clear() queues via on_evict).
            if hasattr(self, "shader_cache") and self.shader_cache:
                self.shader_cache.clear()
                self._program = None
            # The cached programs are gone, so the fingerprint that says "the
            # active program already matches this genome" no longer describes
            # anything. Without this reset _get_program would skip recompiling
            # and leave _program None until the genome mutated again.
            self._last_module_fingerprint = None
            # Program objects are going away, so their memoized locations are
            # invalid and the ids will be reused by the next context.
            self._uniform_loc_cache.clear()

            # Drain the shared FBO/texture pool (releases every pooled GL object).
            if getattr(self, "_fbo_pool", None) is not None:
                try:
                    self._fbo_pool.drain()
                except Exception as e:
                    self._logger.debug(f"FBO pool drain failed: {e}")
                self._fbo_pool = None

            # Replay ring is pure CPU-side bytes; drop it.
            if getattr(self, "_replay", None) is not None:
                try:
                    self._replay.clear()
                except (AttributeError, TypeError, ValueError) as e:
                    self._logger.debug("Replay ring clear failed: %s", e)
                self._replay = None

            # Flush any queued deletions inside the current GL context.
            while self.pending_delete:
                prog = self.pending_delete.popleft()
                try:
                    if GL.glIsProgram(prog):
                        GL.glDeleteProgram(prog)
                except Exception as e:
                    self._logger.debug(f"Failed to delete queued GL program {prog}: {e}")

            self._logger.info("GL cleanup complete")

        except Exception as e:
            self._logger.error(f"Unrealize error: {e}")

        self.gl_ready = False

    def _on_glarea_resize(self, area: Gtk.GLArea, width: int, height: int) -> None:
        scale = self.get_scale_factor()
        self._glarea_w = int(width)
        self._glarea_h = int(height)
        self._logger.debug(
            "ALLOC-CHAIN: glarea_resize surface=%dx%d alloc=%dx%d scale=%d",
            self._glarea_w,
            self._glarea_h,
            area.get_width(),
            area.get_height(),
            scale,
        )

    def _update_ecosystem_memory(self) -> None:
        """Update ecosystem memory and world evolution if enabled."""
        if not self._config_get("enable_ecosystem_memory", False, bool):
            return
        try:
            self._maybe_store_music_pattern()
            self._maybe_evolve_world()
            if self._check_dream_mode():
                self.dream_once()
            self._maybe_revive_species()
        except (RuntimeError, AttributeError, ValueError) as e:
            self._logger.debug("Ecosystem memory update failed: %s", e)
        except Exception as e:
            self._logger.warning("Unexpected error in ecosystem memory update: %s", e)

    def _update_auto_toggles_safe(self, t: float, beat: float) -> None:
        """Update automatic view toggles."""
        try:
            self._update_auto_toggles(t, beat)
        except (RuntimeError, AttributeError, ValueError) as e:
            self._logger.debug("Auto toggles failed: %s", e)
        except Exception as e:
            self._logger.warning("Unexpected error in auto toggles: %s", e)

    def _update_memory_watchdog_safe(self) -> None:
        """Run memory watchdog for OOM prevention."""
        try:
            self._memory_watchdog()
        except (RuntimeError, OSError, MemoryError) as e:
            self._logger.debug("Memory watchdog failed: %s", e)
        except Exception as e:
            self._logger.warning("Unexpected error in memory watchdog: %s", e)

    def on_render(self, area: Gtk.GLArea, ctx) -> bool:
        """Main render callback. MUST always return True (GTK GLArea contract)."""
        self._render_pending = False
        with self._perf_timer("on_render_total", log_threshold_ms=16.0):
            if not self._program or not self.gl_ready:
                now = time.time()
                since = now - getattr(self, "_last_black_screen_warn", 0.0)
                if since >= 1.0:
                    self._last_black_screen_warn = now
                    self._logger.warning(
                        "Render suppressed: program=%s gl_ready=%s",
                        self._program is not None,
                        self.gl_ready,
                    )
                return True

            gtk_default_fbo = GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING)

            area_alloc_w = area.get_width()
            area_alloc_h = area.get_height()
            if self._logger.isEnabledFor(logging.DEBUG):
                # glGetIntegerv(GL_VIEWPORT) is a synchronous round-trip to the
                # driver; only pay for it when the debug line will actually print.
                self._logger.debug(
                    "ALLOC-CHAIN: Notebook→EvoVisualizerTab→EvoRenderer→glViewport | "
                    "alloc=%dx%d scale=%d default_fbo=%s viewport=%s glarea_w=%d glarea_h=%d",
                    area_alloc_w,
                    area_alloc_h,
                    area.get_scale_factor(),
                    gtk_default_fbo,
                    GL.glGetIntegerv(GL.GL_VIEWPORT),
                    self._glarea_w,
                    self._glarea_h,
                )

            with self._perf_timer("gl_program_cleanup"):
                while self.pending_delete:
                    prog = self.pending_delete.popleft()
                    try:
                        GL.glDeleteProgram(prog)
                    except (GL.error.GLError, TypeError, ValueError) as e:
                        self._logger.debug("Failed to delete queued GL program %s: %s", prog, e)
                    except Exception as e:
                        self._logger.warning(
                            "Unexpected error deleting GL program %s: %s", prog, e
                        )

            with self._perf_timer("drain_async_shaders"):
                self._drain_async_shaders()

            now = time.time()
            dt = min(0.1, max(1e-3, now - self._last_frame_ts))
            self._last_frame_ts = now

            ctrl = getattr(self, "quality_controller", None)
            if ctrl is not None:
                try:
                    ctrl.update(dt * 1000.0)
                except (RuntimeError, AttributeError, ValueError) as e:
                    self._logger.debug("Quality controller update failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in quality controller: %s", e)

            # Simulation/evolution updates run BEFORE choosing the presentation
            # mode, so spatial rendering cannot bypass steady-state evolution,
            # beat evolution, auto toggles, fitness cadence, or the watchdog.
            # ``beat`` is consumed inside _pre_render_update() (beat evolution and
            # auto toggles), so the render passes below only need the bands + t.
            bass, mid, treb, _beat, t = self._pre_render_update(dt)

            # Update per-frame animation (Milkdrop-style)
            if hasattr(self.genome, "update_animation"):
                self.genome.update_animation(self.audio.audio, t, _beat)

            # Beat-driven smooth transitions
            self._update_beat_transition(_beat, dt, bass, mid, treb)

            # Evolving post-effects: gene drift, effect selection and
            # crossfade state advance on the same cadence as the genome.
            if self._effects is not None:
                try:
                    self._effects.update(dt, t, bass, mid, treb, _beat)
                except Exception as e:
                    self._logger.debug("Effects update failed: %s", e)

            # Folder visualiser: shader-pool gene drift and selection timers.
            if self._folder_viz is not None:
                try:
                    self._folder_viz.update(dt, t, bass, mid, treb, _beat)
                except Exception as e:
                    self._logger.debug("Folder visualizer update failed: %s", e)

            if self._spatial_active and self.ecosystem is not None and self._vao is not None:
                scale = float(area.get_scale_factor())
                aw = max(1, int(area.get_width() * scale))
                ah = max(1, int(area.get_height() * scale))
                self._last_glarea_w = aw
                self._last_glarea_h = ah
                try:
                    with self._perf_timer("render_spatial"):
                        if self._render_spatial(dt, aw, ah, gtk_default_fbo):
                            # Spatial rendering must not starve visual fitness: score
                            # the rendered phenotype through the same capture path the
                            # feedback mode uses, so spatial organisms evolve from what
                            # is actually on screen.
                            self._run_visual_fitness_capture()
                            self._queue_heatmap_overlay_draw()
                            return True
                except (GL.error.GLError, RuntimeError, MemoryError) as e:
                    import traceback

                    self._logger.error("Spatial render error: %s", e)
                    self._logger.error(traceback.format_exc(limit=8))
                    self._spatial_active = False

        if not self._spatial_active:
            try:
                default_fbo = gtk_default_fbo

                # Presentation-only sizing: simulation/evolution already ran in
                # _pre_render_update() before the spatial/main branch.
                scale = float(area.get_scale_factor())
                aw = area.get_width()
                ah = area.get_height()
                allocated_w = max(1, int(aw * scale))
                allocated_h = max(1, int(ah * scale))
                self._last_glarea_w = allocated_w
                self._last_glarea_h = allocated_h
                fb_scale = 1.0
                if ctrl is not None:
                    fb_scale = float(getattr(ctrl, "feedback_scale", 1.0))
                fb_w = max(64, round(allocated_w * fb_scale))
                fb_h = max(64, round(allocated_h * fb_scale))
                self.feedback.resize(fb_w, fb_h)
                if ctrl is not None:
                    self.feedback.ensure_history(int(getattr(ctrl, "feedback_history", 0)))

                # Folder visualiser mode: the shaders/ + effects/ + textures/
                # pools replace the genome on screen.  The manager renders
                # its own base layer and composites the effects chain, then
                # shares the fitness-capture + heatmap tail below.
                fv = self._folder_viz
                if fv is not None and fv.enabled:
                    try:
                        fv.ensure_size(allocated_w, allocated_h)
                        if fv.render(
                            self,
                            gtk_default_fbo,
                            allocated_w,
                            allocated_h,
                            t=t,
                            dt=dt,
                            bass=bass,
                            mid=mid,
                            treb=treb,
                            beat=_beat,
                        ):
                            self._run_visual_fitness_capture()
                            self._queue_heatmap_overlay_draw()
                            return True
                    except Exception as e:
                        self._logger.warning("Folder visualizer render failed: %s", e)
                        fv.disable()

                if (
                    self._multi_res_pyramid_view
                    and getattr(self, "_multi_res", None) is not None
                    and self._render_multi_res_pyramid(
                        t, bass, mid, treb, allocated_w, allocated_h
                    )
                ):
                    return True

                if (
                    self._competition_view
                    and self._config.population_size > 1
                    and self._render_competition(
                        t, bass, mid, treb, allocated_w, allocated_h, gtk_default_fbo
                    )
                ):
                    return True

                if self._population_view and self._config.population_size > 1:
                    self._render_population_grid(t, bass, mid, treb, allocated_w, allocated_h)

                if self._region_view and self._config.population_size > 1:
                    self._render_region_view(
                        t, bass, mid, treb, allocated_w, allocated_h, gtk_default_fbo
                    )

                GL.glViewport(0, 0, allocated_w, allocated_h)
                self._logger.debug(
                    "glViewport: restored to full GLArea %dx%d after sub-renders",
                    allocated_w,
                    allocated_h,
                )

                self._apply_camera_to_genome()

                self._ensure_mp_pipeline()
                if (
                    isinstance(self.genome, PipelineGenome)
                    and self._mp_pipeline is not None
                    and self._mp_pipeline.programs
                ):
                    try:
                        res = self.feedback.res
                        self._mp_pipeline.resize(res, res)
                        self._mp_pipeline.render(
                            vao=self._vao,
                            quad_count=QUAD_VERTEX_COUNT,
                            time=t,
                            bass=bass,
                            mid=mid,
                            treb=treb,
                            input_tex=self.feedback.src_tex(),
                            feedback_tex=self.feedback.src_tex(),
                            # GTK's GLArea renders into its own framebuffer,
                            # which is not necessarily 0; target the binding
                            # captured at the top of on_render().
                            final_fbo=gtk_default_fbo,
                            anim_values=(
                                self.genome.get_animation_uniforms()
                                if hasattr(self.genome, "get_animation_uniforms")
                                else None
                            ),
                        )
                        self.feedback.swap(default_fbo)
                        return True
                    except Exception as exc:
                        self._logger.debug(f"Multi-pass render failed: {exc}")
                        self._mp_pipeline = None

                self._set_program(self._get_program(self.genome))
                GL.glUseProgram(self._program)
                GL.glBindVertexArray(self._vao)

                self._apply_render_uniforms(
                    bass=bass,
                    mid=mid,
                    treb=treb,
                    t=t,
                    device_w=self.feedback.width,
                    device_h=self.feedback.height,
                    feedback_res=self.feedback.res,
                    previous_frame_tex=self.feedback.src_tex(),
                )

                GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.feedback.dst_fbo())
                self._logger.debug(
                    "glViewport: feedback FBO size=%dx%d",
                    self.feedback.width,
                    self.feedback.height,
                )
                GL.glViewport(0, 0, self.feedback.width, self.feedback.height)
                GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)

                self.feedback.swap(default_fbo)

                # When evolving effects are active the "screen pass" renders
                # into the effects manager's scene target instead of the GTK
                # default framebuffer; the manager then composites the active
                # effect chain on top and blits the result to the screen.
                fx = self._effects
                scene_fbo = 0
                if fx is not None and fx.enabled:
                    try:
                        fx.ensure_size(allocated_w, allocated_h)
                        scene_fbo = fx.scene_fbo()
                    except Exception as e:
                        self._logger.debug("Effects sizing failed: %s", e)
                        scene_fbo = 0
                GL.glBindFramebuffer(
                    GL.GL_FRAMEBUFFER, scene_fbo if scene_fbo else default_fbo
                )
                self._logger.debug(
                    "glViewport: screen size=%dx%d (allocated=%dx%d)",
                    allocated_w,
                    allocated_h,
                    area_alloc_w,
                    area_alloc_h,
                )
                GL.glViewport(0, 0, allocated_w, allocated_h)
                w = allocated_w
                h = allocated_h

                self._apply_render_uniforms(
                    bass=bass,
                    mid=mid,
                    treb=treb,
                    t=t,
                    device_w=w,
                    device_h=h,
                    feedback_res=self.feedback.res,
                    previous_frame_tex=self.feedback.src_tex(),
                    resolution_only=True,
                )

                GL.glDrawArrays(GL.GL_TRIANGLES, 0, QUAD_VERTEX_COUNT)

                if scene_fbo and fx is not None:
                    try:
                        fx.present(
                            self,
                            default_fbo,
                            allocated_w,
                            allocated_h,
                            t=t,
                            dt=dt,
                            bass=bass,
                            mid=mid,
                            treb=treb,
                            beat=_beat,
                        )
                    except Exception as e:
                        self._logger.warning("Effects present failed: %s", e)
                        fx.disable()

                # 3D Ecosystem Scene: render organisms as instanced billboards
                # in a true 3D perspective scene driven by the emergent camera,
                # then composite as an additive overlay on the final output.
                if (
                    self.scene3d is not None
                    and self.scene3d.enabled
                    and self.ecosystem is not None
                ):
                    try:
                        self.scene3d.ensure_size(allocated_w, allocated_h)
                        camera = (
                            self.camera_population.best()
                            if self.camera_population is not None
                            else None
                        )
                        energy = max(bass, mid, treb, _beat)
                        _audio = self.audio.audio
                        if self.scene3d.render(
                            self.ecosystem,
                            camera,
                            allocated_w,
                            allocated_h,
                            t=t,
                            bass=bass,
                            mid=mid,
                            treb=treb,
                            energy=energy,
                            beat=float(_audio.get("beat", 0.0)),
                            beat_phase=float(_audio.get("beat_phase", 0.0)),
                        ):
                            self.scene3d.render_overlay(
                                default_fbo,
                                allocated_w,
                                allocated_h,
                                energy=energy,
                            )
                    except Exception as e:
                        self._logger.debug("Scene3D render failed: %s", e)

                GL.glBindVertexArray(0)
                GL.glUseProgram(0)

                # Fitness capture is shared with the spatial path so both modes
                # score the same way and at the same cadence.
                self._run_visual_fitness_capture()

                # Already run in _pre_render_update(); kept out of the spatial
                # branch deliberately so both modes share one cadence.
                self._queue_heatmap_overlay_draw()

                if self._logger.isEnabledFor(logging.DEBUG):
                    vp_end = GL.glGetIntegerv(GL.GL_VIEWPORT)
                    self._logger.debug(
                        "Render end: feedback=%dx%d screen_viewport=%s end_fbo=%s",
                        self.feedback.width,
                        self.feedback.height,
                        vp_end,
                        GL.glGetIntegerv(GL.GL_FRAMEBUFFER_BINDING),
                    )

                return True

            except (GL.error.GLError, RuntimeError, MemoryError) as e:
                import traceback

                self._logger.error("Render error: %s", e)
                self._logger.error(traceback.format_exc(limit=8))
                # GTK's GLArea contract: always return True. Returning False
                # makes GTK treat the render signal as failed, which turns one
                # bad preset/program into a persistent black widget.
                return True
            except Exception as e:
                import traceback

                self._logger.error("Unexpected render error: %s", e)
                self._logger.error(traceback.format_exc(limit=8))
                return True
        # Spatial mode can stay active while _render_spatial declines a frame;
        # GTK's GLArea contract still requires True on every path.
        return True

if __name__ == "__main__":
    gi.require_version("Gtk", "4.0")
    from gi.repository import Gtk

    class App(Gtk.Application):
        """Main application class."""

        def __init__(self):
            super().__init__(application_id="org.blackboxai.evo")
            self._logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        def do_activate(self):
            """Activate the application."""
            try:
                preset_dir = Path.home() / ".evo_renderer" / "presets"
                config = EvoConfig(
                    feedback_alpha=0.85,
                    feedback_res=512,
                    mutation_strength=0.1,
                    enable_logging=True,
                    preset_dir=preset_dir,
                    debug=False,
                    enable_spatial_ecosystem=True,
                    spatial_mode="territories",
                    spatial_blend="soft",
                    spatial_population_size=18,
                )
                win = Gtk.ApplicationWindow(application=self)
                win.set_default_size(1200, 800)
                win.set_title("EvoRenderer - Real-time Evolutionary Visualization")
                area = EvoRenderer(config)
                area.set_hexpand(True)
                area.set_vexpand(True)
                area.set_halign(Gtk.Align.FILL)
                area.set_valign(Gtk.Align.FILL)
                box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
                box.set_hexpand(True)
                box.set_vexpand(True)
                box.append(area.build_heatmap_overlay())
                win.set_child(box)
                win.present()
                self._logger.info("Application started successfully")
            except Exception as e:
                self._logger.error(f"Failed to activate application: {e}")
                raise

    app = App()
    exit_code = app.run(None)
    logger.info(f"Application exited with code: {exit_code}")
    sys.exit(exit_code)
