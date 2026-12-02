"""EvoRenderer mixin: Evolution scheduling, mutation, speciation, and ecosystem IO."""

from __future__ import annotations

import copy
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from evo.pipeline_genome import PipelineGenome
from evo_bio.music_pressure import MusicPressure, MusicSignature
from evo_bio.pareto import Objectives
from evo_visualizer.genome_params import (
    copy_genome_params,
    flat_genome_params,
    genome_shader_signature,
    write_genome_params,
)
from evo_visualizer.shader_graph import ShaderGraphGenome

logger = logging.getLogger("evo_visualizer.renderer")



class EvolutionMixin:
    def _species_count(self) -> int:
        """Number of distinct species currently alive (spec 13 driver).

        Falls back to the multi-species ecosystem, the spatial ecosystem, or
        the population lineage count when those are unavailable.

        Throttled: shares the same frame gate as
        :meth:`_population_diversity` so the heavy O(n²) diversity sweep is
        not paired with an O(n) species recompute on intermediate frames.  When
        a cached value exists it is returned directly; otherwise both signals
        are recomputed together and cached for the next *interval* frames.
        """
        if self._species_cache is not None:
            return self._species_cache
        # Cache miss — recompute (this only happens when diversity also
        # recomputed, so we share the cost).
        if self.multi_species is not None:
            try:
                result = max(1, len(self.multi_species.species))
                self._species_cache = result
                return result
            except (AttributeError, TypeError):
                logging.getLogger(__name__).debug(
                    "multi_species species lookup failed, falling back"
                )
        eco = getattr(self, "ecosystem", None)
        if eco is not None:
            sp = getattr(eco, "species", None)
            if sp:
                result = max(1, len(sp))
                self._species_cache = result
                return result
        organisms = getattr(self.population, "organisms", None)
        if organisms:
            lineages = {getattr(o, "lineage", None) for o in organisms}
            result = max(1, len(lineages))
            self._species_cache = result
            return result
        self._species_cache = 1
        return 1

    def _best_fitness(self) -> float:
        """Scalar fitness of the current best organism (for stagnation)."""
        best = None
        organisms = getattr(self.population, "organisms", None)
        if organisms:
            for o in organisms:
                try:
                    f = float(o.fitness)
                except (AttributeError, TypeError, ValueError):
                    continue
                if best is None or f > best:
                    best = f
        return best if best is not None else float(getattr(self.genome, "fitness", 0.0))

    def _update_scheduler_inputs(self, dt: float) -> None:
        """Refresh the EMA-tracked signals the scheduler reads each frame.

        Args:
            dt: Seconds since the previous frame (for FPS estimation).
        """
        fps = 1.0 / max(dt, 1e-3)
        a = 0.1
        self._ema_fps += (fps - self._ema_fps) * a

        # GPU load: prefer an explicit signal (adaptive quality controller or
        # GL timer query) and otherwise estimate it from frame-time slack.
        gpu_load = 0.4
        if hasattr(self, "_perf_monitor") and self._perf_monitor is not None:
            try:
                gpu_load = float(self._perf_monitor.gpu_load)
            except (AttributeError, TypeError, ValueError) as e:
                self._logger.debug("Failed to read perf monitor GPU load: %s", e)
        elif hasattr(self, "_gpu_timer_query") and self._gpu_timer_query is not None:
            try:
                gpu_load = float(self._gpu_timer_query.elapsed_ms / 16.0)
            except (AttributeError, TypeError, ValueError) as e:
                self._logger.debug("Failed to read GPU timer query: %s", e)
        self._ema_gpu_load += (gpu_load - self._ema_gpu_load) * a

        # Audio energy: smoothed from current frame.
        try:
            self._ema_audio_energy += (float(self.audio.energy) - self._ema_audio_energy) * 0.2
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("Failed to update audio energy EMA: %s", e)

    def _compute_mutation_rate(self) -> int:
        """Return the number of mutations to apply this frame."""
        cfg = self._config
        if not cfg.enable_dynamic_mutation_schedule:
            return cfg.steady_state_mutations_per_frame

        base = float(cfg.steady_state_mutations_per_frame)

        gpu = self._ema_gpu_load
        gpu_factor = 1.0 + cfg.schedule_weight_gpu * (cfg.schedule_gpu_target - gpu)

        fps_ratio = min(1.0, self._ema_fps / max(1.0, cfg.schedule_fps_target))
        fps_factor = 1.0 - cfg.schedule_weight_fps * (1.0 - fps_ratio)

        audio_factor = 1.0 + cfg.schedule_weight_audio * self._ema_audio_energy

        diversity = self._population_diversity()
        diversity_factor = 1.0 + cfg.schedule_weight_diversity * (diversity - 0.5) * 2.0

        stagnation = getattr(self, "_fitness_stagnation", 0.0)
        stagnation_factor = 1.0 + cfg.schedule_weight_stagnation * stagnation

        species = self._species_count()
        species_norm = min(1.0, species / max(1, cfg.max_species))
        species_factor = 1.0 + cfg.schedule_weight_species * (species_norm - 0.5) * 2.0

        rate = (
            base
            * gpu_factor
            * fps_factor
            * audio_factor
            * diversity_factor
            * stagnation_factor
            * species_factor
        )

        rate = max(0.0, rate)
        self._scheduled_mutations_per_frame += (
            rate - self._scheduled_mutations_per_frame
        ) * cfg.schedule_smoothing
        return round(self._scheduled_mutations_per_frame)

    def _audio_mutation_strength(self, base: float) -> float:
        """Adjust mutation strength from audio pressure.

        Quiet audio explores more, loud audio is conservative.
        """
        if self._audio_system is None:
            return base
        try:
            pressure = self._audio_system.get_audio_pressure()
            if pressure.get("is_silent", False):
                return base * 1.3
            energy = float(pressure.get("energy", 0.0))
            if energy > 0.7:
                return base * 0.8
            return base
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("Audio mutation strength failed: %s", e)
            return base

    def _pick_evolution_parent(self, organisms: list) -> Any:
        """Tournament-select a parent from the living population.

        Fitness-proportional-ish selection (tournament of 3) that still gives
        weaker organisms a chance to contribute genes, so crossover can
        recombine distant lineages instead of only ever mutating the champion.

        Fitness sharing discounts organisms crowded into an
        already-represented region of phenotype space, so parents are drawn
        from under-sampled niches more often and crossover keeps a diverse
        supply of lineages.
        """
        if not organisms:
            return self.genome
        pool = random.sample(organisms, min(3, len(organisms)))
        sigma = 0.35
        scored = []
        for org in pool:
            try:
                score = float(getattr(org, "objectives", Objectives()).scalar())
            except (AttributeError, TypeError, ValueError):
                score = 0.0
            niche = 0.0
            if len(organisms) > 1:
                for other in organisms:
                    if other is org:
                        continue
                    d = self._pop_distance(org, other)
                    if d is None:
                        continue
                    if 0.0 <= d < sigma:
                        niche += 1.0 - d / sigma
            scored.append((score / (1.0 + niche), org))
        return max(scored, key=lambda t: t[0])[1]

    def _immigrant_rate(self) -> float:
        """Fresh-genome injection rate, raised when evolution stalls.

        Immigrants reopen extinct lineages and restore diversity. The rate
        grows with measured fitness stagnation and shrinking phenotypic
        diversity so a converged or stalled population explores more
        aggressively instead of drifting on a fixed 2% trickle.
        """
        base = 0.02
        try:
            stagnation = float(getattr(self, "_fitness_stagnation", 0.0) or 0.0)
        except (TypeError, ValueError):
            stagnation = 0.0
        diversity = getattr(self, "_diversity_cache", None)
        if diversity is None:
            diversity = 0.5
        try:
            diversity = float(diversity)
        except (TypeError, ValueError):
            diversity = 0.5
        rate = base + 0.10 * stagnation + 0.05 * max(0.0, 0.4 - diversity)
        return max(0.005, min(0.20, rate))

    def _make_evolution_candidate(self, organisms: list) -> tuple[Any, Any]:
        """Produce one candidate genome plus its parent.

        Candidates are bred from the whole population: mostly clone+mutate a
        tournament winner, sometimes crossover two distinct parents, and rarely
        restart from a fresh genome (immigrant) to reopen extinct lineages.
        Returns ``(candidate, parent)``.
        """
        cfg = self._config
        crossover_rate = float(getattr(cfg, "crossover_rate", 0.3) or 0.0)
        parent = self._pick_evolution_parent(organisms)
        candidate = None
        if (
            crossover_rate > 0.0
            and len(organisms) >= 2
            and random.random() < crossover_rate
            and hasattr(parent, "crossover")
        ):
            # Prefer a second parent that is phenotypically distant from the
            # first: recombining separated lineages explores more of the
            # genotype space than crossing near-identical neighbours.
            other = parent
            best_d = -1.0
            for _ in range(3):
                contender = self._pick_evolution_parent(organisms)
                if contender is parent:
                    continue
                d = self._pop_distance(parent, contender)
                if d is None:
                    d = 0.0
                if d > best_d:
                    best_d = d
                    other = contender
            if other is parent:
                other = self._pick_evolution_parent(organisms)
            if other is not parent:
                try:
                    candidate = parent.crossover(other)
                except (AttributeError, TypeError, ValueError, RuntimeError) as e:
                    self._logger.debug("Crossover failed, falling back to clone: %s", e)
                    candidate = None
        if candidate is None:
            try:
                candidate = parent.clone()
            except Exception as e:
                self._logger.debug("Parent clone failed, using champion: %s", e)
                parent = self.genome
                candidate = self.genome.clone()
        is_immigrant = random.random() < self._immigrant_rate()
        if is_immigrant:
            try:
                candidate = type(self.genome)()
                # Keep an unmutated snapshot as the "parent" so the caller's
                # pre/post-mutation signature comparison stays meaningful.
                parent = candidate.clone()
            except Exception as e:
                self._logger.debug("Immigrant genome creation failed: %s", e)
                is_immigrant = False
        try:
            candidate.mutate(
                strength=self._audio_mutation_strength(0.02),
                large=is_immigrant,
            )
        except TypeError:
            candidate.mutate(strength=self._audio_mutation_strength(0.02))
        # Crossover products bypass mutate()'s compile-safety rollback, so
        # verify the graph can still compile; otherwise fall back to a plain
        # mutant of the parent.
        graph = getattr(candidate, "graph", None)
        validate = getattr(graph, "validate_for_compile", None)
        if callable(validate):
            try:
                from evo_visualizer.shader_graph import MAX_GRAPH_DEPTH, MAX_GRAPH_NODES

                limits = {"max_nodes": MAX_GRAPH_NODES, "max_depth": MAX_GRAPH_DEPTH}
            except ImportError:
                limits = {}
            try:
                if not validate(**limits):
                    self._logger.debug("Crossover produced invalid graph, using parent mutant")
                    candidate = parent.clone()
                    candidate.mutate(strength=self._audio_mutation_strength(0.02))
            except Exception as e:
                self._logger.debug("Graph validation failed: %s", e)
        return candidate, parent

    def _steady_state_evolve(self) -> None:
        """Continuous per-frame evolution: mutate, evaluate, replace weakest.

        No generations, no timers.  Every frame we apply a small number of
        mutations, score the candidates, and promote the best ones into the
        population by replacing the weakest organisms.

        Entropy drives the mutation regime for each genome:
        * high entropy (invent) -> amplified mutation strength
        * low entropy (refine) -> dampened mutation strength
        * stagnation is detected per-genome; when fitness stops improving
          entropy is raised automatically, forcing exploratory mutations
          that escape local minima.

        Gene usage tracking records the full lifecycle:
        mutation -> visual change -> fitness change -> survival.
        """

        if getattr(self, "_multi_res", None) is not None:
            self._multi_res.step()
            champ = self._multi_res.champion()
            if champ is not None:
                try:
                    if not hasattr(champ, "objectives") or champ.objectives.scalar() <= 0.0:
                        pass
                    elif not hasattr(self.genome, "objectives") or champ.objectives.dominates(
                        self.genome.objectives
                    ):
                        self.genome = champ
                        self.population.organisms[0] = self.genome
                        if self._program is None:
                            self._set_program(self._get_program(self.genome))
                except (AttributeError, TypeError, ValueError) as e:
                    self._logger.debug("Multi-res champion handling failed: %s", e)
            return

        cfg = self._config
        stagnation_raise = float(getattr(cfg, "stagnation_raise", 0.15))
        population_changed = False

        best_fitness = self._best_fitness()

        # Feed the dynamic mutation scheduler's stagnation signal.  It was
        # initialised to 0 and never updated, so schedule_weight_stagnation
        # had no effect — mutations never ramped up when evolution stalled.
        # Stagnation rises while the best fitness fails to improve and decays
        # on any improvement.
        if best_fitness > self._last_best_fitness + 1e-6:
            self._last_best_fitness = best_fitness
            self._fitness_stagnation = max(0.0, self._fitness_stagnation - 0.05)
        else:
            self._fitness_stagnation = min(1.0, self._fitness_stagnation + 0.002)
        self._best_fitness_ema += (best_fitness - self._best_fitness_ema) * 0.05

        # Cache the genome's pre-mutation signature once per evolution step.
        # In the single-organism path ``old`` *is* ``self.genome``; in the
        # multi-organism path every candidate is a clone of ``self.genome``,
        # so the pre-mutation signature is identical for all of them.
        _genome_has_sig = hasattr(self.genome, "shader_signature")
        _cached_genome_sig = self.genome.shader_signature() if _genome_has_sig else {}

        if cfg.population_size <= 1:
            old = self.genome
            old_sig = _cached_genome_sig

            candidate = copy.deepcopy(old)
            candidate.mutate(strength=self._audio_mutation_strength(0.005))

            cand_sig = (
                candidate.shader_signature() if hasattr(candidate, "shader_signature") else {}
            )
            visual_changed = old_sig != cand_sig
            mutated_genes = list(getattr(candidate, "_mutated_genes_last", []))
            if not mutated_genes and candidate.mutations:
                last_m = candidate.mutations[-1]
                mutated_genes = [last_m.split("=")[0].split("+")[0].split("-")[0]]

            old_objectives = self.fitness_evaluator.score_from_genome(old)
            candidate_objectives = self.fitness_evaluator.score_from_genome(candidate)

            # Music pressure tie-breaker: when visual fitness is equal,
            # prefer candidates whose traits match the current music signature.
            accepted = candidate_objectives.dominates(old_objectives)
            if not accepted and self._music_pressure is not None:
                old_mp = self._music_pressure_score(old)
                cand_mp = self._music_pressure_score(candidate)
                if cand_mp > old_mp:
                    accepted = True
            if accepted:
                self._set_program(self._get_program(candidate))
                self.genome = candidate
                self.population.organisms[0] = self.genome
                if self._config.enable_gene_fitness_tracking:
                    delta = candidate_objectives.scalar() - old_objectives.scalar()
                    for m in candidate.mutations:
                        param = m.split("=")[0].split("+")[0].split("-")[0] if m else "unknown"
                        self.gene_fitness_tracker.record(param, delta)
                        self.mutation_heatmap.record(param, delta, True)
            else:
                for m in candidate.mutations:
                    param = m.split("=")[0].split("+")[0].split("-")[0] if m else "unknown"
                    self.mutation_heatmap.record(param, 0.0, False)

            self._record_gene_usage(
                mutated_genes=mutated_genes,
                visual_changed=visual_changed,
                fitness_delta=candidate_objectives.scalar() - old_objectives.scalar(),
                survived=accepted,
            )
            self._record_op_usage(
                mutated_genes, accepted, candidate_objectives.scalar() - old_objectives.scalar()
            )

            old.record_accept(accepted)
            if hasattr(old, "compute_entropy"):
                old.compute_entropy()
            if (
                hasattr(old, "_detect_stagnation")
                and old._detect_stagnation(best_fitness)
                and hasattr(old, "raise_entropy")
            ):
                old.raise_entropy(stagnation_raise)
            old.adapt_strength(
                self._config.mutation_strength_min,
                self._config.mutation_strength_max,
            )
            return

        organisms = self.population.organisms
        if not organisms:
            return

        n_mutations = self._compute_mutation_rate()
        mp_weight = self._config_get("music_pressure_weight", 0.3, float)
        candidates = []
        for _ in range(n_mutations):
            candidate, parent = self._make_evolution_candidate(organisms)
            if parent is self.genome:
                # Champion-parented candidates share the cached pre-mutation
                # signature; other parents need their own.
                old_sig = _cached_genome_sig
            else:
                old_sig = (
                    parent.shader_signature()
                    if hasattr(parent, "shader_signature")
                    else _cached_genome_sig
                )
            cand_sig = (
                candidate.shader_signature() if hasattr(candidate, "shader_signature") else {}
            )
            candidate_objectives = self.fitness_evaluator.score_from_genome(candidate)
            mp_score = self._music_pressure_score(candidate)
            candidates.append(
                (
                    candidate_objectives.scalar(),
                    candidate_objectives,
                    candidate,
                    old_sig != cand_sig,
                    mp_score,
                    parent,
                )
            )

        if not candidates:
            return

        candidates.sort(key=lambda x: x[0] + mp_weight * x[4], reverse=True)

        # Ground the leading candidates in measured visual fitness.  The
        # structural heuristic ranks cheaply, but only genomes whose shader
        # program already exists get a pixel-accurate rescore — anything else
        # would force a synchronous compile inside the update loop.
        visual_budget = int(
            self._config_get("fitness_visual_candidates_per_frame", 1, int) or 0
        )
        if visual_budget > 0:
            for idx in range(min(visual_budget, len(candidates))):
                _s, _o, cand, _vc, _mp, _p = candidates[idx]
                measured = self._visual_score_genome(cand)
                if measured is None:
                    continue
                candidates[idx] = (
                    float(measured.scalar()),
                    measured,
                    cand,
                    _vc,
                    _mp,
                    _p,
                )

        # Sort organisms by fitness once (ascending = weakest first) instead
        # of calling min() per candidate.  The ranking is updated in-place
        # only when an organism's fitness actually changes.
        _org_fitness = [
            (float(getattr(o, "objectives", Objectives()).scalar()), o) for o in organisms
        ]
        _org_fitness.sort(key=lambda t: t[0])

        for _score, obj, cand, visual_changed, _mp_score, parent in candidates:
            weakest = _org_fitness[0][1]
            weakest_obj = getattr(weakest, "objectives", None)
            if weakest_obj is None or not isinstance(weakest_obj, Objectives):
                weakest_obj = Objectives()
            # Accept on Pareto dominance, or when the weighted scalar improves
            # meaningfully — strict dominance alone rejects every trade-off
            # (e.g. better beauty at a small novelty cost) and stalls progress.
            accepted = obj.dominates(weakest_obj)
            if not accepted:
                try:
                    accepted = obj.scalar() > weakest_obj.scalar() + 1e-4
                except (AttributeError, TypeError, ValueError):
                    accepted = False
            if accepted:
                # Niching replacement: the candidate lands in the niche of the
                # beaten organism it most resembles, instead of always culling
                # the global weakest. Distinct lineages survive longer, which
                # keeps crossover supplied with diverse parents.
                weakest = self._niche_victim(cand, obj, organisms)
                weakest_obj = getattr(weakest, "objectives", None)
                if weakest_obj is None or not isinstance(weakest_obj, Objectives):
                    weakest_obj = Objectives()
                self._copy_phenotype(weakest, cand)
                weakest.objectives = obj
                population_changed = True
                # Refresh the victim's entry in the fitness ranking.
                for i, (_s, o) in enumerate(_org_fitness):
                    if o is weakest:
                        _org_fitness[i] = (float(obj.scalar()), weakest)
                        break
                else:
                    _org_fitness.append((float(obj.scalar()), weakest))
                _org_fitness.sort(key=lambda t: t[0])
                if self._config.enable_gene_fitness_tracking:
                    delta = obj.scalar() - weakest_obj.scalar()
                    for m in cand.mutations:
                        param = m.split("=")[0].split("+")[0].split("-")[0] if m else "unknown"
                        self.gene_fitness_tracker.record(param, delta)
                        self.mutation_heatmap.record(param, delta, True)
                else:
                    for m in cand.mutations:
                        param = m.split("=")[0].split("+")[0].split("-")[0] if m else "unknown"
                        self.mutation_heatmap.record(param, 0.0, True)
                survived = True
                # Feed the accept/reject signal back into the surviving
                # organism: ShaderGraphGenome uses it to fill its subgraph
                # library (macros) and to adapt its own mutation strength.
                if hasattr(weakest, "record_accept"):
                    try:
                        weakest.record_accept(True)
                    except (AttributeError, TypeError, ValueError) as e:
                        self._logger.debug("record_accept failed: %s", e)
                if hasattr(weakest, "adapt_strength"):
                    try:
                        weakest.adapt_strength(
                            self._config.mutation_strength_min,
                            self._config.mutation_strength_max,
                        )
                    except (AttributeError, TypeError, ValueError) as e:
                        self._logger.debug("adapt_strength failed: %s", e)
            else:
                for m in cand.mutations:
                    param = m.split("=")[0].split("+")[0].split("-")[0] if m else "unknown"
                    self.mutation_heatmap.record(param, 0.0, False)
                survived = False
                # Attribute the rejected mutation to the parent so its
                # acceptance-rate statistics (and thus adapt_strength) see
                # both outcomes instead of only accepts.
                if parent is not weakest and hasattr(parent, "record_accept"):
                    try:
                        parent.record_accept(False)
                    except (AttributeError, TypeError, ValueError):
                        pass

            mutated_genes = list(getattr(cand, "_mutated_genes_last", []))
            if not mutated_genes and cand.mutations:
                last_m = cand.mutations[-1]
                mutated_genes = [last_m.split("=")[0].split("+")[0].split("-")[0]]

            self._record_gene_usage(
                mutated_genes=mutated_genes,
                visual_changed=visual_changed,
                fitness_delta=obj.scalar() - weakest_obj.scalar(),
                survived=survived,
            )
            self._record_op_usage(mutated_genes, survived, obj.scalar() - weakest_obj.scalar())

        now = time.time()
        if (
            now - self._last_full_fitness_ts >= self._full_fitness_interval
            and self._config.enable_visual_fitness
        ):
            self._last_full_fitness_ts = now
            best = self.population.best()
            if best is not None:
                self._score_genome(best)
                best_obj = getattr(best, "objectives", None)
                gen_obj = getattr(self.genome, "objectives", None)
                if best_obj is not None and gen_obj is not None:
                    if best_obj.dominates(gen_obj):
                        self._set_program(self._get_program(best))
                        self.genome = best
                        self.population.organisms[0] = self.genome
                        population_changed = True
                    if self._config.enable_lineage:
                        self.memory_dna.record(self.genome)

        for org in organisms:
            if hasattr(org, "compute_entropy"):
                org.compute_entropy()
                try:
                    org_fitness = float(getattr(org, "objectives", Objectives()).scalar())
                except (AttributeError, TypeError, ValueError):
                    org_fitness = best_fitness
                # Stagnation must be measured against the organism's own
                # fitness history, not the population best — otherwise every
                # non-champion looks permanently stalled and is forced into
                # the high-entropy regime every frame.
                if org._detect_stagnation(org_fitness):
                    org.raise_entropy(stagnation_raise)

        # Rotate a measured visual rescore through the population so stored
        # objectives converge to the same pixel-based scale the champion is
        # scored on.  One organism per interval keeps the extra 64x64 render
        # amortised to a fraction of a frame; organisms whose program is not
        # compiled yet keep their heuristic objectives until it is.
        rescore_interval = int(
            self._config_get("fitness_visual_rescore_interval", 6, int) or 0
        )
        if rescore_interval > 0 and organisms:
            self._visual_rescore_tick += 1
            if self._visual_rescore_tick >= rescore_interval:
                self._visual_rescore_tick = 0
                org = organisms[self._visual_rescore_idx % len(organisms)]
                self._visual_rescore_idx += 1
                if org is not self.genome:
                    self._visual_score_genome(org, warm_compile=True)

        # Population structure may have changed (phenotypes copied in);
        # invalidate the throttled diversity / species cache so the next
        # scheduler tick recomputes from fresh data.  When no candidate was
        # accepted the phenotypes are bit-identical, so the cached pairwise
        # distances and diversity value are still exact — skipping the
        # invalidation lets the O(n²) distance sweep and the diversity
        # recompute actually honour ``diversity_recompute_interval`` instead
        # of running every frame.
        if population_changed:
            self._invalidate_population_cache()

    def _niche_victim(self, candidate, cand_obj, organisms: list) -> Any:
        """Choose which organism an accepted candidate replaces.

        Among the organisms the candidate beats (Pareto-dominates or outscores
        on the weighted scalar), pick the one phenotypically closest to the
        candidate — crowding/niching replacement keeps distinct clusters
        alive instead of funnelling every improvement into the same slot.
        Falls back to the weakest beaten organism, then the global weakest,
        when no distance metric is available.
        """
        try:
            cand_scalar = float(cand_obj.scalar())
        except (AttributeError, TypeError, ValueError):
            cand_scalar = 0.0

        def _scalar(org) -> float:
            o_obj = getattr(org, "objectives", None)
            if o_obj is None or not isinstance(o_obj, Objectives):
                return 0.0
            try:
                return float(o_obj.scalar())
            except (AttributeError, TypeError, ValueError):
                return 0.0

        beaten: list[tuple[float, Any]] = []
        for org in organisms:
            o_obj = getattr(org, "objectives", None)
            if o_obj is None or not isinstance(o_obj, Objectives):
                continue
            o_scalar = _scalar(org)
            try:
                dominated = cand_obj.dominates(o_obj)
            except (AttributeError, TypeError, ValueError):
                dominated = False
            if dominated or cand_scalar > o_scalar + 1e-4:
                beaten.append((o_scalar, org))

        if not beaten:
            if not organisms:
                return candidate
            return min(organisms, key=_scalar)

        if len(beaten) > 1:
            best = None
            best_key = None
            for o_scalar, org in beaten:
                d = self._pop_distance(candidate, org)
                if d is None:
                    d = 1.0
                # Most similar beaten organism first; ties break toward the
                # weaker one so the victim is never stronger than needed.
                key = (d, o_scalar)
                if best_key is None or key < best_key:
                    best_key = key
                    best = org
            return best
        return min(beaten, key=lambda t: t[0])[1]

    def _record_gene_usage(self, mutated_genes, visual_changed, fitness_delta, survived):
        """Record gene usage tracking data if enabled."""
        if not hasattr(self, "gene_usage_tracker") or self.gene_usage_tracker is None:
            return
        if not mutated_genes:
            return
        try:
            self.gene_usage_tracker.record_mutation(
                mutated_genes,
                visual_changed=visual_changed,
                visual_magnitude=abs(fitness_delta),
            )
            self.gene_usage_tracker.record_fitness_change(mutated_genes, fitness_delta)
            self.gene_usage_tracker.record_survival(mutated_genes, survived)
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("Gene usage tracking failed: %s", e)

    def _record_op_usage(self, mutated_genes, accepted, fitness_delta):
        """Record mutation operator usage for operator evolution."""
        if not hasattr(self, "mutation_op_tracker") or self.mutation_op_tracker is None:
            return
        if not mutated_genes:
            return
        try:
            gene = mutated_genes[0] if mutated_genes else "unknown"
            module = gene.split(".")[0] if "." in gene else gene
            op_name = f"modular:{module}" if "." not in gene else gene
            self.mutation_op_tracker.record(op_name, accepted, fitness_delta)
        except (AttributeError, TypeError, ValueError) as e:
            self._logger.debug("Mutation operator tracking failed: %s", e)

    def human_feedback(self, sentiment: float) -> None:
        """Record human preference to steer evolution.

        Args:
            sentiment: Positive (like) or negative (dislike) feedback
        """
        self._preference_bias += sentiment * 0.1
        self._preference_bias = max(-1.0, min(1.0, self._preference_bias))

        if self._config.enable_lineage:
            self.memory_dna.record(self.genome)

        self._logger.info(f"Human feedback: {sentiment:+.2f}, bias: {self._preference_bias:+.2f}")

    # ------------------------------------------------------------------
    # Ecosystem memory integration
    # ------------------------------------------------------------------

    def _update_music_signature(self) -> None:
        """Update the current music signature and pressure bias.

        Runs independently of ``enable_ecosystem_memory`` so music pressure
        can steer parent selection without the SQLite memory layer.
        """
        if not self._config_get("enable_music_pressure", True, bool):
            self._music_pressure = None
            return
        try:
            self._current_music_sig = MusicSignature.from_audio(self.audio.audio)
            self._music_pressure = MusicPressure.from_signature(self._current_music_sig)
        except (AttributeError, TypeError, ValueError, KeyError) as e:
            self._logger.debug("Music signature update failed: %s", e)
            self._music_pressure = None
            return
        # Audio DNA analysis is still gated on the ecosystem memory layer.
        if not self._config.enable_ecosystem_memory or not self.ecosystem_memory:
            return
        try:
            from evo_renderer.audio_analyzer import AudioAnalyzer

            analyzer = AudioAnalyzer()
            if hasattr(self.audio, "raw") and self.audio.raw is not None:
                self._current_music_dna = analyzer.analyze(self.audio, fft_frame=self.audio.raw)
        except ImportError as e:
            logger.debug("Music DNA analysis failed: %s", e)

    def _music_pressure_score(self, genome: Any) -> float:
        """Return a 0..1 music-matching score for a genome's flat params.

        Uses ``flat_genome_params`` to extract numeric traits and scores
        them against the current ``MusicPressure`` signature.
        """
        if self._music_pressure is None:
            return 0.0
        flat = flat_genome_params(genome)
        if not flat:
            return 0.0
        return self._music_pressure.pressure_for(flat)

    def _music_pressure_bonus(self, genome: Any) -> float:
        """Return a multiplicative bonus factor in [1, 1+weight] for a genome.

        Used to bias parent selection in the steady-state evolution loop so
        that music-matching traits (e.g. ``vortex`` for high energy) are
        preferentially promoted.
        """
        if self._music_pressure is None:
            return 1.0
        weight = self._config_get("music_pressure_weight", 0.3, float)
        score = self._music_pressure_score(genome)
        return 1.0 + weight * score

    def _check_dream_mode(self) -> bool:
        if not self._config.enable_dream_mode or not self.ecosystem_memory:
            return False
        energy = float(getattr(self.audio, "energy", 0.0))
        if energy < self._config.dream_threshold and not self._dream_active:
            self._dream_active = True
            self._logger.info(f"Dream mode activated (energy={energy:.3f})")
            return True
        if energy >= self._config.dream_threshold and self._dream_active:
            self._dream_active = False
            self._logger.info("Dream mode deactivated")
        return self._dream_active

    def _maybe_store_music_pattern(self) -> None:
        if (
            not self._config.enable_ecosystem_memory
            or not self.ecosystem_memory
            or not self._current_music_sig
        ):
            return
        now = time.time()
        if now - self._last_music_pattern_ts >= self._music_pattern_interval_secs:
            self._last_music_pattern_ts = now
            self.ecosystem_memory.store_music_pattern(
                self._current_music_sig, self.genome, self.genome.fitness
            )

    def _maybe_evolve_world(self) -> None:
        if not self._config.enable_world_evolution or not self.ecosystem_memory:
            return
        self.ecosystem_memory.world_dna.mutate(strength=0.02)
        if not hasattr(self, "_world_save_counter"):
            self._world_save_counter = 0
        self._world_save_counter += 1
        if self._world_save_counter >= 60:
            self._world_save_counter = 0
            self.ecosystem_memory.save_world_dna()
        self._logger.debug(f"World DNA evolved: {self.ecosystem_memory.world_dna.to_dict()}")

    def _maybe_revive_species(self) -> None:
        if (
            not self._config.enable_ecosystem_memory
            or not self.ecosystem_memory
            or not self._current_music_sig
        ):
            return
        match = self.ecosystem_memory.revive_species(
            self._current_music_sig, threshold=self._config.music_match_threshold
        )
        if match:
            self._logger.info(
                f"Species revived from music match (similarity={match['similarity']:.3f}, section={match['section']})"
            )

    def _compute_long_term_fitness(self, genome) -> float:
        raw_fitness = float(genome.fitness)
        if not self._config.enable_ecosystem_memory or not self.ecosystem_memory:
            return raw_fitness * self._music_pressure_bonus(genome)
        lineage_id = getattr(genome, "lineage", "")
        adaptability = float(getattr(genome, "_strength", 0.1))
        ltf = self.ecosystem_memory.long_term_fitness(lineage_id, raw_fitness, adaptability)
        return ltf * self._music_pressure_bonus(genome)

    def dream_once(self) -> None:
        """Trigger a single dream-mode mutation."""
        if not self._config.enable_ecosystem_memory or not self.ecosystem_memory:
            return
        dreams = self.ecosystem_memory.dream(PipelineGenome.random_initial, count=1)
        if dreams:
            candidate = dreams[0]
            frag = self._gen_frag_source(candidate)
            self._recompile_fragment_shader(frag, candidate)
            self.genome = candidate
            self.population.organisms[0] = self.genome

    def save_ecosystem(self, path: str | Path | None = None) -> bool:
        if not self.ecosystem_memory:
            return False
        if path is None and self._config.preset_dir:
            path = self._config.preset_dir / "ecosystem_memory.json"
        if path is None:
            return False
        return self.ecosystem_memory.save(path)

    def load_ecosystem(self, path: str | Path) -> bool:
        if not self.ecosystem_memory:
            return False
        return self.ecosystem_memory.load(path)

    def trigger_transition(self) -> None:
        """Trigger a large mutation.

        Compiles the new shader before swapping the genome so the rendered
        program and the genome stay in sync. A compile failure propagates
        rather than silently reverting to the previous genome.
        """
        candidate = copy.deepcopy(self.genome)
        candidate.mutate(strength=self._config.mutation_strength_max)
        frag = self._gen_frag_source(candidate)
        self._recompile_fragment_shader(frag, candidate)
        self.genome = candidate
        self.population.organisms[0] = self.genome
        if self._config.enable_lineage:
            self.memory_dna.record(self.genome)

    def save_preset(self, path: str | Path | None = None) -> bool:
        """Save current genome as a preset file.

        Args:
            path: Save path. If None, uses config preset_dir with auto-generated name.

        Returns:
            True if successful
        """
        try:
            if path is None:
                if not self._config.preset_dir:
                    self._logger.error("No preset directory configured")
                    return False
                path = self._config.preset_dir / f"preset_{int(time.time())}.json"
            else:
                path = Path(path)

            path.parent.mkdir(parents=True, exist_ok=True)

            preset_data = {
                "timestamp": time.time(),
                "genome": self.genome.to_dict(),
                "preference_bias": self._preference_bias,
                "lineage": self.genome.lineage,
                "generation": self.genome.generation,
                "parent_id": self.genome.parent_id,
                "fitness": self.genome.fitness,
                "mutations": list(self.genome.mutations),
                "population_stats": self.population.stats()
                if self._config.population_size > 1
                else None,
            }

            with path.open("w") as f:
                json.dump(preset_data, f, indent=2, default=str)

            self._logger.info(f"Preset saved to {path}")
            return True
        except Exception as e:
            self._logger.error(f"Failed to save preset: {e}")
            return False

    def load_preset(self, path: str | Path) -> bool:
        """Load genome from a preset file.

        Args:
            path: Preset file path

        Returns:
            True if successful
        """
        try:
            path = Path(path)
            snapshot = copy.deepcopy(self.genome)
            try:
                with path.open() as f:
                    preset_data = json.load(f)
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._logger.error(f"Preset is not valid JSON: {path}")
                return False

            self.genome.from_dict(preset_data.get("genome", {}))
            self._preference_bias = float(preset_data.get("preference_bias", 0.0))
            self.genome.lineage = preset_data.get("lineage", self.genome.lineage)
            self.genome.generation = int(preset_data.get("generation", self.genome.generation))
            self.genome.parent_id = preset_data.get("parent_id")
            self.genome.fitness = float(preset_data.get("fitness", 0.0))
            self.genome.mutations = list(preset_data.get("mutations", []))

            # A genome preset replaces whatever is on screen: drop caches
            # derived from the old champion.
            self.population.organisms[0] = self.genome
            self._invalidate_population_cache()
            self._last_module_fingerprint = None

            if self.gl_ready:
                frag = self._gen_frag_source(self.genome)
                self._recompile_fragment_shader(frag, self.genome)

            self._logger.info(f"Preset loaded from {path}")
            return True
        except Exception as e:
            # from_dict may have partially mutated the genome before
            # failing — restore the snapshot so the renderer keeps a
            # consistent state.
            try:
                self.genome = snapshot
                self.population.organisms[0] = self.genome
            except Exception:
                pass
            self._logger.error(f"Failed to load preset: {e}")
            return False

    def _pre_render_update(self, dt: float) -> tuple[float, float, float, float, float]:
        """Run simulation/evolution updates shared by every presentation mode.

        This must run before choosing the rendering path (spatial, main,
        competition, ...) so the spatial view cannot bypass steady-state
        evolution, beat evolution, auto toggles, fitness cadence, or the
        memory watchdog. Returns ``(bass, mid, treb, beat, t)`` for the
        render passes.

        The core evolution calls (``ecosystem.step``,
        ``_sync_camera_organisms``, ``_evolve_shader_graph_genome``,
        ``_steady_state_evolve``, ``_maybe_beat_evolution``) are invoked
        directly here rather than through thin wrappers so the full
        evolution loop is visible at the call site and cannot be silently
        bypassed by a branch that skips ``_pre_render_update``.
        """
        with self._perf_timer("pre_render_update", log_threshold_ms=10.0):
            # Spatial ecosystem step — always runs, even when the spatial
            # renderer is off, so the world simulation stays current.
            if self.ecosystem is not None:
                try:
                    self.ecosystem.step(dt, self.audio.audio, self._current_music_dna)
                except (RuntimeError, AttributeError, ValueError) as e:
                    self._logger.debug("Ecosystem step failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in ecosystem step: %s", e)
                # Champion sync: pull the best spatial organism into the
                # visual genome so the shader keeps evolving even when the
                # spatial view is off.
                if self._config_get("enable_spatial_ecosystem", False, bool):
                    try:
                        self._sync_spatial_champion()
                    except (AttributeError, RuntimeError) as e:
                        self._logger.debug("Champion sync failed: %s", e)
                    except Exception as e:
                        self._logger.warning("Unexpected error in champion sync: %s", e)

            # Update music signature + pressure bias for trait-aware selection
            self._update_music_signature()

            # Update ecosystem memory and world evolution
            self._update_ecosystem_memory()

            # Emergent camera population — evolves camera organisms
            # independently of the main shader genome.
            if (
                self._config_get("enable_emergent_camera", False, bool)
                and self.camera_population is not None
            ):
                try:
                    scene_entropy = float(getattr(self, "_last_scene_entropy", 0.5))
                    scene_motion = float(getattr(self, "_last_scene_motion", 0.0))
                    births = getattr(self, "_recent_births", [])
                    self.camera_population.step(
                        dt,
                        self.audio.audio,
                        scene_entropy,
                        scene_motion,
                        self.ecosystem.organisms if self.ecosystem else [],
                        births,
                    )
                    self._sync_camera_organisms()
                except (AttributeError, RuntimeError, ValueError) as e:
                    self._logger.debug("Camera step failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in camera population update: %s", e)

            # Shader-graph genome — prune and mutate the active graph.
            if (
                isinstance(self.genome, ShaderGraphGenome)
                and self.shader_graph_compiler is not None
            ):
                try:
                    self._evolve_shader_graph_genome()
                except (AttributeError, RuntimeError, ValueError) as e:
                    self._logger.debug("Shader graph mutation failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in shader graph update: %s", e)

            # Continuous per-frame evolution — scheduled mutations,
            # fitness evaluation, and weakest-organism replacement.
            if self._config_get("enable_steady_state_evolution", False, bool):
                try:
                    self._update_scheduler_inputs(dt)
                    self._maybe_steady_state_evolve()
                except (RuntimeError, AttributeError, ValueError) as e:
                    self._logger.debug("Steady-state evolution failed: %s", e)
                except Exception as e:
                    self._logger.warning("Unexpected error in steady-state evolution: %s", e)

            # Get audio levels for beat evolution
            bass, mid, treb, beat = self.audio.uvec()

            # Beat-driven evolution: a burst of mutations on strong beats.
            try:
                self._maybe_beat_evolution(bass, mid, treb, beat)
            except (RuntimeError, AttributeError, ValueError) as e:
                self._logger.debug("Beat evolution failed: %s", e)
            except Exception as e:
                self._logger.warning("Unexpected error in beat evolution: %s", e)

            # Calculate elapsed time
            t = time.time() - self._start_time

            # Update automatic view toggles
            self._update_auto_toggles_safe(t, beat)

            # Memory watchdog for OOM prevention
            self._update_memory_watchdog_safe()

            return bass, mid, treb, beat, t

    def _maybe_steady_state_evolve(self) -> None:
        """Run steady-state evolution, throttled when the frame budget is blown.

        Candidate breeding + scoring costs several milliseconds of CPU per
        frame; when sustained FPS sits far below ``schedule_fps_target`` that
        work is part of the problem, so the cadence drops to every 2nd/4th
        frame and recovers automatically once frame times improve.
        """
        target = float(getattr(self._config, "schedule_fps_target", 60.0) or 60.0)
        ratio = self._ema_fps / max(target, 1.0)
        if ratio >= 0.75:
            self._steady_state_evolve()
            return
        self._evolve_skip_counter = getattr(self, "_evolve_skip_counter", 0) + 1
        interval = 2 if ratio >= 0.4 else 4
        if self._evolve_skip_counter % interval == 0:
            self._steady_state_evolve()

    def _evolve_shader_graph_genome(self) -> None:
        """Prune/mutate the active shader-graph genome (extracted helper)."""
        g = self.genome
        g.track_usage()
        if random.random() < 0.05:
            removed = g.prune_unused_nodes()
            if removed:
                self._logger.debug(f"Self-pruned {removed} unused node(s) from shader graph")
                start = time.perf_counter()
                src = self.shader_graph_compiler.compile(
                    g.graph,
                    brightness=self._config.brightness_base,
                    feedback_alpha=self._config.feedback_alpha,
                )
                compile_ms = (time.perf_counter() - start) * 1000.0
                self._recompile_fragment_shader(src, g)
                self._invalidate_population_cache()
        if random.random() < 0.02:
            g.generation += 1
            event = g.mutate(strength=0.15)
            if not event["valid"]:
                self._logger.debug(
                    f"Shader graph mutation rejected (invalid): "
                    f"{event['mutation']} -> {event['detail']}"
                )
            else:
                if not hasattr(self, "_shader_graph_basis"):
                    self._shader_graph_basis = []
                nov = g.novelty(self._shader_graph_basis)
                sig = None
                try:
                    from evo_visualizer.shader_graph import _graph_signature

                    sig = _graph_signature(g.graph)
                except (ImportError, AttributeError, TypeError, ValueError) as e:
                    self._logger.debug("Graph signature failed: %s", e)
                if sig is not None:
                    self._shader_graph_basis.append(sig)
                    if len(self._shader_graph_basis) > 64:
                        self._shader_graph_basis.pop(0)
                start = time.perf_counter()
                src = self.shader_graph_compiler.compile(
                    g.graph,
                    brightness=self._config.brightness_base,
                    feedback_alpha=self._config.feedback_alpha,
                )
                compile_ms = (time.perf_counter() - start) * 1000.0
                self._recompile_fragment_shader(src, g)
                self._invalidate_population_cache()
                n0, n1 = event["nodes"]
                e0, e1 = event["edges"]
                metrics = event.get("metrics", {})
                self._logger.debug(
                    f"Generation {event['generation']} | "
                    f"Mutation: {event['mutation']} | {event['detail']} | "
                    f"Nodes: {n0}->{n1} | Edges: {e0}->{e1} | "
                    f"Instructions: {metrics.get('instructions', '?')} | "
                    f"ALU: {metrics.get('alu', '?')} | "
                    f"TexReads: {metrics.get('texture_reads', '?')} | "
                    f"Branches: {metrics.get('branches', '?')} | "
                    f"Compile: OK ({compile_ms:.2f} ms) | "
                    f"Fitness: {event['fitness']:+.2f}% | "
                    f"Novelty: {nov:.2f}"
                )

    def _maybe_beat_evolution(self, bass: float, mid: float, treb: float, beat: float) -> None:
        """Trigger a burst of mutations on strong beats, scaled by intensity."""
        if beat < 0.7:
            return
        now = time.time()
        if now - self._last_beat_mutation_ts < self._beat_evolution_cooldown:
            return
        self._last_beat_mutation_ts = now
        # Keep the legacy shared timestamp in sync for external readers.
        self._last_beat_evolution_ts = now
        try:
            genome = self.genome
            if getattr(self, "_multi_res", None) is not None:
                champ = self._multi_res.champion()
                if champ is not None:
                    genome = champ
            burst_size = max(1, int(beat * 6))
            for _ in range(burst_size):
                genome.mutate(strength=self._audio_mutation_strength(0.01 + beat * 0.08))
            frag = self._gen_frag_source(genome)
            self._recompile_fragment_shader(frag, genome)
            if genome is not self.genome:
                self.genome = genome
                self.population.organisms[0] = self.genome
            # The champion's phenotype changed outside _steady_state_evolve;
            # drop cached pairwise distances/diversity so selection doesn't
            # score it against its pre-burst self.
            self._invalidate_population_cache()
            self._logger.debug(f"Beat-driven burst: {burst_size} mutations")
        except Exception as e:
            self._logger.debug(f"Beat-driven mutation failed: {e}")

    def _update_beat_transition(
        self, beat: float, dt: float, bass: float, mid: float, treb: float
    ) -> None:
        """Update beat-driven smooth genome transitions.

        On strong beats, create a target genome with mutated parameters
        and smoothly interpolate toward it over several frames.
        """
        if beat < 0.6:
            # Update existing transition progress
            if self._beat_transition_target is not None:
                self._beat_transition_progress += dt / self._beat_transition_duration
                if self._beat_transition_progress >= 1.0:
                    self._beat_transition_progress = 1.0
                    self._beat_transition_target = None
                self._interpolate_genome(
                    self._beat_transition_target, self._beat_transition_progress
                )
            return

        now = time.time()
        if now - self._beat_transition_start_ts < 0.3:  # Debounce
            return

        self._beat_transition_start_ts = now

        # Create a mutated copy as transition target
        try:
            target = self.genome.clone()
            # Mutate with beat-reactive strength
            target.mutate(strength=self._audio_mutation_strength(0.02 + beat * 0.15))
            # Add extra animation kicks
            if hasattr(target, "anim_zoom"):
                target.anim_zoom_target = min(1.5, target.anim_zoom_target + 0.2 * beat)
                target.anim_rot_target += 0.3 * beat
                target.anim_warp_target = min(0.8, target.anim_warp_target + 0.2 * beat)

            self._beat_transition_target = target
            self._beat_transition_progress = 0.0
            self._logger.debug("Beat-driven transition started")
        except Exception as e:
            self._logger.debug(f"Beat transition setup failed: {e}")

    def _interpolate_genome(self, target: Any, factor: float) -> None:
        """Smoothly interpolate current genome toward target.

        Args:
            target: Target genome to interpolate toward
            factor: Interpolation factor (0.0 = current, 1.0 = target)
        """
        if not hasattr(target, "shader_signature"):
            return
        current = self.genome
        try:
            # Interpolate numeric parameters
            for attr in (
                "field_params",
                "warp_params",
                "palette_params",
                "feedback_params",
                "lighting_params",
                "camera_params",
                "particle_params",
                "post_params",
            ):
                if hasattr(current, attr) and hasattr(target, attr):
                    cur_params = getattr(current, attr, {})
                    tgt_params = getattr(target, attr, {})
                    for k in cur_params:
                        if k in tgt_params:
                            cur_params[k] = cur_params[k] * (1.0 - factor) + tgt_params[k] * factor

            # Interpolate animation parameters
            if hasattr(current, "anim_zoom") and hasattr(target, "anim_zoom"):
                anim_attrs = [k for k in current.__dict__ if k.startswith("anim_")]
                for attr in anim_attrs:
                    if hasattr(target, attr):
                        cur_val = getattr(current, attr, 0.0)
                        tgt_val = getattr(target, attr, 0.0)
                        setattr(current, attr, cur_val * (1.0 - factor) + tgt_val * factor)

            # Recompile shader with interpolated genome.  Source generation +
            # GL compile+link costs several ms, so during a transition it is
            # throttled to ~12 Hz instead of every frame; the param lerp above
            # still runs per-frame so the next compile lands on fresh values.
            now = time.time()
            if now - getattr(self, "_last_interp_recompile_ts", 0.0) >= 0.08 or factor >= 1.0:
                self._last_interp_recompile_ts = now
                frag = self._gen_frag_source(current)
                self._recompile_fragment_shader(frag, current)
        except Exception as e:
            self._logger.debug(f"Genome interpolation failed: {e}")

    def _update_auto_toggles(self, t: float, beat: float) -> None:
        """Automatically toggle views and modes based on system state.

        Replaces keyboard controls so that all interaction is automatic:
        transitions trigger on strong beats, views cycle on timers, and
        spatial modes blend based on audio energy.
        """
        now = time.time()
        self._auto_toggle_step += 1

        # Auto-trigger transition on strong beats (replaces Space key).
        # Uses its own cooldown timestamp so a beat mutation does not suppress
        # the transition (or vice versa).
        if beat >= 0.7 and now - self._last_beat_transition_ts >= self._beat_evolution_cooldown:
            self._last_beat_transition_ts = now
            self._last_beat_evolution_ts = now
            try:
                self.trigger_transition()
                self._logger.debug("Auto beat-driven transition triggered")
            except Exception as e:
                self._logger.debug(f"Auto beat-driven transition failed: {e}")

        # Auto-cycle spatial mode every interval (replaces M key).
        # Uses its own timestamp so blend cycling cannot starve it.
        if now - self._last_auto_mode_ts >= self._auto_toggle_interval:
            self._last_auto_mode_ts = now
            self._last_auto_toggle_ts = now
            modes = ["territories", "colonies", "clouds", "flocks", "cells", "islands", "veins"]
            cur = getattr(self._config, "spatial_mode", "territories")
            try:
                idx = modes.index(cur)
                idx = (idx + 1) % len(modes)
            except ValueError:
                idx = 0
            self._config.spatial_mode = modes[idx]
            self._logger.debug(f"Auto spatial mode: {modes[idx]}")
            self.queue_render_once()

        # Auto-cycle spatial blend every second interval (replaces b key).
        # Independent timestamp: mode cycling above must not reset/starve this.
        if now - self._last_auto_blend_ts >= self._auto_toggle_interval * 2:
            self._last_auto_blend_ts = now
            self._last_auto_toggle_ts = now
            blends = ["hard", "soft", "glow", "fluid"]
            cur = getattr(self._config, "spatial_blend", "soft")
            try:
                idx = blends.index(cur)
                idx = (idx + 1) % len(blends)
            except ValueError:
                idx = 0
            self._config.spatial_blend = blends[idx]
            self._logger.debug(f"Auto spatial blend: {blends[idx]}")
            self.queue_render_once()

        # Auto-toggle views based on population size and config (disabled by default).
        if self._multi_res_pyramid_view != bool(
            getattr(self._config, "enable_multi_resolution_evolution", False)
        ):
            self._multi_res_pyramid_view = bool(
                getattr(self._config, "enable_multi_resolution_evolution", False)
            )
            self._logger.debug(
                f"Auto multi-res view: {'on' if self._multi_res_pyramid_view else 'off'}"
            )
            self.queue_render_once()

        if self._region_view != bool(getattr(self._config, "enable_region_rendering", False)):
            self._region_view = bool(getattr(self._config, "enable_region_rendering", False))
            self._logger.debug(f"Auto region view: {'on' if self._region_view else 'off'}")
            self.queue_render_once()

        # Auto-toggle territory overlay based on spatial ecosystem state.
        if (
            self._config.enable_spatial_ecosystem
            and self._spatial_active
            and not self._config.show_territories
        ):
            self._config.show_territories = True
            self._logger.debug("Auto territory overlay on")
            self.queue_render_once()

    #: Legacy flat gene names tried first when copying the spatial champion's
    #: genome into the visual genome. Anything else the two genomes share is
    #: copied as a fallback.
    _SPATIAL_CHAMPION_GENES = (
        "warp",
        "noise_scale",
        "feedback",
        "glow",
        "symmetry",
        "contrast",
        "flow_speed",
        "vortex",
        "camera_speed",
        "camera_orbit",
        "domain_warp",
    )

    def _sync_spatial_champion(self) -> None:
        """Copy a slice of the best spatial organism's genome into the visual
        genome so the shader keeps evolving even when the spatial view is
        hidden or the user is looking at the feedback mode.

        The copy goes through the target genome's supported parameter API --
        the old ``g.params.update(...)`` was dead code twice over:
        ``VisualGenome.params`` is a property that rebuilds a fresh dict on
        every read (so ``.update()`` only mutated a throwaway copy) and
        ``ShaderGraphGenome`` (the default genome) has no ``params`` at all.

        The sync is throttled by ``spatial_champion_sync_interval`` so a
        champion that improves every frame cannot force a shader compile every
        frame. When a write changes ``shader_signature()``, the active program
        is invalidated and refreshed immediately; unchanged signatures leave
        the compiled shader and cache untouched.
        """
        eco = self.ecosystem
        if eco is None:
            return
        now = time.time()
        interval = float(getattr(self._config, "spatial_champion_sync_interval", 0.5))
        if now - float(getattr(self, "_last_spatial_sync_ts", 0.0)) < interval:
            return
        self._last_spatial_sync_ts = now
        alive = [o for o in eco.organisms if o.alive]
        if not alive:
            return
        genome = self.genome
        if genome is None:
            return
        best = max(alive, key=lambda o: o.fitness)
        source = getattr(best, "genome", None)
        if source is None or source is genome:
            return
        before_signature = genome_shader_signature(genome)
        try:
            params = flat_genome_params(source)
            preferred = {k: v for k, v in params.items() if k in self._SPATIAL_CHAMPION_GENES}
            # Legacy flat names first; otherwise copy gene-for-gene between
            # same-named stores so "scale" from the champion's field module
            # cannot land in the target's lighting module.
            written = write_genome_params(genome, preferred)
            if not written:
                written = copy_genome_params(genome, source)
            if written:
                self._logger.debug(
                    "Spatial champion synced into visual genome (fitness %.3f)",
                    float(best.fitness),
                )
                if genome_shader_signature(genome) != before_signature:
                    self._refresh_shader_for_genome(genome)
        except Exception as e:
            self._logger.debug(f"Champion sync failed: {e}")

    def _refresh_shader_for_genome(self, genome: Any) -> None:
        """Compile and bind a genome's program after an in-place gene sync."""
        try:
            self._last_module_fingerprint = None
            program = self._get_program(genome, allow_async=False)
            if program is not None:
                self._set_program(program)
        except Exception as e:
            self._logger.debug(f"Champion shader refresh failed: {e}")

    def _sync_camera_organisms(self) -> None:
        """Sync camera population births/deaths with the spatial ecosystem."""
        if self.ecosystem is None or self.camera_population is None:
            return
        try:
            existing_ids = {
                id(o)
                for o in self.ecosystem.organisms
                if hasattr(o, "genome") and hasattr(o.genome, "FLOAT_GENES")
            }
            for cam in self.camera_population.cameras:
                if cam.alive and id(cam) not in existing_ids:
                    cam.pos = [random.random(), random.random(), 0.0]
                    self.ecosystem.organisms.append(cam)
            dead = [
                o
                for o in self.ecosystem.organisms
                if hasattr(o, "genome") and hasattr(o.genome, "FLOAT_GENES") and not o.alive
            ]
            for o in dead:
                self.ecosystem.organisms.remove(o)
        except Exception as e:
            self._logger.debug(f"Camera organism sync failed: {e}")


