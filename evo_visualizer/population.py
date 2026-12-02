"""Population and MemoryDNA for evolutionary simulation."""

from __future__ import annotations

import json
import logging
import math
import random
import threading
import time
from pathlib import Path
from typing import Any

from evo.genome_base import GenomeBase
from evo_visualizer.genomes import VisualGenome

logger = logging.getLogger(__name__)

_PARAM_RANGES: dict[str, tuple[float, float]] | None = None


def _param_ranges() -> dict[str, tuple[float, float]]:
    """Merged ``BOUNDS`` table from the gene modules, keyed by flat param name.

    Used to normalise the flat-parameter distance fallback so a difference of
    one gene is comparable across genes with very different numeric ranges.
    """
    global _PARAM_RANGES
    if _PARAM_RANGES is None:
        ranges: dict[str, tuple[float, float]] = {}
        try:
            import importlib

            for mod_name in (
                "camera_genes",
                "field_genes",
                "colour_genes",
                "particle_genes",
                "feedback_genes",
                "lighting_genes",
                "behaviour_genes",
            ):
                mod = importlib.import_module(f"evo_renderer.genes.{mod_name}")
                bounds = getattr(mod, "BOUNDS", None)
                if isinstance(bounds, dict):
                    for k, ab in bounds.items():
                        try:
                            lo, hi = float(ab[0]), float(ab[1])
                        except (TypeError, ValueError, IndexError):
                            continue
                        ranges.setdefault(str(k), (lo, hi))
        except Exception:
            pass
        _PARAM_RANGES = ranges
    return _PARAM_RANGES


class Population:
    """Manages a population of evolving genomes.

    Genome-type agnostic: it only relies on the :class:`GenomeBase` contract
    (``fitness``, ``lineage``, ``mutate``, ``clone``, ``crossover``), so the
    same population works for both ``VisualGenome`` and ``ModularGenome``.
    Thread-safe for concurrent access.

    Features:
    - NSGA-II selection with Pareto dominance and crowding distance
    - Fitness sharing / niching for diversity maintenance
    - Speciation support with species tracking
    - Adaptive mutation rates based on population diversity
    - Elite preservation with diversity pressure
    """

    def __init__(
        self,
        size: int = 32,
        crossover_rate: float = 0.3,
        genome_factory=None,
        elite_fraction: float = 0.15,
        tournament_size: int = 4,
        # New parameters for diversity maintenance
        fitness_sharing_sigma: float = 0.15,
        fitness_sharing_alpha: float = 1.0,
        min_mutation_rate: float = 0.05,
        max_mutation_rate: float = 0.3,
        speciation_threshold: float = 0.3,
        diversity_target: float = 0.4,
        immigration_rate: float = 0.02,
        speciation_mate_rate: float = 0.5,
    ):
        self.size = max(1, int(size))
        self.crossover_rate = float(crossover_rate)
        self._elite_fraction = max(0.0, min(0.5, float(elite_fraction)))
        self._tournament_size = max(2, int(tournament_size))
        self.organisms: list[Any] = []
        self._generation = 0
        self._best_fitness = 0.0
        self._lineage: dict[str, int] = {}
        self._genome_factory = genome_factory
        self._lock = threading.RLock()

        # Diversity maintenance parameters
        self._fitness_sharing_sigma = max(0.01, float(fitness_sharing_sigma))
        self._fitness_sharing_alpha = max(0.1, float(fitness_sharing_alpha))
        self._min_mutation_rate = max(0.0, min(1.0, float(min_mutation_rate)))
        self._max_mutation_rate = max(0.0, min(1.0, float(max_mutation_rate)))
        self._speciation_threshold = max(0.0, min(1.0, float(speciation_threshold)))
        self._diversity_target = max(0.0, min(1.0, float(diversity_target)))
        self._immigration_rate = max(0.0, min(1.0, float(immigration_rate)))
        self._speciation_mate_rate = max(0.0, min(1.0, float(speciation_mate_rate)))

        # Diversity bookkeeping refreshed each evolve() call.
        self._last_diversity: float | None = None
        self._isolation: dict[int, float] = {}
        self._total_immigrants = 0

        # Species tracking
        self._species: dict[int, dict] = {}  # species_id -> {members, centroid, age}
        self._next_species_id = 0

        # Adaptive mutation rate
        self._current_mutation_rate = (self._min_mutation_rate + self._max_mutation_rate) / 2.0

        def _default_factory():
            return VisualGenome(strength=0.1, generation=0)

        if genome_factory is None:
            genome_factory = _default_factory
        self._genome_factory = genome_factory

        for _ in range(self.size):
            g = genome_factory()
            self.organisms.append(g)
            self._record_lineage(g.lineage)

    def evolve(self, fitness_fn) -> None:
        with self._lock:
            from evo_bio.pareto import Objectives, ParetoFront

            for g in self.organisms:
                if hasattr(g, "age_one_generation"):
                    g.age_one_generation()
                else:
                    g.age = getattr(g, "age", 0) + 1

            # Evaluate all organisms and build Pareto front.
            front = ParetoFront()
            scored: list[tuple[float, Any]] = []
            for g in self.organisms:
                if hasattr(g, "objectives") and isinstance(g.objectives, Objectives):
                    objectives = g.objectives
                else:
                    scalar = fitness_fn(g)
                    objectives = Objectives(
                        beauty=float(scalar) * 0.4,
                        novelty=float(scalar) * 0.15,
                        audio_sync=float(scalar) * 0.1,
                        performance=1.0,
                        species_health=float(scalar) * 0.1,
                        motion=float(scalar) * 0.1,
                        complexity=float(scalar) * 0.1,
                        memory=float(scalar) * 0.05,
                    )
                    if hasattr(g, "objectives"):
                        g.objectives = objectives
                front.add(self._key_of(g), objectives)
                scored.append((objectives.scalar(), g))

            front.build()

            # Apply fitness sharing for diversity maintenance
            self._apply_fitness_sharing(scored, front)

            # Re-sort after fitness sharing
            scored.sort(
                key=lambda x: (
                    front.rank_of(self._key_of(x[1])),
                    -x[0],
                )
            )

            best_scalar = scored[0][0] if scored else 0.0
            self._best_fitness = max(self._best_fitness, best_scalar)

            # Update species tracking
            self._update_species(scored)

            # Adaptive mutation rate based on diversity
            self._adapt_mutation_rate(scored)

            # Parent-selection weights combine Pareto rank, niche-shared
            # fitness and phenotypic isolation so crowded clones cannot
            # monopolise reproduction. Species ids feed speciation-aware
            # mating below.
            weights = self._parent_weights(scored, front)
            species_of = self._species_map()

            # Immigration: when diversity collapses well below target, boost
            # the rate at which fresh genomes enter the population. Mutation
            # alone cannot reintroduce genetic material that was lost.
            diversity = (
                self._last_diversity if self._last_diversity is not None else 1.0
            )
            immigrant_p = self._immigration_rate
            if diversity < self._diversity_target * 0.35:
                immigrant_p *= 4.0

            elite_count = max(1, int(self.size * self._elite_fraction))
            elite = scored[:elite_count]
            new_organisms: list[Any] = [g.clone() for _, g in elite]
            for g in new_organisms:
                if hasattr(g, "compute_entropy"):
                    g.compute_entropy()

            while len(new_organisms) < self.size:
                # Use adaptive mutation rate
                mutation_rate = self._current_mutation_rate

                if immigrant_p > 0.0 and random.random() < immigrant_p:
                    child = self._genome_factory()
                    self._total_immigrants += 1
                    if hasattr(child, "compute_entropy"):
                        child.compute_entropy()
                elif random.random() < self.crossover_rate and len(scored) >= 2:
                    parent_a = self._select_parent(scored, weights, species_of)
                    parent_b = self._select_parent(
                        scored,
                        weights,
                        species_of,
                        anchor=parent_a,
                        same_species=random.random() < self._speciation_mate_rate,
                    )
                    if parent_b is parent_a:
                        child = parent_a.clone()
                    else:
                        child = parent_a.crossover(parent_b)
                    child.mutate(strength=mutation_rate)
                    if hasattr(child, "parent_id"):
                        child.parent_id = self._key_of(parent_a)
                    if hasattr(child, "compute_entropy"):
                        child.compute_entropy()
                else:
                    parent = self._select_parent(scored, weights, species_of)
                    child = parent.clone()
                    child.mutate(strength=mutation_rate)
                    if hasattr(child, "parent_id"):
                        child.parent_id = self._key_of(parent)
                    if hasattr(child, "compute_entropy"):
                        child.compute_entropy()

                child.generation = self._generation + 1
                new_organisms.append(child)
                self._record_lineage(child.lineage)

            self.organisms = new_organisms[: self.size]
            self._generation += 1

    def _org_distance(self, a: Any, b: Any) -> float | None:
        """Phenotypic distance via the genome's own ``distance()``.

        Returns ``None`` when the genome class does not override the
        :class:`GenomeBase` no-op default, so callers can fall back to the
        flat-parameter distance.  Values are clamped to the 0..1 contract.
        """
        metric = getattr(a, "distance", None)
        if not callable(metric):
            return None
        base_impl = getattr(GenomeBase, "distance", None)
        impl = getattr(metric, "__func__", metric)
        if base_impl is not None and impl is base_impl:
            return None
        try:
            d = float(metric(b))
        except (AttributeError, TypeError, ValueError):
            return None
        return min(1.0, max(0.0, d))

    def _pair_distance(self, org_i: Any, org_j: Any) -> float:
        """Distance between two organisms: native metric first, params fallback."""
        d = self._org_distance(org_i, org_j)
        if d is not None:
            return d
        return self._genome_distance(self._genome_params(org_i), self._genome_params(org_j))

    @staticmethod
    def _key_of(g: Any) -> str:
        """Stable population key for an organism.

        ``lineage`` may legitimately be ``None`` on freshly built genomes;
        ``getattr`` defaults do not catch that, so fall back to ``id``.
        """
        lin = getattr(g, "lineage", None)
        return lin if lin else str(id(g))

    def _apply_fitness_sharing(self, scored: list[tuple[float, Any]], front: Any) -> None:
        """Apply fitness sharing to maintain diversity.

        Fitness sharing reduces the fitness of individuals that are similar
        to many others, encouraging the population to spread across the
        Pareto front.

        The pairwise distance matrix is computed once and reused for three
        things: the sharing kernel itself, adaptive ``sigma`` (set near the
        median separation so sharing stays meaningful across genome types
        with different distance scales), and per-organism nearest-neighbour
        isolation consumed by :meth:`_parent_weights`. The mean pairwise
        distance is cached in ``_last_diversity`` for
        :meth:`_adapt_mutation_rate` and the immigration check.
        """
        self._last_diversity = None
        self._isolation = {}
        n = len(scored)
        if n < 2:
            return

        dist = [[0.0] * n for _ in range(n)]
        flat: list[float] = []
        for i in range(n):
            org_i = scored[i][1]
            for j in range(i + 1, n):
                d = self._pair_distance(org_i, scored[j][1])
                dist[i][j] = dist[j][i] = d
                flat.append(d)

        if flat:
            flat.sort()
            median = flat[len(flat) // 2]
            # Aim for the sharing radius near the typical separation: too
            # small and nobody shares fitness, too large and everybody does.
            self._fitness_sharing_sigma = min(0.5, max(0.02, median * 0.5))
            self._last_diversity = sum(flat) / len(flat)

        sigma = self._fitness_sharing_sigma
        alpha = self._fitness_sharing_alpha
        shared_fitness = [0.0] * n
        for i in range(n):
            niche_count = 0.0
            min_dist = float("inf")
            for j in range(n):
                if i == j:
                    continue
                d = dist[i][j]
                if d < min_dist:
                    min_dist = d
                if d < sigma:
                    # Sharing function: 1 - (dist/sigma)^alpha
                    niche_count += 1.0 - (d / sigma) ** alpha
            self._isolation[id(scored[i][1])] = min_dist

            # Shared fitness = raw_fitness / (1 + niche_count)
            raw_fitness = scored[i][0]
            shared_fitness[i] = raw_fitness / (1.0 + niche_count)

        # Update scored with shared fitness
        for i in range(n):
            scored[i] = (shared_fitness[i], scored[i][1])

    @staticmethod
    def _genome_params(org: Any) -> dict:
        """Return a flat numeric param dict for *org*, whichever genome type."""
        params = getattr(org, "params", None)
        if isinstance(params, dict):
            return params
        all_params = getattr(org, "_all_params", None)
        if callable(all_params):
            try:
                result = all_params()
            except Exception:
                return {}
            return result if isinstance(result, dict) else {}
        return {}

    def _genome_distance(self, params1: dict, params2: dict) -> float:
        """Calculate normalized distance between two genome parameter sets."""
        if not params1 or not params2:
            return 1.0

        common_keys = set(params1.keys()) & set(params2.keys())
        if not common_keys:
            return 1.0

        ranges = _param_ranges()
        total_dist = 0.0
        count = 0
        for k in common_keys:
            v1 = params1[k]
            v2 = params2[k]
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                diff = abs(float(v1) - float(v2))
                bound = ranges.get(k)
                if bound is not None:
                    span = max(abs(bound[1] - bound[0]), 1e-6)
                    total_dist += min(diff / span, 1.0)
                else:
                    denom = max(abs(float(v1)), abs(float(v2)), 1.0)
                    total_dist += min(diff / denom, 1.0)
                count += 1

        return total_dist / max(count, 1)

    def _update_species(self, scored: list[tuple[float, Any]]) -> None:
        """Update species tracking for speciation support.

        Organisms rejoin a previous-generation species when they fall within
        the speciation threshold of its centroid (nearest centroid wins), so
        species ids remain stable across generations instead of being
        renumbered from zero on every call. Unassigned organisms found new
        singleton species with fresh ids from a monotonic counter, preserving
        ``age`` for continuing species.
        """
        new_species: dict[int, dict] = {}
        next_fresh = self._next_species_id

        def _fresh_sid() -> int:
            nonlocal next_fresh
            while next_fresh in self._species or next_fresh in new_species:
                next_fresh += 1
            sid = next_fresh
            next_fresh += 1
            return sid

        for _, org in scored:
            best_sid = None
            best_dist = self._speciation_threshold
            for sid, sp_data in self._species.items():
                centroid = sp_data.get('centroid')
                if centroid is None:
                    continue
                dist = self._pair_distance(org, centroid)
                if dist < best_dist:
                    best_dist = dist
                    best_sid = sid

            if best_sid is not None:
                old = self._species[best_sid]
                entry = new_species.setdefault(
                    best_sid,
                    {
                        'members': [],
                        'centroid': old.get('centroid'),
                        'age': old.get('age', 0) + 1,
                    },
                )
                entry['members'].append(org)
            else:
                sid = _fresh_sid()
                new_species[sid] = {'members': [org], 'centroid': None, 'age': 0}

        self._next_species_id = next_fresh

        # Recompute centroids
        for sp_data in new_species.values():
            members = sp_data['members']
            if len(members) > 1:
                centroid = members[0].clone()
                param_sums: dict[str, float] = {}
                param_counts: dict[str, int] = {}
                for m in members:
                    params = self._genome_params(m)
                    for k, v in params.items():
                        if isinstance(v, (int, float)):
                            param_sums[k] = param_sums.get(k, 0.0) + float(v)
                            param_counts[k] = param_counts.get(k, 0) + 1
                avg_params = {}
                for k in param_sums:
                    if param_counts[k] > 0:
                        avg_params[k] = param_sums[k] / param_counts[k]
                # Use params setter to update centroid
                centroid.params = avg_params
                if hasattr(centroid, 'clamp'):
                    centroid.clamp()
                sp_data['centroid'] = centroid
            elif len(members) == 1:
                sp_data['centroid'] = members[0].clone()

        self._species = new_species

    def _adapt_mutation_rate(self, scored: list[tuple[float, Any]]) -> None:
        """Adapt mutation rate based on population diversity."""
        if len(scored) < 2:
            return

        # Reuse the mean pairwise distance already computed by
        # _apply_fitness_sharing; only recompute if it is unavailable.
        avg_diversity = self._last_diversity
        if avg_diversity is None:
            total_dist = 0.0
            count = 0
            for i in range(len(scored)):
                _, org_i = scored[i]
                for j in range(i + 1, len(scored)):
                    _, org_j = scored[j]
                    dist = self._pair_distance(org_i, org_j)
                    total_dist += dist
                    count += 1

            if count == 0:
                return
            avg_diversity = total_dist / count

        # Adjust mutation rate: increase if diversity is low, decrease if high
        if avg_diversity < self._diversity_target * 0.5:
            # Low diversity - increase mutation
            self._current_mutation_rate = min(
                self._max_mutation_rate,
                self._current_mutation_rate * 1.1
            )
        elif avg_diversity > self._diversity_target * 1.5:
            # High diversity - decrease mutation
            self._current_mutation_rate = max(
                self._min_mutation_rate,
                self._current_mutation_rate * 0.95
            )
        else:
            # Near target - slow adaptation toward center
            center = (self._min_mutation_rate + self._max_mutation_rate) / 2.0
            if self._current_mutation_rate > center:
                self._current_mutation_rate *= 0.99
            else:
                self._current_mutation_rate *= 1.01

    def _species_map(self) -> dict[str, int]:
        """Map organism key -> species id for the current generation."""
        out: dict[str, int] = {}
        for sid, sp_data in self._species.items():
            for member in sp_data.get('members', []):
                out[self._key_of(member)] = sid
        return out

    def _parent_weights(self, scored: list[tuple[float, Any]], front: Any) -> list[float]:
        """Selection weights combining rank, shared fitness and isolation.

        ``ParetoFront.select`` only sees Pareto rank, so crowded front-0
        clones out-breed genetically distinct organisms. These weights keep
        exponential rank pressure but multiply by the niche-shared fitness
        (already penalised for crowding) and by nearest-neighbour isolation,
        giving phenotypically novel organisms extra reproductive opportunities.
        """
        iso_vals = [self._isolation.get(id(g), 0.0) for _, g in scored]
        max_iso = max(iso_vals) or 1.0
        max_shared = max((s for s, _ in scored), default=0.0) or 1.0
        weights: list[float] = []
        for (shared, g), iso in zip(scored, iso_vals, strict=True):
            rank = front.rank_of(self._key_of(g))
            w = math.exp(-2.0 * rank)
            w *= 0.05 + shared / max_shared
            w *= 0.3 + iso / max_iso
            weights.append(max(w, 1e-12))
        return weights

    def _select_parent(
        self,
        scored: list[tuple[float, Any]],
        weights: list[float],
        species_of: dict[str, int] | None = None,
        anchor: Any = None,
        same_species: bool = False,
    ) -> Any:
        """Weighted-random parent pick honouring species constraints.

        When ``anchor`` is given, candidates are restricted to its species
        (``same_species=True``) or to other species, implementing
        speciation-aware mating. Falls back to the whole population when a
        filter would leave no candidates (e.g. a singleton species).
        """
        idxs = list(range(len(scored)))
        if anchor is not None and species_of:
            anchor_sid = species_of.get(self._key_of(anchor))
            if anchor_sid is not None:
                idxs = [
                    i
                    for i in idxs
                    if scored[i][1] is not anchor
                    and (
                        species_of.get(self._key_of(scored[i][1])) == anchor_sid
                        if same_species
                        else species_of.get(self._key_of(scored[i][1])) != anchor_sid
                    )
                ]
        if not idxs:
            idxs = [i for i in range(len(scored)) if scored[i][1] is not anchor]
        if not idxs:
            idxs = list(range(len(scored)))

        total = sum(weights[i] for i in idxs)
        if total <= 0.0:
            return scored[random.choice(idxs)][1]
        r = random.random() * total
        acc = 0.0
        for i in idxs:
            acc += weights[i]
            if r <= acc:
                return scored[i][1]
        return scored[idxs[-1]][1]

    def _tournament_select(self, scores):
        contestants = random.sample(scores, min(self._tournament_size, len(scores)))
        return max(contestants, key=lambda x: x[0])[1]

    def _record_lineage(self, lineage: str) -> None:
        """Increment the lineage counter, keeping the dict bounded.

        Without a cap the set of unique lineage strings grows forever over long
        sessions; we keep the most recent entries only.
        Thread-safe: caller must hold lock.
        """
        self._lineage[lineage] = self._lineage.get(lineage, 0) + 1
        if len(self._lineage) > 1024:
            # Drop the oldest recorded lineage (dicts preserve insertion order).
            self._lineage.pop(next(iter(self._lineage)))

    def best(self) -> Any:
        """Return the organism with highest Pareto rank (closest to front 0)."""
        with self._lock:
            from evo_bio.pareto import ParetoFront

            if not self.organisms:
                return None
            front = ParetoFront()
            for g in self.organisms:
                obj = getattr(g, "objectives", None)
                if obj is None:
                    from evo_bio.pareto import Objectives

                    obj = Objectives()
                front.add(self._key_of(g), obj)
            front.build()
            best_id = front.best()
            for g in self.organisms:
                if self._key_of(g) == best_id:
                    return g
            return self.organisms[0]

    def stats(self) -> dict:
        """Return population statistics."""
        with self._lock:
            # Calculate diversity
            diversity = 0.0
            if len(self.organisms) > 1:
                total_dist = 0.0
                count = 0
                for i in range(len(self.organisms)):
                    for j in range(i + 1, len(self.organisms)):
                        dist = self._pair_distance(self.organisms[i], self.organisms[j])
                        total_dist += dist
                        count += 1
                if count > 0:
                    diversity = total_dist / count

            return {
                "size": len(self.organisms),
                "generation": self._generation,
                "best_fitness": self._best_fitness,
                "unique_lineages": len(self._lineage),
                "num_species": len(self._species),
                "avg_species_age": sum(s['age'] for s in self._species.values()) / max(len(self._species), 1),
                "diversity": diversity,
                "mutation_rate": self._current_mutation_rate,
                "immigrants": self._total_immigrants,
            }


class MemoryDNA:
    """Tracks lineage and mutation history for hereditary presets."""

    def __init__(self, preset_dir: Path | None = None):
        self.preset_dir = preset_dir or Path.home() / ".evo_renderer" / "lineage"
        self.preset_dir.mkdir(parents=True, exist_ok=True)
        self._lineage_file = self.preset_dir / "lineage.json"
        self._records: dict[str, dict] = {}
        self._last_save = 0.0
        self._save_interval = 30.0
        self._load()

    def _load(self) -> None:
        """Load lineage records from disk."""
        try:
            if self._lineage_file.exists():
                with self._lineage_file.open() as f:
                    self._records = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            logger.debug("Failed to load lineage records: %s", e)
            self._records = {}
        # Legacy records stored a full ``genome.to_dict()`` snapshot per
        # lineage (the file grew to tens of MB), which made every periodic
        # ``_save`` a multi-second render-thread stall.  The params payload is
        # write-only — nothing reads it back — so drop it on load; new records
        # store the compact shader signature instead.
        for rec in self._records.values():
            if isinstance(rec, dict):
                rec.pop("params", None)

    def _save(self) -> None:
        """Save lineage records to disk (atomic write-then-rename)."""
        try:
            tmp = self._lineage_file.with_name(self._lineage_file.name + ".tmp")
            with tmp.open("w") as f:
                json.dump(self._records, f, default=str)
            tmp.replace(self._lineage_file)
        except Exception as e:
            logger.warning(f"Failed to save lineage: {e}")

    def record(self, genome: Any) -> None:
        """Record a genome in the lineage database.

        Args:
            genome: Genome to record
        """
        objectives = getattr(genome, "objectives", None)
        params = None
        sig_factory = getattr(genome, "shader_signature", None)
        if callable(sig_factory):
            try:
                params = sig_factory()
            except Exception:
                params = None
        if params is None:
            try:
                params = genome.to_dict()
            except Exception:
                params = {}
        record = {
            "parent": genome.parent_id,
            "generation": genome.generation,
            "objectives": objectives.to_dict() if objectives else {},
            "mutations": list(genome.mutations[-10:]),
            "timestamp": time.time(),
            "params": params,
        }
        self._records[genome.lineage] = record
        # Bound the in-memory lineage log so it cannot grow without limit over
        # long sessions (one entry per unique lineage). Disk is the durable copy.
        if len(self._records) > 2000:
            oldest = min(
                self._records,
                key=lambda k: self._records[k].get("timestamp", 0.0),
            )
            del self._records[oldest]
        now = time.time()
        if now - self._last_save >= self._save_interval:
            self._last_save = now
            self._save()

    def get_lineage(self, lineage_id: str) -> dict | None:
        """Get lineage history for a genome.

        Args:
            lineage_id: Lineage identifier

        Returns:
            Lineage record or None
        """
        return self._records.get(lineage_id)

    def trim_to(self, max_records: int) -> int:
        """Drop the oldest lineage records until ``len <= max_records``.

        Used by the proactive memory watchdog so the in-memory lineage log
        (one entry per unique lineage, retained for heredity) cannot grow
        without bound over a long session. Disk remains the durable copy.
        Returns the number of records dropped.
        """
        max_records = max(1, int(max_records))
        dropped = 0
        while len(self._records) > max_records:
            oldest = min(
                self._records,
                key=lambda k: self._records[k].get("timestamp", 0.0),
            )
            del self._records[oldest]
            dropped += 1
        return dropped

    def export_preset(self, genome: Any, path: Path | None = None) -> bool:
        """Export genome as hereditary preset.

        Args:
            genome: Genome to export
            path: Export path

        Returns:
            True if successful
        """
        try:
            if path is None:
                path = self.preset_dir / f"lineage_{genome.lineage}.json"

            preset = {
                "genome": genome.to_dict(),
                "parent": genome.parent_id,
                "generation": genome.generation,
                "fitness": genome.fitness,
                "mutations": list(genome.mutations),
                "timestamp": time.time(),
            }

            path = Path(path)
            tmp = path.with_name(path.name + ".tmp")
            with tmp.open("w") as f:
                json.dump(preset, f, indent=2, default=str)
            tmp.replace(path)
            return True
        except Exception as e:
            logger.warning(f"Failed to export preset: {e}")
            return False


def _hsv_to_rgb(h: float, s: float, v: float) -> tuple[float, float, float]:
    i = int(h * 6.0) % 6
    f = h * 6.0 - int(h * 6.0)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    if i == 0:
        return (v, t, p)
    if i == 1:
        return (q, v, p)
    if i == 2:
        return (p, v, t)
    if i == 3:
        return (p, q, v)
    if i == 4:
        return (t, p, v)
    return (v, p, q)


# Complexity tiers (spec 57): evolution acquires complexity over time.
COMPLEXITY_TIERS = [
    ("fbm", "none"),  # 0 simple noise
    ("fbm", "curl"),  # 1 fbm
    ("fbm", "vortex"),  # 2 curl
    ("voronoi", "none"),  # 3 voronoi
    ("reaction_diffusion", "curl"),  # 4 reaction diffusion
    ("mandelbrot", "twist"),  # 5 volumetric-ish
    ("sdf", "vortex"),  # 6 raymarch
    ("sdf", "curl"),  # 7 hybrid
]

SIGNAL_TYPES = ("danger", "food", "mate", "music")
