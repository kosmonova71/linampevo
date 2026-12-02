#!/usr/bin/env python3
"""Heredity layer: epigenetics, evolvability, and horizontal gene transfer.

These are the inheritance channels the spatial ecosystem previously lacked:

* **Epigenetics** — organisms acquire heritable trait marks during life
  (resource-channel preferences, niche affinity, stress). Marks decay over
  an organism's lifetime but pass to offspring at reduced strength, so
  lineages gradually adapt to the environments they actually experience.
* **Evolvability** — every organism carries its own mutation-rate
  multiplier, so lineages can evolve to be more or less mutable.
* **Horizontal gene transfer (HGT)** — symbiotic partners and neighbouring
  organisms can swap individual genes across species boundaries, producing
  hybrids that asexual cloning and same-lineage crossover cannot reach.
"""

from __future__ import annotations

import math
import random
from typing import Any

# Marks fade with a ~2 minute half-life: long enough to matter within a
# lifetime (60-240 s), short enough that unreinforced marks wash out
# across a few generations via the inheritance fidelity below.
EPIGENETIC_HALF_LIFE: float = 120.0
EPIGENETIC_INHERIT_FIDELITY: float = 0.6
EPIGENETIC_MAX_MARKS: int = 64
EPIGENETIC_MIN_MARK: float = 0.01

# Gene-transfer targets inside a ModularGenome-style ``to_dict`` payload.
# ``*_params`` sections hold numeric genes; the module selectors swap whole
# shader modules between donor and recipient.
_HGT_PARAM_SECTIONS = (
    "field_params",
    "warp_params",
    "palette_params",
    "feedback_params",
    "lighting_params",
    "camera_params",
    "particle_params",
    "post_params",
)
_HGT_MODULE_KEYS = (
    "field",
    "warp",
    "palette",
    "feedback_mode",
    "lighting",
    "camera",
    "particles",
    "post",
)


class Epigenome:
    """Heritable acquired trait marks (values clamped to ``[0, 1]``).

    Marks are keyed by trait name, e.g. ``"res_bass"`` (foraging preference
    for the bass resource channel), ``"niche:<name>"`` (affinity for the
    niche the organism has been living in) and ``"stress"`` (recent
    hardship, which raises evolvability).
    """

    def __init__(self, marks: dict[str, float] | None = None):
        self.marks: dict[str, float] = dict(marks or {})

    # ------------------------------------------------------------------
    # Mark maintenance
    # ------------------------------------------------------------------

    def acquire(self, key: str, amount: float = 0.05) -> None:
        """Reinforce a mark, creating it if needed."""
        if not key or amount <= 0.0:
            return
        self.marks[key] = min(1.0, self.marks.get(key, 0.0) + amount)
        if len(self.marks) > EPIGENETIC_MAX_MARKS:
            # Evict the weakest mark so niche-hopping cannot grow the map
            # without bound.
            weakest = min(self.marks, key=lambda k: self.marks[k])
            if self.marks[weakest] <= self.marks.get(key, 0.0):
                del self.marks[weakest]

    def decay(self, dt: float, half_life: float = EPIGENETIC_HALF_LIFE) -> None:
        """Fade all marks exponentially."""
        if dt <= 0.0 or not self.marks:
            return
        factor = math.exp(-math.log(2.0) * dt / max(half_life, 1e-3))
        for key in list(self.marks):
            v = self.marks[key] * factor
            if v < EPIGENETIC_MIN_MARK:
                del self.marks[key]
            else:
                self.marks[key] = v

    def boost(self, key: str) -> float:
        """Current strength of a mark (0 when absent)."""
        return self.marks.get(key, 0.0)

    # ------------------------------------------------------------------
    # Inheritance
    # ------------------------------------------------------------------

    def inherit_child(
        self,
        fidelity: float = EPIGENETIC_INHERIT_FIDELITY,
        jitter: float = 0.1,
    ) -> Epigenome:
        """Produce the offspring epigenome: parent's marks, decayed."""
        marks = {
            k: min(1.0, v * fidelity * random.uniform(1.0 - jitter, 1.0 + jitter))
            for k, v in self.marks.items()
        }
        return Epigenome(marks)

    @staticmethod
    def merge(a: Epigenome, b: Epigenome) -> Epigenome:
        """Blend two epigenomes for sexual reproduction.

        Marks present in both parents are averaged; marks found in only
        one parent are halved (recombination rarely preserves a trait
        wholesale from a single side).
        """
        merged: dict[str, float] = {}
        for key in set(a.marks) | set(b.marks):
            av = a.marks.get(key)
            bv = b.marks.get(key)
            if av is not None and bv is not None:
                merged[key] = (av + bv) * 0.5
            else:
                merged[key] = (av if av is not None else bv) * 0.5  # type: ignore[operator]
        return Epigenome(merged)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, float]:
        return dict(self.marks)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Epigenome:
        marks = {
            str(k): min(1.0, max(0.0, float(v)))
            for k, v in (data or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        return cls(marks)


def transfer_genes(
    donor: Any,
    recipient: Any,
    count: int = 3,
    rng: random.Random | None = None,
) -> int:
    """Move up to ``count`` genes from ``donor`` into ``recipient`` in place.

    Works on any genome exposing ``to_dict``/``from_dict`` with the
    ``ModularGenome`` payload shape. A "gene" is either a single numeric
    parameter inside a ``*_params`` section or an entire module selector
    (field type, warp, palette, ...). Returns the number of genes moved;
    0 means the transfer was impossible (unsupported genome, identical
    genomes, or no shared genes).
    """
    rand = rng or random
    if donor is None or recipient is None or donor is recipient:
        return 0
    if count <= 0:
        return 0
    to_dict = getattr(donor, "to_dict", None)
    from_dict = getattr(recipient, "from_dict", None)
    if not callable(to_dict) or not callable(from_dict):
        return 0

    try:
        src = donor.to_dict()
        dst = recipient.to_dict()
    except Exception:
        return 0
    if not isinstance(src, dict) or not isinstance(dst, dict):
        return 0

    # Build the candidate gene pool: ("param", section, key) and
    # ("module", key) tuples whose values exist on both genomes.
    candidates: list[tuple] = []
    for section in _HGT_PARAM_SECTIONS:
        s_params = src.get(section)
        d_params = dst.get(section)
        if not isinstance(s_params, dict) or not isinstance(d_params, dict):
            continue
        for key, s_val in s_params.items():
            if key in d_params and isinstance(s_val, (int, float)) and not isinstance(s_val, bool):
                candidates.append(("param", section, key))
    candidates.extend(
        ("module", key)
        for key in _HGT_MODULE_KEYS
        if key in src and key in dst and src[key] != dst[key]
    )

    # Flat-param genomes (e.g. VisualGenome) expose genes as top-level
    # numeric keys rather than *_params sections. Treat each shared,
    # differing numeric key as a gene. Metadata keys are "_"-prefixed and
    # non-numeric values (dicts, lists, strings) are skipped, so ModularGenome
    # payloads contribute nothing here.
    covered = {gene[-1] for gene in candidates}
    for key, s_val in src.items():
        if key.startswith("_") or key in covered:
            continue
        d_val = dst.get(key)
        if (
            isinstance(s_val, (int, float))
            and not isinstance(s_val, bool)
            and isinstance(d_val, (int, float))
            and not isinstance(d_val, bool)
            and s_val != d_val
        ):
            candidates.append(("flat", key))

    if not candidates:
        return 0

    moved = 0
    for gene in rand.sample(candidates, min(count, len(candidates))):
        if gene[0] == "param":
            _, section, key = gene
            dst[section][key] = src[section][key]
        else:
            # "module" and "flat" genes are both top-level keys.
            dst[gene[1]] = src[gene[1]]
        moved += 1

    if moved == 0:
        return 0
    try:
        recipient.from_dict(dst)
    except Exception:
        return 0

    # Record the event in the genome's mutation history when available so
    # lineage inspectors can see horizontal transfers alongside mutations.
    # The cap mirrors ModularGenome.MAX_MUTATION_HISTORY (64).
    history = getattr(recipient, "mutations", None)
    if isinstance(history, list):
        history.append(f"hgt:{moved}")
        del history[:-64]
    return moved
