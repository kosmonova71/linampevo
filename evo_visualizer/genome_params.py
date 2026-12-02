#!/usr/bin/env python3
"""Genome parameter access helpers.

Flat read/write views over the heterogeneous genome types used by the
renderer (``ModularGenome`` per-module dicts, ``ShaderGraphGenome`` node
params, ``VisualGenome`` settable ``params`` property, plain attribute
genomes).  Extracted from :class:`evo_visualizer.renderer.EvoRenderer` so
the logic is testable and reusable without a GL context.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

logger = logging.getLogger(__name__)

#: Per-module parameter dicts of a ModularGenome (the pipeline's field
#: pass). The ``extra_*_params`` lists are skipped on purpose: they are
#: positional module lists, not flat genes.
NAMED_PARAM_STORES = (
    "field_params",
    "warp_params",
    "palette_params",
    "feedback_params",
    "lighting_params",
    "camera_params",
    "particle_params",
    "post_params",
)


def get_field_genome(genome: Any) -> Any:
    """Return the primary field-pass ModularGenome from a PipelineGenome,
    or the genome itself if it's already a ModularGenome."""
    try:
        from evo.modular_genome import ModularGenome
        from evo.pipeline_genome import PipelineGenome

        if isinstance(genome, PipelineGenome):
            for p in genome.passes:
                if p.pass_type == "field":
                    return p.modules
            return genome.passes[0].modules if genome.passes else ModularGenome()
    except ImportError:
        logger.debug("PipelineGenome import unavailable, using fallback genome")
    return genome


def flat_genome_params(genome: Any) -> dict[str, float]:
    """Flat numeric gene view of ``genome`` using its own API.

    Graph genomes are handled before serialized signatures because their
    numeric genes live below each node's ``params`` mapping. Other genomes
    use ``shader_signature()``, ``params`` or ``to_dict()``. Nested dicts
    are flattened two levels deep; bools, strings (module selections) and
    lists of strings are skipped.
    """
    nodes = graph_nodes(genome)
    if nodes is not None:
        flat: dict[str, float] = {}
        for params in nodes.values():
            for key, value in params.items():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                flat[str(key)] = float(value)
        if flat:
            return flat

    for name in ("shader_signature", "params", "to_dict"):
        member = getattr(genome, name, None)
        if member is None:
            continue
        try:
            data = member() if callable(member) else member
        except Exception as e:
            logger.debug("Failed to extract genome data from %s: %s", name, e)
            continue
        if not isinstance(data, dict):
            continue
        flat = {}

        def _collect(mapping: dict[str, Any], depth: int, flat: dict[str, float]) -> None:
            for key, value in mapping.items():
                if isinstance(value, bool):
                    continue
                if isinstance(value, (int, float)):
                    flat[str(key)] = float(value)
                elif isinstance(value, dict) and depth > 0:
                    _collect(value, depth - 1, flat)
                elif isinstance(value, list) and depth > 0:
                    for item in value:
                        if isinstance(item, dict):
                            _collect(item, depth - 1, flat)

        _collect(data, 2, flat)
        if flat:
            return flat
    return {}


def genome_shader_signature(genome: Any) -> dict[str, Any]:
    """Return a stable, shader-relevant signature for change detection.

    Returns:
        A dictionary representing the genome's shader signature, or empty dict if unavailable
    """
    for name in ("shader_signature", "to_dict"):
        member = getattr(genome, name, None)
        if member is None:
            continue
        try:
            signature = member() if callable(member) else member
        except Exception as e:
            logger.debug("Failed to read genome signature from %s: %s", name, e)
            continue
        return copy.deepcopy(signature)
    return {}


def graph_nodes(genome: Any) -> dict[str, dict[str, Any]] | None:
    """Map of ``node_id -> params dict`` for a graph genome, else None.

    Returns ``None`` when the genome has no graph layout so callers can
    tell "no such structure" apart from "structure present but empty".

    Returns:
        Dictionary mapping node IDs to parameter dictionaries, or None if no graph structure
    """
    nodes = getattr(getattr(genome, "graph", None), "nodes", None)
    if isinstance(nodes, dict):
        return {
            str(nid): node.params
            for nid, node in nodes.items()
            if isinstance(getattr(node, "params", None), dict)
        }
    if isinstance(nodes, list):
        result: dict[str, dict] = {}
        for node in nodes:
            store = getattr(node, "params", None)
            nid = getattr(node, "node_id", None)
            if isinstance(store, dict) and nid is not None:
                result[str(nid)] = store
        return result
    return None


def graph_node_types(genome: Any) -> dict[str, str | None] | None:
    """Map graph node IDs to node types without exposing node objects.

    Returns:
        Dictionary mapping node IDs to node types, or None if no graph structure
    """
    nodes = getattr(getattr(genome, "graph", None), "nodes", None)
    if isinstance(nodes, dict):
        return {str(nid): getattr(node, "ntype", None) for nid, node in nodes.items()}
    if isinstance(nodes, list):
        return {
            str(getattr(node, "node_id", index)): getattr(node, "ntype", None)
            for index, node in enumerate(nodes)
        }
    return None


def write_genome_params(genome: Any, params: dict[str, float]) -> bool:
    """Write flat ``params`` into ``genome`` through its supported API.

    Returns True when at least one gene actually changed. Dispatches on
    the genome's layout instead of assuming a single ``params`` dict:

    * per-module dicts (``ModularGenome``, the pipeline's field pass):
      keys are written into every module dict that owns them.
    * graph nodes (``ShaderGraphGenome``): same, per node parameters.
    * a *settable* ``params`` property (``VisualGenome``): assigns the
      whole merged dict -- never ``params.update(...)``, which would
      mutate the temporary dict the getter just built.
    * otherwise: existing numeric attributes only, so no bogus attributes
      are invented on a genome that has no such gene.

    Returns:
        True if any parameters were changed, False otherwise
    """
    target = get_field_genome(genome)

    stores = [getattr(target, name, None) for name in NAMED_PARAM_STORES]
    if any(isinstance(store, dict) for store in stores):
        changed = False
        for store in stores:
            if isinstance(store, dict):
                changed |= write_param_dict(store, params)
        note_genome_write(target, changed)
        return changed

    nodes = graph_nodes(target)
    if nodes is not None:
        changed = False
        for store in nodes.values():
            changed |= write_param_dict(store, params)
        note_genome_write(target, changed)
        return changed

    params_prop = getattr(type(target), "params", None)
    if isinstance(params_prop, property) and params_prop.fset is not None:
        try:
            current = getattr(target, "params", None)
        except (AttributeError, TypeError, ValueError):
            return False
        if not isinstance(current, dict):
            return False
        merged = dict(current)
        changed = False
        for key, value in params.items():
            if key not in merged:
                continue
            old = merged[key]
            if isinstance(old, bool) or not isinstance(old, (int, float)):
                continue
            new_value = coerce_like(old, value)
            if new_value != old:
                merged[key] = new_value
                changed = True
        if changed:
            target.params = merged  # property setter, not in-place update
        note_genome_write(target, changed)
        return changed

    changed = False
    for key, value in params.items():
        if not hasattr(target, key):
            continue
        old = getattr(target, key)
        if isinstance(old, bool) or not isinstance(old, (int, float)):
            continue
        new_value = coerce_like(old, value)
        if new_value != old:
            setattr(target, key, new_value)
            changed = True
    note_genome_write(target, changed)
    return changed


def note_genome_write(genome: Any, changed: bool) -> None:
    """Drop a genome's memoized shader signature after param writes.

    ``ShaderGraphGenome.shader_signature`` is memoized on a structural
    fingerprint that cannot see in-place ``node.params`` edits, so every
    write path must invalidate explicitly. Genomes without the hook are
    unaffected.
    """
    if not changed:
        return
    invalidate = getattr(genome, "_invalidate_shader_signature", None)
    if callable(invalidate):
        try:
            invalidate()
        except Exception:
            pass


def copy_genome_params(target: Any, source: Any) -> bool:
    """Copy numeric genes from ``source`` into ``target`` structurally.

    Same-named parameter stores are paired first (ModularGenome module
    dicts, then graph nodes by id) so a gene such as ``scale`` from the
    champion's field module only lands in the target's *field* module.
    Falls back to a flat key-wise copy when the layouts differ (e.g. a
    ModularGenome champion feeding a ShaderGraphGenome or VisualGenome
    target).

    Returns:
        True if any parameters were changed, False otherwise
    """
    target = get_field_genome(target)
    changed = False
    for name in NAMED_PARAM_STORES:
        dst = getattr(target, name, None)
        src = getattr(source, name, None)
        if isinstance(dst, dict) and isinstance(src, dict):
            changed |= write_param_dict(dst, src)
    if changed:
        note_genome_write(target, True)
        return True

    dst_nodes = graph_nodes(target)
    src_nodes = graph_nodes(source)
    if dst_nodes is not None and src_nodes is not None:
        changed = False
        matched_src_ids: set[str] = set()
        dst_types = graph_node_types(target) or {}
        src_types = graph_node_types(source) or {}
        for dst_id in sorted(dst_nodes):
            dst = dst_nodes[dst_id]
            src = src_nodes.get(dst_id)
            src_id = dst_id
            if not isinstance(src, dict):
                dst_type = dst_types.get(dst_id)
                src_id = next(
                    (
                        candidate_id
                        for candidate_id in sorted(src_types)
                        if candidate_id not in matched_src_ids
                        and src_types[candidate_id] == dst_type
                    ),
                    None,
                )
                src = src_nodes.get(src_id) if src_id is not None else None
            if isinstance(src, dict):
                if src_id is not None:
                    matched_src_ids.add(src_id)
                changed |= write_param_dict(dst, src)
        note_genome_write(target, changed)
        return changed

    return write_genome_params(target, flat_genome_params(source))


def write_param_dict(dst: dict[str, Any], src: dict[str, Any]) -> bool:
    """Copy matching numeric genes from ``src`` into ``dst`` in place.

    Returns:
        True if any parameters were changed, False otherwise
    """
    changed = False
    for key, value in src.items():
        if key not in dst or isinstance(value, bool):
            continue
        if not isinstance(value, (int, float)):
            continue
        old = dst[key]
        if isinstance(old, bool) or not isinstance(old, (int, float)):
            continue
        new_value = coerce_like(old, value)
        if new_value != old:
            dst[key] = new_value
            changed = True
    return changed


def coerce_like(current: Any, value: Any) -> int | float:
    """Coerce ``value`` to the same int/float kind as ``current``.

    Returns:
        The coerced value as int or float
    """
    if isinstance(current, int) and not isinstance(current, bool):
        return round(float(value))
    return float(value)
