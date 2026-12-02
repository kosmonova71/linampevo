#!/usr/bin/env python3
"""Spatial layout algorithms for the ecosystem renderer.

Computes pixel-space territory rectangles for each spatial mode
(``territories``, ``colonies``, ``clouds``, ``flocks``, ``cells``,
``islands``, ``veins``).  Extracted from
:class:`evo_visualizer.renderer.EvoRenderer` — these functions are pure
geometry over organism position/energy/radius attributes and carry no GL
or renderer state.
"""

from __future__ import annotations

import logging
import math
import random

import numpy as np

logger = logging.getLogger(__name__)


def org_depth_scale(o, enable_3d: bool = True) -> float:
    """Size multiplier from the organism's depth (z axis).

    Organisms near the mid-plane render at full size; those near the
    volume boundaries shrink slightly, giving the spatial view a
    pseudo-3D depth cue.  Returns 1.0 when 3D movement is disabled.
    """
    if not enable_3d:
        return 1.0
    pos = getattr(o, "pos", None)
    if not pos or len(pos) < 3:
        return 1.0
    return 1.0 - 0.3 * abs(float(pos[2]) - 0.5) * 2.0


def compute_spatial_layout(
    orgs: list,
    W: int,
    H: int,
    mode: str = "territories",
    enable_3d: bool = True,
    voronoi_cache: dict | None = None,
) -> list:
    """Compute pixel territory rectangles using the configured spatial mode."""
    depth_scale = lambda o: org_depth_scale(o, enable_3d)  # noqa: E731
    voronoi_cache = voronoi_cache if voronoi_cache is not None else {}

    if mode == "territories":
        return territories_layout(orgs, W, H, depth_scale, voronoi_cache)
    if mode == "colonies":
        return colonies_layout(orgs, W, H, voronoi_cache)
    if mode == "clouds":
        return clouds_layout(orgs, W, H, depth_scale)
    if mode == "flocks":
        return flocks_layout(orgs, W, H)
    if mode == "cells":
        return cells_layout(orgs, W, H, voronoi_cache)
    if mode == "islands":
        return islands_layout(orgs, W, H, voronoi_cache)
    if mode == "veins":
        return veins_layout(orgs, W, H, depth_scale)
    return territories_layout(orgs, W, H, depth_scale, voronoi_cache)


def territories_layout(orgs: list, W: int, H: int, depth_scale, cache: dict) -> list:
    """Compute pixel territory rectangles with competition (spec 47)."""
    min_dim = float(min(W, H))
    raw = []
    for o in orgs:
        en = max(0.0, min(1.0, o.energy / 3.0))
        cr = o.radius * (0.4 + 0.6 * en) * depth_scale(o)
        cx = o.pos[0] * W
        cy = o.pos[1] * H
        half = cr * min_dim
        raw.append([cx, cy, cr, half, en])
    n = len(raw)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(raw[i][0] - raw[j][0], raw[i][1] - raw[j][1])
            min_d = raw[i][2] + raw[j][2]
            if 1e-4 < d < min_d:
                weak, strong = (i, j) if raw[i][4] <= raw[j][4] else (j, i)
                new_r = max(0.005, min_d - raw[strong][2] - 0.002)
                raw[weak][2] = new_r
                raw[weak][3] = new_r * min_dim
    rects = []
    for cx, cy, _cr, half, _en in raw:
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(half)):
            cx = random.uniform(0.1, 0.9) * W
            cy = random.uniform(0.1, 0.9) * H
            half = 0.05 * min_dim
        x0 = max(0.0, min(float(W) - 1.0, cx - half))
        y0 = max(0.0, min(float(H) - 1.0, cy - half))
        w = max(1.0, min(float(W) - x0, 2.0 * half))
        h = max(1.0, min(float(H) - y0, 2.0 * half))
        rects.append((x0, y0, w, h))
    return rects


def voronoi_cells_for_points(
    points: list[list[float]], W: int, H: int, cache: dict | None = None
) -> list:
    """Compute Approximate Voronoi diagram for a set of seed points.

    Returns a list of (x0, y0, w, h) tuples — the bounding rect of each
    seed's cell in pixel coords.  Results are cached on ``cache`` (a
    caller-owned dict, capped at 32 entries) keyed by rounded point
    positions to avoid recomputing every frame.
    """
    cache = cache if cache is not None else {}
    n = len(points)
    if n == 0:
        return []

    # Create a cache key from point positions (rounded to reduce cache misses)
    cache_key = tuple((round(p[0], 4), round(p[1], 4)) for p in points)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    # Use a grid-based approximation for the GPU
    step = max(4, min(16, W // 40))
    grid_w = math.ceil(W / step)
    grid_h = math.ceil(H / step)

    # Vectorized computation using numpy for speed
    try:
        pts = np.array(points, dtype=np.float32)
        pts[:, 0] *= W
        pts[:, 1] *= H

        gx_coords = (np.arange(grid_w) + 0.5) * step
        gy_coords = (np.arange(grid_h) + 0.5) * step

        # Compute all distances at once using broadcasting
        # Shape: (grid_w, grid_h, n)
        dx = gx_coords[:, None, None] - pts[None, None, :, 0]
        dy = gy_coords[None, :, None] - pts[None, None, :, 1]
        dists = dx * dx + dy * dy

        owner = np.argmin(dists, axis=2)  # Shape: (grid_w, grid_h)

        rects = []
        for k in range(n):
            mask = owner == k
            if np.any(mask):
                gx_indices, gy_indices = np.where(mask)
                x0 = float(gx_indices.min()) * step
                y0 = float(gy_indices.min()) * step
                x1 = float(gx_indices.max() + 1) * step
                y1 = float(gy_indices.max() + 1) * step
                rects.append(
                    (
                        max(0.0, x0),
                        max(0.0, y0),
                        max(1.0, min(W - x0, x1 - x0)),
                        max(1.0, min(H - y0, y1 - y0)),
                    )
                )
            else:
                cx = points[k][0] * W
                cy = points[k][1] * H
                r = 20.0
                rects.append((max(0.0, cx - r), max(0.0, cy - r), r * 2, r * 2))
    except (AttributeError, TypeError, ValueError, ImportError, np.linalg.LinAlgError) as e:
        # Fallback to original implementation if numpy fails
        logger.debug("NumPy Voronoi failed, falling back: %s", e)
        owner = [[-1] * grid_h for _ in range(grid_w)]

        for gx_idx in range(grid_w):
            gx = (gx_idx + 0.5) * step
            for gy_idx in range(grid_h):
                gy = (gy_idx + 0.5) * step
                best_d = 1e9
                best_k = -1
                for k, p in enumerate(points):
                    dx = gx - p[0] * W
                    dy = gy - p[1] * H
                    d = dx * dx + dy * dy
                    if d < best_d:
                        best_d = d
                        best_k = k
                owner[gx_idx][gy_idx] = best_k

        rects = []
        for k in range(n):
            x0 = W
            y0 = H
            x1 = 0.0
            y1 = 0.0
            found = False
            for gx_idx in range(grid_w):
                for gy_idx in range(grid_h):
                    if owner[gx_idx][gy_idx] == k:
                        found = True
                        x0 = min(x0, gx_idx * step)
                        y0 = min(y0, gy_idx * step)
                        x1 = max(x1, (gx_idx + 1) * step)
                        y1 = max(y1, (gy_idx + 1) * step)
            if found:
                rects.append(
                    (
                        max(0.0, x0),
                        max(0.0, y0),
                        max(1.0, min(W - x0, x1 - x0)),
                        max(1.0, min(H - y0, y1 - y0)),
                    )
                )
            else:
                cx = points[k][0] * W
                cy = points[k][1] * H
                r = 20.0
                rects.append((max(0.0, cx - r), max(0.0, cy - r), r * 2, r * 2))

    # Cache the result (limit cache size)
    if len(cache) >= 32:
        cache.clear()
    cache[cache_key] = rects
    return rects


def colonies_layout(orgs: list, W: int, H: int, cache: dict) -> list:
    """Organisms are grouped into colonies by species; colonies get Voronoi
    territory; all organisms within a colony share the colony's visual."""
    if not orgs:
        return []

    # Assign group ids by species cluster
    species_grid: dict[int, list] = {}
    for o in orgs:
        species_grid.setdefault(o.species, []).append(o)

    colony_centers = []
    colony_map = {}
    for cid, members in enumerate(species_grid.values()):
        cx = sum(m.pos[0] for m in members) / len(members)
        cy = sum(m.pos[1] for m in members) / len(members)
        colony_centers.append([cx, cy])
        for m in members:
            colony_map[id(m)] = cid
            m._group_id = cid
            m._group_center = (cx, cy)

    # Add some noise to colony centers to make boundaries interesting
    for c in colony_centers:
        c[0] += random.uniform(-0.05, 0.05)
        c[1] += random.uniform(-0.05, 0.05)
        c[0] = max(0.05, min(0.95, c[0]))
        c[1] = max(0.05, min(0.95, c[1]))

    colony_rects = voronoi_cells_for_points(colony_centers, W, H, cache)

    # Each organism gets the colony rect + a sub-region
    rects = []
    for o in orgs:
        cid = colony_map.get(id(o), 0)
        if cid < len(colony_rects):
            cx0, cy0, cw, ch = colony_rects[cid]
        else:
            cx0, cy0 = o.pos[0] * W, o.pos[1] * H
            cw = ch = 40.0

        # Sub-divide colony rect among its members
        en = max(0.0, min(1.0, o.energy / 3.0))
        base_r = 12.0 + 18.0 * en
        px = o.pos[0] * W
        py = o.pos[1] * H
        half = base_r

        x0 = max(cx0, 0.0, px - half)
        y0 = max(cy0, 0.0, py - half)
        x1 = min(cx0 + cw, float(W), px + half)
        y1 = min(cy0 + ch, float(H), py + half)
        rects.append((x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)))
    return rects


def clouds_layout(orgs: list, W: int, H: int, depth_scale) -> list:
    """Soft overlapping gaussian blobs; territories expand with energy.
    No hard borders between organisms."""
    rects = []
    for o in orgs:
        en = max(0.0, min(1.0, o.energy / 3.0))
        cx = o.pos[0] * W
        cy = o.pos[1] * H
        radius = (
            o.radius
            * (0.3 + 0.9 * en)
            * depth_scale(o)
            * float(min(W, H))
        )
        # Cloud mode uses larger, overlapping territories
        radius *= 1.4
        x0 = max(0.0, cx - radius)
        y0 = max(0.0, cy - radius)
        x1 = min(float(W), cx + radius)
        y1 = min(float(H), cy + radius)
        rects.append((x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)))
    return rects


def flocks_layout(orgs: list, W: int, H: int) -> list:
    """Each organism rendered as a compact swarm tile; flock neighbors
    share a larger collective territory."""
    if not orgs:
        return []

    # Build flock groups from proximity
    flock_radius = 0.12
    parent = list(range(len(orgs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for i in range(len(orgs)):
        for j in range(i + 1, len(orgs)):
            d = math.hypot(orgs[i].pos[0] - orgs[j].pos[0], orgs[i].pos[1] - orgs[j].pos[1])
            if d < flock_radius:
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(orgs)):
        groups.setdefault(find(i), []).append(i)

    rects = []
    for members in groups.values():
        # Collective center
        cx = sum(orgs[i].pos[0] for i in members) / len(members)
        cy = sum(orgs[i].pos[1] for i in members) / len(members)
        r = 20.0 + 8.0 * len(members)
        px = cx * W
        py = cy * H
        x0 = max(0.0, px - r)
        y0 = max(0.0, py - r)
        x1 = min(float(W), px + r)
        y1 = min(float(H), py + r)
        rects.extend((x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)) for _ in members)
    return rects


def cells_layout(orgs: list, W: int, H: int, cache: dict) -> list:
    """True Voronoi cell for each organism. Sharp boundaries."""
    points = [[o.pos[0], o.pos[1]] for o in orgs]
    raw = voronoi_cells_for_points(points, W, H, cache)
    rects = []
    for _, (x0, y0, w, h) in zip(orgs, raw, strict=True):
        # Shrink slightly to show cell wall
        shrink = 2.0
        sx0 = max(0.0, x0 + shrink)
        sy0 = max(0.0, y0 + shrink)
        sx1 = min(float(W), x0 + w - shrink)
        sy1 = min(float(H), y0 + h - shrink)
        rects.append((sx0, sy0, max(1.0, sx1 - sx0), max(1.0, sy1 - sy0)))
    return rects


def islands_layout(orgs: list, W: int, H: int, cache: dict) -> list:
    """Cluster organisms into islands with water gaps between them."""
    if not orgs:
        return []

    n_islands = max(3, min(6, len(orgs) // 3))
    # Simple k-means style clustering
    centers = [[random.random(), random.random()] for _ in range(n_islands)]

    for _ in range(20):
        sums = [[0.0, 0.0, 0] for _ in range(n_islands)]
        for o in orgs:
            best = 0
            best_d = 1e9
            for k, c in enumerate(centers):
                d = math.hypot(o.pos[0] - c[0], o.pos[1] - c[1])
                if d < best_d:
                    best_d = d
                    best = k
            sums[best][0] += o.pos[0]
            sums[best][1] += o.pos[1]
            sums[best][2] += 1
        for k in range(n_islands):
            if sums[k][2] > 0:
                centers[k][0] = sums[k][0] / sums[k][2]
                centers[k][1] = sums[k][1] / sums[k][2]

    # Assign groups
    for o in orgs:
        best = 0
        best_d = 1e9
        for k, c in enumerate(centers):
            d = math.hypot(o.pos[0] - c[0], o.pos[1] - c[1])
            if d < best_d:
                best_d = d
                best = k
        o._group_id = best
        o._group_center = tuple(centers[best])

    # Compute island territories
    island_rects = voronoi_cells_for_points(centers, W, H, cache)

    rects = []
    for o in orgs:
        cid = o._group_id
        if cid < len(island_rects):
            ix0, iy0, iw, ih = island_rects[cid]
        else:
            ix0 = o.pos[0] * W - 30
            iy0 = o.pos[1] * H - 30
            iw = ih = 60.0

        en = max(0.0, min(1.0, o.energy / 3.0))
        r = 10.0 + 12.0 * en
        px = o.pos[0] * W
        py = o.pos[1] * H
        x0 = max(ix0, 0.0, px - r)
        y0 = max(iy0, 0.0, py - r)
        x1 = min(ix0 + iw, float(W), px + r)
        y1 = min(iy0 + ih, float(H), py + r)
        rects.append((x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)))
    return rects


def veins_layout(orgs: list, W: int, H: int, depth_scale) -> list:
    """Build connection network (MST) between organisms; each organism
    owns a territory at the end of a vein."""
    if not orgs:
        return []

    # Compute MST
    edges = []
    n = len(orgs)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(orgs[i].pos[0] - orgs[j].pos[0], orgs[i].pos[1] - orgs[j].pos[1])
            edges.append((d, i, j))
    edges.sort()

    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
            return True
        return False

    vein_edges = []
    for _d, i, j in edges:
        if union(i, j):
            vein_edges.append((i, j))
            if len(vein_edges) >= n - 1:
                break

    # Store vein connections for shader use
    conn = [set() for _ in range(n)]
    for i, j in vein_edges:
        conn[i].add(j)
        conn[j].add(i)
    for i, o in enumerate(orgs):
        o._vein_connections = sorted(conn[i])

    # Each organism gets its own territory rect
    rects = []
    for o in orgs:
        en = max(0.0, min(1.0, o.energy / 3.0))
        cr = o.radius * (0.4 + 0.6 * en) * depth_scale(o)
        cx = o.pos[0] * W
        cy = o.pos[1] * H
        half = cr * float(min(W, H)) * 0.6
        x0 = max(0.0, cx - half)
        y0 = max(0.0, cy - half)
        x1 = min(float(W), cx + half)
        y1 = min(float(H), cy + half)
        rects.append((x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)))
    return rects
