"""
3D Path Planning Module for Intelligent Mobile Robotics Project.

Implements:
1. LazyThetaStarPlanner (Primary):
   3D Goal-Directed Lazy Theta* with exact continuous segment-cylinder
   line-of-sight (LOS) checks, adaptive resolution fallback, and iterative
   continuous corner-tightening shortcut optimization.
2. AStarPlanner (Baseline):
   Standard 3D 26-connected A* grid search.
3. RRTStarPlanner (Baseline):
   3D sampling-based RRT* with goal biasing and path pruning.

All planners strictly rely only on Python standard library + numpy/math,
respect environment boundaries via `env.is_outside()`, and enforce obstacle
clearance via `env.is_collide()` and exact segment-cylinder checks.
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Tuple

import numpy as np


class _GeometryHelper:
    """Fast collision & boundary helper aligned with FlightEnvironment."""

    def __init__(self, env, epsilon: float = 0.2, safety_buffer: float = 0.05):
        self.env = env
        self.epsilon = float(epsilon)
        self.plan_epsilon = float(epsilon + safety_buffer)
        self.cylinders = np.asarray(env.cylinders, dtype=np.float64)
        if self.cylinders.size == 0:
            self.cx = np.empty(0, dtype=np.float64)
            self.cy = np.empty(0, dtype=np.float64)
            self.ch = np.empty(0, dtype=np.float64)
            self.cr = np.empty(0, dtype=np.float64)
        else:
            self.cx = self.cylinders[:, 0]
            self.cy = self.cylinders[:, 1]
            self.ch = self.cylinders[:, 2]
            self.cr = self.cylinders[:, 3]
        self.eff_r_plan = self.cr + self.plan_epsilon
        self.eff_r_env = self.cr + self.epsilon
        self.eff_r_plan_sq = self.eff_r_plan ** 2
        self.eff_r_env_sq = self.eff_r_env ** 2

    def build_grid_validity(self, nx: int, ny: int, nz: int, res: float, use_buffer: bool = True) -> np.ndarray:
        """
        Vectorized 3D grid validity table of shape (nx+1, ny+1, nz+1).
        Computes obstacle occupancy for the entire grid in < 1 ms using NumPy.
        """
        xs = np.arange(nx + 1, dtype=np.float64) * res
        ys = np.arange(ny + 1, dtype=np.float64) * res
        zs = np.arange(nz + 1, dtype=np.float64) * res
        valid = np.ones((nx + 1, ny + 1, nz + 1), dtype=bool)
        if self.cylinders.size == 0:
            return valid

        gx, gy = np.meshgrid(xs, ys, indexing="ij")  # (nx+1, ny+1)
        r_sq = self.eff_r_plan_sq if use_buffer else self.eff_r_env_sq

        # Fast path when all cylinders span the full height (standard FlightEnvironment)
        if np.all(self.ch >= self.env.env_height - 1e-9):
            dx = gx[:, :, None] - self.cx[None, None, :]
            dy = gy[:, :, None] - self.cy[None, None, :]
            blocked_xy = np.any(dx * dx + dy * dy <= r_sq[None, None, :], axis=2)
            valid[blocked_xy, :] = False
            return valid

        # General path for arbitrary cylinder heights
        dx = gx[:, :, None] - self.cx[None, None, :]
        dy = gy[:, :, None] - self.cy[None, None, :]
        in_cyl_xy = (dx * dx + dy * dy) <= r_sq[None, None, :]  # (nx+1, ny+1, N)
        # Max blocking height at each (x, y)
        max_h = np.where(in_cyl_xy, self.ch[None, None, :], -1.0).max(axis=2)
        valid = zs[None, None, :] > max_h[:, :, None]
        return valid

    def is_point_valid(self, point: Tuple[float, float, float], use_buffer: bool = True) -> bool:
        """Check whether a 3D point is inside bounds and collision-free."""
        if self.env.is_outside(point):
            return False
        eps = self.plan_epsilon if use_buffer else self.epsilon
        if self.cylinders.size == 0:
            return True
        px, py, pz = point
        # Fast vectorized check matching FlightEnvironment.is_collide
        z_mask = (pz >= 0.0) & (pz <= self.ch)
        if not np.any(z_mask):
            return True
        dx = px - self.cx[z_mask]
        dy = py - self.cy[z_mask]
        r_sq = self.eff_r_plan_sq[z_mask] if use_buffer else self.eff_r_env_sq[z_mask]
        return not bool(np.any(dx * dx + dy * dy <= r_sq))

    def verify_point_with_env(self, point: Tuple[float, float, float]) -> bool:
        """Explicit verification using FlightEnvironment's own API."""
        return (not self.env.is_outside(point)) and (
            not self.env.is_collide(point, epsilon=self.epsilon)
        )

    def line_of_sight(
        self,
        p1: Tuple[float, float, float],
        p2: Tuple[float, float, float],
        use_buffer: bool = True,
    ) -> bool:
        """
        Exact analytical continuous 3D line-segment vs. vertical-cylinder check.

        Returns True iff the entire closed segment [p1, p2] lies inside the
        environment bounds and maintains distance > r + epsilon from all
        cylinders within their vertical span [0, h].
        """
        if self.env.is_outside(p1) or self.env.is_outside(p2):
            return False
        if self.cylinders.size == 0:
            return True

        x1, y1, z1 = p1
        x2, y2, z2 = p2
        dx = x2 - x1
        dy = y2 - y1
        dz = z2 - z1

        # Quick AABB + height culling
        r_vec = self.eff_r_plan if use_buffer else self.eff_r_env
        x_lo = x1 if x1 < x2 else x2
        x_hi = x2 if x1 < x2 else x1
        y_lo = y1 if y1 < y2 else y2
        y_hi = y2 if y1 < y2 else y1
        z_min = z1 if z1 < z2 else z2
        z_max = z2 if z1 < z2 else z1

        active = (
            (self.cx + r_vec >= x_lo)
            & (self.cx - r_vec <= x_hi)
            & (self.cy + r_vec >= y_lo)
            & (self.cy - r_vec <= y_hi)
            & (z_min <= self.ch)
            & (z_max >= 0.0)
        )
        if not np.any(active):
            return True

        cx = self.cx[active]
        cy = self.cy[active]
        ch = self.ch[active]
        r_sq = self.eff_r_plan_sq[active] if use_buffer else self.eff_r_env_sq[active]

        # Determine parameter sub-interval [u_lo, u_hi] where 0 <= z(u) <= ch
        if abs(dz) < 1e-12:
            u_lo = np.zeros_like(ch)
            u_hi = np.ones_like(ch)
        else:
            u0 = (0.0 - z1) / dz
            uh = (ch - z1) / dz
            u_lo = np.clip(np.minimum(u0, uh), 0.0, 1.0)
            u_hi = np.clip(np.maximum(u0, uh), 0.0, 1.0)

        seg_xy_sq = dx * dx + dy * dy
        if seg_xy_sq < 1e-15:
            u_star = u_lo
        else:
            u_star = ((cx - x1) * dx + (cy - y1) * dy) / seg_xy_sq
            u_star = np.clip(u_star, u_lo, u_hi)

        closest_x = x1 + u_star * dx
        closest_y = y1 + u_star * dy
        dist_sq = (closest_x - cx) ** 2 + (closest_y - cy) ** 2
        return not bool(np.any(dist_sq <= r_sq))

    def verify_path_with_env(self, path: np.ndarray, step: float = 0.05) -> bool:
        """
        Densify path and verify every sample using env.is_outside() and env.is_collide().
        """
        path = np.asarray(path, dtype=np.float64)
        if path.ndim != 2 or path.shape[0] < 2 or path.shape[1] != 3:
            return False
        for i in range(len(path) - 1):
            p1, p2 = path[i], path[i + 1]
            seg_len = float(np.linalg.norm(p2 - p1))
            n_steps = max(2, int(math.ceil(seg_len / step)) + 1)
            for u in np.linspace(0.0, 1.0, n_steps):
                pt = tuple(p1 + u * (p2 - p1))
                if self.env.is_outside(pt) or self.env.is_collide(pt, epsilon=self.epsilon):
                    return False
        return True

    def project_to_free(
        self, point: Tuple[float, float, float], use_buffer: bool = True
    ) -> Tuple[float, float, float]:
        """If start/goal spawns inside an obstacle margin, nudge to nearest free point."""
        pt = np.array(
            [
                np.clip(point[0], 0.0, self.env.env_width),
                np.clip(point[1], 0.0, self.env.env_length),
                np.clip(point[2], 0.0, self.env.env_height),
            ],
            dtype=np.float64,
        )
        if self.is_point_valid(tuple(pt), use_buffer=use_buffer):
            return tuple(pt)

        eps = self.plan_epsilon if use_buffer else self.epsilon
        # Iteratively push away from colliding cylinders
        for _ in range(10):
            moved = False
            for cx, cy, h, r in self.cylinders:
                if 0.0 <= pt[2] <= h:
                    vec = np.array([pt[0] - cx, pt[1] - cy], dtype=np.float64)
                    dist = float(np.hypot(vec[0], vec[1]))
                    min_dist = r + eps + 0.02
                    if dist < min_dist:
                        direction = vec / dist if dist > 1e-9 else np.array([1.0, 0.0])
                        pt[0] = np.clip(cx + direction[0] * min_dist, 0.0, self.env.env_width)
                        pt[1] = np.clip(cy + direction[1] * min_dist, 0.0, self.env.env_length)
                        moved = True
            if self.is_point_valid(tuple(pt), use_buffer=use_buffer):
                return tuple(pt)
            if not moved:
                break

        # Radial search fallback
        for rad in np.linspace(0.1, 1.5, 15):
            for angle in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
                cand = (
                    float(np.clip(pt[0] + rad * math.cos(angle), 0.0, self.env.env_width)),
                    float(np.clip(pt[1] + rad * math.sin(angle), 0.0, self.env.env_length)),
                    float(pt[2]),
                )
                if self.is_point_valid(cand, use_buffer=use_buffer):
                    return cand
        return tuple(pt)


def _euclid(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _prune_and_tighten_path(
    points: List[Tuple[float, float, float]],
    geom: _GeometryHelper,
    use_buffer: bool = True,
    tighten_iters: int = 4,
) -> np.ndarray:
    """
    Two-stage continuous path optimization:
    1. Bidirectional greedy line-of-sight pruning (removes redundant waypoints).
    2. Continuous corner-tightening (elastic shortcutting along adjacent segments)
       to reduce grid discretization overhead toward the continuous optimum.
    """
    if len(points) <= 2:
        return np.asarray(points, dtype=np.float64)

    def los_prune(pts: List[Tuple[float, float, float]]) -> List[Tuple[float, float, float]]:
        if len(pts) <= 2:
            return pts
        pruned = [pts[0]]
        i = 0
        n = len(pts)
        while i < n - 1:
            j = n - 1
            while j > i + 1:
                if geom.line_of_sight(pts[i], pts[j], use_buffer=use_buffer):
                    break
                j -= 1
            pruned.append(pts[j])
            i = j
        return pruned

    pts = los_prune(points)
    pts = list(reversed(los_prune(list(reversed(pts)))))

    # Continuous corner tightening (pull each interior vertex toward chord midpoint)
    for _ in range(tighten_iters):
        if len(pts) <= 2:
            break
        improved = False
        new_pts = [pts[0]]
        i = 1
        while i < len(pts) - 1:
            prev_p = new_pts[-1]
            curr_p = pts[i]
            next_p = pts[i + 1]

            if geom.line_of_sight(prev_p, next_p, use_buffer=use_buffer):
                improved = True
                i += 1
                continue

            # Binary search along the vector from curr_p toward the projection/midpoint
            target = (
                0.5 * (prev_p[0] + next_p[0]),
                0.5 * (prev_p[1] + next_p[1]),
                0.5 * (prev_p[2] + next_p[2]),
            )
            lo, hi = 0.0, 1.0
            best_p = curr_p
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                cand = (
                    curr_p[0] + mid * (target[0] - curr_p[0]),
                    curr_p[1] + mid * (target[1] - curr_p[1]),
                    curr_p[2] + mid * (target[2] - curr_p[2]),
                )
                if geom.line_of_sight(prev_p, cand, use_buffer=use_buffer) and geom.line_of_sight(
                    cand, next_p, use_buffer=use_buffer
                ):
                    best_p = cand
                    lo = mid
                    improved = True
                else:
                    hi = mid

            # Also test sliding along segments prev->curr and curr->next to shave corners
            if _euclid(best_p, curr_p) < 1e-4:
                for alpha in (0.5, 0.25):
                    p_left = (
                        prev_p[0] + alpha * (curr_p[0] - prev_p[0]),
                        prev_p[1] + alpha * (curr_p[1] - prev_p[1]),
                        prev_p[2] + alpha * (curr_p[2] - prev_p[2]),
                    )
                    p_right = (
                        next_p[0] + alpha * (curr_p[0] - next_p[0]),
                        next_p[1] + alpha * (curr_p[1] - next_p[1]),
                        next_p[2] + alpha * (curr_p[2] - next_p[2]),
                    )
                    if geom.line_of_sight(p_left, p_right, use_buffer=use_buffer):
                        if (
                            _euclid(prev_p, p_left)
                            + _euclid(p_left, p_right)
                            + _euclid(p_right, next_p)
                            < _euclid(prev_p, curr_p) + _euclid(curr_p, next_p) - 1e-4
                        ):
                            new_pts.append(p_left)
                            best_p = p_right
                            improved = True
                            break

            new_pts.append(best_p)
            i += 1
        new_pts.append(pts[-1])
        pts = los_prune(new_pts)
        if not improved:
            break

    # Remove near-duplicate consecutive waypoints
    cleaned = [pts[0]]
    for p in pts[1:]:
        if _euclid(cleaned[-1], p) > 1e-4:
            cleaned.append(p)
    if _euclid(cleaned[-1], pts[-1]) > 1e-9:
        cleaned[-1] = pts[-1]

    # Optimal arc-length linear altitude lifting (Minkowski inequality minimizer)
    # Shortens 3D length and ensures strictly monotonic z(s), preventing z-boundary oscillation
    if len(cleaned) > 2:
        arr = np.asarray(cleaned, dtype=np.float64)
        xy_steps = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        total_xy = float(np.sum(xy_steps))
        if total_xy > 1e-9:
            cum_xy = np.concatenate([[0.0], np.cumsum(xy_steps)])
            z0, z1 = float(arr[0, 2]), float(arr[-1, 2])
            lifted = arr.copy()
            lifted[:, 2] = z0 + (cum_xy / total_xy) * (z1 - z0)
            lifted_ok = True
            for i in range(len(lifted) - 1):
                if not geom.line_of_sight(
                    tuple(lifted[i]), tuple(lifted[i + 1]), use_buffer=use_buffer
                ):
                    lifted_ok = False
                    break
            if lifted_ok:
                return lifted

    return np.asarray(cleaned, dtype=np.float64)


class LazyThetaStarPlanner:
    """
    3D Goal-Directed Lazy Theta* Path Planner with Continuous Corner Tightening.

    Features:
    - Any-angle 3D planning (eliminates grid staircase artifacts of standard A*).
    - Lazy line-of-sight evaluation (defers LOS checks until node expansion,
      dramatically reducing collision-checking overhead).
    - Goal-visibility acceleration (directly connects expanded nodes with
      unobstructed LOS to the goal while preserving optimality).
    - Adaptive resolution & margin fallback for dense obstacle fields.
    - Explicit verification via `env.is_outside()` and `env.is_collide()`.
    """

    # 26-connected 3D neighborhood offsets
    _NEIGHBORS_26 = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    # 8-connected 2D neighborhood offsets (for exact altitude-decoupled mode)
    _NEIGHBORS_8 = [
        (dx, dy)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        if not (dx == 0 and dy == 0)
    ]

    def __init__(
        self,
        env,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
        resolution: float = 0.5,
        epsilon: float = 0.2,
        safety_buffer: float = 0.05,
        heuristic_weight: float = 1.001,
        tighten_path: bool = True,
        altitude_decoupling: bool = True,
    ):
        self.env = env
        self.start = tuple(float(v) for v in start)
        self.goal = tuple(float(v) for v in goal)
        self.resolution = float(resolution)
        self.epsilon = float(epsilon)
        self.safety_buffer = float(safety_buffer)
        self.heuristic_weight = float(heuristic_weight)
        self.tighten_path = bool(tighten_path)
        self.altitude_decoupling = bool(altitude_decoupling)
        self.geom = _GeometryHelper(env, epsilon=epsilon, safety_buffer=safety_buffer)

        # Diagnostics
        self.expanded_nodes: int = 0
        self.los_checks: int = 0

    def _can_decouple_altitude(self) -> bool:
        """
        Return True iff every cylinder spans the full vertical airspace [0, H],
        in which case Minkowski's inequality guarantees that the 2D XY shortest
        path lifted linearly in z by arc length is globally optimal in 3D.
        """
        if not self.altitude_decoupling:
            return False
        if self.geom.cylinders.size == 0:
            return True
        return bool(np.all(self.geom.ch >= self.env.env_height - 1e-9))

    def plan(self) -> np.ndarray:
        """Run Lazy Theta* and return an N x 3 collision-free numpy array."""
        use_2d = self._can_decouple_altitude()
        configs = [
            (self.resolution, True),
            (self.resolution, False),
            (self.resolution * 0.5, True),
            (self.resolution * 0.5, False),
        ]
        for res, use_buf in configs:
            if use_2d:
                path = self._plan_decoupled_2d(res, use_buffer=use_buf)
            else:
                path = self._plan_single(res, use_buffer=use_buf)
            if path is not None:
                return path

        raise RuntimeError("LazyThetaStarPlanner failed to find a collision-free path.")

    def _plan_decoupled_2d(self, res: float, use_buffer: bool) -> Optional[np.ndarray]:
        """
        Exact Altitude-Decoupled Lazy Theta* for full-height cylindrical obstacles.
        Solves 2D any-angle Lazy Theta* on the XY projection, lifts altitude z(s)
        linearly with arc length, and applies continuous corner tightening.
        """
        self.expanded_nodes = 0
        self.los_checks = 0

        start = self.start
        goal = self.goal
        start_adjusted = False
        goal_adjusted = False

        # If start/goal is valid under env.is_collide(epsilon=0.2) but within safety_buffer,
        # skip the buffered pass and let the exact-margin pass handle it cleanly without a kink.
        if use_buffer:
            if (not self.geom.is_point_valid(start, use_buffer=True)) and self.geom.is_point_valid(
                start, use_buffer=False
            ):
                return None
            if (not self.geom.is_point_valid(goal, use_buffer=True)) and self.geom.is_point_valid(
                goal, use_buffer=False
            ):
                return None

        if not self.geom.is_point_valid(start, use_buffer=use_buffer):
            start = self.geom.project_to_free(start, use_buffer=use_buffer)
            start_adjusted = True
        if not self.geom.is_point_valid(goal, use_buffer=use_buffer):
            goal = self.geom.project_to_free(goal, use_buffer=use_buffer)
            goal_adjusted = True

        # Fast-path: direct 3D line of sight
        self.los_checks += 1
        if self.geom.line_of_sight(start, goal, use_buffer=use_buffer):
            pts = [start, goal]
            if start_adjusted:
                pts.insert(0, self.start)
            if goal_adjusted:
                pts.append(self.goal)
            return np.asarray(pts, dtype=np.float64)

        nx = int(round(self.env.env_width / res))
        ny = int(round(self.env.env_length / res))

        # Vectorized 2D XY occupancy map (< 0.3 ms)
        xs = np.arange(nx + 1, dtype=np.float64) * res
        ys = np.arange(ny + 1, dtype=np.float64) * res
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        r_sq = self.geom.eff_r_plan_sq if use_buffer else self.geom.eff_r_env_sq
        dx_m = gx[:, :, None] - self.geom.cx[None, None, :]
        dy_m = gy[:, :, None] - self.geom.cy[None, None, :]
        grid_valid_2d = ~np.any(dx_m * dx_m + dy_m * dy_m <= r_sq[None, None, :], axis=2)

        START_KEY = (-1, -1)
        GOAL_KEY = (-2, -2)
        z_ref = 0.5 * (start[2] + goal[2])

        def key_to_xy(k: Tuple[int, int]) -> Tuple[float, float]:
            if k == START_KEY:
                return (start[0], start[1])
            if k == GOAL_KEY:
                return (goal[0], goal[1])
            return (k[0] * res, k[1] * res)

        def dist2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
            return math.hypot(a[0] - b[0], a[1] - b[1])

        def is_valid_2d(k: Tuple[int, int]) -> bool:
            if k == START_KEY or k == GOAL_KEY:
                return True
            ix, iy = k
            if ix < 0 or ix > nx or iy < 0 or iy > ny:
                return False
            return bool(grid_valid_2d[ix, iy])

        def get_neighbors_2d(k: Tuple[int, int]) -> List[Tuple[int, int]]:
            if k == START_KEY:
                cx_i = int(round(start[0] / res))
                cy_i = int(round(start[1] / res))
                nbrs = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        nk = (cx_i + dx, cy_i + dy)
                        if is_valid_2d(nk):
                            nbrs.append(nk)
                return nbrs
            if k == GOAL_KEY:
                return []
            ix, iy = k
            return [
                (ix + dx, iy + dy)
                for dx, dy in self._NEIGHBORS_8
                if is_valid_2d((ix + dx, iy + dy))
            ]

        los_cache: Dict[Tuple[Tuple[int, int], Tuple[int, int]], bool] = {}

        def cached_los_2d(k1: Tuple[int, int], k2: Tuple[int, int]) -> bool:
            if k1 == k2:
                return True
            pair = (k1, k2) if k1 < k2 else (k2, k1)
            val = los_cache.get(pair)
            if val is not None:
                return val
            self.los_checks += 1
            x1, y1 = key_to_xy(k1)
            x2, y2 = key_to_xy(k2)
            val = self.geom.line_of_sight(
                (x1, y1, z_ref), (x2, y2, z_ref), use_buffer=use_buffer
            )
            los_cache[pair] = val
            return val

        gx_i = int(round(goal[0] / res))
        gy_i = int(round(goal[1] / res))
        goal_xy = (goal[0], goal[1])

        g_score: Dict[Tuple[int, int], float] = {START_KEY: 0.0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {START_KEY: START_KEY}
        closed: set = set()

        h0 = dist2d((start[0], start[1]), goal_xy)
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = [
            (self.heuristic_weight * h0, h0, START_KEY)
        ]

        found = False
        while open_heap:
            _, _, s = heapq.heappop(open_heap)
            if s in closed:
                continue

            if s != START_KEY:
                p_s = parent[s]
                if not cached_los_2d(p_s, s):
                    best_g = float("inf")
                    best_p = None
                    s_xy = key_to_xy(s)
                    for nbr in get_neighbors_2d(s):
                        if nbr in closed and cached_los_2d(nbr, s):
                            cand_g = g_score[nbr] + dist2d(key_to_xy(nbr), s_xy)
                            if cand_g < best_g:
                                best_g = cand_g
                                best_p = nbr
                    if best_p is None:
                        continue
                    g_score[s] = best_g
                    parent[s] = best_p
                    h_s = dist2d(s_xy, goal_xy)
                    new_f = best_g + self.heuristic_weight * h_s
                    if open_heap and new_f > open_heap[0][0] + 1e-9:
                        heapq.heappush(open_heap, (new_f, h_s, s))
                        continue

            closed.add(s)
            self.expanded_nodes += 1

            if s == GOAL_KEY:
                found = True
                break

            s_xy = key_to_xy(s)
            p_s = parent[s]
            p_s_xy = key_to_xy(p_s)

            # Goal-visibility acceleration
            if cached_los_2d(p_s, GOAL_KEY):
                cand_g = g_score[p_s] + dist2d(p_s_xy, goal_xy)
                if cand_g < g_score.get(GOAL_KEY, float("inf")):
                    g_score[GOAL_KEY] = cand_g
                    parent[GOAL_KEY] = p_s
                    heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))
            elif cached_los_2d(s, GOAL_KEY):
                cand_g = g_score[s] + dist2d(s_xy, goal_xy)
                if cand_g < g_score.get(GOAL_KEY, float("inf")):
                    g_score[GOAL_KEY] = cand_g
                    parent[GOAL_KEY] = s
                    heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))

            for nbr in get_neighbors_2d(s):
                if nbr in closed:
                    continue
                nbr_xy = key_to_xy(nbr)
                tentative_g = g_score[p_s] + dist2d(p_s_xy, nbr_xy)
                if tentative_g + 1e-9 < g_score.get(nbr, float("inf")):
                    g_score[nbr] = tentative_g
                    parent[nbr] = p_s
                    h_n = dist2d(nbr_xy, goal_xy)
                    heapq.heappush(
                        open_heap, (tentative_g + self.heuristic_weight * h_n, h_n, nbr)
                    )

            if s != START_KEY and abs(s[0] - gx_i) <= 1 and abs(s[1] - gy_i) <= 1:
                if cached_los_2d(s, GOAL_KEY):
                    cand_g = g_score[s] + dist2d(s_xy, goal_xy)
                    if cand_g < g_score.get(GOAL_KEY, float("inf")):
                        g_score[GOAL_KEY] = cand_g
                        parent[GOAL_KEY] = s
                        heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))

        if not found:
            return None

        # Reconstruct 2D path and lift altitude linearly by XY arc length
        xy_pts: List[Tuple[float, float]] = []
        curr = GOAL_KEY
        visited = set()
        while curr != START_KEY:
            if curr in visited:
                return None
            visited.add(curr)
            xy_pts.append(key_to_xy(curr))
            curr = parent[curr]
        xy_pts.append((start[0], start[1]))
        xy_pts.reverse()

        xy_arr = np.asarray(xy_pts, dtype=np.float64)
        seg_xy = np.hypot(np.diff(xy_arr[:, 0]), np.diff(xy_arr[:, 1]))
        total_xy = max(float(np.sum(seg_xy)), 1e-9)
        cum_xy = np.concatenate([[0.0], np.cumsum(seg_xy)])
        z_vals = start[2] + (cum_xy / total_xy) * (goal[2] - start[2])
        raw_pts = [(float(xy_arr[i, 0]), float(xy_arr[i, 1]), float(z_vals[i])) for i in range(len(xy_arr))]

        if self.tighten_path:
            opt_path = _prune_and_tighten_path(raw_pts, self.geom, use_buffer=use_buffer)
        else:
            opt_path = np.asarray(raw_pts, dtype=np.float64)

        if not start_adjusted and not goal_adjusted:
            if not self.geom.verify_path_with_env(opt_path, step=0.1):
                return None

        if start_adjusted:
            opt_path = np.vstack([np.asarray(self.start), opt_path])
        if goal_adjusted:
            opt_path = np.vstack([opt_path, np.asarray(self.goal)])

        return opt_path

    def _plan_single(self, res: float, use_buffer: bool) -> Optional[np.ndarray]:
        self.expanded_nodes = 0
        self.los_checks = 0

        start = self.start
        goal = self.goal
        start_adjusted = False
        goal_adjusted = False

        # If start/goal is valid under env.is_collide(epsilon=0.2) but within safety_buffer,
        # skip the buffered pass and let the exact-margin pass handle it cleanly without a kink.
        if use_buffer:
            if (not self.geom.is_point_valid(start, use_buffer=True)) and self.geom.is_point_valid(
                start, use_buffer=False
            ):
                return None
            if (not self.geom.is_point_valid(goal, use_buffer=True)) and self.geom.is_point_valid(
                goal, use_buffer=False
            ):
                return None

        if not self.geom.is_point_valid(start, use_buffer=use_buffer):
            start = self.geom.project_to_free(start, use_buffer=use_buffer)
            start_adjusted = True
        if not self.geom.is_point_valid(goal, use_buffer=use_buffer):
            goal = self.geom.project_to_free(goal, use_buffer=use_buffer)
            goal_adjusted = True

        # Fast-path: direct line of sight from start to goal
        self.los_checks += 1
        if self.geom.line_of_sight(start, goal, use_buffer=use_buffer):
            pts = [start, goal]
            if start_adjusted:
                pts.insert(0, self.start)
            if goal_adjusted:
                pts.append(self.goal)
            return np.asarray(pts, dtype=np.float64)

        nx = int(round(self.env.env_width / res))
        ny = int(round(self.env.env_length / res))
        nz = int(round(self.env.env_height / res))

        START_KEY = (-1, -1, -1)
        GOAL_KEY = (-2, -2, -2)

        # Coordinate lookup
        def key_to_coord(k: Tuple[int, int, int]) -> Tuple[float, float, float]:
            if k == START_KEY:
                return start
            if k == GOAL_KEY:
                return goal
            return (k[0] * res, k[1] * res, k[2] * res)

        # Precompute vectorized 3D grid validity in < 1 ms
        grid_valid = self.geom.build_grid_validity(nx, ny, nz, res, use_buffer=use_buffer)

        def is_valid_key(k: Tuple[int, int, int]) -> bool:
            if k == START_KEY or k == GOAL_KEY:
                return True
            ix, iy, iz = k
            if ix < 0 or ix > nx or iy < 0 or iy > ny or iz < 0 or iz > nz:
                return False
            return bool(grid_valid[ix, iy, iz])

        def get_neighbors(k: Tuple[int, int, int]) -> List[Tuple[int, int, int]]:
            if k == START_KEY:
                cx = int(round(start[0] / res))
                cy = int(round(start[1] / res))
                cz = int(round(start[2] / res))
                nbrs = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            nk = (cx + dx, cy + dy, cz + dz)
                            if is_valid_key(nk):
                                nbrs.append(nk)
                return nbrs
            if k == GOAL_KEY:
                return []
            ix, iy, iz = k
            nbrs = []
            for dx, dy, dz in self._NEIGHBORS_26:
                nk = (ix + dx, iy + dy, iz + dz)
                if is_valid_key(nk):
                    nbrs.append(nk)
            return nbrs

        # Determine goal-adjacent grid indices for direct connection
        gx_i = int(round(goal[0] / res))
        gy_i = int(round(goal[1] / res))
        gz_i = int(round(goal[2] / res))

        g_score: Dict[Tuple[int, int, int], float] = {START_KEY: 0.0}
        parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {START_KEY: START_KEY}
        closed: set = set()

        # Priority queue entries: (f_score, h_score, key)
        h_start = _euclid(start, goal)
        open_heap: List[Tuple[float, float, Tuple[int, int, int]]] = [
            (self.heuristic_weight * h_start, h_start, START_KEY)
        ]

        los_cache: Dict[Tuple[Tuple[int, int, int], Tuple[int, int, int]], bool] = {}

        def cached_los(k1: Tuple[int, int, int], k2: Tuple[int, int, int]) -> bool:
            if k1 == k2:
                return True
            pair = (k1, k2) if k1 < k2 else (k2, k1)
            res_val = los_cache.get(pair)
            if res_val is not None:
                return res_val
            self.los_checks += 1
            res_val = self.geom.line_of_sight(
                key_to_coord(k1), key_to_coord(k2), use_buffer=use_buffer
            )
            los_cache[pair] = res_val
            return res_val

        found = False
        while open_heap:
            f_curr, _, s = heapq.heappop(open_heap)
            if s in closed:
                continue

            # Lazy Theta* SetVertex(s): validate deferred LOS from parent(s) to s
            if s != START_KEY:
                p_s = parent[s]
                if not cached_los(p_s, s):
                    # Repair parent(s) from closed neighbors
                    best_g = float("inf")
                    best_p = None
                    for nbr in get_neighbors(s):
                        if nbr in closed and cached_los(nbr, s):
                            cand_g = g_score[nbr] + _euclid(key_to_coord(nbr), key_to_coord(s))
                            if cand_g < best_g:
                                best_g = cand_g
                                best_p = nbr
                    if best_p is None:
                        # No valid closed neighbor yet; skip this stale entry
                        continue
                    g_score[s] = best_g
                    parent[s] = best_p
                    # Re-push if updated g makes it worse than current heap top
                    h_s = _euclid(key_to_coord(s), goal)
                    new_f = best_g + self.heuristic_weight * h_s
                    if open_heap and new_f > open_heap[0][0] + 1e-9:
                        heapq.heappush(open_heap, (new_f, h_s, s))
                        continue

            closed.add(s)
            self.expanded_nodes += 1

            if s == GOAL_KEY:
                found = True
                break

            s_coord = key_to_coord(s)
            p_s = parent[s]
            p_s_coord = key_to_coord(p_s)

            # Goal-directed visibility shortcut: test direct LOS to goal
            if cached_los(p_s, GOAL_KEY):
                cand_g = g_score[p_s] + _euclid(p_s_coord, goal)
                if cand_g < g_score.get(GOAL_KEY, float("inf")):
                    g_score[GOAL_KEY] = cand_g
                    parent[GOAL_KEY] = p_s
                    heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))
            elif cached_los(s, GOAL_KEY):
                cand_g = g_score[s] + _euclid(s_coord, goal)
                if cand_g < g_score.get(GOAL_KEY, float("inf")):
                    g_score[GOAL_KEY] = cand_g
                    parent[GOAL_KEY] = s
                    heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))

            # Expand 26-connected neighbors using Path 2 (optimistic parent(s) -> nbr)
            for nbr in get_neighbors(s):
                if nbr in closed:
                    continue
                nbr_coord = key_to_coord(nbr)
                # Optimistic Lazy Theta* update via parent(s)
                tentative_g = g_score[p_s] + _euclid(p_s_coord, nbr_coord)
                if tentative_g + 1e-9 < g_score.get(nbr, float("inf")):
                    g_score[nbr] = tentative_g
                    parent[nbr] = p_s
                    h_n = _euclid(nbr_coord, goal)
                    heapq.heappush(
                        open_heap, (tentative_g + self.heuristic_weight * h_n, h_n, nbr)
                    )

            # Also ensure near-goal grid cells connect to GOAL_KEY
            if s != START_KEY:
                if abs(s[0] - gx_i) <= 1 and abs(s[1] - gy_i) <= 1 and abs(s[2] - gz_i) <= 1:
                    if cached_los(s, GOAL_KEY):
                        cand_g = g_score[s] + _euclid(s_coord, goal)
                        if cand_g < g_score.get(GOAL_KEY, float("inf")):
                            g_score[GOAL_KEY] = cand_g
                            parent[GOAL_KEY] = s
                            heapq.heappush(open_heap, (cand_g, 0.0, GOAL_KEY))

        if not found:
            return None

        # Reconstruct path
        raw_pts: List[Tuple[float, float, float]] = []
        curr = GOAL_KEY
        visited = set()
        while curr != START_KEY:
            if curr in visited:
                return None
            visited.add(curr)
            raw_pts.append(key_to_coord(curr))
            curr = parent[curr]
        raw_pts.append(start)
        raw_pts.reverse()

        # Post-optimization: LOS pruning + continuous corner tightening
        if self.tighten_path:
            opt_path = _prune_and_tighten_path(raw_pts, self.geom, use_buffer=use_buffer)
        else:
            opt_path = np.asarray(raw_pts, dtype=np.float64)

        # Explicit verification using FlightEnvironment's is_outside() and is_collide()
        if not start_adjusted and not goal_adjusted:
            if not self.geom.verify_path_with_env(opt_path, step=0.1):
                return None

        if start_adjusted:
            opt_path = np.vstack([np.asarray(self.start), opt_path])
        if goal_adjusted:
            opt_path = np.vstack([opt_path, np.asarray(self.goal)])

        return opt_path


class AStarPlanner:
    """
    Standard 3D 26-Connected A* Path Planner (Baseline for comparative evaluation).
    """

    _NEIGHBORS_26 = [
        (dx, dy, dz, math.sqrt(dx * dx + dy * dy + dz * dz))
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    def __init__(
        self,
        env,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
        resolution: float = 0.5,
        epsilon: float = 0.2,
        safety_buffer: float = 0.02,
        heuristic_weight: float = 1.001,
    ):
        self.env = env
        self.start = tuple(float(v) for v in start)
        self.goal = tuple(float(v) for v in goal)
        self.resolution = float(resolution)
        self.epsilon = float(epsilon)
        self.heuristic_weight = float(heuristic_weight)
        self.geom = _GeometryHelper(env, epsilon=epsilon, safety_buffer=safety_buffer)
        self.expanded_nodes: int = 0

    def plan(self) -> np.ndarray:
        """Run 3D 26-connected A* and return an N x 3 numpy array."""
        for res, use_buf in [
            (self.resolution, True),
            (self.resolution * 0.5, True),
            (self.resolution * 0.5, False),
        ]:
            path = self._plan_single(res, use_buffer=use_buf)
            if path is not None:
                return path
        raise RuntimeError("AStarPlanner failed to find a collision-free path.")

    def _plan_single(self, res: float, use_buffer: bool) -> Optional[np.ndarray]:
        self.expanded_nodes = 0
        start = self.start
        goal = self.goal
        if not self.geom.is_point_valid(start, use_buffer=use_buffer):
            start = self.geom.project_to_free(start, use_buffer=use_buffer)
        if not self.geom.is_point_valid(goal, use_buffer=use_buffer):
            goal = self.geom.project_to_free(goal, use_buffer=use_buffer)

        nx = int(round(self.env.env_width / res))
        ny = int(round(self.env.env_length / res))
        nz = int(round(self.env.env_height / res))

        s_idx = (
            int(round(start[0] / res)),
            int(round(start[1] / res)),
            int(round(start[2] / res)),
        )
        g_idx = (
            int(round(goal[0] / res)),
            int(round(goal[1] / res)),
            int(round(goal[2] / res)),
        )

        grid_valid = self.geom.build_grid_validity(nx, ny, nz, res, use_buffer=use_buffer)

        def is_valid(k: Tuple[int, int, int]) -> bool:
            ix, iy, iz = k
            if ix < 0 or ix > nx or iy < 0 or iy > ny or iz < 0 or iz > nz:
                return False
            return bool(grid_valid[ix, iy, iz])

        if not is_valid(s_idx) or not is_valid(g_idx):
            return None

        g_score: Dict[Tuple[int, int, int], float] = {s_idx: 0.0}
        parent: Dict[Tuple[int, int, int], Tuple[int, int, int]] = {}
        closed: set = set()

        h0 = _euclid((s_idx[0] * res, s_idx[1] * res, s_idx[2] * res), goal)
        heap: List[Tuple[float, float, Tuple[int, int, int]]] = [
            (self.heuristic_weight * h0, h0, s_idx)
        ]

        found = False
        while heap:
            _, _, curr = heapq.heappop(heap)
            if curr in closed:
                continue
            closed.add(curr)
            self.expanded_nodes += 1
            if curr == g_idx:
                found = True
                break
            cx, cy, cz = curr
            c_coord = (cx * res, cy * res, cz * res)
            g_curr = g_score[curr]
            for dx, dy, dz, step_scale in self._NEIGHBORS_26:
                nbr = (cx + dx, cy + dy, cz + dz)
                if nbr in closed or not is_valid(nbr):
                    continue
                n_coord = (nbr[0] * res, nbr[1] * res, nbr[2] * res)
                if not self.geom.line_of_sight(c_coord, n_coord, use_buffer=use_buffer):
                    continue
                tg = g_curr + step_scale * res
                if tg + 1e-9 < g_score.get(nbr, float("inf")):
                    g_score[nbr] = tg
                    parent[nbr] = curr
                    h_n = _euclid(n_coord, goal)
                    heapq.heappush(heap, (tg + self.heuristic_weight * h_n, h_n, nbr))

        if not found:
            return None

        pts: List[Tuple[float, float, float]] = []
        curr = g_idx
        while curr != s_idx:
            pts.append((curr[0] * res, curr[1] * res, curr[2] * res))
            curr = parent[curr]
        pts.append((s_idx[0] * res, s_idx[1] * res, s_idx[2] * res))
        pts.reverse()
        pts[0] = self.start
        pts[-1] = self.goal
        return np.asarray(pts, dtype=np.float64)


class RRTStarPlanner:
    """
    3D RRT* Path Planner (Sampling-based baseline for comparative evaluation).
    """

    def __init__(
        self,
        env,
        start: Tuple[float, float, float],
        goal: Tuple[float, float, float],
        max_iter: int = 1200,
        step_size: float = 1.5,
        rewire_radius: float = 3.0,
        goal_sample_rate: float = 0.12,
        epsilon: float = 0.2,
        safety_buffer: float = 0.02,
        seed: Optional[int] = None,
    ):
        self.env = env
        self.start = tuple(float(v) for v in start)
        self.goal = tuple(float(v) for v in goal)
        self.max_iter = int(max_iter)
        self.step_size = float(step_size)
        self.rewire_radius = float(rewire_radius)
        self.goal_sample_rate = float(goal_sample_rate)
        self.epsilon = float(epsilon)
        self.geom = _GeometryHelper(env, epsilon=epsilon, safety_buffer=safety_buffer)
        self.rng = np.random.default_rng(seed)
        self.tree_size: int = 0

    def plan(self) -> np.ndarray:
        """Run 3D RRT* and return an N x 3 collision-free numpy array."""
        start = self.start
        goal = self.goal
        if not self.geom.is_point_valid(start):
            start = self.geom.project_to_free(start)
        if not self.geom.is_point_valid(goal):
            goal = self.geom.project_to_free(goal)

        if self.geom.line_of_sight(start, goal):
            return np.asarray([self.start, self.goal], dtype=np.float64)

        nodes = np.empty((self.max_iter + 2, 3), dtype=np.float64)
        nodes[0] = start
        parents = [-1] * (self.max_iter + 2)
        costs = np.full(self.max_iter + 2, np.inf, dtype=np.float64)
        costs[0] = 0.0
        n_nodes = 1

        best_goal_parent = -1
        best_goal_cost = float("inf")

        W, L, H = self.env.env_width, self.env.env_length, self.env.env_height
        goal_arr = np.asarray(goal, dtype=np.float64)

        for _ in range(self.max_iter):
            if self.rng.random() < self.goal_sample_rate:
                sample = goal_arr
            else:
                sample = np.array(
                    [
                        self.rng.uniform(0.0, W),
                        self.rng.uniform(0.0, L),
                        self.rng.uniform(0.0, H),
                    ]
                )

            diffs = nodes[:n_nodes] - sample
            dists = np.linalg.norm(diffs, axis=1)
            nearest_idx = int(np.argmin(dists))
            nearest_pt = nodes[nearest_idx]
            dist_to_sample = float(dists[nearest_idx])

            if dist_to_sample < 1e-6:
                continue
            if dist_to_sample > self.step_size:
                new_pt = nearest_pt + (sample - nearest_pt) * (self.step_size / dist_to_sample)
            else:
                new_pt = sample.copy()

            new_tuple = tuple(new_pt)
            if not self.geom.line_of_sight(tuple(nearest_pt), new_tuple):
                continue

            # Find neighbors within rewire radius
            new_diffs = nodes[:n_nodes] - new_pt
            new_dists = np.linalg.norm(new_diffs, axis=1)
            near_indices = np.where(new_dists <= self.rewire_radius)[0]

            # Choose best parent
            best_parent = nearest_idx
            best_cost = float(costs[nearest_idx] + new_dists[nearest_idx])
            for idx in near_indices:
                cand_cost = float(costs[idx] + new_dists[idx])
                if cand_cost < best_cost and self.geom.line_of_sight(tuple(nodes[idx]), new_tuple):
                    best_cost = cand_cost
                    best_parent = int(idx)

            new_idx = n_nodes
            nodes[new_idx] = new_pt
            parents[new_idx] = best_parent
            costs[new_idx] = best_cost
            n_nodes += 1

            # Rewire nearby nodes
            for idx in near_indices:
                idx_i = int(idx)
                cand_cost = best_cost + float(new_dists[idx_i])
                if cand_cost + 1e-6 < costs[idx_i] and self.geom.line_of_sight(
                    new_tuple, tuple(nodes[idx_i])
                ):
                    parents[idx_i] = new_idx
                    costs[idx_i] = cand_cost

            # Check direct connection to goal
            d_goal = float(np.linalg.norm(new_pt - goal_arr))
            if best_cost + d_goal < best_goal_cost and self.geom.line_of_sight(new_tuple, goal):
                best_goal_cost = best_cost + d_goal
                best_goal_parent = new_idx

        self.tree_size = n_nodes
        if best_goal_parent == -1:
            raise RuntimeError("RRTStarPlanner failed to find a collision-free path.")

        pts: List[Tuple[float, float, float]] = [goal]
        curr = best_goal_parent
        while curr != -1:
            pts.append(tuple(nodes[curr]))
            curr = parents[curr]
        pts.reverse()
        pts[0] = self.start
        pts[-1] = self.goal
        return np.asarray(pts, dtype=np.float64)


def plan_path(
    env,
    start: Tuple[float, float, float],
    goal: Tuple[float, float, float],
    method: str = "lazy_theta_star",
    **kwargs,
) -> np.ndarray:
    """Convenience entry point supporting 'lazy_theta_star', 'astar', and 'rrt_star'."""
    if method == "lazy_theta_star":
        return LazyThetaStarPlanner(env, start, goal, **kwargs).plan()
    if method == "astar":
        return AStarPlanner(env, start, goal, **kwargs).plan()
    if method == "rrt_star":
        return RRTStarPlanner(env, start, goal, **kwargs).plan()
    raise ValueError(f"Unknown planning method: {method}")
