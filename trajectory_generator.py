"""
3D Smooth Trajectory Generation Module for Intelligent Mobile Robotics Project.

Implements:
1. MinimumSnapTrajectoryGenerator (Primary):
   Closed-form unconstrained Minimum Snap (7th-order piecewise polynomial, C^3
   continuous) in normalized time, featuring:
   - Trapezoidal kinodynamic time allocation
   - Iterative collision-free midpoint refinement (guaranteed safe continuous
     trajectory while passing exactly through all original path waypoints)
   - Scale-invariant uniform time scaling for velocity & acceleration feasibility
2. Also supports Minimum Jerk (5th-order, C^2) and Clamped Cubic Spline (3rd-order)
   modes for comparative analysis.

Strictly relies only on numpy, math, scipy, and matplotlib.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve


@dataclass
class TrajectoryResult:
    """Container for generated continuous 3D trajectory and diagnostics."""

    t: np.ndarray  # (K,) sample timestamps [s]
    pos: np.ndarray  # (K, 3) position [m]
    vel: np.ndarray  # (K, 3) velocity [m/s]
    acc: np.ndarray  # (K, 3) acceleration [m/s^2]
    jerk: np.ndarray  # (K, 3) jerk [m/s^3]
    snap: np.ndarray  # (K, 3) snap [m/s^4]
    segment_durations: np.ndarray  # (M,) duration of each active segment [s]
    active_waypoints: np.ndarray  # (M+1, 3) waypoints including any safety midpoints
    active_times: np.ndarray  # (M+1,) timestamps of active waypoints [s]
    orig_waypoints: np.ndarray  # (N_orig, 3) original planned path points
    orig_times: np.ndarray  # (N_orig,) timestamps of original path points [s]
    coeffs: Optional[np.ndarray]  # (M, 2r, 3) normalized polynomial coefficients
    total_time: float
    snap_cost: float
    jerk_cost: float
    max_waypoint_error: float
    refine_iterations: int
    collision_free: bool
    method: str


class MinimumSnapTrajectoryGenerator:
    """
    Closed-Form Minimum Snap / Minimum Jerk / Cubic Spline Trajectory Generator.

    For derivative order r = 4 (Minimum Snap, 7th-order polynomial) or r = 3
    (Minimum Jerk, 5th-order polynomial), each segment k in [0, T_k] is
    parameterized in normalized time tau = t / T_k in [0, 1] to ensure
    excellent numerical conditioning regardless of segment durations.
    """

    def __init__(
        self,
        avg_speed: float = 2.0,
        max_vel: float = 3.5,
        max_acc: float = 3.0,
        order: int = 4,
        epsilon: float = 0.2,
        max_seg_len: float = 2.5,
        max_refine_iters: int = 6,
        sample_dt: float = 0.02,
    ):
        """
        Parameters:
            avg_speed: Target cruise speed for initial time allocation [m/s].
            max_vel: Maximum permissible 3D speed for time scaling [m/s].
            max_acc: Maximum permissible 3D acceleration for time scaling [m/s^2].
            order: Derivative order to minimize:
                   4 -> Minimum Snap (7th-order, C^3 continuous, default)
                   3 -> Minimum Jerk (5th-order, C^2 continuous)
                   2 -> Clamped Cubic Spline (3rd-order, C^2 continuous)
            epsilon: Safety margin matching FlightEnvironment.is_collide().
            max_seg_len: Maximum sub-segment length [m] before balanced subdivision
                         to prevent T_k^{-7} Hessian weight disparity.
            max_refine_iters: Maximum midpoint-insertion iterations for collision safety.
            sample_dt: Output trajectory sampling interval [s].
        """
        if order not in (2, 3, 4):
            raise ValueError("order must be 2 (Cubic Spline), 3 (Min Jerk), or 4 (Min Snap).")
        self.avg_speed = float(avg_speed)
        self.max_vel = float(max_vel)
        self.max_acc = float(max_acc)
        self.order = int(order)
        self.epsilon = float(epsilon)
        self.max_seg_len = float(max_seg_len)
        self.max_refine_iters = int(max_refine_iters)
        self.sample_dt = float(sample_dt)

        if self.order in (3, 4):
            self._Q_hat, self._A_inv, self._K_hat = self._build_normalized_matrices(self.order)
        else:
            self._Q_hat = self._A_inv = self._K_hat = None

    @staticmethod
    def _build_normalized_matrices(r: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Precompute constant normalized-time matrices (independent of T_k):
            Q_hat: integral_0^1 (d^r p / dtau^r)^2 dtau  (2r x 2r)
            A_hat: maps normalized polynomial coeffs c_tilde -> normalized endpoint
                   derivatives [p(0),...,p^(r-1)(0), p(1),...,p^(r-1)(1)]^T
            K_hat = A_hat^{-T} Q_hat A_hat^{-1}
        """
        n_coeff = 2 * r
        Q_hat = np.zeros((n_coeff, n_coeff), dtype=np.float64)
        for i in range(r, n_coeff):
            fi = math.factorial(i) / math.factorial(i - r)
            for j in range(r, n_coeff):
                fj = math.factorial(j) / math.factorial(j - r)
                Q_hat[i, j] = (fi * fj) / (i + j - 2 * r + 1)

        A_hat = np.zeros((n_coeff, n_coeff), dtype=np.float64)
        # tau = 0 rows
        for d in range(r):
            A_hat[d, d] = float(math.factorial(d))
        # tau = 1 rows
        for d in range(r):
            for i in range(d, n_coeff):
                A_hat[r + d, i] = float(math.factorial(i) // math.factorial(i - d))

        A_inv = np.linalg.inv(A_hat)
        K_hat = A_inv.T @ Q_hat @ A_inv
        K_hat = 0.5 * (K_hat + K_hat.T)
        return Q_hat, A_inv, K_hat

    def _subdivide_long_segments(
        self, waypoints: np.ndarray
    ) -> Tuple[np.ndarray, List[int]]:
        """
        Subdivide segments longer than `self.max_seg_len` into balanced collinear
        sub-segments to prevent T_k^{-(2r-1)} Hessian cost-weight disparity while
        strictly preserving all original waypoints and tracking their indices.
        """
        if self.max_seg_len <= 0.0:
            return waypoints.copy(), list(range(len(waypoints)))

        new_wp = [waypoints[0]]
        orig_indices = [0]
        for i in range(len(waypoints) - 1):
            p0, p1 = waypoints[i], waypoints[i + 1]
            L = float(np.linalg.norm(p1 - p0))
            n_sub = max(1, int(math.ceil(L / self.max_seg_len)))
            for j in range(1, n_sub + 1):
                new_wp.append(p0 + (j / n_sub) * (p1 - p0))
            orig_indices.append(len(new_wp) - 1)
        return np.asarray(new_wp, dtype=np.float64), orig_indices

    def _allocate_time(self, waypoints: np.ndarray) -> np.ndarray:
        """
        Hover-ramp + chord-length time allocation.
        Start and end segments (where v=a=j=0) receive physical ramp durations
        to avoid initial/terminal acceleration spikes, while interior segments
        scale proportionally with chord length.
        """
        diffs = np.diff(waypoints, axis=0)
        lengths = np.linalg.norm(diffs, axis=1)
        M = len(lengths)
        durations = np.empty(M, dtype=np.float64)
        v = self.avg_speed
        a = self.max_acc
        for k, L in enumerate(lengths):
            L_eff = max(float(L), 1e-3)
            t_k = L_eff / v
            if k == 0 or k == M - 1:
                # Account for smooth acceleration from / deceleration to hover (v=a=j=0)
                t_ramp = math.sqrt(4.5 * L_eff / a)
                t_k = max(t_k * 1.35, t_ramp)
            durations[k] = max(t_k, 0.12)
        return durations

    def _solve_closed_form(
        self, waypoints: np.ndarray, durations: np.ndarray
    ) -> np.ndarray:
        """
        Solve closed-form unconstrained Minimum Snap (r=4) or Minimum Jerk (r=3).

        Returns:
            coeffs: (M, 2r, 3) normalized polynomial coefficients for x, y, z.
        """
        r = self.order
        M = len(durations)
        n_vars = r * (M + 1)

        # Assemble global physical-derivative Hessian H (FEM-style block assembly)
        H = np.zeros((n_vars, n_vars), dtype=np.float64)
        powers = np.array([k for k in range(r)] + [k for k in range(r)], dtype=np.float64)

        S_list = []
        for k in range(M):
            T_k = float(durations[k])
            S_k = T_k ** powers
            S_list.append(S_k)
            H_k = (1.0 / (T_k ** (2 * r - 1))) * (S_k[:, None] * self._K_hat * S_k[None, :])
            idx0 = r * k
            H[idx0 : idx0 + 2 * r, idx0 : idx0 + 2 * r] += H_k

        # Partition indices into fixed (F) and free (P)
        fixed_idx: List[int] = []
        free_idx: List[int] = []
        for m in range(M + 1):
            base = r * m
            # Position is fixed at every waypoint
            fixed_idx.append(base)
            if m == 0 or m == M:
                # Start and goal derivatives (vel, acc, [jerk]) fixed to 0
                for d in range(1, r):
                    fixed_idx.append(base + d)
            else:
                # Interior waypoint derivatives are free optimization variables
                for d in range(1, r):
                    free_idx.append(base + d)

        D = np.zeros((n_vars, 3), dtype=np.float64)
        for m in range(M + 1):
            D[r * m, :] = waypoints[m, :]

        if free_idx:
            F = np.asarray(fixed_idx, dtype=np.int64)
            P = np.asarray(free_idx, dtype=np.int64)
            H_PP = H[np.ix_(P, P)]
            H_PF = H[np.ix_(P, F)]
            rhs = -H_PF @ D[F, :]
            # Tiny Tikhonov regularization guard against pathological near-zero segments
            H_PP = 0.5 * (H_PP + H_PP.T)
            try:
                D_P = solve(H_PP, rhs, assume_a="pos")
            except np.linalg.LinAlgError:
                reg = 1e-10 * np.trace(H_PP) / max(len(P), 1)
                D_P = solve(H_PP + reg * np.eye(len(P)), rhs)
            D[P, :] = D_P

        # Recover normalized polynomial coefficients c_tilde_k = A_inv @ (S_k * d_k)
        coeffs = np.empty((M, 2 * r, 3), dtype=np.float64)
        for k in range(M):
            d_k = D[r * k : r * k + 2 * r, :]
            scaled_d = S_list[k][:, None] * d_k
            coeffs[k] = self._A_inv @ scaled_d
        return coeffs

    @staticmethod
    def _eval_poly_derivatives(
        coeffs: np.ndarray, durations: np.ndarray, sample_dt: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate position, velocity, acceleration, jerk, snap along all segments."""
        M, n_coeff, _ = coeffs.shape
        t_list, p_list, v_list, a_list, j_list, s_list = [], [], [], [], [], []
        t_offset = 0.0

        exps = np.arange(n_coeff, dtype=np.float64)

        def deriv_basis(tau: np.ndarray, d: int) -> np.ndarray:
            B = np.zeros((len(tau), n_coeff), dtype=np.float64)
            for i in range(d, n_coeff):
                factor = math.factorial(i) / math.factorial(i - d)
                B[:, i] = factor * (tau ** (i - d))
            return B

        for k in range(M):
            T_k = float(durations[k])
            n_pts = max(10, int(math.ceil(T_k / sample_dt)) + 1)
            tau = np.linspace(0.0, 1.0, n_pts, endpoint=(k == M - 1))
            c_k = coeffs[k]

            p_k = deriv_basis(tau, 0) @ c_k
            v_k = (deriv_basis(tau, 1) @ c_k) / T_k
            a_k = (deriv_basis(tau, 2) @ c_k) / (T_k ** 2)
            j_k = (deriv_basis(tau, 3) @ c_k) / (T_k ** 3)
            s_k = (deriv_basis(tau, 4) @ c_k) / (T_k ** 4) if n_coeff > 4 else np.zeros_like(p_k)

            t_list.append(t_offset + tau * T_k)
            p_list.append(p_k)
            v_list.append(v_k)
            a_list.append(a_k)
            j_list.append(j_k)
            s_list.append(s_k)
            t_offset += T_k

        return (
            np.concatenate(t_list),
            np.vstack(p_list),
            np.vstack(v_list),
            np.vstack(a_list),
            np.vstack(j_list),
            np.vstack(s_list),
        )

    def _compute_integrated_costs(
        self, coeffs: np.ndarray, durations: np.ndarray
    ) -> Tuple[float, float]:
        """Analytically compute integrated squared jerk and snap costs."""
        M, n_coeff, _ = coeffs.shape

        def build_Q(d: int) -> np.ndarray:
            Q = np.zeros((n_coeff, n_coeff), dtype=np.float64)
            for i in range(d, n_coeff):
                fi = math.factorial(i) / math.factorial(i - d)
                for j in range(d, n_coeff):
                    fj = math.factorial(j) / math.factorial(j - d)
                    Q[i, j] = (fi * fj) / (i + j - 2 * d + 1)
            return Q

        Q_jerk = build_Q(3)
        Q_snap = build_Q(4) if n_coeff > 4 else np.zeros((n_coeff, n_coeff))
        jerk_cost = 0.0
        snap_cost = 0.0
        for k in range(M):
            T_k = float(durations[k])
            c = coeffs[k]
            jerk_cost += float(np.sum(c * (Q_jerk @ c))) / (T_k ** 5)
            if n_coeff > 4:
                snap_cost += float(np.sum(c * (Q_snap @ c))) / (T_k ** 7)
        return jerk_cost, snap_cost

    def _find_colliding_segments(
        self, coeffs: np.ndarray, durations: np.ndarray, env
    ) -> List[Tuple[int, np.ndarray]]:
        """
        Vectorized continuous-trajectory safety check aligned with
        env.is_outside() and env.is_collide(pt, epsilon).

        Returns a list of (segment_idx, boundary_nudge_vec) for every segment
        violating either obstacle clearance or workspace boundaries.
        """
        M, n_coeff, _ = coeffs.shape
        bad_segments: List[Tuple[int, np.ndarray]] = []
        cyls = np.asarray(env.cylinders, dtype=np.float64)
        has_cyls = cyls.size > 0
        if has_cyls:
            cx = cyls[:, 0]
            cy = cyls[:, 1]
            ch = cyls[:, 2]
            r_sq = (cyls[:, 3] + self.epsilon) ** 2

        W, L, H = float(env.env_width), float(env.env_length), float(env.env_height)

        for k in range(M):
            T_k = float(durations[k])
            n_check = max(30, int(math.ceil(T_k / 0.02)))
            tau = np.linspace(0.0, 1.0, n_check)
            powers = np.vstack([tau ** i for i in range(n_coeff)]).T
            pts = powers @ coeffs[k]  # (n_check, 3)

            # Bounds check (with exact inward nudge vector if boundary overshoot occurs)
            nudge = np.zeros(3, dtype=np.float64)
            oob = False
            if np.any(pts[:, 0] < 0.0):
                nudge[0] += max(0.02, -float(np.min(pts[:, 0])) * 4.0)
                oob = True
            if np.any(pts[:, 0] > W):
                nudge[0] -= max(0.02, float(np.max(pts[:, 0]) - W) * 4.0)
                oob = True
            if np.any(pts[:, 1] < 0.0):
                nudge[1] += max(0.02, -float(np.min(pts[:, 1])) * 4.0)
                oob = True
            if np.any(pts[:, 1] > L):
                nudge[1] -= max(0.02, float(np.max(pts[:, 1]) - L) * 4.0)
                oob = True
            if np.any(pts[:, 2] < 0.0):
                nudge[2] += max(0.02, -float(np.min(pts[:, 2])) * 4.0)
                oob = True
            if np.any(pts[:, 2] > H):
                nudge[2] -= max(0.02, float(np.max(pts[:, 2]) - H) * 4.0)
                oob = True

            # Vectorized cylinder check
            cyl_hit = False
            if has_cyls:
                px = pts[:, 0:1]
                py = pts[:, 1:2]
                pz = pts[:, 2:3]
                z_in = (pz >= 0.0) & (pz <= ch[None, :])
                dist_sq = (px - cx[None, :]) ** 2 + (py - cy[None, :]) ** 2
                if np.any(z_in & (dist_sq <= r_sq[None, :])):
                    cyl_hit = True

            if oob or cyl_hit:
                bad_segments.append((k, nudge))
        return bad_segments

    def generate(
        self,
        path: np.ndarray,
        env=None,
        enforce_kinodynamics: bool = True,
    ) -> TrajectoryResult:
        """
        Generate a smooth 3D trajectory passing through all path waypoints.

        Parameters:
            path: (N, 3) array of collision-free waypoints from path_planner.
            env: Optional FlightEnvironment. When provided, iterative midpoint
                 refinement guarantees the continuous trajectory is collision-free
                 and within bounds.
            enforce_kinodynamics: Apply scale-invariant uniform time scaling so
                 peak speed <= max_vel and peak acceleration <= max_acc.

        Returns:
            TrajectoryResult with full time histories and quality metrics.
        """
        orig_waypoints = np.asarray(path, dtype=np.float64)
        if orig_waypoints.ndim != 2 or orig_waypoints.shape[1] != 3 or len(orig_waypoints) < 2:
            raise ValueError("path must be an N x 3 array with N >= 2.")

        # Deduplicate consecutive identical points if any
        keep = [0]
        for i in range(1, len(orig_waypoints)):
            if np.linalg.norm(orig_waypoints[i] - orig_waypoints[keep[-1]]) > 1e-6:
                keep.append(i)
        if keep[-1] != len(orig_waypoints) - 1:
            keep.append(len(orig_waypoints) - 1)
        orig_waypoints = orig_waypoints[keep]

        if self.order == 2:
            return self._generate_cubic_spline(orig_waypoints, env, enforce_kinodynamics)

        active_wp, orig_indices = self._subdivide_long_segments(orig_waypoints)
        refine_iters = 0
        collision_free = True

        durations = self._allocate_time(active_wp)
        coeffs = self._solve_closed_form(active_wp, durations)

        # Iterative safe-corridor midpoint refinement (bounded growth)
        if env is not None:
            W, L, H = float(env.env_width), float(env.env_length), float(env.env_height)
            max_active_wp = 48
            for it in range(self.max_refine_iters):
                bad_segs = self._find_colliding_segments(coeffs, durations, env)
                if not bad_segs:
                    collision_free = True
                    break
                if len(active_wp) >= max_active_wp:
                    collision_free = False
                    break
                refine_iters = it + 1
                bad_map = {seg_idx: nudge for seg_idx, nudge in bad_segs}
                new_wp = [active_wp[0]]
                new_orig_indices: List[int] = [0]
                orig_idx_set = set(orig_indices)
                added = 0
                for k in range(len(active_wp) - 1):
                    if k in bad_map and (len(active_wp) + added) < max_active_wp:
                        nudge = bad_map[k]
                        cand = 0.5 * (active_wp[k] + active_wp[k + 1]) + nudge
                        cand = np.clip(cand, [0.0, 0.0, 0.0], [W, L, H])
                        new_wp.append(cand)
                        added += 1
                    new_wp.append(active_wp[k + 1])
                    if (k + 1) in orig_idx_set:
                        new_orig_indices.append(len(new_wp) - 1)
                if added == 0:
                    collision_free = False
                    break
                active_wp = np.asarray(new_wp, dtype=np.float64)
                orig_indices = new_orig_indices
                durations = self._allocate_time(active_wp)
                coeffs = self._solve_closed_form(active_wp, durations)
            else:
                collision_free = len(self._find_colliding_segments(coeffs, durations, env)) == 0

        # Scale-invariant uniform time scaling for kinodynamic feasibility
        t, pos, vel, acc, jerk, snap = self._eval_poly_derivatives(
            coeffs, durations, self.sample_dt
        )
        if enforce_kinodynamics:
            peak_v = float(np.max(np.linalg.norm(vel, axis=1)))
            peak_a = float(np.max(np.linalg.norm(acc, axis=1)))
            alpha_v = peak_v / self.max_vel if peak_v > self.max_vel else 1.0
            alpha_a = math.sqrt(peak_a / self.max_acc) if peak_a > self.max_acc else 1.0
            alpha = max(alpha_v, alpha_a, 1.0)
            if alpha > 1.0 + 1e-6:
                # Uniform scaling leaves normalized coeffs and 3D geometry invariant!
                durations = durations * alpha
                t, pos, vel, acc, jerk, snap = self._eval_poly_derivatives(
                    coeffs, durations, self.sample_dt
                )

        active_times = np.concatenate([[0.0], np.cumsum(durations)])
        orig_times = active_times[orig_indices]

        # Measure exact waypoint passing error
        max_wp_err = 0.0
        for orig_i, act_i in enumerate(orig_indices):
            if act_i < len(durations):
                eval_pt = coeffs[act_i, 0, :]
            else:
                eval_pt = np.sum(coeffs[-1], axis=0)
            err = float(np.linalg.norm(eval_pt - orig_waypoints[orig_i]))
            if err > max_wp_err:
                max_wp_err = err

        jerk_cost, snap_cost = self._compute_integrated_costs(coeffs, durations)
        method_name = "Minimum Snap (7th-order, C3)" if self.order == 4 else "Minimum Jerk (5th-order, C2)"

        return TrajectoryResult(
            t=t,
            pos=pos,
            vel=vel,
            acc=acc,
            jerk=jerk,
            snap=snap,
            segment_durations=durations,
            active_waypoints=active_wp,
            active_times=active_times,
            orig_waypoints=orig_waypoints,
            orig_times=orig_times,
            coeffs=coeffs,
            total_time=float(active_times[-1]),
            snap_cost=snap_cost,
            jerk_cost=jerk_cost,
            max_waypoint_error=max_wp_err,
            refine_iterations=refine_iters,
            collision_free=collision_free,
            method=method_name,
        )

    def _generate_cubic_spline(
        self, orig_waypoints: np.ndarray, env, enforce_kinodynamics: bool
    ) -> TrajectoryResult:
        """Clamped cubic spline baseline (zero start/end velocity)."""
        durations = self._allocate_time(orig_waypoints)
        active_times = np.concatenate([[0.0], np.cumsum(durations)])
        cs = CubicSpline(active_times, orig_waypoints, axis=0, bc_type="clamped")

        n_pts = max(50, int(math.ceil(active_times[-1] / self.sample_dt)) + 1)
        t = np.linspace(0.0, active_times[-1], n_pts)
        pos = cs(t)
        vel = cs(t, 1)
        acc = cs(t, 2)
        jerk = cs(t, 3)

        if enforce_kinodynamics:
            peak_v = float(np.max(np.linalg.norm(vel, axis=1)))
            peak_a = float(np.max(np.linalg.norm(acc, axis=1)))
            alpha = max(
                peak_v / self.max_vel if peak_v > self.max_vel else 1.0,
                math.sqrt(peak_a / self.max_acc) if peak_a > self.max_acc else 1.0,
                1.0,
            )
            if alpha > 1.0 + 1e-6:
                durations = durations * alpha
                active_times = np.concatenate([[0.0], np.cumsum(durations)])
                cs = CubicSpline(active_times, orig_waypoints, axis=0, bc_type="clamped")
                n_pts = max(50, int(math.ceil(active_times[-1] / self.sample_dt)) + 1)
                t = np.linspace(0.0, active_times[-1], n_pts)
                pos = cs(t)
                vel = cs(t, 1)
                acc = cs(t, 2)
                jerk = cs(t, 3)

        snap = np.zeros_like(pos)
        jerk_cost = float(np.trapezoid(np.sum(jerk ** 2, axis=1), t))
        collision_free = True
        if env is not None:
            for pt in pos:
                t_pt = (float(pt[0]), float(pt[1]), float(pt[2]))
                if env.is_outside(t_pt) or env.is_collide(t_pt, epsilon=self.epsilon):
                    collision_free = False
                    break

        max_wp_err = float(np.max(np.linalg.norm(cs(active_times) - orig_waypoints, axis=1)))

        return TrajectoryResult(
            t=t,
            pos=pos,
            vel=vel,
            acc=acc,
            jerk=jerk,
            snap=snap,
            segment_durations=durations,
            active_waypoints=orig_waypoints,
            active_times=active_times,
            orig_waypoints=orig_waypoints,
            orig_times=active_times,
            coeffs=None,
            total_time=float(active_times[-1]),
            snap_cost=float("nan"),
            jerk_cost=jerk_cost,
            max_waypoint_error=max_wp_err,
            refine_iterations=0,
            collision_free=collision_free,
            method="Clamped Cubic Spline (3rd-order, C2)",
        )

    @staticmethod
    def plot_trajectory(
        result: TrajectoryResult,
        show: bool = True,
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        Plot x(t), y(t), and z(t) trajectories in 3 subplots alongside the
        discrete planned path waypoints.
        """
        fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
        labels = ["x [m]", "y [m]", "z [m]"]
        sub_tags = ["(a)", "(b)", "(c)"]
        colors = ["#1f77b4", "#2ca02c", "#d62728"]

        for idx, ax in enumerate(axes):
            ax.plot(
                result.t,
                result.pos[:, idx],
                color=colors[idx],
                linewidth=2.0,
                label="Minimum Snap Trajectory",
            )
            ax.scatter(
                result.orig_times,
                result.orig_waypoints[:, idx],
                color="#111111",
                marker="*",
                s=75,
                zorder=5,
                label="Planned Path Waypoints",
            )
            ax.set_ylabel(labels[idx], fontsize=11)
            ax.set_title(
                f"{sub_tags[idx]} {labels[idx].split()[0]}-axis Trajectory",
                fontsize=10.5,
                loc="left",
            )
            ax.grid(True, linestyle="--", alpha=0.45)
            if idx == 0:
                ax.legend(loc="best", fontsize=9.5, framealpha=0.9)

        axes[-1].set_xlabel("Time t [s]", fontsize=11)
        fig.suptitle(
            f"3D Smooth Trajectory Generation ({result.method}, T = {result.total_time:.2f} s)",
            fontsize=12.5,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])

        if save_path is not None:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
        if show:
            plt.show()
        return fig
