"""
Comprehensive Benchmark and Publication-Grade Figure Generation Script
for the Intelligent Mobile Robotics Path & Trajectory Planning Project.

Generates:
1. Monte Carlo comparative statistics across N in {50, 100, 150} cylinders:
   - 3D A* (26-connected baseline)
   - 3D RRT* (sampling-based baseline)
   - 3D Lazy Theta* (full 3D ablation)
   - AD-Lazy Theta* (Proposed Altitude-Decoupled Lazy Theta* + Tightening)
2. Back-end trajectory optimization comparison:
   - Clamped Cubic Spline (3rd-order)
   - Minimum Jerk (5th-order, C2)
   - Minimum Snap w/o Balanced Subdivision (Ablation)
   - Minimum Snap + Balanced Subdivision & Safe Refinement (Proposed, 7th-order, C3)
3. High-resolution vector PDF + PNG figures saved to ../report/figures/
4. Exact numerical summary saved to ../report/benchmark_results.json
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import (
    AStarPlanner,
    LazyThetaStarPlanner,
    RRTStarPlanner,
    _GeometryHelper,
)
from trajectory_generator import MinimumSnapTrajectoryGenerator


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 9.5,
        "axes.titlesize": 10.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    }
)


def path_length(path: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def total_turning_angle_deg(path: np.ndarray) -> float:
    if len(path) < 3:
        return 0.0
    vecs = np.diff(path, axis=0)
    norms = np.linalg.norm(vecs, axis=1)
    total = 0.0
    for i in range(len(vecs) - 1):
        if norms[i] > 1e-9 and norms[i + 1] > 1e-9:
            cos_th = np.clip(np.dot(vecs[i], vecs[i + 1]) / (norms[i] * norms[i + 1]), -1.0, 1.0)
            total += math.degrees(math.acos(float(cos_th)))
    return total


def min_clearance(path: np.ndarray, env: FlightEnvironment, step: float = 0.05) -> float:
    """Minimum surface-to-path clearance (dist_xy - r) across the path."""
    cyls = env.cylinders
    if cyls.size == 0:
        return float("inf")
    min_c = float("inf")
    for i in range(len(path) - 1):
        p1, p2 = path[i], path[i + 1]
        seg_len = float(np.linalg.norm(p2 - p1))
        n = max(2, int(math.ceil(seg_len / step)) + 1)
        pts = p1 + np.linspace(0.0, 1.0, n)[:, None] * (p2 - p1)
        dx = pts[:, 0:1] - cyls[:, 0:1].T
        dy = pts[:, 1:2] - cyls[:, 1:2].T
        d_surf = np.hypot(dx, dy) - cyls[:, 3:4].T
        c_val = float(np.min(d_surf))
        if c_val < min_c:
            min_c = c_val
    return min_c


def pick_representative_scene(start, goal, obs_num: int = 100):
    """Find a deterministic dense scene with multiple clear obstacle detours."""
    for seed in range(200, 300):
        np.random.seed(seed)
        env = FlightEnvironment(obs_num)
        if env.is_collide(start, 0.25) or env.is_collide(goal, 0.25):
            continue
        p = LazyThetaStarPlanner(env, start, goal).plan()
        if 5 <= len(p) <= 8 and path_length(p) > 24.0:
            return seed, env
    np.random.seed(205)
    return 205, FlightEnvironment(obs_num)


def run_monte_carlo(start, goal, n_trials: int = 20) -> Dict:
    """Run Monte Carlo comparison across N = 50, 100, 150 cylinders."""
    results: Dict[str, Dict] = {}

    for obs_num in [50, 100, 150]:
        methods = {
            "A*": {"time_ms": [], "length": [], "wps": [], "turn_deg": [], "clearance": [], "success": 0},
            "RRT*": {"time_ms": [], "length": [], "wps": [], "turn_deg": [], "clearance": [], "success": 0},
            "LazyTheta3D": {"time_ms": [], "length": [], "wps": [], "turn_deg": [], "clearance": [], "success": 0},
            "AD-LazyTheta*": {"time_ms": [], "length": [], "wps": [], "turn_deg": [], "clearance": [], "success": 0},
        }
        traj_methods = {
            "CubicSpline": {"time_ms": [], "total_t": [], "jerk_cost": [], "snap_cost": [], "peak_v": [], "peak_a": [], "peak_j": [], "wp_err": [], "safe": 0},
            "MinJerk": {"time_ms": [], "total_t": [], "jerk_cost": [], "snap_cost": [], "peak_v": [], "peak_a": [], "peak_j": [], "wp_err": [], "safe": 0},
            "MinSnap-Naive": {"time_ms": [], "total_t": [], "jerk_cost": [], "snap_cost": [], "peak_v": [], "peak_a": [], "peak_j": [], "wp_err": [], "safe": 0},
            "MinSnap-Ours": {"time_ms": [], "total_t": [], "jerk_cost": [], "snap_cost": [], "peak_v": [], "peak_a": [], "peak_j": [], "wp_err": [], "safe": 0},
        }

        valid_count = 0
        seed = 5000 + obs_num * 100
        while valid_count < n_trials:
            seed += 1
            np.random.seed(seed)
            env = FlightEnvironment(obs_num)
            if env.is_collide(start, 0.20) or env.is_collide(goal, 0.20):
                continue
            valid_count += 1
            geom = _GeometryHelper(env)

            # 1. 3D A*
            t0 = time.perf_counter()
            try:
                p_as = AStarPlanner(env, start, goal).plan()
                dt = (time.perf_counter() - t0) * 1000.0
                if geom.verify_path_with_env(p_as, step=0.1):
                    methods["A*"]["success"] += 1
                    methods["A*"]["time_ms"].append(dt)
                    methods["A*"]["length"].append(path_length(p_as))
                    methods["A*"]["wps"].append(len(p_as))
                    methods["A*"]["turn_deg"].append(total_turning_angle_deg(p_as))
                    methods["A*"]["clearance"].append(min_clearance(p_as, env))
            except Exception:
                pass

            # 2. 3D RRT*
            t0 = time.perf_counter()
            try:
                p_rrt = RRTStarPlanner(env, start, goal, max_iter=800, seed=seed).plan()
                dt = (time.perf_counter() - t0) * 1000.0
                if geom.verify_path_with_env(p_rrt, step=0.1):
                    methods["RRT*"]["success"] += 1
                    methods["RRT*"]["time_ms"].append(dt)
                    methods["RRT*"]["length"].append(path_length(p_rrt))
                    methods["RRT*"]["wps"].append(len(p_rrt))
                    methods["RRT*"]["turn_deg"].append(total_turning_angle_deg(p_rrt))
                    methods["RRT*"]["clearance"].append(min_clearance(p_rrt, env))
            except Exception:
                pass

            # 3. Full 3D Lazy Theta* (without altitude decoupling)
            t0 = time.perf_counter()
            try:
                p_lt3 = LazyThetaStarPlanner(env, start, goal, altitude_decoupling=False).plan()
                dt = (time.perf_counter() - t0) * 1000.0
                if geom.verify_path_with_env(p_lt3, step=0.1):
                    methods["LazyTheta3D"]["success"] += 1
                    methods["LazyTheta3D"]["time_ms"].append(dt)
                    methods["LazyTheta3D"]["length"].append(path_length(p_lt3))
                    methods["LazyTheta3D"]["wps"].append(len(p_lt3))
                    methods["LazyTheta3D"]["turn_deg"].append(total_turning_angle_deg(p_lt3))
                    methods["LazyTheta3D"]["clearance"].append(min_clearance(p_lt3, env))
            except Exception:
                pass

            # 4. Proposed AD-Lazy Theta*
            t0 = time.perf_counter()
            p_ours = LazyThetaStarPlanner(env, start, goal, altitude_decoupling=True).plan()
            dt = (time.perf_counter() - t0) * 1000.0
            if geom.verify_path_with_env(p_ours, step=0.1):
                methods["AD-LazyTheta*"]["success"] += 1
                methods["AD-LazyTheta*"]["time_ms"].append(dt)
                methods["AD-LazyTheta*"]["length"].append(path_length(p_ours))
                methods["AD-LazyTheta*"]["wps"].append(len(p_ours))
                methods["AD-LazyTheta*"]["turn_deg"].append(total_turning_angle_deg(p_ours))
                methods["AD-LazyTheta*"]["clearance"].append(min_clearance(p_ours, env))

            # Back-end Trajectory Comparisons on p_ours
            t_configs = [
                ("CubicSpline", MinimumSnapTrajectoryGenerator(order=2), None),
                ("MinJerk", MinimumSnapTrajectoryGenerator(order=3), env),
                ("MinSnap-Naive", MinimumSnapTrajectoryGenerator(order=4, max_seg_len=0.0, max_refine_iters=0), None),
                ("MinSnap-Ours", MinimumSnapTrajectoryGenerator(order=4, max_seg_len=2.5, max_refine_iters=6), env),
            ]
            for name, gen, e_arg in t_configs:
                t0 = time.perf_counter()
                tr = gen.generate(p_ours, env=e_arg, enforce_kinodynamics=True)
                dt_tr = (time.perf_counter() - t0) * 1000.0
                # Independent strict safety check against env
                is_safe = True
                for pt in tr.pos[::2]:
                    tp = (float(pt[0]), float(pt[1]), float(pt[2]))
                    if env.is_outside(tp) or env.is_collide(tp, epsilon=0.2):
                        is_safe = False
                        break
                if tr.collision_free and is_safe:
                    traj_methods[name]["safe"] += 1
                traj_methods[name]["time_ms"].append(dt_tr)
                traj_methods[name]["total_t"].append(tr.total_time)
                traj_methods[name]["jerk_cost"].append(tr.jerk_cost)
                if not math.isnan(tr.snap_cost):
                    traj_methods[name]["snap_cost"].append(tr.snap_cost)
                traj_methods[name]["peak_v"].append(float(np.max(np.linalg.norm(tr.vel, axis=1))))
                traj_methods[name]["peak_a"].append(float(np.max(np.linalg.norm(tr.acc, axis=1))))
                traj_methods[name]["peak_j"].append(float(np.max(np.linalg.norm(tr.jerk, axis=1))))
                traj_methods[name]["wp_err"].append(tr.max_waypoint_error)

        def summarize(d: Dict, total_n: int) -> Dict:
            out = {"trials": total_n}
            for k, v in d.items():
                if isinstance(v, list):
                    arr = np.asarray(v, dtype=np.float64)
                    out[k] = {
                        "mean": float(np.mean(arr)) if len(arr) else float("nan"),
                        "std": float(np.std(arr)) if len(arr) else float("nan"),
                        "median": float(np.median(arr)) if len(arr) else float("nan"),
                        "max": float(np.max(arr)) if len(arr) else float("nan"),
                    }
                else:
                    out[k] = v
                    out["rate_pct"] = 100.0 * v / total_n
            return out

        results[str(obs_num)] = {
            "path": {m: summarize(d, valid_count) for m, d in methods.items()},
            "traj": {m: summarize(d, valid_count) for m, d in traj_methods.items()},
        }
        print(f"Completed N={obs_num} ({valid_count} valid trials).")

    return results


def generate_figures(fig_dir: Path, bench: Dict, start, goal):
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Representative dense scene (N = 100)
    rep_seed, env = pick_representative_scene(start, goal, obs_num=100)
    p_as = AStarPlanner(env, start, goal).plan()
    p_rrt = RRTStarPlanner(env, start, goal, max_iter=1000, seed=rep_seed).plan()
    p_ours = LazyThetaStarPlanner(env, start, goal).plan()

    tr_ours = MinimumSnapTrajectoryGenerator(order=4, max_seg_len=2.5).generate(p_ours, env=env)
    tr_jerk = MinimumSnapTrajectoryGenerator(order=3, max_seg_len=2.5).generate(p_ours, env=env)
    tr_cubic = MinimumSnapTrajectoryGenerator(order=2).generate(p_ours, env=None)
    tr_naive = MinimumSnapTrajectoryGenerator(order=4, max_seg_len=0.0, max_refine_iters=0).generate(p_ours, env=None)

    # ----------------------------------------------------------------------- #
    # Fig 1: 3D Environment + Top-Down XY Comparison (A*, RRT*, Ours, MinSnap)
    # ----------------------------------------------------------------------- #
    fig = plt.figure(figsize=(10.5, 4.4))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    for cx, cy, h, r in env.cylinders:
        z = np.linspace(0, h, 8)
        th = np.linspace(0, 2 * np.pi, 14)
        TH, Z = np.meshgrid(th, z)
        ax3d.plot_surface(cx + r * np.cos(TH), cy + r * np.sin(TH), Z, color="#8fbcd4", alpha=0.55, linewidth=0)

    ax3d.plot(p_as[:, 0], p_as[:, 1], p_as[:, 2], color="#7f7f7f", linestyle="--", linewidth=1.3, label=f"3D A* ({path_length(p_as):.2f} m)")
    ax3d.plot(p_rrt[:, 0], p_rrt[:, 1], p_rrt[:, 2], color="#ff7f0e", linestyle=":", linewidth=1.4, label=f"3D RRT* ({path_length(p_rrt):.2f} m)")
    ax3d.plot(p_ours[:, 0], p_ours[:, 1], p_ours[:, 2], color="#1f77b4", linewidth=2.0, label=f"AD-Lazy Theta* ({path_length(p_ours):.2f} m)")
    ax3d.plot(tr_ours.pos[:, 0], tr_ours.pos[:, 1], tr_ours.pos[:, 2], color="#d62728", linewidth=2.2, label="Min-Snap Traj.")
    ax3d.scatter(*start, color="#2ca02c", s=55, marker="o", zorder=10, label="Start")
    ax3d.scatter(*goal, color="#9467bd", s=70, marker="^", zorder=10, label="Goal")
    ax3d.set_xlim(0, 20); ax3d.set_ylim(0, 20); ax3d.set_zlim(0, 5)
    ax3d.set_xlabel("X [m]", labelpad=4); ax3d.set_ylabel("Y [m]", labelpad=4); ax3d.set_zlabel("Z [m]", labelpad=2)
    ax3d.view_init(elev=28, azim=-52)
    ax3d.set_title("(a) 3D Cluttered Forest (N = 100 Cylinders)", pad=4)

    ax2d = fig.add_subplot(1, 2, 2)
    for cx, cy, h, r in env.cylinders:
        ax2d.add_patch(Circle((cx, cy), r + 0.2, facecolor="#e6eef4", edgecolor="none", zorder=1))
        ax2d.add_patch(Circle((cx, cy), r, facecolor="#6ba3c4", edgecolor="#3a6b88", linewidth=0.5, zorder=2))
    ax2d.plot(p_as[:, 0], p_as[:, 1], color="#7f7f7f", linestyle="--", linewidth=1.3, label=f"3D A* ({path_length(p_as):.2f} m)", zorder=4)
    ax2d.plot(p_rrt[:, 0], p_rrt[:, 1], color="#ff7f0e", linestyle=":", linewidth=1.5, label=f"3D RRT* ({path_length(p_rrt):.2f} m)", zorder=4)
    ax2d.plot(p_ours[:, 0], p_ours[:, 1], color="#1f77b4", linewidth=1.8, label=f"AD-Lazy Theta* ({path_length(p_ours):.2f} m)", zorder=5)
    ax2d.plot(tr_ours.pos[:, 0], tr_ours.pos[:, 1], color="#d62728", linewidth=2.0, label="Min-Snap Traj. (Safe)", zorder=6)
    ax2d.scatter(p_ours[:, 0], p_ours[:, 1], color="#111111", marker="*", s=50, zorder=7, label="Key Waypoints")
    ax2d.scatter(start[0], start[1], color="#2ca02c", s=55, marker="o", zorder=8)
    ax2d.scatter(goal[0], goal[1], color="#9467bd", s=70, marker="^", zorder=8)
    ax2d.set_xlim(0, 20); ax2d.set_ylim(0, 20); ax2d.set_aspect("equal")
    ax2d.set_xlabel("X [m]"); ax2d.set_ylabel("Y [m]")
    ax2d.set_title("(b) Top-Down XY Projection (Shaded: Safety Margin)", pad=6)
    ax2d.grid(True, linestyle="--", alpha=0.35)
    ax2d.legend(loc="lower right", framealpha=0.92, fontsize=7.6)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_3d_comparison.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig1_3d_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # Fig 2: 3-Axis Smooth Trajectory x(t), y(t), z(t) + Waypoints
    # ----------------------------------------------------------------------- #
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 5.4), sharex=True)
    axis_labels = ["x [m]", "y [m]", "z [m]"]
    titles = ["(a) x-axis Position Profile", "(b) y-axis Position Profile", "(c) z-axis Altitude Profile"]
    colors = ["#1f77b4", "#2ca02c", "#d62728"]
    for idx, ax in enumerate(axes):
        ax.plot(tr_ours.t, tr_ours.pos[:, idx], color=colors[idx], linewidth=1.9, label="Minimum Snap Trajectory ($C^3$)")
        ax.scatter(
            tr_ours.orig_times,
            tr_ours.orig_waypoints[:, idx],
            color="#111111",
            marker="*",
            s=65,
            zorder=5,
            label="Planned Path Waypoints",
        )
        ax.set_ylabel(axis_labels[idx])
        ax.set_title(titles[idx], loc="left", fontsize=9.2, pad=3)
        ax.grid(True, linestyle="--", alpha=0.4)
        if idx == 0:
            ax.legend(loc="lower right", framealpha=0.92)
    axes[-1].set_xlabel("Time t [s]")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_trajectory_xyz.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig2_trajectory_xyz.png", bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # Fig 3: Kinodynamic Profiles Comparison (Cubic vs MinJerk vs MinSnap)
    # ----------------------------------------------------------------------- #
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    tr_list = [
        ("Cubic Spline ($C^2$)", tr_cubic, "#7f7f7f", "--"),
        ("Min-Jerk ($C^2$)", tr_jerk, "#ff7f0e", "-."),
        ("Min-Snap (Ours, $C^3$)", tr_ours, "#1f77b4", "-"),
    ]
    for label, tr_item, col, ls in tr_list:
        v_norm = np.linalg.norm(tr_item.vel, axis=1)
        a_norm = np.linalg.norm(tr_item.acc, axis=1)
        j_norm = np.linalg.norm(tr_item.jerk, axis=1)
        axes[0].plot(tr_item.t, v_norm, color=col, linestyle=ls, linewidth=1.6, label=label)
        axes[1].plot(tr_item.t, a_norm, color=col, linestyle=ls, linewidth=1.6, label=label)
        axes[2].plot(tr_item.t, j_norm, color=col, linestyle=ls, linewidth=1.6, label=label)

    axes[0].axhline(3.5, color="#d62728", linestyle=":", linewidth=1.2, label="$v_{\\max}=3.5$")
    axes[1].axhline(3.0, color="#d62728", linestyle=":", linewidth=1.2, label="$a_{\\max}=3.0$")
    axes[0].set_title("(a) 3D Speed $\\|\\mathbf{v}(t)\\|_2$")
    axes[1].set_title("(b) 3D Acceleration $\\|\\mathbf{a}(t)\\|_2$")
    axes[2].set_title("(c) 3D Jerk $\\|\\mathbf{j}(t)\\|_2$")
    axes[0].set_ylabel("Speed [m/s]")
    axes[1].set_ylabel("Accel. [m/s$^2$]")
    axes[2].set_ylabel("Jerk [m/s$^3$]")
    for ax in axes:
        ax.set_xlabel("Time t [s]")
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower center", fontsize=7.4, framealpha=0.9)
    axes[1].legend(loc="upper right", fontsize=7.4, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_kinodynamics.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig3_kinodynamics.png", bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # Fig 4: Monte Carlo Scaling Benchmark (N = 50, 100, 150)
    # ----------------------------------------------------------------------- #
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ns = ["50", "100", "150"]
    x = np.arange(len(ns))
    width = 0.20
    p_methods = [
        ("A*", "3D A*", "#7f7f7f"),
        ("RRT*", "3D RRT*", "#ff7f0e"),
        ("LazyTheta3D", "3D Lazy Theta*", "#2ca02c"),
        ("AD-LazyTheta*", "AD-Lazy Theta* (Ours)", "#1f77b4"),
    ]

    for idx, (m_key, m_lbl, col) in enumerate(p_methods):
        offset = (idx - 1.5) * width
        lens = [bench[n]["path"][m_key]["length"]["mean"] for n in ns]
        lens_std = [bench[n]["path"][m_key]["length"]["std"] for n in ns]
        times = [bench[n]["path"][m_key]["time_ms"]["mean"] for n in ns]
        wps = [bench[n]["path"][m_key]["wps"]["mean"] for n in ns]

        axes[0].bar(x + offset, lens, width, yerr=lens_std, capsize=2, color=col, label=m_lbl, alpha=0.9)
        axes[1].bar(x + offset, times, width, color=col, label=m_lbl, alpha=0.9)
        axes[2].bar(x + offset, wps, width, color=col, label=m_lbl, alpha=0.9)

    euclid_lb = math.sqrt((goal[0] - start[0]) ** 2 + (goal[1] - start[1]) ** 2 + (goal[2] - start[2]) ** 2)
    axes[0].axhline(euclid_lb, color="#d62728", linestyle="--", linewidth=1.1, label=f"Euclid. LB ({euclid_lb:.2f} m)")
    axes[0].set_ylim(22.5, max(28.5, axes[0].get_ylim()[1]))
    axes[0].set_ylabel("Path Length [m]")
    axes[0].set_title("(a) Mean Path Length")

    axes[1].set_yscale("log")
    axes[1].set_ylabel("Runtime [ms] (Log Scale)")
    axes[1].set_title("(b) Mean Computation Time")

    axes[2].set_ylabel("Waypoint Count")
    axes[2].set_title("(c) Path Sparsity (Waypoints)")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in ns])
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(loc="upper left", fontsize=7.0, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_benchmark_scaling.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig4_benchmark_scaling.png", bbox_inches="tight")
    plt.close(fig)

    # ----------------------------------------------------------------------- #
    # Fig 5: Ablation of T_k^{-7} Cost Imbalance & Balanced Subdivision
    # ----------------------------------------------------------------------- #
    np.random.seed(1500)
    env_ab = FlightEnvironment(50)
    p_ab = LazyThetaStarPlanner(env_ab, start, goal).plan()
    tr_ab_naive = MinimumSnapTrajectoryGenerator(order=4, max_seg_len=0.0, max_refine_iters=0).generate(p_ab, env=None)
    tr_ab_ours = MinimumSnapTrajectoryGenerator(order=4, max_seg_len=2.5, max_refine_iters=6).generate(p_ab, env=env_ab)

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    # Normalized progress time tau = t / T
    axes[0].plot(tr_ab_naive.t / tr_ab_naive.total_time, tr_ab_naive.pos[:, 2], color="#d62728", linestyle="--", linewidth=1.7, label=f"Naive Min-Snap (T={tr_ab_naive.total_time:.1f}s)")
    axes[0].plot(tr_ab_ours.t / tr_ab_ours.total_time, tr_ab_ours.pos[:, 2], color="#1f77b4", linewidth=2.0, label=f"Balanced + Safe (T={tr_ab_ours.total_time:.1f}s)")
    axes[0].axhline(0.0, color="#333333", linestyle=":", linewidth=1.0, label="Floor Boundary z=0")
    axes[0].set_xlabel("Normalized Time t / T")
    axes[0].set_ylabel("Altitude z [m]")
    axes[0].set_title("(a) Eliminating $T_k^{-7}$ Overshoot")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend(loc="lower right", fontsize=7.6)

    # Safety rate comparison across N=50, 100, 150
    t_keys = [("CubicSpline", "Cubic Spline", "#7f7f7f"), ("MinSnap-Naive", "Naive Min-Snap", "#d62728"), ("MinSnap-Ours", "Proposed Min-Snap", "#1f77b4")]
    w2 = 0.25
    for idx, (tk, tlbl, col) in enumerate(t_keys):
        rates = [bench[n]["traj"][tk]["rate_pct"] for n in ns]
        axes[1].bar(x + (idx - 1) * w2, rates, w2, color=col, label=tlbl, alpha=0.9)
    axes[1].set_ylim(0, 115)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"N={n}" for n in ns])
    axes[1].set_ylabel("Collision-Free Rate [%]")
    axes[1].set_title("(b) Continuous Trajectory Safety Rate")
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.4)
    axes[1].legend(loc="lower left", fontsize=7.6, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_ablation.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / "fig5_ablation.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "rep_seed": rep_seed,
        "rep_path_len_as": path_length(p_as),
        "rep_path_len_rrt": path_length(p_rrt),
        "rep_path_len_ours": path_length(p_ours),
        "rep_wps_ours": len(p_ours),
        "rep_traj_total_time": tr_ours.total_time,
        "rep_traj_wp_err": tr_ours.max_waypoint_error,
        "rep_traj_snap_cost": tr_ours.snap_cost,
        "ablation_naive_zmin": float(tr_ab_naive.pos[:, 2].min()),
        "ablation_naive_T": tr_ab_naive.total_time,
        "ablation_ours_zmin": float(tr_ab_ours.pos[:, 2].min()),
        "ablation_ours_T": tr_ab_ours.total_time,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Run 3D path & trajectory planning benchmarks.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
        help="Directory for benchmark JSON and generated figures.",
    )
    parser.add_argument("--trials", type=int, default=20, help="Valid Monte Carlo trials per N.")
    args = parser.parse_args()

    start = (1.0, 2.0, 0.0)
    goal = (18.0, 18.0, 3.0)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running {args.trials}-trial Monte Carlo benchmark across N = 50, 100, 150...")
    bench = run_monte_carlo(start, goal, n_trials=args.trials)
    print("Generating publication-grade figures...")
    rep_meta = generate_figures(fig_dir, bench, start, goal)

    payload = {"benchmark": bench, "representative": rep_meta}
    with open(out_dir / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved results to {out_dir / 'benchmark_results.json'} and figures to {fig_dir}")


if __name__ == "__main__":
    main()
