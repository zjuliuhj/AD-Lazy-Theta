import time
import numpy as np

from flight_environment import FlightEnvironment
from path_planner import LazyThetaStarPlanner
from trajectory_generator import MinimumSnapTrajectoryGenerator


def main():
    env = FlightEnvironment(50)
    start = (1, 2, 0)
    goal = (18, 18, 3)

    # ----------------------------------------------------------------------- #
    # 1. Front-end 3D Path Planning: Goal-Directed Lazy Theta* + Tightening
    # ----------------------------------------------------------------------- #
    t0 = time.perf_counter()
    planner = LazyThetaStarPlanner(env, start, goal)
    path = planner.plan()
    t_plan_ms = (time.perf_counter() - t0) * 1000.0

    path = np.asarray(path, dtype=np.float64)
    path_length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    print(
        f"[Path Planning] Method: 3D Lazy Theta* | "
        f"Time: {t_plan_ms:.2f} ms | "
        f"Length: {path_length:.3f} m | "
        f"Waypoints: {len(path)} | "
        f"Expanded Nodes: {planner.expanded_nodes}"
    )

    # Figure 1: 3D environment and collision-free path visualization
    env.plot_cylinders(path)

    # ----------------------------------------------------------------------- #
    # 2. Back-end Trajectory Planning: Closed-Form Minimum Snap (7th-order)
    # ----------------------------------------------------------------------- #
    t1 = time.perf_counter()
    traj_gen = MinimumSnapTrajectoryGenerator(
        avg_speed=2.0,
        max_vel=3.5,
        max_acc=3.0,
        order=4,
    )
    traj = traj_gen.generate(path, env=env, enforce_kinodynamics=True)
    t_traj_ms = (time.perf_counter() - t1) * 1000.0

    peak_v = float(np.max(np.linalg.norm(traj.vel, axis=1)))
    peak_a = float(np.max(np.linalg.norm(traj.acc, axis=1)))
    print(
        f"[Trajectory Planning] Method: {traj.method} | "
        f"Time: {t_traj_ms:.2f} ms | "
        f"Flight Duration: {traj.total_time:.2f} s | "
        f"Max Waypoint Err: {traj.max_waypoint_error:.2e} m | "
        f"Peak Vel: {peak_v:.2f} m/s | "
        f"Peak Acc: {peak_a:.2f} m/s^2 | "
        f"Refine Iters: {traj.refine_iterations} | "
        f"Collision-Free: {traj.collision_free}"
    )

    # Figure 2: Smooth x(t), y(t), z(t) trajectories with original path points
    traj_gen.plot_trajectory(traj, show=True)


if __name__ == "__main__":
    main()
