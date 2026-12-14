# AD-Lazy-Theta*: 3D Path Planning & Closed-Form Minimum Snap Trajectory Generation

三维密集圆柱障碍环境下的空中移动机器人分层运动规划仿真实验代码（前端 **Altitude-Decoupled Lazy Theta\*** 路径规划 + 后端 **Normalized-Time Closed-Form Minimum Snap** $C^3$ 光滑轨迹生成）。

- **小组成员**：刘红健（12632053）、巫澄宇（12632091）
- **仓库地址**：https://github.com/zjuliuhj/AD-Lazy-Theta

## 项目结构

| 文件 | 说明 |
| :--- | :--- |
| `flight_environment.py` | 原始三维圆柱障碍仿真环境（未改动） |
| `path_planner.py` | 前端路径规划模块：主算法 `LazyThetaStarPlanner`（高度解耦目标引导 Lazy Theta\* + 解析连续碰撞检测 + 连续转角拉紧），以及对比基线 `AStarPlanner`、`RRTStarPlanner` |
| `trajectory_generator.py` | 后端轨迹规划模块：主算法 `MinimumSnapTrajectoryGenerator`（归一化时间闭式 7 阶 $C^3$ Minimum Snap + 均衡弧长细分 + 悬停斜坡时间分配 + 迭代安全中点细化 + 尺度不变均匀时间缩放），并支持 Minimum Jerk 与 Cubic Spline 对比 |
| `main.py` | 主入口程序，依次运行前端路径规划与后端轨迹规划，并直接展示 **2 张结果图**（三维路径图 + 三轴轨迹及路径点图） |
| `experiments.py` | 多密度（$N \in \{50, 100, 150\}$，各 20 组随机地图）蒙特卡洛评测与图表复现脚本 |
| `requirements.txt` | 仅依赖基础科学计算库（`numpy`、`scipy`、`matplotlib`） |

## 快速运行

```bash
git clone https://github.com/zjuliuhj/AD-Lazy-Theta.git
cd AD-Lazy-Theta
pip install -r requirements.txt
python3 main.py
```

运行 `python3 main.py` 后程序将依次弹出显示：
1. **图 1**：三维圆柱障碍物环境与无碰撞最短路径（`env.plot_cylinders(path)`）；
2. **图 2**：$x(t)$、$y(t)$、$z(t)$ 三轴光滑连续轨迹及前端离散路径点叠加图。

如需复现完整 60 组蒙特卡洛实验数据及对比图表：

```bash
python3 experiments.py
```

## 核心性能指标（60 组随机地图均值）

| 障碍数 $N$ | 3D A\*（耗时 / 长度） | 3D RRT\*（耗时 / 长度 / 成功率） | **AD-Lazy Theta\*（耗时 / 长度）** | **MinSnap（耗时 / 安全率 / 航点误差）** |
| :---: | :---: | :---: | :---: | :---: |
| 50 | 197.34 ms / 24.90 m | 55.72 ms / 24.07 m / 100% | **19.37 ms / 23.63 m** | **1.60 ms / 100% / $3.4\times 10^{-13}$ m** |
| 100 | 360.87 ms / 25.54 m | 59.99 ms / 25.57 m / 100% | **40.13 ms / 23.87 m** | **2.08 ms / 100% / $2.7\times 10^{-13}$ m** |
| 150 | 778.67 ms / 26.00 m | 57.24 ms / 27.33 m / 85% | **61.83 ms / 24.28 m** | **2.77 ms / 100% / $2.4\times 10^{-13}$ m** |
