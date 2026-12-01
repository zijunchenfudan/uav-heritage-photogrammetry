# 面向文物三维采集的无人机目标感知与视点飞行控制

**Visual Perception and Viewpoint Flight Control for UAV Cultural-Heritage Capture**

作者：Zijun Chen

这是采集pipeline里“看见文物并飞到一组重叠视点”的那一层，不是完整的三维重建系统。SfM / MVS 留给 COLMAP 一类已有工具。下面的任务数字来自运动学仿真；YOLOv5 只提供数据格式、类别表和官方 `train.py` 的启动命令，本仓库没有训练，也没有检测 mAP。

## 摘要

紧凑文物的环绕采集可以事先规定方位角步长，使相邻照片的水平重叠率达到约 0.6，而不必在线求解下一最佳视点。本系统的感知接口输出边界框。有权重时由 YOLOv5 适配器填充；没有权重时，仿真用按类别色调涂好的椭圆和对应的色调检测器，把飞行控制从检测器权重里解耦出来。单目尺度来自各类别的迎面宽度先验，\(z = f_x W / w\)，再变回世界坐标。任务状态机是起飞、搜索、沿视点跟踪、悬停记录、返航、降落。指令被写成 Tello SDK 的四通道摇杆量，并在预测步会飞出围栏时把该方向速度清零。

默认相机水平视场下，12 个视点的相邻重叠率为 0.612，方位角覆盖率为 1。一次仿真中，首次定位误差 1.5 cm，12 个视点全部记录，返航后水平误差 0.17 m，仿真时间 19.6 s（196 步，步长 0.1 s）。低电量会在进入环绕之前返航。这些数依赖“物体正面宽度已知、仿真里没有遮挡”这两条假设。

## Abstract

The package plans an overlap-constrained cylindrical orbit around a compact artifact, localizes it from a bounding box plus a per-class width prior, and flies a Tello-style RC interface in simulation. With the default pinhole camera, 12 viewpoints share 0.612 of the horizontal field of view and cover every azimuth bin. One run localizes the artifact to 1.5 cm, logs all 12 captures, and returns to within 0.17 m of home. No YOLOv5 mAP is reported: the closed loop uses a chromatic stand-in so that control can be tested without weights.

## 1. 范围

文物三维采集通常包括检测、视点、飞控、然后才是特征匹配、增量式 SfM 和密集重建（Schönberger and Frahm, 2016；Furukawa and Ponce, 2010 那条密集匹配路线；Hartley and Zisserman, 2004）。本仓库停在飞控把相机放到一组已知重叠的位姿上，并写出这些位姿。它不运行光束法平差（Triggs et al., 2000）。

类别是为数据格式准备的六类，宽度是数量级先验，不是任何一件器物的实测：青铜器 0.28 m、瓷器 0.22 m、石像 0.55 m、壁画区域 0.90 m、建筑构件 0.70 m、石刻 0.60 m。字段在 `src/heritage_uav/taxonomy.py`。

## 2. 系统

```mermaid
stateDiagram-v2
    [*] --> Preflight
    Preflight --> Takeoff
    Takeoff --> Search
    Preflight --> RTL: 电量低于阈值
    Takeoff --> RTL: 电量低于阈值
    Search --> Orbit: 类别匹配且框宽足够
    Orbit --> Capture: 位置与偏航进入容差
    Capture --> Orbit: 仍有未访问视点
    Capture --> RTL: 视点用尽
    Search --> RTL: 电量低于阈值
    Orbit --> RTL: 电量低于阈值
    RTL --> Land
    Land --> [*]
```

| 模块 | 文件 | 作用 |
| --- | --- | --- |
| 几何 | `src/heritage_uav/geometry.py` | 投影、宽度先验反投影、机体系与世界系 |
| 数据 | `src/heritage_uav/dataset.py` | YOLO 标签、划分、合成集、`train.py` 命令 |
| 检测 | `src/heritage_uav/detector.py` | 色调检测器与 YOLOv5 适配器 |
| 视点 | `src/heritage_uav/planner.py` | 柱面环绕与重叠率 |
| 机体 | `src/heritage_uav/vehicle.py` | Tello 摇杆符号、围栏、运动学模型、SDK 薄封装 |
| 任务 | `src/heritage_uav/mission.py` | 上表中的状态机 |

方法细节在 [docs/method.md](docs/method.md)，文献在 [docs/references.bib](docs/references.bib)。

## 3. 实验协议

相机 \(f_x = f_y = 400\)，\(640 \times 480\)。水平视场 \(2\arctan(w / 2f_x)\)。12 个视点均匀分布在估计位置周围，半径 1.45 m，高出物体中心 0.75 m。相邻重叠率按 \(1 - (2\pi / n) / \mathrm{hfov}\) 计算，这里是 0.612。

物体是青铜器先验尺寸的椭圆，真值在 \((2.30, 0.10, 0.85)\,\mathrm{m}\)。起飞后第一帧可见。检测器是色调连通域，不是 YOLOv5。定位只用这一帧的框和宽度先验，之后视点不再在线重规划。制导是机体坐标下的比例控制，速度上限 1.1 m/s，偏航 1.2 rad/s。到达容差 0.18 m / 0.25 rad。围栏半径 8 m、高度 4 m。

成功的定义：12 次记录、方位角覆盖率 1、水平回到原点 0.30 m 以内、高度为 0、没有因电量中止。另有一条电量用例：电池 10%、阈值 20%，应在环绕前结束且记录数为 0。

YOLOv5 数据实验只检查标签往返、训练/验证划分，以及色调检测器对一只已知椭圆的 IoU。合成图像由 `scripts/build_dataset.py` 写到 `data/synthetic/`（该目录被 git 忽略）。训练命令假定本机已克隆 [ultralytics/yolov5](https://github.com/ultralytics/yolov5)，本仓库不下载权重。

## 4. 结果

| 量 | 值 |
| --- | --- |
| 视点数 / 实际记录 | 12 / 12 |
| 相邻水平重叠率 | 0.612 |
| 方位角覆盖率 | 1 |
| 首次定位误差 | 0.015 m |
| 返航水平误差 | 0.169 m |
| 仿真步数 | 196（19.6 s） |

绿点是计划视点，棕线是比例导引实际飞过的水平轨迹，不是预先画好的圆。轨迹在物体两侧向内弯，是因为前进和侧向速度定义在机头坐标系里，机头同时又在转向。

![环绕与返航](experiments/results/orbit.png)

定位误差只有 1.5 cm，是因为仿真椭圆的像素宽度几乎等于 \(f_x W / z\)，先验宽度又等于生成宽度。换一张真实照片、或物体侧过去，这个误差会变成先验误差，而不是检测噪声。

## 5. 复现

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
python3 scripts/evaluate.py
python3 scripts/build_dataset.py
```

`TelloSDK.connect()` 会导入 `djitellopy` 并调用 `connect`、`streamon`、`send_rc_control`。任务循环本身飞的是 `MockTello`：真机没有把 SDK 的机体状态接进视点跟踪，所以不要把 `scripts/evaluate.py` 对着飞机跑。

## 6. 局限

- 没有文物照片，没有训练好的 YOLOv5，报告里因此没有 mAP、召回或混淆矩阵。
- 宽度先验是作者给定的数量级，反投影在先验错 20% 时会错 20% 的距离。
- 渲染不处理自遮挡和背景纹理。环绕过程不再用检测修正估计，飞控误差会留在轨迹里。返航 0.17 m 就是这组比例增益和 0.18 m 到达容差的结果，不是 GPS 精度。
- 视点是固定重叠的柱面环，不是 Connolly (1985) 那种在线的下一最佳视点。重叠率公式把场景当成“一步方位角对应一份视场”，对深处背景并不严格。
- 重叠照片要变成模型，仍需外部的 COLMAP 或等价的 SfM。本仓库不产出网格。

## 参考文献

Redmon and Farhadi (2018)，Bochkovskiy, Wang, and Liao (2020)，Jocher et al. 的 YOLOv5 软件（2020，不是期刊论文），Schönberger and Frahm (2016)，Hartley and Zisserman (2004)，Triggs et al. (2000)，Connolly (1985)，Scott, Roth, and Rivest (2003)。条目见 [docs/references.bib](docs/references.bib)。
