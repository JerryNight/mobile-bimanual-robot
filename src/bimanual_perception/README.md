# bimanual_perception

头部相机 RGB-D 感知：**YOLO-seg（ONNX Runtime）实例分割 + 深度/TF 三维定位**。

参照旧项目 `mobile_manipulation_ws/mobile_arm_perception`（YOLO-seg ONNX + 掩码+深度定位）
重写，换成这台机器人的头部相机和会移动的底盘。

## 节点 `yolo_seg_detector`

| 项 | 内容 |
|---|---|
| 订阅 | `/head_camera/image`、`/head_camera/depth_image`、`/head_camera/camera_info` |
| 发布 | `/detections`（`vision_msgs/Detection3DArray`，frame=`base_link`）、`/bimanual_perception/overlay`（bgr8）、`/bimanual_perception/metrics`（`Float64MultiArray`） |
| 模型 | `yolo11n-seg` 导出的 ONNX，4 类：`red_cube` / `blue_cube` / `green_cylinder` / `can` |

## 三维定位怎么做

```
掩码像素 (u, v) + depth(u, v)
  → 相机内参 (fx, fy, cx, cy) 反投影到光学系
  → TF: base_link ← head_camera_optical_frame（按图像时间戳查）
  → 点云 5% ~ 95% 分位的 3D 包围盒 → 中心 + 尺寸
  → Detection3D（results[0].hypothesis.class_id/score，bbox.center = 3D 中心）
```

- **不用"按类别固定高度"的假设**（旧节点用 `class_heights` 把可见顶面往上抬半个高度）：
  头部相机是斜俯视，能看到顶面 + 前面，直接取点云包围盒中心，实测和真值差 ~1 mm；
- **TF 用图像时间戳查**，所以机器人一边走一边看也能算对（查不到才退回最新 TF）；
- 深度/内参和图像有 `sync_slop` 时间检查，不同步的帧直接丢（移动时别用错帧）。

## 用法

```bash
# 模型：datasets/head_rgbd_seg_v0.1/train/yolo11n_seg/best.onnx
ros2 launch bimanual_perception yolo_seg_detector.launch.py
ros2 launch bimanual_perception yolo_seg_detector.launch.py model_path:=/path/to/best.onnx overlay:=false
```

## 数据集 / 训练（tools/）

| 脚本 | 作用 |
|---|---|
| `tools/sim_dataset_generator.py` | 在 `home_scene` 里自动采 320 条：随机机器人位姿（两个工位 + 移动途中）× 随机物体摆放 → RGB-D + 实例掩码 |
| `tools/export_yolo_seg.py` | 把源数据集导成 Ultralytics YOLO-seg 格式（掩码→多边形，归一化） |
| 训练 | `yolo segment train model=yolo11n-seg.pt data=.../dataset.yaml epochs=10 imgsz=480`（CPU） |

数据集（`datasets/head_rgbd_seg_v0.1/`，不进 git）：320 samples / 876 个实例，
train 256 / val 32 / test 32；相机都是头部相机，视角随机器人位姿变化（含 26 条"移动途中"的负样本）。