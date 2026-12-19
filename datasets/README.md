# datasets/head_rgbd

第 23 课（下）头部相机 RGB-D 采集结果（不进 git，可由脚本重建）。

```text
datasets/head_rgbd/
├── station_a/            工位 A（餐桌，机器人 (-2.20, 1.20) yaw=π）
│   ├── rgb_000.png       640x480 8 位 RGB
│   ├── depth_000.npy     640x480 float32 深度（米）
│   ├── rgb_001.png ...   （共 3 帧）
│   └── meta.json         内参 + 外参 + 场景真值 + 每帧时间戳
└── station_b/            工位 B（厨房台面，机器人 (3.25, -1.35) yaw=0）
```

## meta.json 字段

| 字段 | 内容 |
|---|---|
| `camera_info` | width/height、K（fx,fy,cx,cy）、D、distortion_model |
| `extrinsics_optical_to_base_link` | 4x4 矩阵，optical frame（z 前 / x 右 / y 下）→ base_link |
| `known_objects_base_link` | 场景真值：物体中心在 base_link 下的三维坐标（米） |
| `frames` | 每帧的序号、ROS 时间戳、对应文件名 |

## 重新采集

```bash
# 工位 A
ros2 launch bimanual_description gazebo.launch.py          # 默认就是工位 A
python3 tools/collect_head_rgbd.py --station a --frames 3

# 工位 B
ros2 launch bimanual_description gazebo.launch.py spawn_x:=3.25 spawn_y:=-1.35 spawn_yaw:=0.0
python3 tools/collect_head_rgbd.py --station b --frames 3
```

采集前可以先跑自检：

```bash
python3 tools/head_camera_check.py --station a   # 或 b
```