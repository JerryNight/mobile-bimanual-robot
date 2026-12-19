#!/usr/bin/env python3
"""第 26 课：双臂协同端托盘 —— MoveIt 规划 + 笛卡尔同步。

工位 B（厨房台面）：托盘 tray_kitchen 放在台面上（台面高 0.74 m），
左右两侧各有一个竖直把手（base_link 下 y = ±0.13，z 0.54~0.64）。
左臂抓 +y 把手，右臂抓 -y 把手：

  IK         MoveIt /compute_ik 求两条手臂在把手上方的关节角
  OPEN       两个夹爪张开
  PRE        OMPL 分别把两条手臂规划到把手上方（PlanningScene 里有台面/托盘/把手，
             所以不会再像初版那样"手臂扫到托盘把机器人带转"）
  GRASP      笛卡尔直线下降 12 cm      —— 双臂**同时**执行（同步轨迹）
  CLOSE      两个夹爪同时闭合
  LIFT       笛卡尔直线抬起 10 cm      —— 双臂同步
  HOLD       停 2 s
  DOWN       笛卡尔直线放回台面        —— 双臂同步
  OPEN       两个夹爪同时张开
  RETREAT    笛卡尔直线抬起 12 cm（同步） -> OMPL 回 STOW

为什么叫"笛卡尔同步"
--------------------
* 两条手臂是两个独立控制器（/left_arm_controller、/right_arm_controller），
  不可能让一个控制器同时管 12 个关节；
* 但两条 JointTrajectory 可以人为对齐：
    - 每只手各自算一条**笛卡尔直线**（同样的 max_step）-> 点数相同、路径等距
    - 重采样到**同一个时间栅格**（余弦速度曲线，time_from_start 完全一致）
    - 两条轨迹**同时下发**
  这样任意时刻两只手的进度一样，托盘两个把手被同步抬起，不会别着劲。

用法（工位 B 启动仿真，station:=b 会把机器人放到厨房台面前）
------------------------------------------------------------
  ros2 launch bimanual_moveit_config moveit_gazebo.launch.py station:=b
  python3 tools/tray_demo.py
  python3 tools/tray_demo.py --dry-run     # 只做 IK
  python3 tools/tray_demo.py --trace       # 打印机器人/托盘位姿 + 录实际关节状态查碰撞

注意：抓取点是**场景真值**（托盘在 base_link 下 (0.72, ±0.13, 0.59)），
这个脚本**没有用相机看托盘**。托盘一旦被蹭偏几厘米，抓取就会落空——
脚本会在 STEP HOLD 打印 `tray z: a -> b`，抬不起来会直接提示。
"""

import argparse
import os
import subprocess
import sys

import numpy as np
import rclpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moveit_client import (MoveItTask, SIDES, sync_trajectories,  # noqa: E402
                           top_down_quat, traj_duration)

STOW = {
    'left': [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86],
    'right': [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594],
}

# 求 IK 的种子（前伸的中转姿态）。从收拢姿态直接解，目标太远，KDL 会随机重启、
# 分支不可控；从这两个种子出发，两条手臂每次都收敛到同一个自然的解
# （和旧版数值 IK 的结果一致）。
SEED = {
    'left': [-2.265, 0.739, -1.475, 0.736, -0.694, -0.285],
    'right': [-0.876, 2.101, 1.154, -0.113, -0.694, 0.188],
}

# 目标点（TCP，base_link）：x, |y|（左臂 +y，右臂 -y）, z
WAYPOINTS = {
    'pre': (0.72, 0.13, 0.71),     # 把手上方 12 cm
    'grasp': (0.72, 0.13, 0.59),   # 把手中心（把手 z 0.54~0.64）
    'lift': (0.72, 0.13, 0.69),    # 抬起 10 cm
}

GRIP_OPEN = 0.030
GRIP_CLOSE_HANDLE = -0.003       # 把手直径 24 mm：gap=0.028+2q -> q=-0.002 接触，再压 1 mm

# PlanningScene 里托盘的真实几何（和 load_scene.py 一致）
TRAY_OBJECTS = [
    ('tray_plate', (0.72, 0.0, 0.53), (0.24, 0.36, 0.02)),
    ('tray_handle_py', (0.72, 0.13, 0.59), (0.024, 0.024, 0.10)),
    ('tray_handle_ny', (0.72, -0.13, 0.59), (0.024, 0.024, 0.10)),
]
# 规划 OMPL 时换成这个大一圈的"安全壳"：RRT 的路径是随机的，没有安全距离的概念，
# 实跑时会贴着托盘边缘擦过去（验证器说没碰，Gazebo 里却把它蹭走了）。
# 抓取段（笛卡尔）之前必须换回真实几何，否则手指塞不进把手两侧。
ENVELOPE = ('tray_safety_envelope', (0.72, 0.0, 0.59), (0.30, 0.44, 0.14))


def inflate_tray(node):
    node.add_world_box(ENVELOPE[0], ENVELOPE[1], ENVELOPE[2])
    for obj_id, _center, _size in TRAY_OBJECTS:
        node.remove_world_box(obj_id)


def restore_tray(node):
    node.remove_world_box(ENVELOPE[0])
    for obj_id, center, size in TRAY_OBJECTS:
        node.add_world_box(obj_id, center, size)


def robot_pose_str(model='bimanual_robot'):
    try:
        out = subprocess.run(['gz', 'model', '-m', model, '-p'],
                             capture_output=True, text=True, timeout=10)
        lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        return ' | '.join(lines[-2:]) if len(lines) >= 2 else 'n/a'
    except Exception:
        return 'n/a'


def tray_xyz():
    """读 Gazebo 里托盘的实际位置（需要 GZ_PARTITION 环境变量）。"""
    try:
        out = subprocess.run(['gz', 'model', '-m', 'tray_kitchen', '-p'],
                             capture_output=True, text=True, timeout=15)
        lines = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        return [float(v) for v in lines[-2].strip('[]').split()]
    except Exception:
        return None


def target(side, key):
    x, y, z = WAYPOINTS[key]
    return np.array([x, y if side == 'left' else -y, z])


def cartesian_sync(node, targets, max_step=0.01, avoid_collisions=True):
    """两条手臂各算一条笛卡尔直线 -> 对齐到同一时间栅格 -> 同时执行。"""
    trajs = {}
    for side, (pos, quat) in targets.items():
        traj, frac, code = node.plan_cartesian(side, [(pos, quat)],
                                               max_step=max_step,
                                               avoid_collisions=avoid_collisions)
        print('  %-5s fraction=%.2f code=%d points=%d'
              % (side, frac, code, len(traj.points)))
        if frac < 0.99:
            print('  ! %s 笛卡尔路径不完整，停止' % side)
            return False
        trajs[side] = traj
    synced, total = sync_trajectories(trajs)
    print('  synced: %d points each, %.2f s'
          % (len(synced['left'].points), total))
    return node.exec_sync(synced)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()

    rclpy.init()
    node = MoveItTask('tray_demo')
    try:
        node.wait_ready(timeout=90.0)

        def trace(label):
            if args.trace:
                print('  %-8s robot: %s | tray: %s'
                      % (label, robot_pose_str('bimanual_robot'),
                         robot_pose_str('tray_kitchen')))

        # ---------- IK ----------
        print('STEP IK (MoveIt /compute_ik)')
        quat = top_down_quat(0.0)      # z 轴朝下，夹爪指面朝 x
        q_pre = {}
        for side in SIDES:
            q = node.ik_tcp(side, target(side, 'pre'), quat, seed=SEED[side],
                            fingers=GRIP_OPEN)
            if q is None:
                raise SystemExit('MoveIt IK failed: %s pre' % side)
            valid, contacts = node.state_valid(side, q, fingers=GRIP_OPEN)
            q_pre[side] = q
            print('  %-5s pre valid=%s q=%s' % (side, valid, np.round(q, 3)))
            if not valid:
                print('     碰撞:', contacts[:4])

        if args.dry_run:
            print('TRAY_DEMO: DRY_RUN_OK')
            return

        print('STEP OPEN')
        node.grip_both(GRIP_OPEN, 1.0)

        print('STEP PRE (OMPL, one arm at a time)')
        inflate_tray(node)          # 规划期间托盘换成安全壳
        for side in SIDES:
            traj = node.plan_joint_goal(side, q_pre[side])
            if traj is None:
                raise SystemExit('OMPL planning failed: %s pre' % side)
            print('  %-5s planned %d points, %.1f s'
                  % (side, len(traj.points), traj_duration(traj)))
            node.exec_arm(side, traj, watch=args.trace)
            trace(side)
        restore_tray(node)          # 抓取之前换回真实几何

        start = tray_xyz()

        print('STEP GRASP (Cartesian sync)')
        if not cartesian_sync(node, {s: (target(s, 'grasp'), quat) for s in SIDES}):
            raise SystemExit('grasp failed')
        trace('grasp')

        print('STEP CLOSE')
        node.grip_both(GRIP_CLOSE_HANDLE, 1.5)

        # 夹爪已经压住把手（指尖比把手宽 1 mm），这一段的碰撞检查只会误报，
        # 所以夹住物体之后的运动中把 avoid_collisions 关掉。
        print('STEP LIFT (Cartesian sync)')
        if not cartesian_sync(node, {s: (target(s, 'lift'), quat) for s in SIDES},
                              avoid_collisions=False):
            raise SystemExit('lift failed')
        trace('lift')

        print('STEP HOLD (2 s)')
        node.spin_for(2.0)
        trace('hold')
        lifted = tray_xyz()
        if start is not None and lifted is not None:
            print('  tray z: %.3f -> %.3f  (%+.3f m)'
                  % (start[2], lifted[2], lifted[2] - start[2]))
            if lifted[2] - start[2] < 0.05:
                print('  ! 托盘没有被抬起来（夹爪没夹住/托盘位置和场景不一致）')

        print('STEP DOWN (Cartesian sync)')
        if not cartesian_sync(node, {s: (target(s, 'grasp'), quat) for s in SIDES},
                              avoid_collisions=False):
            raise SystemExit('down failed')

        print('STEP OPEN (release)')
        node.grip_both(GRIP_OPEN, 1.0)
        trace('release')

        print('STEP RETREAT (Cartesian sync)')
        cartesian_sync(node, {s: (target(s, 'pre'), quat) for s in SIDES})
        trace('retreat')

        print('STEP RETREAT (OMPL -> STOW)')
        inflate_tray(node)
        for side in SIDES:
            traj = node.plan_joint_goal(side, STOW[side])
            if traj is not None:
                print('  %-5s planned %d points, %.1f s'
                      % (side, len(traj.points), traj_duration(traj)))
                node.exec_arm(side, traj, watch=args.trace)
            trace(side + ' stow')
        restore_tray(node)

        print('TRAY_DEMO: DONE')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()