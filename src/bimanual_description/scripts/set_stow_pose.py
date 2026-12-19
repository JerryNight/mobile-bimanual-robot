#!/usr/bin/env python3
"""
Move both arms into the tucked STOW pose right after startup.

两条手臂同时下发目标：如果先动一条再动另一条，重心会短暂偏到一侧，
在轮距 0.60 m 的小车上会把机器人掀翻；同时运动时左右反力矩相互抵消。
"""

import time

from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

STOW_JOINTS = {
    'left': [
        'left_shoulder_pan_joint',
        'left_shoulder_lift_joint',
        'left_elbow_joint',
        'left_wrist_1_joint',
        'left_wrist_2_joint',
        'left_wrist_3_joint',
    ],
    'right': [
        'right_shoulder_pan_joint',
        'right_shoulder_lift_joint',
        'right_elbow_joint',
        'right_wrist_1_joint',
        'right_wrist_2_joint',
        'right_wrist_3_joint',
    ],
}

# 收拢姿态：两臂折叠在身侧，左右严格镜像，与躯干/底盘/对侧臂都不碰撞。
STOW_POSITIONS = {
    'left': [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86],
    'right': [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594],
}

STOW_DURATION_SEC = 6.0


class StowPoseNode(Node):
    def __init__(self):
        super().__init__('set_stow_pose')
        self._arm_clients = {
            side: ActionClient(
                self,
                FollowJointTrajectory,
                f'/{side}_arm_controller/follow_joint_trajectory',
            )
            for side in ('left', 'right')
        }


def build_goal(side, duration_sec):
    point = JointTrajectoryPoint()
    point.positions = list(STOW_POSITIONS[side])
    point.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
    trajectory = JointTrajectory()
    trajectory.joint_names = STOW_JOINTS[side]
    trajectory.points = [point]
    goal = FollowJointTrajectory.Goal()
    goal.trajectory = trajectory
    return goal


def main():
    rclpy.init()
    node = StowPoseNode()
    try:
        for side, client in node._arm_clients.items():
            if not client.wait_for_server(timeout_sec=60.0):
                node.get_logger().error(f'{side} arm action server missing')

        # 同时把两条手臂的目标发出去
        accepts = []
        for side, client in node._arm_clients.items():
            accepts.append((side, client.send_goal_async(
                build_goal(side, STOW_DURATION_SEC))))

        handles = []
        for side, future in accepts:
            rclpy.spin_until_future_complete(node, future, timeout_sec=20.0)
            handle = future.result()
            if handle is None or not handle.accepted:
                node.get_logger().error(f'{side} stow goal rejected')
                continue
            handles.append((side, handle))

        results = [(side, handle.get_result_async()) for side, handle in handles]
        for side, future in results:
            rclpy.spin_until_future_complete(node, future, timeout_sec=30.0)
            node.get_logger().info(f'{side} arm moved to stow pose')
        time.sleep(0.2)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
