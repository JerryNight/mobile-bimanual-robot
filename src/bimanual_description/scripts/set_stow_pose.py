#!/usr/bin/env python3
"""Move both arms into the tucked STOW pose right after startup."""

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

# 收拢姿态：两臂折叠在腹前，左右严格镜像，不遮挡头部相机也不碰躯干。
STOW_POSITIONS = {
    'left': [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86],
    'right': [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594],
}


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

    def send(self, side, positions, duration_sec):
        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(sec=int(duration_sec), nanosec=0)
        trajectory = JointTrajectory()
        trajectory.joint_names = STOW_JOINTS[side]
        trajectory.points = [point]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory

        accept = self._arm_clients[side].send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accept, timeout_sec=10.0)
        handle = accept.result()
        if handle is None or not handle.accepted:
            self.get_logger().error(f'{side} stow goal rejected')
            return False
        result = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result, timeout_sec=duration_sec + 20.0
        )
        self.get_logger().info(f'{side} arm moved to stow pose')
        return True


def main():
    rclpy.init()
    node = StowPoseNode()
    try:
        for side, client in node._arm_clients.items():
            if not client.wait_for_server(timeout_sec=60.0):
                node.get_logger().error(f'{side} arm action server missing')
                continue
            node.send(side, STOW_POSITIONS[side], 3.0)
            time.sleep(0.5)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
