#!/usr/bin/env python3
"""第 22 课整机最小闭环验收脚本。

依次检查：
  1. 六个控制器是否全部 active；
  2. odom -> base_footprint -> base_link 的 TF 是否连通；
  3. 头部 RGB-D 相机与激光雷达是否在发布数据；
  4. 左右臂能否执行一条收拢（stow）轨迹并到位；
  5. 左右夹爪能否张开、闭合；
  6. 发布 /cmd_vel 后 /odom 与 TF 是否真的动了。
"""

import time

import rclpy
import tf2_ros
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from controller_manager_msgs.srv import ListControllers
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState, LaserScan
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

LEFT_ARM_JOINTS = [
    "left_shoulder_pan_joint",
    "left_shoulder_lift_joint",
    "left_elbow_joint",
    "left_wrist_1_joint",
    "left_wrist_2_joint",
    "left_wrist_3_joint",
]
RIGHT_ARM_JOINTS = [
    "right_shoulder_pan_joint",
    "right_shoulder_lift_joint",
    "right_elbow_joint",
    "right_wrist_1_joint",
    "right_wrist_2_joint",
    "right_wrist_3_joint",
]

# 收拢姿态（STOW）：两臂折叠在腹前，不遮挡头部相机、也不向前伸出。
# TCP 位于 (-0.12, +-0.46, 0.38) m（base_link），夹爪朝正下方，
# 全部连杆与夹爪都在躯干/底盘外面，且左右两臂之间没有任何重叠。
LEFT_STOW = [-0.17, 0.10, -2.57, 2.52, 1.38, 0.86]
RIGHT_STOW = [-2.972, 3.042, 2.57, 0.622, -1.38, -0.594]

LEFT_GRIPPER_JOINTS = [
    "left_gripper_left_finger_joint",
    "left_gripper_right_finger_joint",
]
RIGHT_GRIPPER_JOINTS = [
    "right_gripper_left_finger_joint",
    "right_gripper_right_finger_joint",
]

EXPECTED_CONTROLLERS = [
    "joint_state_broadcaster",
    "diff_drive_controller",
    "left_arm_controller",
    "right_arm_controller",
    "left_gripper_controller",
    "right_gripper_controller",
]


class SmokeTest(Node):
    def __init__(self):
        super().__init__("bimanual_smoke_test")
        self.joint_positions = {}
        self.odom = None
        self.msg_counts = {"scan": 0, "image": 0, "depth": 0, "info": 0}

        self.create_subscription(
            JointState, "/joint_states", self.on_joint_state, 10
        )
        self.create_subscription(Odometry, "/odom", self.on_odom, 10)
        self.create_subscription(
            LaserScan, "/scan", self.on_scan, qos_profile_sensor_data
        )
        self.create_subscription(
            Image, "/head_camera/image", self.on_image,
            qos_profile_sensor_data
        )
        self.create_subscription(
            Image, "/head_camera/depth_image", self.on_depth,
            qos_profile_sensor_data
        )
        self.create_subscription(
            CameraInfo, "/head_camera/camera_info", self.on_info,
            qos_profile_sensor_data
        )

        self._tf_buffer = tf2_ros.Buffer()
        self._tf_listener = tf2_ros.TransformListener(
            self._tf_buffer, self
        )

        self.cmd_vel_publisher = self.create_publisher(Twist, "/cmd_vel", 10)

        self.arm_clients = {
            "left": ActionClient(
                self,
                FollowJointTrajectory,
                "/left_arm_controller/follow_joint_trajectory",
            ),
            "right": ActionClient(
                self,
                FollowJointTrajectory,
                "/right_arm_controller/follow_joint_trajectory",
            ),
        }
        self.gripper_clients = {
            "left": ActionClient(
                self,
                FollowJointTrajectory,
                "/left_gripper_controller/follow_joint_trajectory",
            ),
            "right": ActionClient(
                self,
                FollowJointTrajectory,
                "/right_gripper_controller/follow_joint_trajectory",
            ),
        }
        self.controller_client = self.create_client(
            ListControllers, "/controller_manager/list_controllers"
        )

    # ---- 回调 ----
    def on_joint_state(self, message):
        self.joint_positions = dict(zip(message.name, message.position))

    def on_odom(self, message):
        self.odom = message

    def on_scan(self, message):
        self.msg_counts["scan"] += 1

    def on_image(self, message):
        self.msg_counts["image"] += 1

    def on_depth(self, message):
        self.msg_counts["depth"] += 1

    def on_info(self, message):
        self.msg_counts["info"] += 1

    # ---- 工具函数 ----
    def spin_for(self, seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_until(self, predicate, timeout, description):
        deadline = time.time() + timeout
        while time.time() < deadline:
            rclpy.spin_once(self, timeout_sec=0.05)
            if predicate():
                return True
        self.get_logger().error(f"timeout while waiting: {description}")
        return False

    def send_trajectory(self, client, joints, positions, duration_sec):
        point = JointTrajectoryPoint()
        point.positions = list(positions)
        point.time_from_start = Duration(
            sec=int(duration_sec), nanosec=0
        )
        trajectory = JointTrajectory()
        trajectory.joint_names = list(joints)
        trajectory.points = [point]
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = trajectory

        accept_future = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, accept_future, timeout_sec=10.0)
        handle = accept_future.result()
        if handle is None or not handle.accepted:
            return GoalStatus.STATUS_UNKNOWN

        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(
            self, result_future, timeout_sec=duration_sec + 20.0
        )
        result = result_future.result()
        if result is None:
            return GoalStatus.STATUS_UNKNOWN
        return result.status

    def wait_controllers(self, timeout=90.0):
        if not self.controller_client.wait_for_service(timeout_sec=10.0):
            return None
        deadline = time.time() + timeout
        while time.time() < deadline:
            request = ListControllers.Request()
            future = self.controller_client.call_async(request)
            rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)
            response = future.result()
            if response is not None:
                states = {
                    controller.name: controller.state
                    for controller in response.controller
                }
                if all(
                    states.get(name) == "active"
                    for name in EXPECTED_CONTROLLERS
                ):
                    return states
            self.spin_for(2.0)
        return None


def report(name, ok, detail=""):
    tag = "PASS" if ok else "FAIL"
    print(f"[{tag}] {name}: {detail}", flush=True)
    return ok


def main():
    rclpy.init()
    node = SmokeTest()
    results = []

    try:
        # 1. 控制器
        states = node.wait_controllers()
        if states is None:
            results.append(report("controllers", False, "not all active"))
        else:
            detail = ", ".join(
                f"{name}={states[name]}" for name in EXPECTED_CONTROLLERS
            )
            results.append(report("controllers", True, detail))

        # 2. TF 链
        node.spin_for(1.0)
        try:
            transform = node._tf_buffer.lookup_transform(
                "odom", "base_link", rclpy.time.Time()
            )
            ok = transform is not None
            detail = f"base_link in odom: x={transform.transform.translation.x:.3f}"
        except Exception as error:  # noqa: BLE001
            ok = False
            detail = repr(error)
        results.append(report("tf_odom_to_base_link", ok, detail))

        # 3. 传感器
        got_sensors = node.wait_until(
            lambda: all(count > 0 for count in node.msg_counts.values()),
            timeout=30.0,
            description="sensor messages",
        )
        results.append(
            report("sensors", got_sensors, str(node.msg_counts))
        )

        # 4. 左右臂 stow（收拢）轨迹
        for side, joints, home in (
            ("left", LEFT_ARM_JOINTS, LEFT_STOW),
            ("right", RIGHT_ARM_JOINTS, RIGHT_STOW),
        ):
            client = node.arm_clients[side]
            if not client.wait_for_server(timeout_sec=30.0):
                results.append(
                    report(f"{side}_arm_stow", False, "action unavailable")
                )
                continue
            status = node.send_trajectory(client, joints, home, 4.0)
            node.spin_for(0.5)
            max_error = max(
                abs(node.joint_positions.get(name, 99.0) - target)
                for name, target in zip(joints, home)
            )
            ok = status == GoalStatus.STATUS_SUCCEEDED and max_error < 0.05
            results.append(
                report(
                    f"{side}_arm_stow",
                    ok,
                    f"status={status}, max_error={max_error:.4f} rad",
                )
            )

        # 5. 夹爪开合
        for side, joints in (
            ("left", LEFT_GRIPPER_JOINTS),
            ("right", RIGHT_GRIPPER_JOINTS),
        ):
            client = node.gripper_clients[side]
            if not client.wait_for_server(timeout_sec=30.0):
                results.append(
                    report(f"{side}_gripper", False, "action unavailable")
                )
                continue
            open_status = node.send_trajectory(client, joints, [0.03, 0.03], 2.0)
            node.spin_for(0.5)
            open_error = max(
                abs(node.joint_positions.get(name, 99.0) - 0.03)
                for name in joints
            )
            close_status = node.send_trajectory(
                client, joints, [0.002, 0.002], 2.0
            )
            node.spin_for(0.5)
            close_error = max(
                abs(node.joint_positions.get(name, 99.0) - 0.002)
                for name in joints
            )
            ok = (
                open_status == GoalStatus.STATUS_SUCCEEDED
                and close_status == GoalStatus.STATUS_SUCCEEDED
                and open_error < 0.005
                and close_error < 0.005
            )
            results.append(
                report(
                    f"{side}_gripper",
                    ok,
                    f"open_err={open_error:.4f}, close_err={close_error:.4f}",
                )
            )

        # 6. 底盘运动
        node.spin_for(0.5)
        before = node.odom.pose.pose.position if node.odom else None
        command = Twist()
        # 向后倒 0.4 m：默认出生点在餐桌工位，朝前会撞桌子
        command.linear.x = -0.2
        for _ in range(40):
            node.cmd_vel_publisher.publish(command)
            node.spin_for(0.05)
        node.cmd_vel_publisher.publish(Twist())
        node.spin_for(1.0)
        after = node.odom.pose.pose.position if node.odom else None
        if before is None or after is None:
            results.append(report("diff_drive", False, "no /odom"))
        else:
            delta = ((after.x - before.x) ** 2 + (after.y - before.y) ** 2) ** 0.5
            results.append(
                report(
                    "diff_drive",
                    delta > 0.15,
                    f"odom moved {delta:.3f} m in 2 s",
                )
            )

        # 7. 移动后再次检查 TF
        node.spin_for(0.5)
        try:
            transform = node._tf_buffer.lookup_transform(
                "odom", "base_link", rclpy.time.Time()
            )
            ok = abs(transform.transform.translation.x) > 0.1
            detail = f"base_link x={transform.transform.translation.x:.3f}"
        except Exception as error:  # noqa: BLE001
            ok = False
            detail = repr(error)
        results.append(report("tf_after_drive", ok, detail))

        print("SMOKE_TEST:", "PASSED" if all(results) else "FAILED", flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()