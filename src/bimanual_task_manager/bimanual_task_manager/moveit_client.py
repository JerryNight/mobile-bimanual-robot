#!/usr/bin/env python3
"""第 25 课：MoveIt 任务层客户端（IK / 规划 / 执行 / 双笛卡尔同步）。

任务脚本（grasp_demo / tray_demo）不再自己算数值 IK，而是把"怎么动"交给 move_group：

    /compute_ik              moveit_msgs/srv/GetPositionIK       KDL 逆解（可查碰撞）
    /plan_kinematic_path     moveit_msgs/srv/GetMotionPlan       OMPL 自由空间规划（避障）
    /compute_cartesian_path  moveit_msgs/srv/GetCartesianPath   笛卡尔直线段规划
    /<side>_arm_controller/follow_joint_trajectory               执行（FollowJointTrajectory）

分工：
    MoveIt  -> 决定关节怎么走（IK、避障、时间参数化）
    JTC     -> 跟踪关节轨迹（ros2_control 里的 joint_trajectory_controller）
    本模块  -> 把两者接起来

坐标约定
--------
* MoveIt 的 left_arm / right_arm 组：base_link -> left_tool0 / right_tool0；
* 视觉抓取用的是夹爪 TCP（left_gripper_tcp），它在 tool0 的 +z 方向 0.155 m 处
  （tool0 -> gripper base_link 0.080 + gripper base_link -> tcp 0.075）；
* 本模块对外一律用 **TCP** 描述目标（位置 + 姿态），内部折算成 tool0 再发给 MoveIt；
* 四元数顺序 (x, y, z, w)，z 轴 = 抓取接近方向（朝下抓取时 z = (0, 0, -1)）。
"""

import math
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from geometry_msgs.msg import Pose, PoseStamped
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject,
                            Constraints, JointConstraint, RobotState)
from moveit_msgs.srv import (GetCartesianPath, GetMotionPlan,
                             GetPositionIK, GetStateValidity)
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

SIDES = ('left', 'right')

ARM_JOINTS = {
    side: [
        f'{side}_shoulder_pan_joint',
        f'{side}_shoulder_lift_joint',
        f'{side}_elbow_joint',
        f'{side}_wrist_1_joint',
        f'{side}_wrist_2_joint',
        f'{side}_wrist_3_joint',
    ]
    for side in SIDES
}
GRIPPER_JOINTS = {
    side: [
        f'{side}_gripper_left_finger_joint',
        f'{side}_gripper_right_finger_joint',
    ]
    for side in SIDES
}
TOOL_LINK = {side: f'{side}_tool0' for side in SIDES}
# 附着物体时允许"碰到"的 link（夹爪两侧的手指）
GRIPPER_TOUCH_LINKS = {
    side: [
        f'{side}_tool0',
        f'{side}_gripper_base_link',
        f'{side}_gripper_left_finger_link',
        f'{side}_gripper_right_finger_link',
        f'{side}_gripper_tcp',
    ]
    for side in SIDES
}

# tool0 -> gripper_tcp 的距离（沿 tool0 的 +z 方向）
TCP_OFFSET = 0.155
# z 轴朝下的标准抓取姿态（绕 y 轴转 180 度）：(x, y, z, w)
TOP_DOWN = (0.0, 1.0, 0.0, 0.0)
# MoveItErrorCodes.SUCCESS
ERR_SUCCESS = 1


# --------------------------------------------------------------------------
# 四元数 / 位姿小工具
# --------------------------------------------------------------------------
def rot_from_quat(quat):
    x, y, z, w = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_rot(rot):
    m = rot
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return (x, y, z, w)


def top_down_quat(yaw=0.0):
    """z 轴朝下的抓取姿态；yaw 是绕世界 z 轴的转角（弧度）。"""
    c, s = math.cos(yaw), math.sin(yaw)
    rot_z = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    rot_y_pi = np.diag([-1.0, 1.0, -1.0])
    return quat_from_rot(rot_z @ rot_y_pi)


def make_pose(pos, quat):
    pose = Pose()
    pose.position.x = float(pos[0])
    pose.position.y = float(pos[1])
    pose.position.z = float(pos[2])
    pose.orientation.x = float(quat[0])
    pose.orientation.y = float(quat[1])
    pose.orientation.z = float(quat[2])
    pose.orientation.w = float(quat[3])
    return pose


def tcp_to_tool0(pos, quat):
    """TCP 目标 -> tool0 目标：沿 z 轴回退 0.155 m，姿态不变。"""
    rot = rot_from_quat(quat)
    return np.asarray(pos, dtype=float) - TCP_OFFSET * rot[:, 2], quat


# --------------------------------------------------------------------------
# 轨迹时间 / 同步工具
# --------------------------------------------------------------------------
def traj_duration(jt):
    """JointTrajectory 的总时长（秒）。"""
    if not jt.points:
        return 0.0
    t = jt.points[-1].time_from_start
    return t.sec + t.nanosec * 1e-9


def resample_positions(jt, count):
    """把轨迹按归一化进度 u in [0, 1] 线性重采样成 count 个关节位置。"""
    n = len(jt.points)
    if n <= 1:
        return [list(jt.points[0].positions)] * count
    out = []
    for k in range(count):
        u = k / (count - 1) if count > 1 else 0.0
        x = u * (n - 1)
        i0 = int(math.floor(x))
        i1 = min(i0 + 1, n - 1)
        f = x - i0
        a = jt.points[i0].positions
        b = jt.points[i1].positions
        out.append([a[j] * (1.0 - f) + b[j] * f for j in range(len(a))])
    return out


def sync_trajectories(jt_map, v_max=0.35, min_time=1.5, max_time=10.0):
    """把几条关节轨迹重采样到同一时间栅格（余弦速度曲线）。

    点数相同 + time_from_start 相同 + 平滑的起停 -> 双臂按完全一致的进度
    走完各自的笛卡尔直线，这就是"笛卡尔同步"。
    返回 (新轨迹字典, 总时长秒)。
    """
    count = max(len(jt.points) for jt in jt_map.values())
    worst = 0.0
    for jt in jt_map.values():
        for axis in range(len(jt.joint_names)):
            d = abs(jt.points[-1].positions[axis] - jt.points[0].positions[axis])
            worst = max(worst, d)
    # 余弦曲线的峰值速度 = (pi/2) * 平均速度
    total = max(min_time, (math.pi / 2.0) * worst / v_max)
    total = min(total, max_time)

    synced = {}
    for key, jt in jt_map.items():
        out = JointTrajectory()
        out.joint_names = list(jt.joint_names)
        for k, positions in enumerate(resample_positions(jt, count)):
            point = JointTrajectoryPoint()
            point.positions = [float(v) for v in positions]
            s = 0.5 * (1.0 - math.cos(math.pi * k / (count - 1))) if count > 1 else 1.0
            t = total * s
            point.time_from_start.sec = int(t)
            point.time_from_start.nanosec = int((t - int(t)) * 1e9)
            out.points.append(point)
        synced[key] = out
    return synced, total


def single_point_traj(joint_names, positions, duration):
    jt = JointTrajectory()
    jt.joint_names = list(joint_names)
    point = JointTrajectoryPoint()
    point.positions = [float(v) for v in positions]
    point.time_from_start.sec = int(duration)
    point.time_from_start.nanosec = int((duration - int(duration)) * 1e9)
    jt.points.append(point)
    return jt


# --------------------------------------------------------------------------
# MoveIt 任务层
# --------------------------------------------------------------------------
class MoveItTask(Node):
    """MoveIt 服务 + 控制器执行 的封装。任务脚本继承它即可。"""

    def __init__(self, node_name='moveit_task'):
        super().__init__(node_name)
        self.ik_cli = self.create_client(GetPositionIK, '/compute_ik')
        self.plan_cli = self.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.cart_cli = self.create_client(GetCartesianPath, '/compute_cartesian_path')
        self.validity_cli = self.create_client(GetStateValidity, '/check_state_validity')
        self.arm_clients = {
            side: ActionClient(self, FollowJointTrajectory,
                               f'/{side}_arm_controller/follow_joint_trajectory')
            for side in SIDES
        }
        self.grip_clients = {
            side: ActionClient(self, FollowJointTrajectory,
                               f'/{side}_gripper_controller/follow_joint_trajectory')
            for side in SIDES
        }
        self._js = None
        self._watch = None      # 调试：执行期间录下 /joint_states
        self.create_subscription(JointState, '/joint_states', self._on_joint_state, 10)
        self._aco_pub = self.create_publisher(AttachedCollisionObject,
                                              '/attached_collision_object', 10)
        self._co_pub = self.create_publisher(CollisionObject, '/collision_object', 10)

    # ---------------- 基础 spin 工具 ----------------
    def _on_joint_state(self, msg):
        self._js = msg
        if self._watch is not None:
            self._watch.append(dict(zip(msg.name, msg.position)))

    def spin_for(self, seconds):
        end = time.time() + seconds
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_until(self, pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
            if pred():
                return True
        return False

    def wait_ready(self, timeout=60.0):
        """等 MoveIt 的三个服务 + 4 个控制器 action + /joint_states 全部就绪。"""
        def ready():
            return (self.ik_cli.service_is_ready()
                    and self.plan_cli.service_is_ready()
                    and self.cart_cli.service_is_ready()
                    and self.validity_cli.service_is_ready()
                    and all(c.server_is_ready() for c in self.arm_clients.values())
                    and all(c.server_is_ready() for c in self.grip_clients.values())
                    and self._js is not None)
        if not self.wait_until(ready, timeout):
            raise RuntimeError('move_group 服务或控制器没就绪（moveit_gazebo.launch.py 起来了吗？）')

    def _call(self, client, request, timeout=15.0, label='service'):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            self.get_logger().error(f'{label} 调用超时 ({timeout:.1f}s)')
            return None
        return future.result()

    # ---------------- 当前状态 ----------------
    def current_positions(self):
        if self._js is None:
            return {}
        return dict(zip(self._js.name, self._js.position))

    def current_q(self, side):
        pos = self.current_positions()
        return np.array([pos[name] for name in ARM_JOINTS[side]])

    def _seed_state(self, side, seed=None, fingers=None):
        """RobotState = /joint_states 全量，再用 seed 覆盖这条手臂的 6 个关节。

        fingers 用来假设"手指张开/闭合到什么程度"——手指位置也参与碰撞检查，
        夹爪还没张开时算出来的抓取位会被判成手指插进物体里。
        """
        state = RobotState()
        pos = self.current_positions()
        names = list(pos.keys())
        values = [pos[name] for name in names]

        def assign(name, value):
            if name in names:
                values[names.index(name)] = float(value)
            else:
                names.append(name)
                values.append(float(value))

        if seed is not None:
            for name, value in zip(ARM_JOINTS[side], seed):
                assign(name, value)
        if fingers is not None:
            for name in GRIPPER_JOINTS[side]:
                assign(name, fingers)
        state.joint_state.name = names
        state.joint_state.position = values
        return state

    # ---------------- IK ----------------
    def ik_tcp(self, side, pos, quat=None, seed=None, avoid_collisions=False,
               timeout=0.5, fingers=None):
        """TCP 目标（base_link）-> 6 关节角；失败返回 None。

        avoid_collisions 默认 False：**用 seed 控制分支**——从 seed 出发做数值迭代，
        得到"离 seed 最近的那个解"。第 24 课用数值 IK 时也是这么做的（solve_near）。
        打开 avoid_collisions=True 时，MoveIt 会随机重启去找"不碰撞的解"，
        分支就不可控了（实测同一个目标会时而返回手腕翻转 180 度的解），
        后面 OMPL 要绕一大圈甚至规划失败。解完自己用 state_valid() 校验更可控。
        """
        quat = TOP_DOWN if quat is None else quat
        pos_tool, _ = tcp_to_tool0(pos, quat)
        request = GetPositionIK.Request()
        ikr = request.ik_request
        ikr.group_name = f'{side}_arm'
        ikr.ik_link_name = TOOL_LINK[side]
        ikr.avoid_collisions = bool(avoid_collisions)
        ikr.timeout.sec = int(timeout)
        ikr.timeout.nanosec = int((timeout - int(timeout)) * 1e9)
        ikr.pose_stamped = PoseStamped()
        ikr.pose_stamped.header.frame_id = 'base_link'
        ikr.pose_stamped.pose = make_pose(pos_tool, quat)
        ikr.robot_state = self._seed_state(side, seed, fingers)
        response = self._call(self.ik_cli, request, timeout=timeout + 10.0,
                              label='compute_ik')
        if response is None or response.error_code.val != ERR_SUCCESS:
            return None
        solution = dict(zip(response.solution.joint_state.name,
                            response.solution.joint_state.position))
        try:
            q = np.array([solution[name] for name in ARM_JOINTS[side]])
        except KeyError:
            return None
        # 归一化到 [-pi, pi]：KDL 有时给出 2*pi 偏移的解（同一个位姿，但关节要绕一整圈）
        return (q + math.pi) % (2.0 * math.pi) - math.pi

    def ik_tcp_yaws(self, side, pos, yaws=(0.0, math.pi / 2, -math.pi / 2, math.pi),
                    seed=None, avoid_collisions=False, fingers=None):
        """依次试几个绕 z 的抓取朝向；返回 (q, quat)，都失败则 (None, None)。"""
        for yaw in yaws:
            quat = top_down_quat(yaw)
            q = self.ik_tcp(side, pos, quat, seed=seed, avoid_collisions=avoid_collisions,
                            fingers=fingers)
            if q is not None:
                return q, quat
        return None, None

    def state_valid(self, side, q=None, fingers=None):
        """用 /check_state_validity 检查某个关节角状态是否有效（含与场景的碰撞）。

        返回 (valid, [(body1, body2), ...])。
        """
        request = GetStateValidity.Request()
        request.group_name = f'{side}_arm'
        if q is None:
            request.robot_state = RobotState()
            request.robot_state.is_diff = True
        else:
            request.robot_state = self._seed_state(side, q, fingers)
        response = self._call(self.validity_cli, request, timeout=10.0,
                              label='check_state_validity')
        if response is None:
            return False, []
        contacts = [(c.contact_body_1, c.contact_body_2) for c in response.contacts]
        return bool(response.valid), contacts

    # ---------------- 关节空间规划（OMPL） ----------------
    def plan_joint_goal(self, side, q_goal, vel_scale=0.3, acc_scale=0.2,
                        attempts=3, planning_time=5.0, retries=6):
        """OMPL：当前状态 -> 目标关节角（带 PlanningScene 避障）。返回 JointTrajectory 或 None。

        retries：整个服务调用重试几次。OMPL(RRTConnect) 是随机算法，而且规划出来的
        路径还要过 ValidateSolution（密集重采样后再逐点查碰撞，比 OMPL 内部的采样更密），
        偶尔会出现"规划成功但被 ValidateSolution 判成 INVALID_MOTION_PLAN"的情况
        （日志里是 Computed path is not valid ... contact kitchen_counter），
        重试一次基本就好。
        """
        request = GetMotionPlan.Request()
        mpr = request.motion_plan_request
        mpr.group_name = f'{side}_arm'
        mpr.start_state.is_diff = True     # 起点 = move_group 内部的当前状态
        constraint = Constraints()
        for name, value in zip(ARM_JOINTS[side], q_goal):
            joint = JointConstraint()
            joint.joint_name = name
            joint.position = float(value)
            joint.tolerance_above = 1e-3
            joint.tolerance_below = 1e-3
            joint.weight = 1.0
            constraint.joint_constraints.append(joint)
        mpr.goal_constraints.append(constraint)
        mpr.num_planning_attempts = attempts
        mpr.allowed_planning_time = planning_time
        mpr.max_velocity_scaling_factor = vel_scale
        mpr.max_acceleration_scaling_factor = acc_scale
        mpr.workspace_parameters.header.frame_id = 'base_link'
        mpr.workspace_parameters.min_corner.x = -1.2
        mpr.workspace_parameters.min_corner.y = -1.2
        mpr.workspace_parameters.min_corner.z = -0.3
        mpr.workspace_parameters.max_corner.x = 1.2
        mpr.workspace_parameters.max_corner.y = 1.2
        mpr.workspace_parameters.max_corner.z = 1.5

        for attempt in range(retries):
            response = self._call(self.plan_cli, request,
                                  timeout=planning_time * attempts + 15.0,
                                  label='plan_kinematic_path')
            if response is None:
                continue
            result = response.motion_plan_response
            if result.error_code.val == ERR_SUCCESS:
                return result.trajectory.joint_trajectory
            self.get_logger().warning(
                'OMPL 规划失败(第 %d/%d 次): %d (%s)'
                % (attempt + 1, retries, result.error_code.val,
                   result.error_code.message))
        return None

    # ---------------- 笛卡尔规划 ----------------
    def plan_cartesian(self, side, waypoints, max_step=0.01, avoid_collisions=True,
                       vel_scale=0.3, acc_scale=0.2):
        """笛卡尔直线规划。waypoints = [(pos, quat), ...]（TCP，base_link）。
        返回 (JointTrajectory, fraction, error_code)。"""
        request = GetCartesianPath.Request()
        request.header.frame_id = 'base_link'
        request.group_name = f'{side}_arm'
        # start_state 留空 = 用 move_group 内部的当前状态；
        # 但留空时 move_group 会顺手打一条 "Found empty JointState message" 的 ERROR，
        # 标成 is_diff 就明确告诉它"从当前状态开始"，日志也干净了。
        request.start_state.is_diff = True
        request.link_name = TOOL_LINK[side]
        request.max_step = float(max_step)
        request.jump_threshold = 0.0            # 0 = 不做跳变检查
        request.avoid_collisions = bool(avoid_collisions)
        request.max_velocity_scaling_factor = vel_scale
        request.max_acceleration_scaling_factor = acc_scale
        for pos, quat in waypoints:
            pos_tool, _ = tcp_to_tool0(pos, quat)
            request.waypoints.append(make_pose(pos_tool, quat))
        response = self._call(self.cart_cli, request, timeout=30.0,
                              label='compute_cartesian_path')
        if response is None:
            return None, 0.0, -1
        return (response.solution.joint_trajectory, float(response.fraction),
                int(response.error_code.val))

    # ---------------- 执行（FollowJointTrajectory） ----------------
    def _send_goal(self, client, jt):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory = jt
        return client.send_goal_async(goal)

    def _goal_succeeded(self, accept_future, timeout):
        rclpy.spin_until_future_complete(self, accept_future, timeout_sec=timeout)
        if not accept_future.done():
            return False
        handle = accept_future.result()
        if handle is None or not handle.accepted:
            return False
        result_future = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future, timeout_sec=timeout)
        if not result_future.done():
            return False
        result = result_future.result()
        return result is not None and result.status == GoalStatus.STATUS_SUCCEEDED

    def exec_arm(self, side, jt, settle=0.4, watch=False):
        """执行一条 MoveIt 规划出来的 JointTrajectory。"""
        timeout = traj_duration(jt) + 30.0
        if watch:
            self._watch = []
        future = self._send_goal(self.arm_clients[side], jt)
        ok = self._goal_succeeded(future, timeout)
        self.spin_for(settle)
        if watch:
            samples = self._watch or []
            self._watch = None
            self.report_watch(side, samples)
        return ok

    def exec_sync(self, jt_map, settle=0.4, watch=False):
        """多条手臂轨迹同时下发（笛卡尔同步用）。"""
        futures = {}
        for side, jt in jt_map.items():
            futures[side] = self._send_goal(self.arm_clients[side], jt)
        timeout = max(traj_duration(jt) for jt in jt_map.values()) + 30.0
        ok = True
        for side, future in futures.items():
            if not self._goal_succeeded(future, timeout):
                self.get_logger().error(f'{side} 手臂执行失败')
                ok = False
        self.spin_for(settle)
        return ok

    def report_watch(self, side, samples):
        """把执行期间录到的实际关节状态逐个过 /check_state_validity。

        用于排查"MoveIt 说这条轨迹没问题，但实跑却撞了"的情况：
        是真的撞了（实际状态与场景碰撞），还是压根没撞（那就是别的原因）。
        """
        if not samples:
            print('  [watch] 没有录到 /joint_states')
            return
        bad = []
        for index, sample in enumerate(samples):
            state = RobotState()
            state.joint_state.name = list(sample.keys())
            state.joint_state.position = list(sample.values())
            request = GetStateValidity.Request()
            request.robot_state = state
            request.group_name = f'{side}_arm'
            response = self._call(self.validity_cli, request, timeout=5.0,
                                  label='check_state_validity')
            if response is not None and not response.valid:
                contacts = [(c.contact_body_1, c.contact_body_2)
                            for c in response.contacts[:3]]
                bad.append((index, contacts))
        print('  [watch] %s 实测 %d 帧，碰撞帧 %d %s'
              % (side, len(samples), len(bad), bad[:3]))

    # ---------------- 夹爪 ----------------
    def grip(self, side, value, duration=1.5):
        jt = single_point_traj(GRIPPER_JOINTS[side], [value, value], duration)
        future = self._send_goal(self.grip_clients[side], jt)
        ok = self._goal_succeeded(future, duration + 20.0)
        self.spin_for(0.2)
        return ok

    def grip_both(self, value, duration=1.5):
        futures = {
            side: self._send_goal(
                self.grip_clients[side],
                single_point_traj(GRIPPER_JOINTS[side], [value, value], duration))
            for side in SIDES
        }
        ok = True
        for side, future in futures.items():
            if not self._goal_succeeded(future, duration + 20.0):
                ok = False
        self.spin_for(0.2)
        return ok

    # ---------------- PlanningScene：附着 / 释放物体 ----------------
    def attach_box(self, side, obj_id, center, size, touch_links=None):
        """把世界里的一个盒子改成"附着在夹爪上"（AttachedCollisionObject）。

        注意这只是 MoveIt 的**逻辑附着**：让规划器知道"物体跟着夹爪走了"。
        Gazebo 里物体真正被夹住靠的是夹爪的摩擦/接触，两者不是一回事。
        """
        aco = AttachedCollisionObject()
        aco.link_name = TOOL_LINK[side]
        aco.object.id = obj_id
        aco.object.header.frame_id = 'base_link'
        aco.object.header.stamp = self.get_clock().now().to_msg()
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(v) for v in size]
        aco.object.primitives = [primitive]
        aco.object.primitive_poses = [make_pose(center, (0.0, 0.0, 0.0, 1.0))]
        aco.object.operation = CollisionObject.ADD
        aco.touch_links = list(touch_links if touch_links is not None
                               else GRIPPER_TOUCH_LINKS[side])
        self._aco_pub.publish(aco)
        self.spin_for(0.3)

    def detach_object(self, side, obj_id):
        """解除附着（物体从 attached 集合里删除）。"""
        aco = AttachedCollisionObject()
        aco.link_name = TOOL_LINK[side]
        aco.object.id = obj_id
        aco.object.operation = CollisionObject.REMOVE
        self._aco_pub.publish(aco)
        self.spin_for(0.3)

    def add_world_box(self, obj_id, center, size):
        """在 PlanningScene 里加一个世界盒子（同 id 会覆盖原来的物体）。"""
        obj = CollisionObject()
        obj.id = obj_id
        obj.header.frame_id = 'base_link'
        obj.header.stamp = self.get_clock().now().to_msg()
        primitive = SolidPrimitive()
        primitive.type = SolidPrimitive.BOX
        primitive.dimensions = [float(v) for v in size]
        obj.primitives = [primitive]
        obj.primitive_poses = [make_pose(center, (0.0, 0.0, 0.0, 1.0))]
        obj.operation = CollisionObject.ADD
        self._co_pub.publish(obj)
        self.spin_for(0.3)

    def remove_world_box(self, obj_id):
        """从 PlanningScene 里删掉一个世界物体。"""
        obj = CollisionObject()
        obj.id = obj_id
        obj.operation = CollisionObject.REMOVE
        self._co_pub.publish(obj)
        self.spin_for(0.3)