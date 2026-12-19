#!/usr/bin/env python3
"""兼容外壳：MoveIt 任务层客户端已经搬进 bimanual_task_manager 包（第 27 课）。

旧的 tools/*.py（grasp_demo / tray_demo）继续 `from moveit_client import ...` 就行，
实现只有一份：src/bimanual_task_manager/bimanual_task_manager/moveit_client.py
"""

from bimanual_task_manager.moveit_client import *  # noqa: F401,F403