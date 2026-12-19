#!/usr/bin/env python3
"""导出给 MoveIt Setup Assistant 用的“干净”URDF。

    bimanual_robot.urdf.xacro  ->  去掉 <gazebo> 传感器块
    ->  src/bimanual_description/urdf/bimanual_robot_moveit.urdf

这个文件是**自动生成**的（每次改了 xacro 都要重新跑），不要手改。
Setup Assistant 读不了 xacro，也读不了带 <gazebo> 的 URDF，所以要先导出这一份。

用法：
    python3 tools/export_moveit_urdf.py [输出路径]
"""

import os
import re
import subprocess
import sys

from ament_index_python.packages import get_package_share_directory

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(
    HERE, '..', 'src', 'bimanual_description', 'urdf',
    'bimanual_robot_moveit.urdf'))

HEADER = ('<!-- 自动生成：tools/export_moveit_urdf.py（源：bimanual_robot.urdf.xacro，'
          '已去掉 <gazebo> 块）。给 MoveIt Setup Assistant 用，勿手改。 -->')


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT
    share = get_package_share_directory('bimanual_description')
    xacro = os.path.join(share, 'urdf', 'bimanual_robot.urdf.xacro')
    text = subprocess.run(['xacro', xacro], capture_output=True, text=True,
                          check=True).stdout
    text = re.sub(r'<gazebo.*?</gazebo>', '', text, flags=re.S)
    # 在 XML 声明后面插一行“自动生成”的注释（xacro 输出是 `<?xml version="1.0" ?>`）
    text = re.sub(r'(<\?xml[^>]*\?>\s*)',
                  lambda m: m.group(1) + HEADER + '\n', text, count=1)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as handle:
        handle.write(text)
    print('wrote', out_path, '(%d bytes)' % len(text))


if __name__ == '__main__':
    main()