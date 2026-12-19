from setuptools import find_packages, setup

package_name = 'bimanual_perception'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/perception.yaml']),
        ('share/' + package_name + '/launch', ['launch/yolo_seg_detector.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yongtao',
    maintainer_email='yongtao@example.com',
    description='Head RGB-D perception: YOLO-seg (ONNX Runtime) + 3D localization',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'yolo_seg_detector = bimanual_perception.yolo_seg_detector:main',
        ],
    },
)