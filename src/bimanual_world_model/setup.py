from setuptools import find_packages, setup

package_name = 'bimanual_world_model'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='yongtao',
    maintainer_email='yongtao@example.com',
    description='Semantic world model for the bimanual mobile manipulator',
    license='Apache-2.0',
    entry_points={
        'console_scripts': [
            'world_model = bimanual_world_model.world_model:main',
        ],
    },
)
