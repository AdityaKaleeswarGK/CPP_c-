"""
C* Master Launch File.

Brings up the full simulation stack with TurtleBot3 Burger by default.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    TimerAction,
    SetEnvironmentVariable,
    AppendEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node


def generate_launch_description():
    os.environ['TURTLEBOT3_MODEL'] = 'burger'
    pkg_dir = get_package_share_directory('c_star_algorithm')

    use_rviz_arg = DeclareLaunchArgument(
        'use_rviz', default_value='true',
        description='Whether to launch RViz2',
    )
    world_arg = DeclareLaunchArgument(
        'world', default_value=os.path.join(
            get_package_share_directory('jetauto_gazebo'),
            'worlds',
            'test_world.world'
        ),
        description='Full path to the Gazebo .world file',
    )
    x_arg = DeclareLaunchArgument(
        'x', default_value='-2.0',
        description='Spawn X position for JetAuto',
    )
    y_arg = DeclareLaunchArgument(
        'y', default_value='-0.5',
        description='Spawn Y position for JetAuto',
    )
    z_arg = DeclareLaunchArgument(
        'z', default_value='0.01',
        description='Spawn Z position for JetAuto',
    )
    yaw_arg = DeclareLaunchArgument(
        'yaw', default_value='0.0',
        description='Spawn Yaw angle for JetAuto',
    )

    gazebo_ros_dir = get_package_share_directory('gazebo_ros')
    tb3_gazebo_dir = get_package_share_directory('turtlebot3_gazebo')

    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(gazebo_ros_dir, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={'world': LaunchConfiguration('world')}.items()
    )

    tb3_rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(tb3_gazebo_dir, 'launch', 'robot_state_publisher.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items()
    )

    tb3_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(tb3_gazebo_dir, 'launch', 'spawn_turtlebot3.launch.py')
        ),
        launch_arguments={
            'x_pose': LaunchConfiguration('x'),
            'y_pose': LaunchConfiguration('y'),
        }.items()
    )

    nav2_launch = TimerAction(
        period=15.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_dir, 'launch', 'nav2.launch.py')
                ),
                launch_arguments={
                    'use_rviz': LaunchConfiguration('use_rviz'),
                }.items(),
            ),
        ],
    )

    c_star_node = TimerAction(
        period=25.0,
        actions=[
            Node(
                package='c_star_algorithm',
                executable='c_star_node',
                name='c_star_node',
                output='screen',
                parameters=[
                    os.path.join(pkg_dir, 'config', 'c_star_params.yaml'),
                    {'use_sim_time': True},
                ],
            ),
        ],
    )

    return LaunchDescription([
        use_rviz_arg,
        world_arg,
        x_arg,
        y_arg,
        z_arg,
        yaw_arg,
        gazebo_launch,
        tb3_rsp,
        tb3_spawn,
        nav2_launch,
        c_star_node,
    ])
