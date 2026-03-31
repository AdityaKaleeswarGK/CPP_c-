"""
One-time launch: generates occupancy.pgm + occupancy.yaml for a GADEN scenario.

Run this ONCE per scenario. It starts gaden_environment, waits for it, then
gaden_map_bridge calls the 3D occupancy service, collapses to 2D, and saves
the files to the scenario folder.

After running, kill it with Ctrl+C. The generated files are then used by:
  - BasicSim (map field in BasicSimScene.yaml)
  - Nav2 map_server (yaml_filename param in nav2_launch.py)

Usage:
  ros2 launch c_star_algorithm generate_gaden_occupancy.launch.py
  ros2 launch c_star_algorithm generate_gaden_occupancy.launch.py \\
      scenario:=10x6_maze configuration:=config1
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile


def generate_launch_description():
    pkg_test_env = get_package_share_directory('test_env')
    gaden_params = os.path.join(pkg_test_env, 'ros_params', 'gaden_params.yaml')

    scenario_arg = DeclareLaunchArgument(
        'scenario', default_value='10x6_central_obstacle',
    )
    configuration_arg = DeclareLaunchArgument(
        'configuration', default_value='config1',
    )

    set_pkg_dir    = SetLaunchConfiguration('pkg_dir',    pkg_test_env)
    set_simulation = SetLaunchConfiguration('simulation', 'none')
    set_playback   = SetLaunchConfiguration('playback',   'scene1')

    gaden_environment = Node(
        package='gaden_environment',
        executable='environment',
        name='gaden_environment',
        output='screen',
        parameters=[ParameterFile(gaden_params, allow_substs=True)],
    )

    # Runs after gaden_environment is up, saves occupancy files into the scenario folder
    def make_save_path(context):
        scenario      = LaunchConfiguration('scenario').perform(context)
        configuration = LaunchConfiguration('configuration').perform(context)
        return os.path.join(
            pkg_test_env, 'scenarios', scenario,
            'environment_configurations', configuration, 'occupancy'
        )

    from launch.actions import OpaqueFunction

    def bridge_action(context, *args, **kwargs):
        save_path = make_save_path(context)
        return [
            TimerAction(
                period=5.0,
                actions=[
                    Node(
                        package='c_star_algorithm',
                        executable='gaden_map_bridge',
                        name='gaden_map_bridge',
                        output='screen',
                        parameters=[
                            {'use_sim_time': False},
                            {'save_map_path': save_path},
                        ],
                    ),
                ],
            )
        ]

    return LaunchDescription([
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),
        scenario_arg,
        configuration_arg,
        set_pkg_dir,
        set_simulation,
        set_playback,
        gaden_environment,
        OpaqueFunction(function=bridge_action),
    ])
