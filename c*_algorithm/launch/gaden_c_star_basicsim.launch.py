"""
C* algorithm in the GADEN test environment using BasicSim (no Gazebo, no TurtleBot3).
The full environment map is provided by GADEN — C* has complete map knowledge from t=0.

Prerequisites (run once per scenario to generate the occupancy map):
    ros2 launch c_star_algorithm generate_gaden_occupancy.launch.py \\
        scenario:=10x6_central_obstacle

Stack:
    BasicSim              — 2D robot simulator: TF, odom, laser scan, /clock
                            Robot name = PioneerP3DX
                            Frames: map → PioneerP3DX_odom → PioneerP3DX_base_link
    gaden_environment     — loads CAD/occupancy, serves occupancyMap3D
    gaden_player          — serves /odor_value and /wind_position
    gaden_map_bridge      — calls occupancyMap3D → publishes /map (TRANSIENT_LOCAL)
    Nav2 (namespaced)     — path planning under /PioneerP3DX namespace
      map_server          — loads occupancy.yaml → /PioneerP3DX/map
      navigation nodes    — planner, controller, bt_navigator, behaviors
    C* node               — runs under /PioneerP3DX namespace
                            goal: /PioneerP3DX/navigate_to_pose
                            costmap: /PioneerP3DX/global_costmap/costmap
                            odom: /PioneerP3DX/odom  (BasicSim)
                            pose: /PioneerP3DX/ground_truth → remapped from amcl_pose

Usage:
    ros2 launch c_star_algorithm gaden_c_star_basicsim.launch.py
    ros2 launch c_star_algorithm gaden_c_star_basicsim.launch.py \\
        scenario:=10x6_central_obstacle use_rviz:=true
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    OpaqueFunction,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.parameter_descriptions import ParameterFile

NAMESPACE = 'PioneerP3DX'


def generate_launch_description():
    pkg_c_star   = get_package_share_directory('c_star_algorithm')
    pkg_test_env = get_package_share_directory('test_env')

    gaden_params = os.path.join(pkg_test_env, 'ros_params', 'gaden_params.yaml')
    nav2_params  = os.path.join(pkg_test_env, 'navigation_config', 'nav2_params.yaml')

    # ── Arguments ────────────────────────────────────────────────────────────
    scenario_arg      = DeclareLaunchArgument('scenario',      default_value='10x6_central_obstacle')
    configuration_arg = DeclareLaunchArgument('configuration', default_value='config1')
    use_rviz_arg      = DeclareLaunchArgument('use_rviz',      default_value='true')

    # GADEN yaml substitution variables
    set_pkg_dir    = SetLaunchConfiguration('pkg_dir',    pkg_test_env)
    set_simulation = SetLaunchConfiguration('simulation', 'none')
    set_playback   = SetLaunchConfiguration('playback',   'scene1')
    set_namespace  = SetLaunchConfiguration('namespace',  NAMESPACE)

    # ── GADEN nodes (no namespace — they are global) ─────────────────────────
    gaden_environment = Node(
        package='gaden_environment',
        executable='environment',
        name='gaden_environment',
        output='screen',
        parameters=[ParameterFile(gaden_params, allow_substs=True)],
    )

    gaden_player = Node(
        package='gaden_player',
        executable='player',
        name='gaden_player',
        output='screen',
        parameters=[
            ParameterFile(gaden_params, allow_substs=True),
            {'player_freq': 2.0},
        ],
    )

    # Publishes /map (TRANSIENT_LOCAL) from GADEN's 3D occupancy service
    gaden_map_bridge = TimerAction(
        period=5.0,
        actions=[
            Node(
                package='c_star_algorithm',
                executable='gaden_map_bridge',
                name='gaden_map_bridge',
                output='screen',
                parameters=[{'use_sim_time': True}],
            ),
        ],
    )

    # ── Everything below runs under the PioneerP3DX namespace ────────────────
    def namespaced_nodes(context, *args, **kwargs):
        scenario      = LaunchConfiguration('scenario').perform(context)
        configuration = LaunchConfiguration('configuration').perform(context)

        scene_yaml = os.path.join(
            pkg_test_env, 'scenarios', scenario,
            'environment_configurations', configuration, 'BasicSimScene.yaml',
        )
        map_yaml = os.path.join(
            pkg_test_env, 'scenarios', scenario,
            'environment_configurations', configuration, 'occupancy.yaml',
        )

        # ── 1. BasicSim ───────────────────────────────────────────────────────
        # Simulates the PioneerP3DX robot in the GADEN map.
        # Publishes: /clock, /basic_sim/map, TF chain, /PioneerP3DX/odom,
        #            /PioneerP3DX/ground_truth, PioneerP3DX/laser_scanner
        # Subscribes: /PioneerP3DX/cmd_vel
        basic_sim = Node(
            package='basic_sim',
            executable='basic_sim',
            name='basic_sim',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'deltaTime': 0.05},
                {'speed': 1.0},
                {'worldFile': scene_yaml},
            ],
        )

        # ── 2. Robot state publisher (URDF → TF for the giraff/pioneer model) ─
        robot_desc_path = os.path.join(
            pkg_test_env, 'navigation_config', 'resources', 'giraff.xacro'
        )
        import xacro
        robot_desc = xacro.process_file(
            robot_desc_path, mappings={'frame_ns': NAMESPACE}
        ).toprettyxml(indent='  ')

        rsp = Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'robot_description': robot_desc},
            ],
        )

        # ── 3. Nav2: map_server ───────────────────────────────────────────────
        # Loads the pre-generated occupancy.yaml (produced by generate_gaden_occupancy.launch.py).
        map_server = Node(
            package='nav2_map_server',
            executable='map_server',
            name='map_server',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'yaml_filename': map_yaml},
                {'frame_id': 'map'},
            ],
        )

        # ── 4. Nav2: navigation stack ─────────────────────────────────────────
        bt_navigator = Node(
            package='nav2_bt_navigator',
            executable='bt_navigator',
            name='bt_navigator',
            output='screen',
            parameters=[
                ParameterFile(nav2_params, allow_substs=True),
                {'use_sim_time': True},
            ],
        )
        planner = Node(
            package='nav2_planner',
            executable='planner_server',
            name='planner_server',
            output='screen',
            parameters=[
                ParameterFile(nav2_params, allow_substs=True),
                {'use_sim_time': True},
            ],
        )
        controller = Node(
            package='nav2_controller',
            executable='controller_server',
            name='controller_server',
            output='screen',
            parameters=[
                ParameterFile(nav2_params, allow_substs=True),
                {'use_sim_time': True},
            ],
            # Nav2 controller outputs /cmd_vel → remap to BasicSim's namespaced topic
            remappings=[('cmd_vel', 'cmd_vel')],  # stays relative, namespace handles it
        )
        behaviors = Node(
            package='nav2_behaviors',
            executable='behavior_server',
            name='behavior_server',
            output='screen',
            parameters=[
                ParameterFile(nav2_params, allow_substs=True),
                {'use_sim_time': True},
            ],
        )
        lifecycle_nav = Node(
            package='nav2_lifecycle_manager',
            executable='lifecycle_manager',
            name='lifecycle_manager_navigation',
            output='screen',
            parameters=[
                {'use_sim_time': True},
                {'autostart': True},
                {'node_names': [
                    'map_server',
                    'planner_server',
                    'controller_server',
                    'bt_navigator',
                    'behavior_server',
                ]},
            ],
        )

        # ── 5. Simulated gas + wind sensors (attached to the robot) ───────────
        gas_sensor = Node(
            package='simulated_gas_sensor',
            executable='simulated_gas_sensor',
            name='fake_pid',
            output='screen',
            parameters=[
                {'sensor_model':  30},
                {'sensor_frame':  f'{NAMESPACE}_base_link'},
                {'fixed_frame':   'map'},
                {'noise_std':     20.1},
                {'use_sim_time':  True},
            ],
        )
        anemometer = Node(
            package='simulated_anemometer',
            executable='simulated_anemometer',
            name='fake_anemometer',
            output='screen',
            parameters=[
                {'sensor_frame':       f'{NAMESPACE}_base_link'},
                {'fixed_frame':        'map'},
                {'noise_std':          0.3},
                {'use_map_ref_system': False},
                {'use_sim_time':       True},
            ],
        )

        # ── 6. C* coverage node ───────────────────────────────────────────────
        # Runs in the PioneerP3DX namespace so all its relative topic references
        # (global_costmap/costmap, odom, navigate_to_pose action, etc.) automatically
        # resolve to /PioneerP3DX/... — matching BasicSim and the namespaced Nav2.
        #
        # Remapping: C* subscribes to 'amcl_pose' for pose covariance checks;
        # BasicSim publishes 'ground_truth' (same PoseWithCovarianceStamped type).
        # With namespace this is /PioneerP3DX/amcl_pose → /PioneerP3DX/ground_truth.
        # Covariance from ground_truth is always ~0 (perfect sim localization) so
        # C*'s relocalization logic simply never triggers — correct for known-map mode.
        c_star = TimerAction(
            period=20.0,
            actions=[
                Node(
                    package='c_star_algorithm',
                    executable='c_star_node',
                    name='c_star_node',
                    output='screen',
                    parameters=[
                        os.path.join(pkg_c_star, 'config', 'c_star_params.yaml'),
                        {'use_sim_time': True},
                    ],
                    remappings=[
                        ('amcl_pose', 'ground_truth'),  # BasicSim ground truth → C* pose input
                    ],
                ),
            ],
        )

        # ── 7. Optional RViz ──────────────────────────────────────────────────
        rviz = Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            condition=IfCondition(LaunchConfiguration('use_rviz')),
            arguments=['-d', os.path.join(pkg_c_star, 'rviz', 'c_star.rviz')],
            parameters=[{'use_sim_time': True}],
        )

        namespaced = GroupAction(actions=[
            PushRosNamespace(NAMESPACE),
            basic_sim,
            rsp,
            map_server,
            bt_navigator,
            planner,
            controller,
            behaviors,
            lifecycle_nav,
            gas_sensor,
            anemometer,
            c_star,
        ])

        return [namespaced, rviz]

    return LaunchDescription([
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT', '1'),
        scenario_arg,
        configuration_arg,
        use_rviz_arg,
        set_pkg_dir,
        set_simulation,
        set_playback,
        set_namespace,
        # Global nodes (no namespace)
        gaden_environment,
        gaden_player,
        gaden_map_bridge,
        # Namespaced nodes
        OpaqueFunction(function=namespaced_nodes),
    ])
