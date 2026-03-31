"""
C* algorithm with GADEN-derived known map — no SLAM required.

Stack:
  1. Gazebo + TurtleBot3 (robot simulation)
  2. gaden_environment  (loads CAD/occupancy data, serves occupancyMap3D service)
  3. gaden_player       (serves /odor_value and /wind_position)
  4. gaden_map_bridge   (calls occupancyMap3D → collapses 3D→2D → publishes /map)
  5. AMCL               (localizes robot against the GADEN-derived map, provides map→odom TF)
  6. Nav2 navigation    (planner + controller + bt_navigator, no SLAM Toolbox)
  7. Simulated sensors  (gas sensor + anemometer, query GADEN at robot pose)
  8. C* coverage node   (reads /global_costmap/costmap, drives Nav2)

Why no SLAM:
  GADEN already knows the full environment. gaden_map_bridge converts that into the
  standard nav_msgs/OccupancyGrid that Nav2 and C* expect on /map.
  AMCL handles the map→odom TF using the robot's lidar against the known map.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
    SetLaunchConfiguration,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterFile


def generate_launch_description():
    os.environ['TURTLEBOT3_MODEL'] = 'burger'

    pkg_c_star   = get_package_share_directory('c_star_algorithm')
    pkg_test_env = get_package_share_directory('test_env')
    pkg_tb3_gz   = get_package_share_directory('turtlebot3_gazebo')
    pkg_gz_ros   = get_package_share_directory('gazebo_ros')

    nav2_params  = os.path.join(pkg_c_star, 'config', 'nav2_params.yaml')
    gaden_params = os.path.join(pkg_test_env, 'ros_params', 'gaden_params.yaml')

    # ── Arguments ────────────────────────────────────────────────────────────
    use_rviz_arg = DeclareLaunchArgument('use_rviz', default_value='true')
    scenario_arg = DeclareLaunchArgument(
        'scenario', default_value='10x6_central_obstacle',
        description='GADEN scenario folder name inside test_env/scenarios/',
    )
    configuration_arg = DeclareLaunchArgument(
        'configuration', default_value='config1',
    )
    world_arg = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(pkg_c_star, 'worlds', 'c_star_world.world'),
        description='Gazebo world file — use a world matching the GADEN scenario geometry',
    )
    x_arg   = DeclareLaunchArgument('x',   default_value='2.0')
    y_arg   = DeclareLaunchArgument('y',   default_value='3.0')
    yaw_arg = DeclareLaunchArgument('yaw', default_value='0.0')

    # GADEN yaml substitution variables (used inside gaden_params.yaml via $(var ...))
    set_pkg_dir    = SetLaunchConfiguration('pkg_dir',    pkg_test_env)
    set_simulation = SetLaunchConfiguration('simulation', 'none')
    set_playback   = SetLaunchConfiguration('playback',   'scene1')

    # ── 1. Gazebo ─────────────────────────────────────────────────────────────
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gz_ros, 'launch', 'gazebo.launch.py')
        ),
        launch_arguments={'world': LaunchConfiguration('world')}.items(),
    )

    tb3_rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_tb3_gz, 'launch', 'robot_state_publisher.launch.py')
        ),
        launch_arguments={'use_sim_time': 'true'}.items(),
    )

    tb3_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_tb3_gz, 'launch', 'spawn_turtlebot3.launch.py')
        ),
        launch_arguments={
            'x_pose': LaunchConfiguration('x'),
            'y_pose': LaunchConfiguration('y'),
        }.items(),
    )

    # ── 2. GADEN environment node (must start before gaden_map_bridge) ────────
    gaden_environment = Node(
        package='gaden_environment',
        executable='environment',
        name='gaden_environment',
        output='screen',
        parameters=[ParameterFile(gaden_params, allow_substs=True)],
    )

    # ── 3. GADEN player ───────────────────────────────────────────────────────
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

    # ── 4. GADEN map bridge (3D occupancy → /map) ─────────────────────────────
    # Small delay to ensure gaden_environment is up before we call its service.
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

    # ── 5. Nav2 navigation (no SLAM) ─────────────────────────────────────────
    # Uses the nav2.launch.py from c_star but with slam:=false (skips slam_toolbox).
    # AMCL below provides the map→odom TF instead.
    nav2 = TimerAction(
        period=15.0,
        actions=[
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(pkg_c_star, 'launch', 'nav2.launch.py')
                ),
                launch_arguments={
                    'slam':     'false',
                    'use_rviz': LaunchConfiguration('use_rviz'),
                }.items(),
            ),
        ],
    )

    # ── 6. AMCL (localizes robot against the GADEN-derived /map) ─────────────
    # Provides map→odom TF. Replaces slam_toolbox for localization.
    # nav2_params.yaml already has the full amcl config block.
    amcl = TimerAction(
        period=15.0,
        actions=[
            Node(
                package='nav2_amcl',
                executable='amcl',
                name='amcl',
                output='screen',
                parameters=[
                    nav2_params,
                    {'use_sim_time': True},
                ],
            ),
            Node(
                package='nav2_lifecycle_manager',
                executable='lifecycle_manager',
                name='lifecycle_manager_localization',
                output='screen',
                parameters=[
                    {'use_sim_time': True},
                    {'autostart': True},
                    {'node_names': ['amcl']},
                ],
            ),
        ],
    )

    # ── 7. Simulated sensors ──────────────────────────────────────────────────
    gas_sensor = Node(
        package='simulated_gas_sensor',
        executable='simulated_gas_sensor',
        name='fake_pid',
        output='screen',
        parameters=[
            {'sensor_model':  30},
            {'sensor_frame':  'base_link'},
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
            {'sensor_frame':       'base_link'},
            {'fixed_frame':        'map'},
            {'noise_std':          0.3},
            {'use_map_ref_system': False},
            {'use_sim_time':       True},
        ],
    )

    # ── 8. C* coverage node ───────────────────────────────────────────────────
    # Delayed to wait for Nav2 + AMCL to be fully up.
    c_star = TimerAction(
        period=35.0,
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
            ),
        ],
    )

    return LaunchDescription([
        SetEnvironmentVariable('RCUTILS_LOGGING_BUFFERED_STREAM', '1'),
        SetEnvironmentVariable('RCUTILS_COLORIZED_OUTPUT',        '1'),
        use_rviz_arg,
        scenario_arg,
        configuration_arg,
        world_arg,
        x_arg, y_arg, yaw_arg,
        set_pkg_dir,
        set_simulation,
        set_playback,
        # Launch order
        gazebo,
        tb3_rsp,
        tb3_spawn,
        gaden_environment,
        gaden_player,
        gaden_map_bridge,
        nav2,
        amcl,
        gas_sensor,
        anemometer,
        c_star,
    ])
