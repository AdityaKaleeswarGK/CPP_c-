"""
C* Coverage Path Planning – Main ROS 2 Node.

Implements Algorithm 4 (the C* main loop) that orchestrates:
  1. Navigation, Discovery and Coverage
  2. Progressive Sampling
  3. RCG Expansion / Pruning
  4. Goal Node Selection + State Update
  5. Coverage Hole Detection + TSP
  6. Collision Detection + Relocalization Recovery
"""

from __future__ import annotations

import csv
import math
import threading
import time
from pathlib import Path as FilePath
from typing import List, Optional, Tuple

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Point, Quaternion
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import String, ColorRGBA
from std_srvs.srv import Empty, SetBool
from visualization_msgs.msg import Marker, MarkerArray

from action_msgs.msg import GoalStatus
from nav2_msgs.action import NavigateToPose

from .occupancy_grid_manager import OccupancyGridManager
from .rcg import RCG, NodeState
from .progressive_sampling import ProgressiveSampler
from .goal_selection import GoalSelector
from .tsp_solver import TSPSolver, TSPPlan


class CStarNode(Node):
    """ROS 2 node implementing the C* coverage path planning algorithm."""

    def __init__(self):
        super().__init__("c_star_node")

        # ── Parameters ──────────────────────────────────────────────
        self.declare_parameter("sampling_resolution_w", 0.80)
        self.declare_parameter("coverage_radius_rc", 0.40)
        self.declare_parameter("detection_radius_rd", 3.0)
        self.declare_parameter("sweep_direction_x", 0.0)
        self.declare_parameter("sweep_direction_y", 1.0)
        self.declare_parameter("navigation_timeout", 60.0)
        self.declare_parameter("waypoint_tolerance", 0.25)
        self.declare_parameter("free_threshold", 50)
        self.declare_parameter("autostart", True)
        self.declare_parameter("autostart_delay", 5.0)

        # Relocalization / collision recovery parameters
        self.declare_parameter("collision_accel_threshold", 20.0)
        self.declare_parameter("covariance_threshold", 0.15)
        self.declare_parameter("relocalization_timeout", 20.0)
        self.declare_parameter("relocalization_converge_count", 5)
        self.declare_parameter("prune_interval", 50)

        self.w = self.get_parameter("sampling_resolution_w").value
        self.rc = self.get_parameter("coverage_radius_rc").value
        self.rd = self.get_parameter("detection_radius_rd").value
        sweep_x = self.get_parameter("sweep_direction_x").value
        sweep_y = self.get_parameter("sweep_direction_y").value
        self.nav_timeout = self.get_parameter("navigation_timeout").value
        self.wp_tolerance = self.get_parameter("waypoint_tolerance").value
        free_thresh = self.get_parameter("free_threshold").value
        autostart = self.get_parameter("autostart").value
        autostart_delay = self.get_parameter("autostart_delay").value

        self._collision_accel_thresh = self.get_parameter(
            "collision_accel_threshold"
        ).value
        self._cov_threshold = self.get_parameter("covariance_threshold").value
        self._reloc_timeout = self.get_parameter("relocalization_timeout").value
        self._frontier_min_distance = max(self.wp_tolerance * 2.0, self.w * 0.75)
        self._reloc_converge_count = self.get_parameter(
            "relocalization_converge_count"
        ).value
        self._prune_interval = self.get_parameter("prune_interval").value

        # ── Core algorithm objects ──────────────────────────────────
        self.ogm = OccupancyGridManager(free_threshold=free_thresh)
        self.rcg = RCG(self.w, self.ogm)
        self.sampler = ProgressiveSampler(self.w, self.rd, (sweep_x, sweep_y), self.ogm)
        self.goal_selector = GoalSelector(self.rcg)
        self.tsp_solver = TSPSolver(self.rcg)

        # ── State ───────────────────────────────────────────────────
        self.robot_x = 0.0  # map-frame position (from AMCL/SLAM)
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self._odom_vx = 0.0  # odom-frame velocity (for collision detect)
        self._pose_received = False  # map-frame pose received
        self._odom_received = False
        self._map_received = False
        self._running = False
        self._coverage_complete = False
        self._current_node_id: Optional[int] = None
        self._iteration = 0
        self._visited_waypoints: List[Tuple[float, float]] = []
        self._nav_active = False
        self._consecutive_no_samples = 0  # track empty sample iterations
        self._consecutive_nav_failures = 0  # track navigation failures
        self._coverage_thread: Optional[threading.Thread] = None

        # ── Relocalization state ────────────────────────────────────
        self._collision_detected = False
        self._pose_covariance_xy = 0.0
        self._relocalizing = False
        self._reloc_lock = threading.Lock()
        self._last_report_x = 0.0
        self._last_report_y = 0.0

        # ── QoS for map topic ──────────────────────────────────────
        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            depth=1,
        )

        # ── Subscriptions ──────────────────────────────────────────
        self.create_subscription(
            OccupancyGrid, "/global_costmap/costmap", self._map_cb, map_qos
        )
        self.create_subscription(Odometry, "/odom", self._odom_cb, 10)
        self.create_subscription(Imu, "/imu/data", self._imu_cb, 10)
        self.create_subscription(
            PoseWithCovarianceStamped, "/amcl_pose", self._amcl_pose_cb, 10
        )
        # Also monitor SLAM Toolbox pose if available
        self.create_subscription(
            PoseWithCovarianceStamped, "/pose", self._amcl_pose_cb, 10
        )

        # ── Publishers ─────────────────────────────────────────────
        self.marker_pub = self.create_publisher(MarkerArray, "/c_star/rcg_markers", 10)
        self.path_pub = self.create_publisher(NavPath, "/c_star/coverage_path", 10)
        self.status_pub = self.create_publisher(String, "/c_star/status", 10)
        self.tsp_marker_pub = self.create_publisher(MarkerArray, "/c_star/tsp_plan", 10)

        # ── Services ───────────────────────────────────────────────
        self.create_service(SetBool, "/c_star/start_coverage", self._start_coverage_cb)

        # ── Service clients for recovery ──
        self._clear_costmap_client = self.create_client(
            Empty, "/global_costmap/clear_entirely_global_costmap"
        )

        # SLAM Toolbox control (to prevent map corruption during collision)
        self._pause_mapping_client = self.create_client(
            Empty, "/slam_toolbox/pause_new_measurements"
        )
        self._resume_mapping_client = self.create_client(
            Empty, "/slam_toolbox/toggle_new_measurements"
        )

        # ── Service clients for relocalization ─────────────────────
        self._reinit_global_loc_client = self.create_client(
            Empty, "/reinitialize_global_localization"
        )
        self._nomotion_update_client = self.create_client(
            Empty, "/request_nomotion_update"
        )

        # ── Nav2 Action Client ─────────────────────────────────────
        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # ── Visualisation and Memory timers ────────────────────────
        self.create_timer(1.0, self._publish_markers)
        self.create_timer(2.0, self._publish_status)
        self.create_timer(0.5, self._mark_covered_cb)

        self.get_logger().info(
            "C* node initialised.  Call /c_star/start_coverage to begin."
        )

        # Autostart
        if autostart:
            self.get_logger().info(
                f"Autostart enabled – will begin in {autostart_delay}s"
            )
            self.create_timer(autostart_delay, self._autostart_once)
            self._autostart_fired = False

    # ==================================================================
    # Callbacks
    # ==================================================================
    def _map_cb(self, msg: OccupancyGrid):
        self.ogm.update(msg)
        self._map_received = True

    def _odom_cb(self, msg: Odometry):
        # Only use odom for velocity; position comes from map-frame pose
        self._odom_vx = msg.twist.twist.linear.x
        if not self._odom_received:
            # Bootstrap position from odom until first map-frame pose arrives
            if not self._pose_received:
                self.robot_x = msg.pose.pose.position.x
                self.robot_y = msg.pose.pose.position.y
                q = msg.pose.pose.orientation
                self.robot_yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2)
                )
                self._last_report_x = self.robot_x
                self._last_report_y = self.robot_y
            self._odom_received = True

    def _imu_cb(self, msg: Imu):
        """Detect collisions via sudden acceleration spikes."""
        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        accel_xy = math.hypot(ax, ay)

        if accel_xy > self._collision_accel_thresh:
            with self._reloc_lock:
                if not self._collision_detected and not self._relocalizing:
                    self._collision_detected = True
                    self.get_logger().warn(
                        f"COLLISION detected! accel={accel_xy:.2f} m/s^2 "
                        f"(threshold={self._collision_accel_thresh})"
                    )

    def _amcl_pose_cb(self, msg: PoseWithCovarianceStamped):
        """Primary position source: map-frame pose from AMCL or SLAM Toolbox."""
        cov = msg.pose.covariance
        self._pose_covariance_xy = cov[0] + cov[7]

        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        self.robot_yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y**2 + q.z**2)
        )
        self._last_report_x = self.robot_x
        self._last_report_y = self.robot_y
        self._pose_received = True

    def _start_coverage_cb(self, request: SetBool.Request, response: SetBool.Response):
        if request.data:
            if self._running:
                response.success = False
                response.message = "Coverage already running"
            else:
                response.success = True
                response.message = "Coverage started"
                self._start_coverage_thread()
        else:
            self._running = False
            response.success = True
            response.message = "Coverage stopped"
        return response

    def _autostart_once(self):
        if self._autostart_fired:
            return
        self._autostart_fired = True
        if not self._running:
            self.get_logger().info("Autostart: launching coverage")
            self._start_coverage_thread()

    def _start_coverage_thread(self):
        if self._coverage_thread is not None and self._coverage_thread.is_alive():
            return
        self._coverage_thread = threading.Thread(
            target=self._run_coverage, daemon=False, name="c_star_coverage"
        )
        self._coverage_thread.start()

    def _flush_trajectory_on_shutdown(self):
        self._running = False
        worker = self._coverage_thread
        if (
            worker is not None
            and worker.is_alive()
            and worker is not threading.current_thread()
        ):
            worker.join(timeout=2.0)
        self._write_trajectory_csv()

    # ==================================================================
    # Relocalization recovery
    # ==================================================================
    def _trigger_relocalization(self) -> bool:
        """
        Trigger AMCL global relocalization and wait for pose to converge.
        Returns True if relocalization converged within timeout.
        """
        with self._reloc_lock:
            if self._relocalizing:
                return False
            self._relocalizing = True
            self._collision_detected = False

        self.get_logger().warn("RELOCALIZATION: triggering global localization reset")

        if self._nav_active:
            self.get_logger().info("RELOCALIZATION: cancelling active navigation")
            # Navigation is cancelled by the caller or by the nav_active=False below
            self._nav_active = False

        # Pause mapping to avoid integrating bad data during collision/spin
        if self._pause_mapping_client.wait_for_service(timeout_sec=0.5):
            self._pause_mapping_client.call_async(Empty.Request())
            self.get_logger().info("RELOCALIZATION: SLAM mapping paused")

        # Clear costmaps to remove potential phantom obstacles from jitter
        if self._clear_costmap_client.wait_for_service(timeout_sec=1.0):
            self._clear_costmap_client.call_async(Empty.Request())
            self.get_logger().info("RELOCALIZATION: global costmap clearing requested")

        if self._reinit_global_loc_client.wait_for_service(timeout_sec=0.5):
            self._reinit_global_loc_client.call_async(Empty.Request())
            self.get_logger().info(
                "RELOCALIZATION: global localization reset sent (AMCL)"
            )
        else:
            self.get_logger().info(
                "RELOCALIZATION: /reinitialize_global_localization not found (normal for SLAM-only)"
            )

        if self._nomotion_update_client.wait_for_service(timeout_sec=2.0):
            for _ in range(3):
                self._nomotion_update_client.call_async(Empty.Request())
                time.sleep(0.5)
            self.get_logger().info("RELOCALIZATION: no-motion updates requested")

        t0 = time.time()
        converge_count = 0

        self.get_logger().info(
            f"RELOCALIZATION: waiting for convergence "
            f"(cov < {self._cov_threshold}, need {self._reloc_converge_count} "
            f"consecutive readings, timeout={self._reloc_timeout}s)"
        )

        while rclpy.ok() and self._running:
            time.sleep(0.2)  # main executor handles _amcl_pose_cb

            if self._pose_covariance_xy < self._cov_threshold:
                converge_count += 1
                if converge_count >= self._reloc_converge_count:
                    elapsed = time.time() - t0
                    self.get_logger().info(
                        f"RELOCALIZATION: converged in {elapsed:.1f}s "
                        f"(cov={self._pose_covariance_xy:.4f})"
                    )
                    with self._reloc_lock:
                        self._relocalizing = False
                    return True
            else:
                converge_count = 0
                if self._nomotion_update_client.service_is_ready():
                    self._nomotion_update_client.call_async(Empty.Request())

            if time.time() - t0 > self._reloc_timeout:
                self.get_logger().warn(
                    f"RELOCALIZATION: timeout after {self._reloc_timeout}s "
                    f"(cov={self._pose_covariance_xy:.4f}). "
                    f"Resuming with best estimate."
                )
                break

        # Resume mapping
        if self._resume_mapping_client.wait_for_service(timeout_sec=0.5):
            self._resume_mapping_client.call_async(Empty.Request())
            self.get_logger().info("RELOCALIZATION: SLAM mapping resumed")

        with self._reloc_lock:
            self._relocalizing = False
        return True

    def _check_and_relocalize(self) -> bool:
        """Relocalize only after an actual collision event."""
        if self._collision_detected:
            self._trigger_relocalization()
            return True
        return False

    # ==================================================================
    # Unexplored area detection
    # ==================================================================
    def _has_reachable_unexplored(self) -> bool:
        """
        Check if there are still unknown cells adjacent to known free
        space in the map.  If yes, coverage is NOT complete — there
        are frontiers the robot hasn't reached yet.
        """
        if not self.ogm.ready:
            return False
        return self.ogm.has_frontier_cells(self.w)

    def _find_nearest_frontier_point(self) -> Optional[Tuple[float, float]]:
        """
        Find the nearest reachable frontier point (free cell adjacent
        to unknown space) from the robot's current position.
        """
        if not self.ogm.ready:
            return None
        return self.ogm.find_nearest_frontier(
            self.robot_x,
            self.robot_y,
            self.w,
            max_range=self.rd * 3,
            min_distance=self._frontier_min_distance,
        )

    # ==================================================================
    # Main coverage loop  (Algorithm 4)
    # ==================================================================
    def _run_coverage(self):
        self._running = True
        self.get_logger().info("C* coverage loop started")

        # Wait for map and map-frame pose
        while rclpy.ok() and self._running:
            if self._map_received and (self._pose_received or self._odom_received):
                break
            self.get_logger().info(
                "Waiting for map and pose …", throttle_duration_sec=3.0
            )
            time.sleep(0.5)

        if not self._running:
            return

        # Wait for Nav2 action server
        self.get_logger().info("Waiting for navigate_to_pose action server…")
        while rclpy.ok() and self._running:
            if self._nav_client.wait_for_server(timeout_sec=2.0):
                break
            self.get_logger().info("Still waiting for Nav2…", throttle_duration_sec=5.0)

        if not self._running:
            return

        # ── Initialise RCG at current robot position ──────────────
        self._sync_current_node_to_robot(force_new=True)
        self._visited_waypoints.append((self.robot_x, self.robot_y))

        self.get_logger().info(
            f"Robot start @ ({self.robot_x:.2f}, {self.robot_y:.2f})"
        )

        # ── Main loop ────────────────────────────────────────────
        while rclpy.ok() and self._running:
            self._iteration += 1
            if self._iteration % self._prune_interval == 0:
                self.sampler._prune_distant_cells(self.robot_x, self.robot_y)
            self.get_logger().info(f"── Iteration {self._iteration} ──")

            # 0. Auto-close nodes already covered by the robot's sensor
            self._auto_close_nodes()

            # ── Check for collision / covariance spike ──
            if self._check_and_relocalize():
                self.get_logger().info("  Post-relocalization: re-evaluating position")
                self._snap_to_nearest_node()
                self._sync_current_node_to_robot()

            cur = self.rcg.nodes.get(self._current_node_id)
            if cur is None:
                self.get_logger().error("Current node lost!")
                break

            # 1. Progressive sampling
            samples = self.sampler.generate_samples(self.robot_x, self.robot_y)

            # --- Status Reporting ---
            perc, area, total = self.ogm.get_coverage_statistics()
            self.get_logger().info(
                f"Coverage Progress: {perc:.1f}% ({area:.2f}m² / {total:.2f}m²)"
            )
            # ------------------------
            self.get_logger().info(f"  Frontier samples: {len(samples)}")

            # 2. RCG expansion
            if samples:
                self._consecutive_no_samples = 0
                new_ids = self.rcg.expand(samples)
                self.get_logger().info(
                    f"  RCG expanded: {len(new_ids)} new nodes, "
                    f"total {len(self.rcg.nodes)}"
                )

                # 3. RCG pruning
                self.rcg.prune(new_ids)
                self.get_logger().info(f"  After pruning: {len(self.rcg.nodes)} nodes")
            else:
                self._consecutive_no_samples += 1

            # 4. Update retreat nodes
            self.goal_selector.update_retreat_nodes(self.robot_x, self.robot_y)

            # 5. Select next goal node (Algorithm 1)
            goal_id = self.goal_selector.select_goal_node(self._current_node_id)

            if goal_id is None:
                # Before declaring complete, check if there are
                # unexplored frontiers we haven't sampled yet
                if self._has_reachable_unexplored():
                    frontier = self._find_nearest_frontier_point()
                    if frontier is not None:
                        self.get_logger().info(
                            f"  No open RCG nodes, but unexplored "
                            f"frontier at ({frontier[0]:.2f}, "
                            f"{frontier[1]:.2f}) – navigating there"
                        )
                        success = self._navigate_to(frontier[0], frontier[1])
                        if success:
                            self._visited_waypoints.append(frontier)
                            self._sync_current_node_to_robot()
                        else:
                            self.get_logger().warn(
                                f"  Frontier navigation failed at ({frontier[0]:.2f}, {frontier[1]:.2f}). "
                                "NOT marking as covered - will retry on next iteration."
                            )
                        # Forget distant cells to allow local re-sampling without amnesia
                        self.sampler._prune_distant_cells(self.robot_x, self.robot_y)
                        time.sleep(0.2)
                        continue
                    else:
                        self.get_logger().info(
                            "Unexplored areas exist but none reachable"
                        )

                self.get_logger().info("Coverage complete!")
                self._coverage_complete = True
                break

            # 6. Update state (Algorithm 2)
            self.goal_selector.update_state(self._current_node_id, goal_id)

            # 7. Handle coverage holes (TSP)
            new_goal = self._handle_coverage_holes(self._current_node_id, goal_id)
            if new_goal is not None:
                goal_id = new_goal
            elif not self._running:
                return

            # 8. Navigate to goal (with dead-end handling)
            success = self._navigate_to_goal(goal_id, self._current_node_id)

            # 9. Process navigation result
            if success:
                self._consecutive_nav_failures = 0
                self._post_navigation_update(goal_id)
            else:
                if not self._handle_failed_navigation(goal_id):
                    continue

            # 10. Check for completion
            complete = self._check_coverage_complete()
            if complete is True:
                break
            elif complete is None:
                continue

        self._running = False
        self._write_trajectory_csv()
        self.get_logger().info("Coverage loop ended.")

    # ==================================================================
    # Modular helper methods for main loop
    # ==================================================================
    def _handle_coverage_holes(self, current_id: int, goal_id: int) -> Optional[int]:
        """Detect and fill coverage holes. Returns new goal_id or None."""
        holes = self.tsp_solver.detect_coverage_holes(current_id, goal_id)
        if not holes:
            return None

        self.get_logger().info(f"  Coverage holes detected: {len(holes)}")
        for hole in holes:
            tsp_plan = self.tsp_solver.compute_tsp_plan(hole, current_id, goal_id)
            if tsp_plan is None:
                continue
            self.get_logger().info(
                f"  TSP trajectory: {len(tsp_plan.waypoints)} waypoints"
            )
            if not self._execute_tsp_plan(tsp_plan):
                break
            if not self._running:
                return None

        new_goal = self.goal_selector.select_goal_node(current_id)
        if new_goal is None and self._has_reachable_unexplored():
            self.sampler._prune_distant_cells(self.robot_x, self.robot_y)
        return new_goal

    def _is_dead_end(self, node_id: int) -> bool:
        """Check if current node is a dead-end with no open neighbors."""
        node = self.rcg.nodes.get(node_id)
        if node is None:
            return False
        return (
            self.rcg.get_open_neighbor(node, "left") is None
            and self.rcg.get_open_neighbor(node, "up") is None
            and self.rcg.get_open_neighbor(node, "down") is None
            and self.rcg.get_open_neighbor(node, "right") is None
        )

    def _navigate_to_goal(self, goal_id: int, current_id: int) -> bool:
        """Navigate to goal with dead-end handling. Returns success."""
        goal_node = self.rcg.nodes.get(goal_id)
        if goal_node is None:
            self.get_logger().warn("Goal node missing, skipping")
            return False

        if self._is_dead_end(current_id):
            self.get_logger().info(
                f"  Dead-end! Trying RCG escape path to "
                f"({goal_node.x:.2f}, {goal_node.y:.2f})"
            )
            escape_path = self.goal_selector.get_escape_path(current_id, goal_id)
            if escape_path and len(escape_path) > 1:
                success = True
                for pt in escape_path:
                    success = self._navigate_to(pt[0], pt[1])
                    if success:
                        self._visited_waypoints.append(pt)
                    else:
                        break
                return success
            else:
                self.get_logger().info(
                    f"  No RCG path – Nav2 Jump-to-Goal to "
                    f"({goal_node.x:.2f}, {goal_node.y:.2f})"
                )
                success = self._navigate_to(goal_node.x, goal_node.y)
                if success:
                    self._visited_waypoints.append((goal_node.x, goal_node.y))
                return success
        else:
            self.get_logger().info(
                f"  -> Navigating to ({goal_node.x:.2f}, {goal_node.y:.2f})"
            )
            success = self._navigate_to(goal_node.x, goal_node.y)
            if success:
                self._visited_waypoints.append((goal_node.x, goal_node.y))
            return success

    def _post_navigation_update(self, goal_id: int) -> bool:
        """Process result after navigation. Returns whether to continue."""
        if goal_id not in self.rcg.nodes:
            self.get_logger().warn(f"Goal node {goal_id} not found")
            return False
        self.rcg.set_node_state(goal_id, NodeState.CLOSED)
        self._current_node_id = goal_id
        return True

    def _handle_failed_navigation(self, goal_id: int) -> bool:
        """Handle navigation failure. Returns whether to continue."""
        self._consecutive_nav_failures += 1
        self.get_logger().warn(
            f"  Navigation failed ({self._consecutive_nav_failures}x)"
        )

        if self._consecutive_nav_failures >= 3:
            self.get_logger().warn(
                "  Multiple nav failures - triggering relocalization!"
            )
            self._trigger_relocalization()
            self._consecutive_nav_failures = 0

        if goal_id in self.rcg.nodes:
            self.rcg.set_node_state(goal_id, NodeState.CLOSED)
        return False

    def _check_coverage_complete(self) -> Optional[bool]:
        """Check if coverage is complete. Returns True if complete, None if continuing."""
        if not self.rcg.num_open:
            if self._has_reachable_unexplored():
                self.get_logger().info(
                    "  All RCG nodes closed but unexplored areas remain – continuing"
                )
                self.sampler._prune_distant_cells(self.robot_x, self.robot_y)
                return None
            self.get_logger().info("All nodes visited – coverage complete!")
            self._coverage_complete = True
            return True
        return None

    # ==================================================================
    # Navigation helper
    # ==================================================================
    def _navigate_to(self, x: float, y: float) -> bool:
        """Send a NavigateToPose goal and block until done or timeout."""
        if self._collision_detected:
            self.get_logger().info(
                "Collision flag set – relocalizing before navigation"
            )
            self._trigger_relocalization()

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = PoseStamped()
        goal_msg.pose.header.frame_id = "map"
        # A stamp of 0 tells TF/Nav2 to use the most recent transform.
        # This prevents "Extrapolation into the past" errors for long-running goals
        # that exceed the TF buffer's cache length (~10 seconds).
        goal_msg.pose.header.stamp.sec = 0
        goal_msg.pose.header.stamp.nanosec = 0
        goal_msg.pose.pose.position.x = x
        goal_msg.pose.pose.position.y = y
        goal_msg.pose.pose.position.z = 0.0

        dx = x - self.robot_x
        dy = y - self.robot_y
        initial_dist = math.hypot(dx, dy)
        if initial_dist <= self.wp_tolerance:
            return True
        yaw = math.atan2(dy, dx)
        goal_msg.pose.pose.orientation = self._yaw_to_quaternion(yaw)

        self._nav_active = True
        future = self._nav_client.send_goal_async(goal_msg)

        # Wait for goal acceptance — main executor handles callbacks; use Event
        accept_event = threading.Event()
        future.add_done_callback(lambda f: accept_event.set())
        t0 = time.time()
        while rclpy.ok() and self._running:
            if accept_event.wait(timeout=0.1):
                break
            if time.time() - t0 > 10.0:
                self.get_logger().warn("Nav2 goal acceptance timeout")
                self._nav_active = False
                return False

        goal_handle = future.result()
        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().warn("Nav2 goal rejected")
            self._nav_active = False
            return False

        # Wait for result — main executor handles callbacks; use Event
        result_future = goal_handle.get_result_async()
        result_event = threading.Event()
        result_future.add_done_callback(lambda f: result_event.set())
        t0 = time.time()
        timed_out = False
        while rclpy.ok() and self._running:
            if result_event.wait(timeout=0.1):
                break

            # --- Swath Coverage Optimization (Continuous Pruning) ---
            # Mark the area around the robot as 'sampled' so no new nodes
            # spawn in its wake during long jumps.
            self.sampler.mark_covered(self.robot_x, self.robot_y, self.rc)

            # Mark existing nodes we pass near as CLOSED so we don't
            # redundantly visit them later.
            self.rcg.close_nearby_nodes(self.robot_x, self.robot_y, self.rc)
            # --------------------------------------------------------

            # Check for mid-navigation collision
            if self._collision_detected:
                self.get_logger().warn("Collision during navigation – cancelling goal")
                try:
                    goal_handle.cancel_goal_async()
                except Exception:
                    pass
                self._nav_active = False
                self._trigger_relocalization()
                return False

            if time.time() - t0 > self.nav_timeout:
                self.get_logger().warn("Nav2 navigation timeout – cancelling goal")
                timed_out = True
                try:
                    goal_handle.cancel_goal_async()
                except Exception:
                    pass
                break

        if timed_out:
            cancel_deadline = time.time() + 2.0
            while (
                rclpy.ok()
                and self._running
                and not result_future.done()
                and time.time() < cancel_deadline
            ):
                result_event.wait(timeout=0.1)

        self._nav_active = False
        dist = math.hypot(self.robot_x - x, self.robot_y - y)
        if not result_future.done():
            return dist <= self.wp_tolerance

        result = result_future.result()
        status = result.status if result is not None else GoalStatus.STATUS_UNKNOWN
        if status == GoalStatus.STATUS_SUCCEEDED:
            return True
        return dist <= self.wp_tolerance

    def _execute_tsp_plan(self, tsp_plan: TSPPlan) -> bool:
        self._publish_tsp_plan(tsp_plan)
        for waypoint in tsp_plan.waypoints:
            success = self._navigate_to(waypoint.x, waypoint.y)
            if not success:
                self._clear_tsp_plan()
                return False
            self._visited_waypoints.append((waypoint.x, waypoint.y))

            # Mark nearby nodes as closed (swath monitoring)
            self.rcg.close_nearby_nodes(waypoint.x, waypoint.y, self.rc)

            # 1. First, mark the waypoint's explicit node if it has one.
            if waypoint.node_id is not None and waypoint.node_id in self.rcg.nodes:
                self.rcg.set_node_state(waypoint.node_id, NodeState.CLOSED)
                self._current_node_id = waypoint.node_id

            # 2. Also check for any nearby nodes that weren't explicitly
            # tagged (common for appended coverage hole waypoints).
            for node in self.rcg.nodes.values():
                if node.state == NodeState.OPEN:
                    dist = math.hypot(node.x - waypoint.x, node.y - waypoint.y)
                    if dist <= self.wp_tolerance:
                        self.rcg.set_node_state(node.id, NodeState.CLOSED)
                        self._current_node_id = node.id

        self._clear_tsp_plan()
        return True

    def _snap_to_nearest_node(self):
        """After relocalization, snap current node to nearest RCG node."""
        best_id = None
        best_dist = float("inf")
        for nid, node in self.rcg.nodes.items():
            d = math.hypot(node.x - self.robot_x, node.y - self.robot_y)
            if d < best_dist:
                best_dist = d
                best_id = nid
        if best_id is not None and best_dist < self.rd:
            self._current_node_id = best_id
            self.get_logger().info(
                f"  Snapped to nearest RCG node {best_id} (dist={best_dist:.2f}m)"
            )

    def _sync_current_node_to_robot(self, force_new: bool = False):
        """Attach the planner state to the robot's current lap/node."""
        best_id = None
        best_dist = float("inf")
        for nid, node in self.rcg.nodes.items():
            d = math.hypot(node.x - self.robot_x, node.y - self.robot_y)
            if d < best_dist:
                best_dist = d
                best_id = nid

        if not force_new and best_id is not None and best_dist <= self.w * 0.75:
            self._current_node_id = best_id
            self.rcg.set_node_state(best_id, NodeState.CLOSED)
            return

        lap_index, lap_position = self.sampler.lap_coordinates(
            self.robot_x, self.robot_y
        )
        node = self.rcg.add_node(
            self.robot_x, self.robot_y, lap_index=lap_index, lap_position=lap_position
        )
        self.rcg.set_node_state(node.id, NodeState.CLOSED)
        self.rcg._connect_node(node.id)
        self._current_node_id = node.id

    def _write_trajectory_csv(self):
        """Persist visited waypoints for offline inspection."""
        if not self._visited_waypoints:
            return
        out_path = FilePath.home() / "c_star_trajectory.csv"
        try:
            with out_path.open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["index", "x", "y"])
                for idx, (x, y) in enumerate(self._visited_waypoints):
                    writer.writerow([idx, f"{x:.4f}", f"{y:.4f}"])
            self.get_logger().info(f"Trajectory CSV written to {out_path}")
        except Exception as exc:
            self.get_logger().warn(f"Failed to write trajectory CSV: {exc}")

    @staticmethod
    def _yaw_to_quaternion(yaw: float) -> Quaternion:
        q = Quaternion()
        q.w = math.cos(yaw / 2.0)
        q.z = math.sin(yaw / 2.0)
        return q

    # ==================================================================
    # Visualisation
    def _mark_covered_cb(self):
        """Continuously stamp robot physical position into Volumetric Memory."""
        if self._running and self._odom_received and self.ogm.ready:
            self.ogm.mark_covered(self.robot_x, self.robot_y, self.rc)

    # ==================================================================
    def _publish_markers(self):
        """Publish RCG nodes and edges as RViz markers."""
        self._auto_close_nodes()
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        clear = Marker()
        clear.header.frame_id = "map"
        clear.header.stamp = stamp
        clear.ns = "rcg"
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)

        nodes_snapshot = list(self.rcg.nodes.values())
        edges_snapshot = list(self.rcg.edges)
        visited_snapshot = list(self._visited_waypoints)

        for node in nodes_snapshot:
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "rcg_nodes"
            m.id = node.id
            m.type = Marker.SPHERE
            m.action = Marker.ADD
            m.pose.position.x = node.x
            m.pose.position.y = node.y
            m.pose.position.z = 0.15
            m.scale.x = m.scale.y = m.scale.z = 0.08
            if node.state == NodeState.OPEN:
                m.color = ColorRGBA(r=0.2, g=0.9, b=0.2, a=0.9)
            else:
                m.color = ColorRGBA(r=0.9, g=0.2, b=0.2, a=0.7)
            ma.markers.append(m)

        edge_marker = Marker()
        edge_marker.header.frame_id = "map"
        edge_marker.header.stamp = stamp
        edge_marker.ns = "rcg_edges"
        edge_marker.id = 999999
        edge_marker.type = Marker.LINE_LIST
        edge_marker.action = Marker.ADD
        edge_marker.scale.x = 0.02
        edge_marker.color = ColorRGBA(r=0.5, g=0.5, b=1.0, a=0.5)
        for a, b in edges_snapshot:
            na = self.rcg.nodes.get(a)
            nb = self.rcg.nodes.get(b)
            if na and nb:
                edge_marker.points.append(Point(x=na.x, y=na.y, z=0.12))
                edge_marker.points.append(Point(x=nb.x, y=nb.y, z=0.12))
        if edge_marker.points:
            ma.markers.append(edge_marker)

        cur = self.rcg.nodes.get(self._current_node_id)
        if cur:
            m = Marker()
            m.header.frame_id = "map"
            m.header.stamp = stamp
            m.ns = "current"
            m.id = 0
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.pose.position.x = cur.x
            m.pose.position.y = cur.y
            m.pose.position.z = 0.3
            m.scale.x = 0.3
            m.scale.y = 0.08
            m.scale.z = 0.08
            m.color = ColorRGBA(r=0.0, g=0.5, b=1.0, a=1.0)
            ma.markers.append(m)

        self.marker_pub.publish(ma)

        path_msg = NavPath()
        path_msg.header.frame_id = "map"
        path_msg.header.stamp = stamp
        for wx, wy in visited_snapshot:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = wx
            ps.pose.position.y = wy
            path_msg.poses.append(ps)
        self.path_pub.publish(path_msg)

    def _publish_tsp_plan(self, tsp_plan: TSPPlan):
        """Show the upcoming TSP trajectory in RViz (Gold/Yellow)."""
        ma = MarkerArray()
        stamp = self.get_clock().now().to_msg()

        m = Marker()
        m.header.frame_id = "map"
        m.header.stamp = stamp
        m.ns = "tsp_plan"
        m.id = 0
        m.type = Marker.LINE_STRIP
        m.action = Marker.ADD
        m.scale.x = 0.04
        m.color = ColorRGBA(r=1.0, g=0.8, b=0.0, a=0.8)  # Gold

        # Start the line from the robot's current position
        m.points.append(Point(x=self.robot_x, y=self.robot_y, z=0.2))

        for wp in tsp_plan.waypoints:
            m.points.append(Point(x=wp.x, y=wp.y, z=0.2))

        ma.markers.append(m)
        self.tsp_marker_pub.publish(ma)

    def _auto_close_nodes(self):
        """
        Mark nodes as CLOSED if they are within the robot's
        effective coverage radius.
        """
        for node in self.rcg.nodes.values():
            if node.state == NodeState.OPEN:
                dist = math.hypot(node.x - self.robot_x, node.y - self.robot_y)
                if dist <= self.rc:  # or self.wp_tolerance
                    self.rcg.set_node_state(node.id, NodeState.CLOSED)
                    self._current_node_id = node.id

    def _clear_tsp_plan(self):
        ma = MarkerArray()
        m = Marker()
        m.header.frame_id = "map"
        m.ns = "tsp_plan"
        m.id = 0
        m.action = Marker.DELETE
        ma.markers.append(m)
        self.tsp_marker_pub.publish(ma)

    def _publish_status(self):
        total = len(self.rcg.nodes) or 1
        closed = len(self.rcg.closed_nodes)
        pct = 100.0 * closed / total

        reloc_str = ""
        if self._relocalizing:
            reloc_str = " | RELOCALIZING"
        elif self._collision_detected:
            reloc_str = " | COLLISION"

        status = String()
        if self._coverage_complete:
            status.data = f"COMPLETE | {closed}/{total} nodes | 100%"
        elif self._running:
            status.data = (
                f"RUNNING  | iter {self._iteration} | "
                f"{closed}/{total} nodes ({pct:.0f}%)"
                f"{reloc_str}"
            )
        else:
            status.data = "IDLE"
        self.status_pub.publish(status)


def main(args=None):
    rclpy.init(args=args)
    node = CStarNode()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node._flush_trajectory_on_shutdown()
        except Exception:
            pass
        try:
            if rclpy.ok():
                node.destroy_node()
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
