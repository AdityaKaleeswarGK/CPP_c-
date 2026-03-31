"""
gaden_map_bridge: converts GADEN's 3D occupancy grid to a 2D OccupancyGrid on /map.

Calls /gaden_environment/occupancyMap3D, collapses the Z axis (any occupied Z cell → 2D
occupied), and publishes on /map with TRANSIENT_LOCAL QoS so map_server, AMCL, and the
Nav2 static_layer all receive it even if they start later.

Optionally saves the result as .pgm + .yaml files (standard ROS map_server format) so
BasicSim and map_server can load the map on future runs without needing this node.

GADEN 3D array index: x + y*nx + z*nx*ny
nav_msgs/OccupancyGrid: row-major, x varies fastest, 0=free, 100=occupied
.pgm pixel convention: 0=black=occupied, 254=white=free, 205=gray=unknown
Image Y is flipped relative to map Y (image row 0 = map top = max Y).
"""

import os
import struct

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy

from nav_msgs.msg import OccupancyGrid
from gaden_msgs.srv import Occupancy


class GadenMapBridge(Node):
    def __init__(self):
        super().__init__('gaden_map_bridge')

        # Optional: save the map to disk (for BasicSim + map_server reuse)
        self._save_path = self.declare_parameter('save_map_path', '').value

        latched_qos = QoSProfile(
            depth=1,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE,
        )
        self._pub = self.create_publisher(OccupancyGrid, '/map', latched_qos)
        self._map_msg = None

        self._client = self.create_client(Occupancy, '/gaden_environment/occupancyMap3D')
        self.get_logger().info('Waiting for /gaden_environment/occupancyMap3D ...')
        self._client.wait_for_service()
        self.get_logger().info('Service ready — requesting 3D occupancy grid...')
        future = self._client.call_async(Occupancy.Request())
        future.add_done_callback(self._on_response)

    def _on_response(self, future):
        resp = future.result()
        if resp is None:
            self.get_logger().error('Service call failed')
            return

        nx, ny, nz = resp.num_cells_x, resp.num_cells_y, resp.num_cells_z
        res = float(resp.resolution)
        occ = resp.occupancy  # uint8[], index = x + y*nx + z*nx*ny

        self.get_logger().info(f'3D grid: {nx}x{ny}x{nz} cells @ {res:.3f}m — projecting to 2D...')

        # Collapse Z: mark 2D cell occupied if any Z slice is occupied
        data = [0] * (nx * ny)
        for y in range(ny):
            for x in range(nx):
                base2d = x + y * nx
                for z in range(nz):
                    if occ[base2d + z * nx * ny] > 0:
                        data[base2d] = 100
                        break

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = res
        msg.info.width = nx
        msg.info.height = ny
        msg.info.origin.position.x = float(resp.origin.x)
        msg.info.origin.position.y = float(resp.origin.y)
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = data
        self._map_msg = msg

        self._pub.publish(msg)
        self.get_logger().info(
            f'Published /map {nx}x{ny}, origin=({resp.origin.x:.2f},{resp.origin.y:.2f})'
        )

        if self._save_path:
            self._save_to_disk(msg, nx, ny, res,
                               float(resp.origin.x), float(resp.origin.y))

        # Republish periodically for any late-joining subscribers
        self.create_timer(5.0, self._republish)

    def _save_to_disk(self, msg, nx, ny, res, origin_x, origin_y):
        """Save map as .pgm + .yaml in standard ROS map_server format."""
        pgm_path  = self._save_path + '.pgm'
        yaml_path = self._save_path + '.yaml'
        pgm_name  = os.path.basename(pgm_path)

        # Build pixel array: image row 0 = max Y (flip Y vs OccupancyGrid)
        # OccupancyGrid row y=0 is at origin_y (bottom), y=ny-1 is at top
        # .pgm row 0 is at image top → row 0 corresponds to grid row ny-1
        pixels = bytearray(nx * ny)
        for y in range(ny):
            img_row = ny - 1 - y  # flip
            for x in range(nx):
                val = msg.data[x + y * nx]
                if val == 100:
                    pixels[x + img_row * nx] = 0    # occupied → black
                else:
                    pixels[x + img_row * nx] = 254  # free → white

        # Write binary PGM (P5)
        with open(pgm_path, 'wb') as f:
            f.write(f'P5\n{nx} {ny}\n255\n'.encode())
            f.write(bytes(pixels))

        # Write YAML metadata
        with open(yaml_path, 'w') as f:
            f.write(f'image: {pgm_name}\n')
            f.write( 'mode: trinary\n')
            f.write(f'resolution: {res}\n')
            f.write(f'origin: [{origin_x}, {origin_y}, 0.0]\n')
            f.write( 'negate: 0\n')
            f.write( 'occupied_thresh: 0.65\n')
            f.write( 'free_thresh: 0.25\n')

        self.get_logger().info(f'Map saved: {pgm_path}  {yaml_path}')

    def _republish(self):
        if self._map_msg is not None:
            self._map_msg.header.stamp = self.get_clock().now().to_msg()
            self._pub.publish(self._map_msg)


def main(args=None):
    rclpy.init(args=args)
    node = GadenMapBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
