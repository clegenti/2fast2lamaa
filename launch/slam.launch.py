# SLAM: lidar_scan_odometry, gp_map with submaps and the pose graph (loop closures between the submaps).
#   ros2 launch ffastllamaa slam.launch.py sensor_config:=<name or path> [params_file:=<path>] [map_path:=<dir>/]
#       [rviz:=true] [bag_path:=<bag>]
# The sensor config needs a submap_length > 0. gp_map writes the scans (write_scans), which the pose graph uses.
import os
import sys

from launch import LaunchDescription
from launch.actions import OpaqueFunction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffastllamaa_config as fc


def setup(context):
    sensor = fc.readSensorConfig(context)
    if float(sensor['submap_length']) <= 0.0:
        raise ValueError(f"slam.launch.py needs submaps: set a submap_length > 0 in the sensor config "
                         f"(it is {sensor['submap_length']})")
    params = fc.readParams(context)
    return [
        fc.odometryNode(context, sensor, params),
        fc.gpMapNode(context, sensor, params, {'write_scans': True}),
        fc.poseGraphNode(params),
    ] + fc.vizNodes(context, sensor)


def generate_launch_description():
    return LaunchDescription(fc.commonArguments() + [OpaqueFunction(function=setup)])
