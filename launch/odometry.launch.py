# Lidar-inertial odometry and mapping: lidar_scan_odometry and gp_map.
#   ros2 launch ffastllamaa odometry.launch.py sensor_config:=<name or path> [params_file:=<path>] [map_path:=<dir>/]
#       [rviz:=true] [bag_path:=<bag>] [gp_map:=true]
# The sensor config is the name of a file of config/sensors (e.g. boreas) or the path to one, and the parameter
# file defaults to config/parameters.yaml (see the two for the parameters).
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffastllamaa_config as fc


def setup(context):
    sensor = fc.readSensorConfig(context)
    params = fc.readParams(context)
    nodes = [fc.odometryNode(context, sensor, params)]
    if fc.boolArg(context, 'gp_map'):
        nodes.append(fc.gpMapNode(context, sensor, params, {}))
    return nodes + fc.vizNodes(context, sensor)


def generate_launch_description():
    return LaunchDescription(fc.commonArguments() + [
        # false: the odometry alone (its poses in map_path/trajectory_odom.csv)
        DeclareLaunchArgument('gp_map', default_value='true'),
        OpaqueFunction(function=setup),
    ])
