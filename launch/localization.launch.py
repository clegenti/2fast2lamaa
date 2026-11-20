# Localization in a map built by odometry.launch.py or slam.launch.py: lidar_scan_odometry and gp_map in
# localization_only mode (no map update, no free-space carving).
#   ros2 launch ffastllamaa localization.launch.py sensor_config:=<name or path> map_path:=<map dir>/
#       [params_file:=<path>] [using_submaps:=true] [reverse_path:=false] [rviz:=true] [bag_path:=<bag>]
# Use the sensor config of the mapping. The initial pose in the map is in the parameter file (init_pose_*).
# gp_map writes its trajectory in map_path.
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ffastllamaa_config as fc


def setup(context):
    sensor = fc.readSensorConfig(context)
    params = fc.readParams(context)
    imposed = {
        'localization_only': True,
        'using_submaps': fc.boolArg(context, 'using_submaps'),
        'reverse_path': fc.boolArg(context, 'reverse_path'),
        'free_space_carving_radius': -1.0,
        'write_scans': False,
    }
    return [
        fc.odometryNode(context, sensor, params),
        fc.gpMapNode(context, sensor, params, imposed),
    ] + fc.vizNodes(context, sensor)


def generate_launch_description():
    return LaunchDescription(fc.commonArguments() + [
        # The map is a topometric one (submaps)
        DeclareLaunchArgument('using_submaps', default_value='true'),
        # The path of the map is traversed in the reverse direction of the mapping (with submaps)
        DeclareLaunchArgument('reverse_path', default_value='false'),
        OpaqueFunction(function=setup),
    ])
