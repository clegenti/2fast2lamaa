"""Shared by odometry.launch.py, slam.launch.py and localization.launch.py: reads the sensor config
(config/sensors/*.yaml) and the parameter file (config/parameters.yaml) and builds the nodes.

The parameters of each node are, in order of precedence (the last wins): the parameter file, the ones derived
from the sensor config, and the ones a launch file imposes (e.g. localization_only)."""
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

kPackage = 'ffastllamaa'
kShare = get_package_share_directory(kPackage)

kRequired = ('lidar_topic', 'imu_topic', 'calib_position', 'calib_rotation', 'min_range', 'max_range')
kOptional = {
    'unsorted_pc': False,
    'key_framing': False,
    'submap_length': -1.0,
    'free_space_carving': False,
    'force_edges': False,
    'voxel_size': None,         # None: the one of the parameter file
    'minimum_intensity': None,  # None: the one of the parameter file
    'acc_in_m_per_s2': True,
    'invert_imu': False,
    'acc_std': 0.02,
    'gyr_std': 0.005,
    'gravity': 9.81,
    'rviz_flip': False,
}


def commonArguments():
    """The launch arguments of the three launch files."""
    return [
        # Name of a file of config/sensors (without .yaml) or path to a sensor config
        DeclareLaunchArgument('sensor_config'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(kShare, 'config', 'parameters.yaml')),
        DeclareLaunchArgument('map_path', default_value=os.path.join(kShare, 'maps') + '/'),
        DeclareLaunchArgument('rviz', default_value='true'),
        # Offline: the odometry reads this bag itself (no frame dropped, as fast as it computes) and the launch
        # stops at its end
        DeclareLaunchArgument('bag_path', default_value=''),
    ]


def arg(context, name):
    return LaunchConfiguration(name).perform(context)


def boolArg(context, name):
    value = arg(context, name).lower()
    if value not in ('true', 'false'):
        raise ValueError(f"launch argument {name} must be true or false, not '{value}'")
    return value == 'true'


def readSensorConfig(context):
    name = arg(context, 'sensor_config')
    path = name if os.path.isfile(name) else os.path.join(kShare, 'config', 'sensors', name + '.yaml')
    if not os.path.isfile(path):
        raise FileNotFoundError(f"sensor config '{name}' is neither a file nor one of {os.path.join(kShare, 'config', 'sensors')}")
    with open(path) as f:
        config = yaml.safe_load(f) or {}
    unknown = set(config) - set(kRequired) - set(kOptional)
    if unknown:
        raise KeyError(f"unknown fields in the sensor config {path}: {sorted(unknown)}")
    missing = [k for k in kRequired if k not in config]
    if missing:
        raise KeyError(f"missing fields in the sensor config {path}: {missing}")
    return {**kOptional, **config}


def readParams(context):
    with open(arg(context, 'params_file')) as f:
        params = yaml.safe_load(f) or {}
    return {node: (params.get(node) or {}).get('ros__parameters', {}) for node in ('lidar_scan_odometry', 'gp_map', 'pose_graph')}


def imuParams(sensor):
    return {
        'acc_in_m_per_s2': sensor['acc_in_m_per_s2'],
        'invert_imu': sensor['invert_imu'],
        'acc_std': float(sensor['acc_std']),
        'gyr_std': float(sensor['gyr_std']),
    }


def odometryNode(context, sensor, params):
    map_path = arg(context, 'map_path')
    p = {
        'min_range': float(sensor['min_range']),
        'max_range': float(sensor['max_range']),
        'calib_px': float(sensor['calib_position'][0]),
        'calib_py': float(sensor['calib_position'][1]),
        'calib_pz': float(sensor['calib_position'][2]),
        'calib_rx': float(sensor['calib_rotation'][0]),
        'calib_ry': float(sensor['calib_rotation'][1]),
        'calib_rz': float(sensor['calib_rotation'][2]),
        'unsorted_pc': sensor['unsorted_pc'],
        'force_edges': sensor['force_edges'],
        'g': float(sensor['gravity']),
        **imuParams(sensor),
        'bag_path': arg(context, 'bag_path'),
        'bag_acc_topic': sensor['imu_topic'],
        'bag_lidar_topic': sensor['lidar_topic'],
        'trajectory_path': os.path.join(map_path, 'trajectory_odom.csv'),
    }
    if sensor['voxel_size'] is not None:
        p['feature_voxel_size'] = float(sensor['voxel_size'])
    if sensor['minimum_intensity'] is not None:
        p['minimum_intensity'] = float(sensor['minimum_intensity'])
    return Node(
        package=kPackage,
        executable='lidar_scan_odometry',
        name='lidar_scan_odometry',
        remappings=[
            ('/imu/acc', sensor['imu_topic']),
            ('/imu/gyr', sensor['imu_topic']),
            ('/lidar_raw_points', sensor['lidar_topic']),
        ],
        parameters=[params['lidar_scan_odometry'], p],
        output='screen',
        on_exit=Shutdown(),
    )


def gpMapNode(context, sensor, params, imposed):
    p = {
        'min_range': float(sensor['min_range']),
        'key_framing': sensor['key_framing'],
        'submap_length': float(sensor['submap_length']),
        'map_path': arg(context, 'map_path'),
        'imu_estimator_gravity_norm': float(sensor['gravity']),
        **imuParams(sensor),
    }
    if not sensor['free_space_carving']:
        p['free_space_carving_radius'] = -1.0
    if sensor['voxel_size'] is not None:
        p['voxel_size'] = float(sensor['voxel_size'])
    return Node(
        package=kPackage,
        executable='gp_map',
        name='gp_map',
        remappings=[
            ('/points_input', '/lidar_scan_undistorted'),
            ('/pose_input', '/undistortion_pose'),
            ('/gp_map/acc', sensor['imu_topic']),
            ('/gp_map/gyr', sensor['imu_topic']),
            ('/twist', '/start_of_scan_twist'),
        ],
        parameters=[params['gp_map'], p, imposed],
        output='screen',
        on_exit=Shutdown(),
    )


def poseGraphNode(params):
    return Node(
        package=kPackage,
        executable='pose_graph',
        name='pose_graph',
        parameters=[params['pose_graph']],
        output='screen',
        emulate_tty=True,
        on_exit=Shutdown(),
    )


def vizNodes(context, sensor):
    nodes = [Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--x', '0', '--y', '0', '--z', '0', '--yaw', '0', '--pitch', '0',
                   '--roll', '3.14' if sensor['rviz_flip'] else '0', '--frame-id', 'map', '--child-frame-id', 'map_viz'],
    )]
    if boolArg(context, 'rviz'):
        nodes.append(Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', os.path.join(kShare, 'cfg', 'rviz_config.rviz')],
        ))
    return nodes
