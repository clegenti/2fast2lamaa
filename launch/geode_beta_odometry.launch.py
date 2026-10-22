# GEODE dataset, device beta: Ouster OS1-64 and its internal IMU (the bags converted by
# scripts/geode_to_ros2bags_lidar_imu.py). The IMU noise is the Xsens MTi-30 one of the dataset's
# beta_config.yaml (none is given for the Ouster IMU).
# Launch arguments: map_path, use_imu_estimator, use_priors, rviz, intensity, voxel_size, registration_max_range (gp_map), velocity_prior_std, bag_path, gp_map.
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.actions import Shutdown
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_prefix


min_range = float(1.0)
max_range = float(150.0)
voxel_size = float(0.15)

key_framing = False

imu_topic = '/ouster/imu'
lidar_topic = '/ouster/points'

# T_IMU_LiDAR of the Ouster (its internal IMU), from imu_to_sensor_transform of the dataset's metadata_beta.json
# (the points are in the os_sensor frame): p_imu = R p_lidar + t, R as a rotation vector
calib_p = [-0.006253, 0.011775, -0.007645]
calib_r = [0.0, 0.0, 0.0]
# Xsens noise of beta_config.yaml
acc_std = 1.1118983704388789e-02
gyr_std = 9.6134865171113148e-03


def generate_launch_description():
    rviz_file = PathJoinSubstitution([FindPackageShare("ffastllamaa"), "cfg", "rviz_config.rviz"])
    return LaunchDescription([
        DeclareLaunchArgument('map_path', default_value=get_package_prefix('ffastllamaa') + "/share/ffastllamaa/maps/"),
        DeclareLaunchArgument('use_imu_estimator', default_value='false'),
        DeclareLaunchArgument('use_priors', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='true'),
        # Intensity features (use_intensity of the odometry; gp_map uses them whenever it gets them)
        DeclareLaunchArgument('intensity', default_value='true'),
        # Offline: the odometry reads this bag itself (no frame dropped, as fast as it computes) and the launch
        # stops at its end; the odometry poses go to map_path/trajectory_odom.csv
        DeclareLaunchArgument('bag_path', default_value=''),
        # gp_map (false: the odometry alone)
        DeclareLaunchArgument('gp_map', default_value='true'),
        # Binary dump of the point-to-point features and associations (scripts/feature_eval.py), '' for none
        DeclareLaunchArgument('feature_dump_path', default_value=''),
        # Prior on the velocity at the start of each odometry window (std in m/s, <= 0: off)
        DeclareLaunchArgument('velocity_prior_std', default_value='0.1'),
        # Voxel size of both the odometry features and the GP map (m)
        DeclareLaunchArgument('voxel_size', default_value=str(voxel_size)),
        DeclareLaunchArgument('registration_max_range', default_value='-1.0'),
        Node(
            package='ffastllamaa',
            executable='lidar_scan_odometry',
            name='lidar_scan_odometry',
            remappings=[
                ('/imu/acc', imu_topic),
                ('/imu/gyr', imu_topic),
                ('/lidar_raw_points', lidar_topic)
            ],
            parameters=[
                {'dense_pc_output': False},
                {'min_range': min_range},
                {'max_range': max_range},
                {'feature_voxel_size': ParameterValue(LaunchConfiguration('voxel_size'), value_type=float)},
                {"max_associations_per_type": 1000},
                {"planar_only": False},
                {"g": 9.81},
                {"mode": "imu"},
                {"acc_std": acc_std},
                {"gyr_std": gyr_std},

                {"acc_in_m_per_s2": True},
                {"invert_imu": False},

                {"calib_px": calib_p[0]},
                {"calib_py": calib_p[1]},
                {"calib_pz": calib_p[2]},
                {"calib_rx": calib_r[0]},
                {"calib_ry": calib_r[1]},
                {"calib_rz": calib_r[2]},

                # The Ouster driver gives the points column by column, not in time order
                {"unsorted_pc": True},

                {"use_priors": LaunchConfiguration('use_priors')},

                {"use_intensity": LaunchConfiguration('intensity')},
                {"bag_path": LaunchConfiguration('bag_path')},
                {"feature_dump_path": LaunchConfiguration('feature_dump_path')},
                {"bag_acc_topic": imu_topic},
                {"bag_lidar_topic": lidar_topic},
                {"trajectory_path": PathJoinSubstitution([LaunchConfiguration('map_path'), 'trajectory_odom.csv'])},
                {"velocity_prior_std": ParameterValue(LaunchConfiguration('velocity_prior_std'), value_type=float)},
                # Weak geometry of each scan (lice/scan_observability.h), next to the map
                {"scan_observability_log_path": PathJoinSubstitution([LaunchConfiguration('map_path'), 'scan_observability.csv'])},
            ],
            output='screen',
            on_exit=Shutdown(),
        ),
        Node(
            package='ffastllamaa',
            executable='gp_map',
            name='gp_map',
            condition=IfCondition(LaunchConfiguration('gp_map')),
            remappings=[
                ('/points_input', '/lidar_scan_undistorted'),
                ('/pose_input', '/undistortion_pose'),
                ('/gp_map/acc', imu_topic),
                ('/gp_map/gyr', imu_topic),
                ('/twist', '/start_of_scan_twist')
            ],
            parameters=[
                {"voxel_size": ParameterValue(LaunchConfiguration('voxel_size'), value_type=float)},
                {"max_num_pts_for_registration": 2000},
                {"key_framing": key_framing},
                {"min_range": min_range},
                # Free space carving (<= 0.0 to disable it)
                {"free_space_carving_radius": float(-50)},
                {"map_path": LaunchConfiguration('map_path')},
                {"submap_length": -200.0},
                {"register": True},
                #{"loss_function_scale": 0.5},

                {"acc_in_m_per_s2": True},
                {"invert_imu": False},
                {"acc_std": acc_std},
                {"gyr_std": gyr_std},
                {"use_imu_estimator": LaunchConfiguration('use_imu_estimator')},
                {"registration_max_range": ParameterValue(LaunchConfiguration('registration_max_range'), value_type=float)},
                # Observability of each registration (lidar information eigenvalues)
                {"observability_log_path": PathJoinSubstitution([LaunchConfiguration('map_path'), 'observability.csv'])},
            ],
            output='screen',
            on_exit=Shutdown()
        ),
        Node(package="tf2_ros",
             executable="static_transform_publisher",
             arguments=["--x", "0", "--y", "0", "--z", "0", "--yaw", "0", "--pitch", "0", "--roll", "0", "--frame-id", "map", "--child-frame-id", "map_viz"]),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', rviz_file],
            condition=IfCondition(LaunchConfiguration('rviz')),
        )
    ])
