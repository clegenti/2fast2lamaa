# Nodes: topics and parameters

The topics, frames and parameters of the `lidar_scan_odometry` and `gp_map` nodes. The defaults below are the ones of
the nodes, used when a parameter is not given. The launch files (see the [README](../README.md#launching-2fast-2lamaa))
pass them `config/parameters.yaml`, which sets some of them differently (e.g. `feature_voxel_size` and `voxel_size` 0.20,
`use_advanced_features` true), and the parameters derived from the sensor config.


## lidar_odometry node topics and parameters

The most important step to run 2Fast-2Lamaa is to provide the correct topic remapping for the lidar and IMU data, and to set the extrinsic calibration between the two sensors (with the launch files, both come from the [sensor config](../README.md#sensor-config)).

#### Topics and Frames

| Input Topics | | |
|-------|------|-------------|
| __Topic__ | __Type__ | __Description__ |
| `/imu/acc` | `sensor_msgs/msg/Imu` | Accelerometer measurements from IMU |
| `/imu/gyr` | `sensor_msgs/msg/Imu` | Gyroscope measurements from IMU |
| `/lidar_raw_points` | `sensor_msgs/msg/PointCloud2` | Raw LiDAR point cloud input |
| `/odom_map_correction` | `geometry_msgs/msg/TransformStamped` | Optional, from the `gp_map` node: the `map` to `odom` correction, republished as TF (see the frames below) |


| Output Topics | | |
| -------|------|-------------|
| __Topic__ | __Type__ | __Description__ |
| `/undistortion_delta_transform` | `geometry_msgs/msg/TransformStamped` | Incremental transform between consecutive scans |
| `/undistortion_pose` | `geometry_msgs/msg/TransformStamped` | Current pose in odom frame |
| `/end_of_scan_odom` | `nav_msgs/msg/Odometry` | Full odometry message with pose and twist at end of scan |
| `/end_of_scan_odom_twist` | `geometry_msgs/msg/TwistStamped` | Velocity estimate at end of scan |
| `/start_of_scan_twist` | `geometry_msgs/msg/TwistStamped` | Velocity estimate at the start of the scan |
| `/lidar_scan_undistorted` | `sensor_msgs/msg/PointCloud2` | Motion-compensated point cloud, expressed in the `imu` frame at the scan reference time (the extrinsic calibration is applied during the undistortion) |
| `/lidar_scan_undistorted_dense` | `sensor_msgs/msg/PointCloud2` | Dense motion-compensated point cloud (only if `dense_pc_output` is enabled), same frame as above |
| `/lidar_odometry/associations` | `visualization_msgs/msg/Marker` | Debug, only if `publish_associations` is enabled: one line per data association, coloured by feature type, in the `association_debug` frame |
| `/lidar_odometry/association_source` | `sensor_msgs/msg/PointCloud2` | Debug, only if `publish_associations` is enabled: the projected source features of the registration |
| `/lidar_odometry/association_target` | `sensor_msgs/msg/PointCloud2` | Debug, only if `publish_associations` is enabled: the projected target features of the registration |

Note that the estimated state is the pose of the IMU/body frame, not the pose of the physical LiDAR.
The undistorted point clouds and every published pose are therefore expressed in the `imu` frame.

| Published TF Frames | | |
|--------------|-------------|-------------|
| __Parent Frame__ | __Child Frame__ | __Description__ |
| `map` | `odom` | Map to odom correction (if `/odom_map_correction` is received from the `gp_map` node) |
| `odom` | `imu` | Current IMU/body pose estimate |
| `odom` | `imu_head` | IMU/body pose at the end of the scan, with velocity information |
| `imu` | `lidar` | Extrinsic calibration, broadcast once as a static transform (locates the raw LiDAR point clouds) |
| `odom` | `association_debug` | Only if `publish_associations` is enabled: the pose the registration state is anchored at, which is where the association debug topics above are drawn |


#### Required Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `calib_px` | double | X-component of translation extrinsic calibration (meters) |
| `calib_py` | double | Y-component of translation extrinsic calibration (meters) |
| `calib_pz` | double | Z-component of translation extrinsic calibration (meters) |
| `calib_rx` | double | X-component of rotation extrinsic calibration (radians) |
| `calib_ry` | double | Y-component of rotation extrinsic calibration (radians) |
| `calib_rz` | double | Z-component of rotation extrinsic calibration (radians) |

The extrinsic calibration parameters define the pose of the LiDAR expressed in the IMU frame, i.e. the rigid transform that brings points from the LiDAR frame into the IMU frame.
The rotation is expressed as a rotation vector (axis-angle representation).
If you have the transform `T_imu_lidar`, that transforms points from the LiDAR frame to the IMU frame as `p_imu = T_imu_lidar * p_lidar`, then the parameters are defined as:
- `calib_p = T_imu_lidar[0,:3]`
- `calib_r = Log(T_imu_lidar[0:3,0:3])` with `Log` the SO(3) logarithm map.

Here is a python snippet to compute these parameters from a given `T_imu_lidar`:
```python
import numpy as np
from scipy.spatial.transform import Rotation as R

T_imu_lidar = np.array([[...],  # 4x4 transformation matrix
                         [...],
                         [...],
                         [...]])
calib_p = T_imu_lidar[0:3, 3]
R_imu_lidar = T_imu_lidar[0:3, 0:3]
rvec = R.from_matrix(R_imu_lidar).as_rotvec()
calib_rx, calib_ry, calib_rz = rvec
```

#### Algorithm Parameters

| Lidar frontend parameters |  |  |  |
|---------------------|--|--|--|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `min_range` | double | `1.0` | Minimum point range to consider (meters) |
| `max_range` | double | `150.0` | Maximum point range to consider (meters) |
| `min_feature_dist` | double | `0.05` | Minimum distance for feature association (meters) |
| `max_feature_dist` | double | `1.5` | Maximum distance for feature association (meters) |
| `max_feature_range` | double | `max_range` | Maximum range for feature extraction (meters) |
| `feature_voxel_size` | double | `0.3` | Voxel size for (planar) feature downsampling (meters) |
| `force_edges` | bool | `true` | Use the edge features on every scan, not only in the weakly observable sections (with `use_advanced_features`). Significantly improves Boreas tunnel localization; degrades Livox and the GEODE Ouster. The launch files set it from the sensor config (default `false` there) |
| `planar_only` | bool | `false` | Legacy name of `!force_edges` (`force_edges` wins when both are given) |
| `use_advanced_features` | bool | `false` | Extract intensity features and small edges, and flag the scans of the weakly observable sections (e.g. tunnels): there the odometry also uses the edges (without `force_edges`), and `gp_map` registers the intensity features and small edges. `true` in `config/parameters.yaml` |
| `minimum_intensity` | double | `-1.0` | If positive, drop the points whose intensity is below it during feature extraction. A non-positive value disables the test |
| `point_cloud_scale` | double | `1.0` | Scale factor applied to incoming point cloud coordinates in case there is a discrepancy in scale or unit between the LiDAR data and the map |
| `unsorted_pc` | bool | `false` | Indicates if incoming point cloud is unsorted (not ordered by time). If true, the algorithm will handle the point cloud accordingly given a bit more computation burden |
| `broken_channels` | string | `""` | Comma-separated list of LiDAR channels to ignore (e.g., "0,5,10") |
| `point_time_multiplier` | double | `1e-9` | Multiplier to convert point timestamps to seconds (default assumes nanoseconds) |
| `absolute_time` | bool | `false` | Whether point timestamps are absolute (true) or relative to scan start (false) |

| IMU processing parameters |  |  |  |
|---------------------|--|--|--|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `acc_in_m_per_s2` | bool | `true` | Whether accelerometer data is in m/s² (false means in g units) |
| `invert_imu` | bool | `true` | Invert IMU measurements (for different mounting orientations) |

The `gp_map` node reads the same IMU parameters when it is given the IMU (gravity factor and [pose at the IMU rate](#pose-at-the-imu-rate)), but __its default for `invert_imu` is `false`__: set these parameters explicitly to the same values for both nodes. The launch files pass the IMU fields of the sensor config to both nodes for that reason.

| Back-end/estimation parameters |  |  |  |
|---------------------|--|--|--|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `loss_function_scale` | double | `1.0` | Scale parameter for robust loss function |
| `max_associations_per_type` | int | `1000` | Maximum number of feature associations per type |
| `g` | double | `9.80` | Gravitational acceleration magnitude (m/s²) |
| `gyr_std` | double | `0.005` | Assumed gyroscope noise standard deviation (rad/s). __Currently has no effect on the estimate__: it only feeds the uncertainty propagation of the preintegration, and with the LPM preintegration in use the resulting covariance is not read by any residual. The IMU is not a cost term here, it parameterises the state |
| `acc_std` | double | `0.02` | Assumed accelerometer noise standard deviation (m/s²). Same as above: __currently has no effect on the estimate__ |
| `lidar_std` | double | `0.02` | LiDAR point noise standard deviation (meters). Its inverse scales every point-to-plane/point-to-line residual and its jacobian. Since the robust loss is applied to the scaled residual, this is effectively a second handle on where the loss cuts, alongside `loss_function_scale`; it also sets the weight of the LiDAR term relative to the zero-prior on the accelerometer bias |
| `dense_pc_output` | bool | `false` | Enable publishing of dense undistorted point cloud |
| `mode` | string | `imu` | Mode of operation: `imu` (acc. and gyr. preintegration), `gyr` (gyr. preintegration and constant linear velocity model), or `no_imu` (constant linear and angular velocity model) |
| `num_threads` | int | `4` | Number of threads for the Ceres solver. It only reaches the residual/jacobian evaluation: the feature extraction, the kd-tree construction and the association search do not use it |
| `publish_associations` | bool | `false` | Debug: publish the data associations of every registration (see the topics above). Off by default, and it costs nothing when off |



## gp_map node topics and parameters

The `gp_map` node builds and maintains a Gaussian Process-based distance field map from incoming point clouds. It can operate in two modes: **mapping** (building a new map) or **localization** (localizing against an existing map). The node supports optional scan-to-map registration and key-framing for efficient map updates.

__For odometry/mapping__, the `localization_only` parameter should be set to `false` (default).
In that case, the parameter `submap_length` can be set to a positive value to enable topometric mapping (submap-based) or kept to a negative value to build a global map.

__For pure localization__, the `localization_only` parameter should be set to `true`.
In that case, the parameter `using_submaps` can be set to `true` to enable topometric localization (submap-based) or kept to `false` to use a global map.


#### Topics

| Input Topics | | |
|-------|------|-------------|
| __Topic__ | __Type__ | __Description__ |
| `/points_input` | `sensor_msgs/msg/PointCloud2` | The scan to register and add to the map, typically `/lidar_scan_undistorted` from the `lidar_odometry` node |
| `/pose_input` | `geometry_msgs/msg/TransformStamped` | The initial guess for the registration, typically `/undistortion_pose`. Only when `with_init_guess` is `true` (the default), in which case it is __time-synchronized__ with `/points_input`: the two must carry identical stamps or nothing is processed |
| `/gp_map/gyr` | `sensor_msgs/msg/Imu` | Optional gyroscope input, see `/twist` below. Also required by the [pose at the IMU rate](#pose-at-the-imu-rate) |
| `/gp_map/acc` | `sensor_msgs/msg/Imu` | Optional accelerometer input, see `/twist` below. Also required by the [pose at the IMU rate](#pose-at-the-imu-rate) |
| `/twist` | `geometry_msgs/msg/TwistStamped` | Optional body velocity, only accepted with `imu` as its `frame_id`. Together with the two IMU inputs above it estimates the gravity direction and the IMU biases: the velocities at two consecutive registration times, and the preintegration between them, give a gravity measurement. That estimate is stored with the map/submaps and added as a factor to the registration. All three topics are needed — the factor is skipped if the velocity of either time is missing |

| Output Topics | | |
|-------|------|-------------|
| __Topic__ | __Type__ | __Description__ |
| `/map` | `sensor_msgs/msg/PointCloud2` | Current map point cloud (published periodically based on `map_publish_period`) |
| `/odom_map_correction` | `geometry_msgs/msg/TransformStamped` | Transform correction from odom frame to map frame (published during registration) |
| `/scan_to_map_pose` | `geometry_msgs/msg/TransformStamped` | Current scan pose in map frame |
| `/submap_info` | `ffastllamaa/msg/SubmapInfo` | Only with submaps: the ply file, trajectory file, scan folder, resolution and gravity of each submap as it is completed |
| `/imu_rate_odom` | `nav_msgs/msg/Odometry` | Only with `use_imu_estimator`: the pose of the IMU/body frame in the `map` frame at the rate of the IMU, with its velocity (twist expressed in the body frame, angular velocity without the gyroscope bias). See [Pose at the IMU rate](#pose-at-the-imu-rate) |

| Published TF Frames | | |
|--------------|-------------|-------------|
| __Parent Frame__ | __Child Frame__ | __Description__ |
| `map` | `imu_rate` | Only with `use_imu_estimator` and `imu_estimator_publish_tf`: the same pose as `/imu_rate_odom` (the child frame name is set by `imu_estimator_frame`) |

#### Services

| Service | Type | Description |
|---------|------|-------------|
| `/query_dist_field` | `ffastllamaa/srv/QueryDistField` | Query distance values at specified 3D points in the distance field map |

#### Parameters

| Required Parameters | | |
|-----------|------|-------------|
| __Parameter__ | __Type__ | __Description__ |
| `voxel_size` | double | Voxel size for the distance field map (meters) |
| `map_path` | string | Path to directory for saving/loading map data and trajectory |
| `min_range` | double | Minimum range of points to consider from sensor (meters) |

__In localization-only mode with 2Fast-2Lamaa-made maps, the voxel_size parameter should match the one used during mapping.__

| Registration Parameters |  |  |  |
|---------------------|--|--| --|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `localization_only` | bool | `false` | Enable localization-only mode (no map building, requires existing map) |
| `register` | bool | `true` | Enable scan-to-map registration (if false, uses dead-reckoning from input poses) |
| `no_gp` | bool | `false` | Use approximate distance field queries for faster registration (point-to-point, no GP distance field) |
| `loss_function_scale` | double | `5/3*voxel_size` (`1.0` with `use_point_covariances`) | Scale parameter for robust loss function in registration optimization |
| `use_point_covariances` | bool | `false` | Weight the registration with the per-point position covariance of the input cloud, and apply the robust loss to the Mahalanobis distance instead of the euclidean one (see below) |
| `point_covariances_per_iteration` | bool | `true` | Only with `use_point_covariances`: refresh the covariance projection at every evaluation point of the solver, instead of freezing it at the initial guess |
| `use_scale_optimization` | bool | `false` | Estimate a scale of the scans alongside the pose: the points are multiplied by it around the sensor origin before being registered, so a scan that comes out `k` times too big converges to `1/k`. The scale is only applied inside the registration, the points added to the map and the input odometry are not rescaled |
| `scale_prior_weight` | double | `100.0` | Only with `use_scale_optimization`: inverse of the standard deviation of the scale change between two consecutive scans. Nothing else pins the scale down, so this is what makes it a slowly drifting quantity rather than a free parameter of every registration |
| `voxel_size_factor_for_registration` | double | `2.0` | Multiplier for `voxel_size` to compute downsampling size for registration. A non-positive value disables the downsampling: the scans are registered as they come, and `max_num_pts_for_registration` no longer applies (useful for an already sparse input, such as the landmarks of a visual front-end) |
| `max_num_pts_for_registration` | int | `8000` with `key_framing`, `2000` without | Maximum number of points to use for scan-to-map registration |
| `max_num_alpha_cells` | int | `-1` | Maximum number of cells allowed to cache their GP weights at once, or `-1` for no limit. The weights are released whenever points are added to the map, so this only applies to `localization_only` runs, where they never are: there the map is fixed, the weights stay valid from one scan to the next, and reusing them cuts the node's cpu time by about a quarter instead of recomputing them for every scan. A mapping run rebuilds them every scan whatever this is set to. Cells further than 100 m from the current pose are dropped regardless, which bounds the memory on a trajectory that keeps travelling but not on a map that fits inside that range; set this to bound it in that case too, at the price of rebuilding what it evicts. A cached cell costs a few hundred bytes to a kilobyte, depending on `neighborhood_size` |
| `use_odom_prior` | bool | `false` | Use the input odometry as a prior of the registration and not only as an initial guess. Warns if set without an odometry input (`with_init_guess` false), as the prior then anchors the registration to the previous pose |
| `odom_prior_weight_pos` | double | `1.0` | Only with `use_odom_prior`: __factor__, not an absolute weight. It is multiplied by the mean number of registered points of the recent scans, so the prior follows how much the distance-field part of the cost weighs. The effective weight is logged per scan |
| `odom_prior_weight_rot` | double | `1.0` | Only with `use_odom_prior`: the same factor for the rotation part of the prior |
| `key_framing` | bool | `false` | Enable key-frame-based map updates (skip scans that don't meet criteria) |
| `key_framing_dist_thr` | double | `1.0` | Distance threshold for creating new keyframe (meters) |
| `key_framing_rot_thr` | double | `0.1` | Rotation threshold for creating new keyframe (radians) |
| `key_framing_time_thr` | double | `1.0` | Time threshold for creating new keyframe (seconds) |
| `neighbourhood_size` | int | `2` | Number of neighboring cells to consider for distance field computation |
| `with_init_guess` | bool | `true` | Whether to use time-synchronized pose input as initial guess for registration (should be `true` for normal 2fast2lamaa operation) |

| Mapping and free space carving parameters |  |  |  |
|---------------------|--|--|--|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `max_range` | double | `1000.0` | Maximum range of points to consider from sensor (meters) |
| `free_space_carving_radius` | double | `-1.0` | Radius for free space carving (negative value disables carving) |

| Topometric mapping/odometry parameters |  |  |  |
|-----------|------|---------|-------------|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `submap_length` | double | `-1.0` | Length of each submap along trajectory (meters, negative disables submaps) |
| `submap_overlap` | double | `0.2` | Overlap ratio between consecutive submaps |

| Localization-specific parameters | | | |
|-----------|------|---------|-------------|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `using_submaps` | bool | `false` | Enable submap-based localization (automatically enabled if `submap_length` > 0 in mapping mode) |
| `can_trust_init` | bool | `false` | Skip the coarse-to-fine registrations of the first scan and register it like any other one. The first scan is otherwise registered four times with decreasing loss scales (10, 5, 2, then `loss_function_scale`) to pull a rough initial guess onto the map, which is wasted work — and a risk of being dragged off — when the initial pose is already good |
| `reverse_path` | bool | REQUIRED | Only for topometric localization: whether to traverse submaps in reverse order during localization |
| `submap_node_search_dist` | double | `20.0` | Only for topometric localization: maximum "jump" allowed in the topometric graph, in meters along the mapped path (see below) |
| `init_pose_x` | double | `0.0` | Initial X position for localization (meters) |
| `init_pose_y` | double | `0.0` | Initial Y position for localization (meters) |
| `init_pose_z` | double | `0.0` | Initial Z position for localization (meters) |
| `init_pose_rx` | double | `0.0` | Initial rotation around X-axis for localization (radians) |
| `init_pose_ry` | double | `0.0` | Initial rotation around Y-axis for localization (radians) |
| `init_pose_rz` | double | `0.0` | Initial rotation around Z-axis for localization (radians) |

The initial pose parameters define the starting pose of the system in the map frame during localization.
The rotation is expressed as a rotation vector (axis-angle representation), same as for the extrinsic calibration in the `lidar_odometry` node.

During topometric localization, the map is represented as a graph of nodes placed along the mapped trajectory, each one pointing to the submap it belongs to.
At every registration, the node closest to the current estimate is looked up, and the corresponding submap is loaded if it differs from the current one.
That lookup does not scan the whole graph: it only walks along the path from the current node, in the direction of travel (or backwards if `reverse_path` is set), and stops after `submap_node_search_dist` meters.

This parameter is therefore the __maximum "jump" the localization can make in the topometric graph in a single scan__.
It has to be larger than the distance the platform can travel between two registrations, with enough margin to recover when the estimate temporarily drifts ahead of the map, but small enough that the graph cannot latch onto a distant node of a path that comes back close to itself (a loop, a roundabout, or the opposite lane of a divided road).
The distance is accumulated between consecutive graph nodes, so it follows the mapped path rather than the straight line: a value of 20 meters means 20 meters of driving along the route, not a 20 meter radius.

### Registration with per-point covariances

Points do not always deserve the same say in the registration. Triangulated landmarks coming out of a
visual or visual-inertial front-end are the extreme case: their uncertainty is strongly anisotropic,
being large along the viewing ray and small across it.

Setting `use_point_covariances` makes the registration account for it. The input cloud then has to
carry the 6 unique entries of the symmetric position covariance of each point, as the `cov_xx`,
`cov_xy`, `cov_xz`, `cov_yy`, `cov_yz` and `cov_zz` fields of the `PointCloud2` message (`float32` or
`float64`). The registration residual of a point is the scalar distance `d(p)` to the surface, so the
covariance of the point propagates to the residual as

```
sigma^2 = n^T (R Sigma R^T) n,      n = grad(d)/||grad(d)||
```

and the robust loss is applied to the Mahalanobis distance `d/sigma` instead of `d`. Because the
distance field is eikonal, `n` is the surface normal: __only the component of the position uncertainty
along the normal is observable in the residual__, the component tangent to the surface does not move it
at all. A landmark facing a wall head-on is therefore heavily down-weighted, while the same landmark
seen at grazing incidence keeps its weight. The map itself is taken as exact.

Two consequences to keep in mind:

- `loss_function_scale` becomes a __number of standard deviations__ rather than a distance in meters,
  which is why its default changes from `5/3*voxel_size` to `1.0`.
- `sigma` depends on the pose, both through the rotation of the covariance and through the normal
  itself, and is therefore refreshed at every evaluation point of the solver (an iteratively reweighted
  least squares scheme). This is done in a `ceres::EvaluationCallback` rather than inside the cost
  function: the solver evaluates the cost function both with and without its jacobian, only the latter
  has the gradient of the field at hand, and a weighting that differed between the two would make them
  evaluate different functions and corrupt the trust region. The jacobian still ignores the derivative
  of `sigma` itself, which would need the hessian of the distance field.
  Setting `point_covariances_per_iteration` to `false` freezes the weighting at the initial guess
  instead, which is worth trying if the solver struggles to converge.

Points whose covariance is missing, non-finite or invalid are given a very large variance, so they keep
their geometry in the map but have no say in the registration. If the cloud carries no covariance at
all, the node warns once and registers with uniform weights.

| Other parameters |  |  |  |
|-----------|------|---------|-------------|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `map_publish_period` | double | `2.0` | Period for publishing map point cloud (seconds). Each publish walks every cell of the map and recomputes its normal while holding the map mutex, so it competes with the registration: lower it only when you actually need a responsive `/map` view |
| `write_scans` | bool | `false` | Save individual scans to disk in `map_path/scans/` directory |
| `point_cloud_internal_type` | bool | `true` | Use internal point cloud representation (optimization for specific format). Should be `true` for normal 2fast2lamaa operation. |
| `use_frame_dropout_detection` | bool | `true` | Detect a gap in the input stream and, for the increment spanning it, replace the odometry prior by a constant-velocity prediction from the mean velocity of the recent scans |


### Pose at the IMU rate

The poses of the `gp_map` node come at the rate of the lidar, and only once each scan is registered.
With `use_imu_estimator` set to `true`, the node also runs a sliding-window estimator of the IMU state (pose, velocity, IMU biases, and gravity direction) and publishes the pose of the IMU/body frame in the `map` frame at the rate of the IMU, on `/imu_rate_odom` and as the `map` to `imu_rate` transform.

The window holds one node per registered pose over the last `imu_estimator_window` seconds (at least `imu_estimator_min_nodes` nodes).
It is optimised, in its own thread, with the following factors:
- the registered pose of each node, weighted by the covariance of the registration (or by `imu_estimator_pose_pos_std` and `imu_estimator_pose_rot_std` if `imu_estimator_use_registration_covariance` is `false`), with a robust loss;
- the IMU preintegration between consecutive nodes;
- a random walk of the biases between consecutive nodes, and a zero-mean prior on the accelerometer bias of the first node.

The nodes leaving the window are marginalised into a prior on the next one.
Between two optimisations, the state of the newest node is propagated with the IMU measurements as they arrive, so the output is available at the rate of the IMU with no lidar latency.
When a new optimisation corrects the estimate, the correction is blended in over `imu_estimator_output_smoothing` seconds instead of making the output jump.

Requirements:
- `/gp_map/acc` and `/gp_map/gyr` have to be remapped to the same IMU topics as the `lidar_scan_odometry` node.
- `acc_in_m_per_s2`, `invert_imu`, `acc_std`, and `gyr_std` have to match the ones of the `lidar_scan_odometry` node (__the default of `invert_imu` differs between the two nodes__). The launch files take them, the IMU topic, and the gravity from the sensor config for both nodes.
- With `key_framing`, only the key frames are registered, and thus only they provide poses to the estimator. With few key frames per second, a longer `imu_estimator_window` keeps more nodes in the window.

The estimated trajectory is also written as `trajectory_imu_estimator.csv` (see [Output](../README.md#output)).

| IMU and IMU-rate estimator parameters |  |  |  |
|-----------|------|---------|-------------|
| __Parameter__ | __Type__ | __Default__ | __Description__ |
| `acc_in_m_per_s2` | bool | `true` | Whether accelerometer data is in m/s² (false means in g units). Same as for the `lidar_scan_odometry` node |
| `invert_imu` | bool | `false` | Invert IMU measurements. Same as for the `lidar_scan_odometry` node, __but with a different default__ |
| `acc_std` | double | `0.02` | Accelerometer noise standard deviation (m/s²), for the gravity factor and the IMU estimator |
| `gyr_std` | double | `0.005` | Gyroscope noise standard deviation (rad/s), for the gravity factor and the IMU estimator |
| `use_imu_estimator` | bool | `false` | Enable the pose at the IMU rate |
| `imu_estimator_window` | double | `1.0` | Duration of the sliding window (seconds) |
| `imu_estimator_min_nodes` | int | `3` | Minimum number of nodes in the window, whatever its duration |
| `imu_estimator_acc_bias_walk_std` | double | `1e-3` | Random walk of the accelerometer bias (m/s²/√s) |
| `imu_estimator_gyr_bias_walk_std` | double | `1e-4` | Random walk of the gyroscope bias (rad/s/√s) |
| `imu_estimator_acc_bias_prior_std` | double | `0.2` | Standard deviation of the zero-mean prior on the accelerometer bias of the first node (m/s²) |
| `imu_estimator_gravity_norm` | double | `9.81` | Norm of the gravity vector (m/s²), only its direction is estimated |
| `imu_estimator_gravity_walk_std` | double | `1e-3` | Random walk of the gravity direction (rad/√s), to follow a slow drift of the map frame |
| `imu_estimator_use_registration_covariance` | bool | `true` | Weight the registered poses with the covariance of the registration, rescaled so that its smallest eigenvalues match the two standard deviations below (the directions poorly constrained by the registration stay loose) |
| `imu_estimator_pose_pos_std` | double | `0.02` | Position standard deviation of the registered poses (meters) |
| `imu_estimator_pose_rot_std` | double | `0.002` | Rotation standard deviation of the registered poses (radians) |
| `imu_estimator_pose_loss_scale` | double | `3.0` | Scale of the robust (Cauchy) loss on the pose residuals, in standard deviations |
| `imu_estimator_max_iterations` | int | `10` | Maximum number of solver iterations per optimisation of the window |
| `imu_estimator_output_smoothing` | double | `0.1` | Time over which a correction is blended into the output (seconds), `0` to disable |
| `imu_estimator_frame` | string | `imu_rate` | Child frame of `/imu_rate_odom` and of the published transform |
| `imu_estimator_publish_tf` | bool | `true` | Publish the `map` to `imu_estimator_frame` transform |
| `imu_estimator_log` | string | `""` | If not empty, path of a csv file logging every processed pose (debug) |
