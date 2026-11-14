#include "rclcpp/rclcpp.hpp"
#include "ros_utils.h"
#include "lice/types.h"
#include "lice/math_utils.h"
#include "lice/lidar_feature_extraction.h"
#include "lice/wheel_gyro_odometry.h"

#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <deque>
#include <algorithm>
#include <limits>
#include <cmath>
#include <fstream>

#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "tf2_ros/transform_broadcaster.hpp"
#include "tf2_ros/static_transform_broadcaster.hpp"


const int64_t kNanoToSec = 1000000000;


// One odometry output (pose of the IMU in the odom frame), used to interpolate the
// sensor pose at the timestamp of each individual lidar point
struct OdomSample
{
    int64_t t = 0;
    Vec3 pos = Vec3::Zero();
    Mat3 rot = Mat3::Identity();
};


// Linearly interpolate a pose in a time-sorted vector of odometry outputs (slerp for the rotation)
inline bool interpolateOdom(const std::vector<OdomSample>& data, const int64_t t, Vec3& pos, Mat3& rot)
{
    if(data.size() < 2)
    {
        return false;
    }
    if((t < data.front().t) || (t > data.back().t))
    {
        return false;
    }
    auto it = std::lower_bound(data.begin(), data.end(), t,
            [](const OdomSample& a, const int64_t& b){ return a.t < b; });
    if(it->t == t)
    {
        pos = it->pos;
        rot = it->rot;
        return true;
    }
    const OdomSample& s1 = *it;
    const OdomSample& s0 = *(it - 1);
    const double dt = (double)(s1.t - s0.t);
    if(dt <= 0.0)
    {
        return false;
    }
    const double alpha = (double)(t - s0.t) / dt;
    pos = s0.pos + alpha * (s1.pos - s0.pos);
    rot = Eigen::Quaterniond(s0.rot).slerp(alpha, Eigen::Quaterniond(s1.rot)).normalized().toRotationMatrix();
    return true;
}


class WheelGyroOdometryNode : public rclcpp::Node
{
    public:
        WheelGyroOdometryNode()
            : rclcpp::Node("wheel_gyro_odometry")
        {
            RCLCPP_INFO(this->get_logger(), "Starting wheel_gyro_odometry node");

            WheelGyroOdometryParams params;

            // Wheel encoder to travelled distance (in meters per encoder count) and encoder wrap-around
            params.wheel_scale = readRequiredFieldDouble(this, "wheel_scale");
            params.encoder_wrap = (double)readFieldInt(this, "encoder_wrap_max", 16777216);

            // Calibration between the IMU and the lidar (T_imu_lidar, same convention as the
            // calib_* parameters of the lidar_scan_odometry node)
            {
                Vec3 calib_pos, calib_rot;
                calib_pos << readRequiredFieldDouble(this, "calib_px"),
                             readRequiredFieldDouble(this, "calib_py"),
                             readRequiredFieldDouble(this, "calib_pz");
                calib_rot << readRequiredFieldDouble(this, "calib_rx"),
                             readRequiredFieldDouble(this, "calib_ry"),
                             readRequiredFieldDouble(this, "calib_rz");
                T_imu_lidar_ = posRotToTransform(calib_pos, calib_rot);
            }

            // Calibration between the IMU and the wheel encoder (T_wheel_imu: pose of the IMU
            // frame in the wheel frame, the rotation being given as a rotation vector as for the
            // calib_* parameters). The wheel frame is the one the encoder measures the travelled
            // distance along its y axis.
            {
                Vec3 calib_pos, calib_rot;
                calib_pos << readRequiredFieldDouble(this, "wheel_calib_px"),
                             readRequiredFieldDouble(this, "wheel_calib_py"),
                             readRequiredFieldDouble(this, "wheel_calib_pz");
                calib_rot << readRequiredFieldDouble(this, "wheel_calib_rx"),
                             readRequiredFieldDouble(this, "wheel_calib_ry"),
                             readRequiredFieldDouble(this, "wheel_calib_rz");
                params.T_wheel_imu = posRotToTransform(calib_pos, calib_rot);
            }

            // Initial gyroscope bias in the IMU frame (rad/s)
            params.gyr_bias_init << readFieldDouble(this, "gyr_bias_init_x", 0.0),
                                    readFieldDouble(this, "gyr_bias_init_y", 0.0),
                                    readFieldDouble(this, "gyr_bias_init_z", 0.0);

            // Online gyroscope bias estimation over the windows where the encoder does not tick.
            // The bias is averaged over `bias_use_time` seconds taken in the middle of a
            // `zero_vel_required_time` seconds long stationary window (the edges of the window are
            // discarded as they are polluted by the start/stop motion). The accumulation window is
            // capped to `bias_max_use_time` seconds. The bias_margin_*, bias_min_use_time,
            // bias_commit, bias_max_block_dev, bias_max_change and bias_axes parameters extend the
            // rule (see lice/gyr_bias_stop_rule.h), their defaults keep the rule above.
            params.bias_rule.enabled = readFieldBool(this, "estimate_gyr_bias", true);
            params.bias_rule.zero_vel_time = readFieldDouble(this, "zero_vel_required_time", 3.0);
            params.bias_rule.bias_use_time = readFieldDouble(this, "bias_use_time", 2.0);
            params.bias_rule.bias_max_time = readFieldDouble(this, "bias_max_use_time", 10.0);
            if(params.bias_rule.bias_use_time > params.bias_rule.zero_vel_time)
            {
                RCLCPP_ERROR(this->get_logger(), "bias_use_time (%f) must not be greater than zero_vel_required_time (%f)", params.bias_rule.bias_use_time, params.bias_rule.zero_vel_time);
                throw std::invalid_argument("Invalid parameter");
            }
            params.bias_rule.margin_start = readFieldDouble(this, "bias_margin_start", -1.0);
            params.bias_rule.margin_end = readFieldDouble(this, "bias_margin_end", -1.0);
            params.bias_rule.min_use_time = readFieldDouble(this, "bias_min_use_time", -1.0);
            params.bias_rule.commit = readFieldBool(this, "bias_commit", false);
            params.bias_rule.block_time = readFieldDouble(this, "bias_block_time", 0.5);
            params.bias_rule.max_block_dev = readFieldDouble(this, "bias_max_block_dev", 0.0);
            params.bias_rule.max_change = readFieldDouble(this, "bias_max_change", 0.0);
            params.bias_rule.axes = readFieldString(this, "bias_axes", "xyz");

            // Rotation increments smaller than that are discarded while the encoder does not tick,
            // this prevents the gyroscope noise from being integrated while standing still
            params.zero_vel_rot_thr = readFieldDouble(this, "zero_vel_rot_threshold", 1e-3);

            // Extra rotation of the odom frame around its z axis. It is 0 by default so that the
            // odom frame is the IMU frame at the first integration step, as in the
            // lidar_scan_odometry node. Set it to pi/2 to reproduce the reference python
            // implementation, which started with the wheel frame's y axis (the direction the
            // encoder measures) along the odom frame's x axis.
            params.init_yaw = readFieldDouble(this, "init_yaw", 0.0);

            // How long the raw encoder/gyroscope readings are kept to integrate the odometry
            params.sensor_buffer_time = readFieldDouble(this, "sensor_buffer_time", 2.0);

            // Slip-aware window (lice/wheel_gyro_slip_window.h): the accelerometer (the
            // linear_acceleration of the /imu/gyr messages) fused with the wheel over the LiDAR scan
            // timestamps, the wheel translation under a robust loss so that the accelerometer takes
            // over when the wheel slips. The orientation stays the gyroscope's, the outputs (and thus
            // the undistortion) follow the window's trajectory
            use_acc_slip_window_ = readFieldBool(this, "use_acc_slip_window", false);
            acc_in_m_s2_ = readFieldBool(this, "acc_in_m_per_s2", true);
            params.use_acc_slip_window = use_acc_slip_window_;
            {
                WheelGyroSlipWindowOptions& o = params.slip;
                o.gravity_norm = readFieldDouble(this, "g", 9.81);
                o.window_duration = readFieldDouble(this, "slip_window_duration", 5.0);
                o.min_nodes = readFieldInt(this, "slip_min_nodes", 3);
                o.max_iterations = readFieldInt(this, "slip_max_iterations", 10);
                o.acc_noise_density = readFieldDouble(this, "slip_acc_noise_density", 0.05);                o.wheel_along_std_abs = readFieldDouble(this, "slip_wheel_along_std_abs", 0.005);
                o.wheel_along_std_rel = readFieldDouble(this, "slip_wheel_along_std_rel", 0.01);
                o.nhc_lat_vel_std = readFieldDouble(this, "slip_nhc_lat_vel_std", 0.1);
                o.nhc_vert_vel_std = readFieldDouble(this, "slip_nhc_vert_vel_std", 0.1);
                o.wheel_factor = readFieldString(this, "slip_wheel_factor", "axis");
                o.wheel_loss = readFieldString(this, "slip_wheel_loss", "cauchy");
                o.wheel_loss_scale = readFieldDouble(this, "slip_wheel_loss_scale", 3.0);
                o.nhc_loss_scale = readFieldDouble(this, "slip_nhc_loss_scale", 1.0);
                o.acc_bias_prior_std = readFieldDouble(this, "slip_acc_bias_prior_std", 0.2);
                o.acc_bias_walk_std = readFieldDouble(this, "slip_acc_bias_walk_std", 1e-3);
                o.gravity_prior_std = readFieldDouble(this, "slip_gravity_prior_std", 0.1);
                o.gravity_walk_std = readFieldDouble(this, "slip_gravity_walk_std", 1e-4);
                o.init_vel_std = readFieldDouble(this, "slip_init_vel_std", 0.5);
                o.stop_speed_threshold = readFieldDouble(this, "slip_stop_speed_threshold", 0.25);
                // The window's own gyroscope bias rule: stops longer than 5 s, 1.5 s discarded at
                // both edges (the motion starts before the first encoder tick)
                o.bias_rule = params.bias_rule;
                o.bias_rule.enabled = readFieldBool(this, "slip_estimate_gyr_bias", true);
                o.bias_rule.margin_start = readFieldDouble(this, "slip_bias_margin_start", 1.5);
                o.bias_rule.margin_end = readFieldDouble(this, "slip_bias_margin_end", 1.5);
                o.bias_rule.min_use_time = readFieldDouble(this, "slip_bias_min_use_time", 2.0);
                o.bias_rule.axes = readFieldString(this, "slip_bias_axes", "xyz");
            }

            odometry_ = std::make_unique<WheelGyroOdometry>(params);
            odometry_->on_odom = [this](const WheelGyroOdometry::Output& out){ this->pushOdom(out); };
            if(use_acc_slip_window_)
            {
                const std::string slip_log = readFieldString(this, "slip_log_path", "");
                if(!slip_log.empty())
                {
                    odometry_->slipWindow()->diag_log.open(slip_log);
                    odometry_->slipWindow()->diag_log << WheelGyroSlipWindow::kDiagHeader << ",nodes,solve_ms,iterations\n";
                }
                RCLCPP_INFO(this->get_logger(), "Slip-aware window on (%.1f s, %s loss %.2f)", params.slip.window_duration, params.slip.wheel_loss.c_str(), params.slip.wheel_loss_scale);
            }

            undistort_pc_ = readFieldBool(this, "undistort_pc", true);
            time_field_multiplier_ = readFieldDouble(this, "point_time_multiplier", 1e-9);
            absolute_time_ = readFieldBool(this, "absolute_time", false);
            publish_tf_ = readFieldBool(this, "publish_tf", true);

            // How long the odometry output is kept to undistort the point clouds
            odom_buffer_time_ = readFieldDouble(this, "odom_buffer_time", 5.0);
            max_pc_wait_time_ = readFieldDouble(this, "max_pc_wait_time", 2.0);

            // Feature extraction / downsampling of the raw point clouds, applied before the
            // undistortion so that the output of this node matches the one of the
            // lidar_scan_odometry node (the parameter names are the ones of that node)
            extract_features_ = readFieldBool(this, "extract_features", true);
            feature_params_.min_range = readFieldDouble(this, "min_range", 1.0);
            // As in the lidar_scan_odometry node, max_range is only used as the default of
            // max_feature_range, the extraction itself does not use it
            const double max_range = readFieldDouble(this, "max_range", 150.0);
            feature_params_.max_feature_range = readFieldDouble(this, "max_feature_range", max_range);
            feature_params_.feature_voxel_size = readFieldDouble(this, "feature_voxel_size", 0.3);
            feature_params_.planar_only = readFieldBool(this, "planar_only", false);
            feature_params_.intensity_threshold = readFieldDouble(this, "minimum_intensity", -1.0);
            feature_params_.unsorted_pc = readFieldBool(this, "unsorted_pc", false);
            dense_pc_output_ = readFieldBool(this, "dense_pc_output", false);

            odom_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/wheel_gyro_odom", 100);
            global_odom_pub_ = this->create_publisher<geometry_msgs::msg::TransformStamped>("/undistortion_pose", 10);
            odom_twist_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/end_of_scan_odom", 10);
            pc_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_scan_undistorted", 10);
            if(dense_pc_output_)
            {
                pc_dense_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_scan_undistorted_dense", 10);
            }

            encoder_sub_ = this->create_subscription<sensor_msgs::msg::JointState>("/wheel_encoder", 500, std::bind(&WheelGyroOdometryNode::encoderCallback, this, std::placeholders::_1));
            gyr_sub_ = this->create_subscription<sensor_msgs::msg::Imu>("/imu/gyr", 500, std::bind(&WheelGyroOdometryNode::gyrCallback, this, std::placeholders::_1));
            lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>("/lidar_raw_points", 100, std::bind(&WheelGyroOdometryNode::pcCallback, this, std::placeholders::_1));
            odom_map_correction_sub_ = this->create_subscription<geometry_msgs::msg::TransformStamped>("/odom_map_correction", 10, std::bind(&WheelGyroOdometryNode::odomMapCorrectionCallback, this, std::placeholders::_1));

            br_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this, tf2_ros::DynamicBroadcasterQoS(), rclcpp::PublisherOptions());

            // The odometry publishes the pose of the IMU/body frame, broadcast the lidar extrinsic
            // so that the raw point clouds (which are in the physical lidar frame) can be located
            static_br_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
            {
                geometry_msgs::msg::TransformStamped imu_to_lidar;
                imu_to_lidar.header.stamp = this->now();
                imu_to_lidar.header.frame_id = "imu";
                imu_to_lidar.child_frame_id = "lidar";
                imu_to_lidar.transform = mat4ToTransform(T_imu_lidar_);
                static_br_->sendTransform(imu_to_lidar);
            }

            thread_ = std::thread(&WheelGyroOdometryNode::undistortionThread, this);
        }

        ~WheelGyroOdometryNode()
        {
            running_.store(false);
            pc_cv_.notify_all();
            {
                std::lock_guard<std::mutex> lock(data_mutex_);
                odom_cv_.notify_all();
            }
            if(thread_.joinable())
            {
                thread_.join();
            }
        }

    private:
        // Status of a point cloud waiting to be undistorted
        enum class PcStatus { WAITING, READY, TOO_OLD };

        void encoderCallback(const sensor_msgs::msg::JointState::SharedPtr msg)
        {
            if(msg->position.empty())
            {
                RCLCPP_WARN(this->get_logger(), "Encoder message without any position, ignoring it");
                return;
            }

            const int64_t t = rclcpp::Time(msg->header.stamp).nanoseconds();
            std::lock_guard<std::mutex> lock(data_mutex_);
            if(!odometry_->addEncoder(t, msg->position[0]))
            {
                RCLCPP_WARN(this->get_logger(), "Encoder reading with a non-increasing timestamp, ignoring it");
            }
        }

        void gyrCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
        {
            const int64_t t = rclcpp::Time(msg->header.stamp).nanoseconds();
            const Vec3 gyr(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
            Vec3 acc(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
            if(!acc_in_m_s2_)
            {
                acc *= 9.81;
            }

            std::lock_guard<std::mutex> lock(data_mutex_);
            if(!odometry_->addImu(t, gyr, acc))
            {
                RCLCPP_WARN(this->get_logger(), "Gyroscope reading with a non-increasing timestamp, ignoring it");
            }
        }

        void odomMapCorrectionCallback(const geometry_msgs::msg::TransformStamped::SharedPtr msg)
        {
            br_mutex_.lock();
            // Save the correction
            odom_map_correction_msg_ = msg;
            br_mutex_.unlock();
        }

        void pcCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg)
        {
            if(use_acc_slip_window_)
            {
                // The scan timestamps are the nodes of the slip window
                std::lock_guard<std::mutex> lock(data_mutex_);
                odometry_->addLidarTime(rclcpp::Time(msg->header.stamp).nanoseconds());
            }

            if(!undistort_pc_)
            {
                // Raw relay, neither undistortion nor feature extraction is applied
                pc_pub_->publish(*msg);
                return;
            }

            {
                std::lock_guard<std::mutex> lock(pc_mutex_);
                pending_pc_.push_back(msg);
            }
            pc_cv_.notify_one();
        }

        // Store and publish an odometry output (see WheelGyroOdometry). The `data_mutex_` must be
        // held by the caller.
        void pushOdom(const WheelGyroOdometry::Output& out)
        {
            OdomSample sample;
            sample.t = out.t;
            sample.pos = out.pos;
            sample.rot = out.rot;
            odom_history_.push_back(sample);

            // nav_msgs/Odometry expresses the twist in the child frame (IMU)
            nav_msgs::msg::Odometry msg;
            msg.header.stamp = rclcpp::Time(out.t);
            msg.header.frame_id = "odom";
            msg.child_frame_id = "imu";
            msg.pose.pose.position.x = sample.pos[0];
            msg.pose.pose.position.y = sample.pos[1];
            msg.pose.pose.position.z = sample.pos[2];
            const Eigen::Quaterniond q(sample.rot);
            msg.pose.pose.orientation.x = q.x();
            msg.pose.pose.orientation.y = q.y();
            msg.pose.pose.orientation.z = q.z();
            msg.pose.pose.orientation.w = q.w();
            msg.twist.twist.linear.x = out.vel_imu[0];
            msg.twist.twist.linear.y = out.vel_imu[1];
            msg.twist.twist.linear.z = out.vel_imu[2];
            msg.twist.twist.angular.x = out.ang_vel_imu[0];
            msg.twist.twist.angular.y = out.ang_vel_imu[1];
            msg.twist.twist.angular.z = out.ang_vel_imu[2];
            odom_pub_->publish(msg);

            // Drop the odometry that is too old to be of any use for the undistortion
            const int64_t t_min = odom_history_.back().t - (int64_t)(odom_buffer_time_*kNanoToSec);
            while((odom_history_.size() > 2) && (odom_history_[1].t < t_min))
            {
                odom_history_.pop_front();
            }

            // Only wake the undistortion thread up if it is actually waiting for the odometry
            if(num_pc_waiting_ > 0)
            {
                odom_cv_.notify_all();
            }
        }

        // The `data_mutex_` must be held by the caller.
        PcStatus pcStatus(const int64_t t_min, const int64_t t_max) const
        {
            if(odom_history_.size() < 2)
            {
                return PcStatus::WAITING;
            }
            if(odom_history_.front().t > t_min)
            {
                // The odometry will never cover the beginning of that scan
                return PcStatus::TOO_OLD;
            }
            if(odom_history_.back().t < t_max)
            {
                return PcStatus::WAITING;
            }
            return PcStatus::READY;
        }

        // Copy the odometry samples bracketing [t_min, t_max] so that the undistortion does not
        // have to hold the `data_mutex_` while interpolating every single point.
        // The `data_mutex_` must be held by the caller.
        void getOdomWindow(const int64_t t_min, const int64_t t_max, std::vector<OdomSample>& output) const
        {
            auto it_first = std::upper_bound(odom_history_.begin(), odom_history_.end(), t_min,
                    [](const int64_t& a, const OdomSample& b){ return a < b.t; });
            if(it_first != odom_history_.begin())
            {
                --it_first;
            }
            auto it_last = std::lower_bound(odom_history_.begin(), odom_history_.end(), t_max,
                    [](const OdomSample& a, const int64_t& b){ return a.t < b; });
            if(it_last != odom_history_.end())
            {
                ++it_last;
            }
            output.assign(it_first, it_last);
        }

        void undistortionThread()
        {
            while(running_.load())
            {
                sensor_msgs::msg::PointCloud2::ConstSharedPtr pc_msg;
                {
                    std::unique_lock<std::mutex> lock(pc_mutex_);
                    pc_cv_.wait(lock, [this](){ return !running_.load() || !pending_pc_.empty(); });
                    if(!running_.load())
                    {
                        return;
                    }
                    pc_msg = pending_pc_.front();
                    pending_pc_.pop_front();
                }

                std::vector<Pointd> pts;
                bool rubish0, has_channel, is_2d;
                std::tie(pts, rubish0, has_channel, is_2d) = pointCloud2MsgToPtsVec<double>(pc_msg, time_field_multiplier_, true, {}, absolute_time_);
                if(pts.size() < 1)
                {
                    continue;
                }

                int64_t t_min = pts.front().t;
                int64_t t_max = pts.front().t;
                for(const auto& pt : pts)
                {
                    t_min = std::min(t_min, pt.t);
                    t_max = std::max(t_max, pt.t);
                }

                // The scan is undistorted in the IMU frame at the timestamp of the message, which
                // is the beginning of the scan. This is the same reference as the one used by the
                // lidar_scan_odometry node (the header timestamp of the point cloud chunk).
                const int64_t t_ref = rclcpp::Time(pc_msg->header.stamp).nanoseconds();
                // The odometry has to cover the reference time as well as all the points (with
                // `absolute_time`, the message timestamp is not necessarily in the points' span)
                const int64_t t_cover_min = std::min(t_ref, t_min);
                const int64_t t_cover_max = std::max(t_ref, t_max);

                // Wait for the odometry (integrated in the subscription callbacks) to cover the scan
                PcStatus status = PcStatus::WAITING;
                std::vector<OdomSample> odom_window;
                {
                    std::unique_lock<std::mutex> lock(data_mutex_);
                    ++num_pc_waiting_;
                    odom_cv_.wait_for(lock, std::chrono::duration<double>(max_pc_wait_time_),
                        [&](){
                            status = this->pcStatus(t_cover_min, t_cover_max);
                            return !running_.load() || (status != PcStatus::WAITING);
                        });
                    --num_pc_waiting_;
                    if(status == PcStatus::READY)
                    {
                        this->getOdomWindow(t_cover_min, t_cover_max, odom_window);
                    }
                }
                if(!running_.load())
                {
                    return;
                }
                if(status != PcStatus::READY)
                {
                    RCLCPP_WARN(this->get_logger(), "Dropping a point cloud: the odometry does not cover it (%s)",
                            (status == PcStatus::TOO_OLD) ? "too old" : "timed out");
                    continue;
                }

                // Extract the features before the undistortion, the edge detection relies on the
                // per-channel scanline ordering and on the ranges as measured by the sensor.
                // The time span is left as computed on the raw cloud, the features are a subset of it.
                std::vector<Pointd> features;
                bool has_features = false;
                if(extract_features_)
                {
                    if(!has_channel && !is_2d)
                    {
                        // Without channels the whole cloud would be considered as a single scanline
                        if(!channel_warning_)
                        {
                            channel_warning_ = true;
                            RCLCPP_WARN(this->get_logger(), "The point clouds do not have a channel/ring field, publishing them without feature extraction");
                        }
                    }
                    else
                    {
                        FeatureExtractionParams feature_params = feature_params_;
                        feature_params.is_2d = is_2d;
                        try
                        {
                            has_features = extractLidarFeatures(pts, feature_params, median_dt_, features);
                        }
                        catch(const std::exception& e)
                        {
                            RCLCPP_ERROR(this->get_logger(), "Feature extraction failed, publishing the raw scan: %s", e.what());
                            has_features = false;
                        }
                        if(!has_features)
                        {
                            RCLCPP_WARN(this->get_logger(), "Could not extract any feature from a point cloud, publishing the raw scan");
                        }
                    }
                }

                // Pose of the IMU frame at the reference time of the scan
                Vec3 pos_ref = Vec3::Zero();
                Mat3 rot_ref = Mat3::Identity();
                if(!interpolateOdom(odom_window, t_ref, pos_ref, rot_ref))
                {
                    RCLCPP_WARN(this->get_logger(), "Dropping a point cloud: could not interpolate the reference pose");
                    continue;
                }
                this->publishPc(t_ref, this->undistortPc(has_features ? features : pts, odom_window, pos_ref, rot_ref));
                this->publishPose(t_ref, pos_ref, logMap(rot_ref));
                // The dense cloud is published last so that the second undistortion pass does not
                // delay the pose (it would be a duplicate of the other topic without features)
                if(dense_pc_output_ && has_features)
                {
                    this->publishPcDense(t_ref, this->undistortPc(pts, odom_window, pos_ref, rot_ref));
                }
            }
        }

        // Bring the points of a scan, given in the lidar frame with their own timestamp, into the
        // IMU frame at the reference time of the scan
        std::vector<Pointd> undistortPc(
                const std::vector<Pointd>& pc
                , const std::vector<OdomSample>& odom_window
                , const Vec3& pos_ref
                , const Mat3& rot_ref) const
        {
            const Mat3 rot_ref_inv = rot_ref.transpose();
            const Mat3 R_imu_lidar = T_imu_lidar_.block<3, 3>(0, 0);
            const Vec3 p_imu_lidar = T_imu_lidar_.block<3, 1>(0, 3);

            std::vector<Pointd> pts_corrected;
            pts_corrected.reserve(pc.size());
            for(const auto& pt : pc)
            {
                Vec3 pos_t = Vec3::Zero();
                Mat3 rot_t = Mat3::Identity();
                if(!interpolateOdom(odom_window, pt.t, pos_t, rot_t))
                {
                    continue;
                }
                const Vec3 p_imu = R_imu_lidar * pt.vec3() + p_imu_lidar;
                const Vec3 p_odom = rot_t * p_imu + pos_t;
                const Vec3 p_ref = rot_ref_inv * (p_odom - pos_ref);
                pts_corrected.push_back(Pointd(p_ref, pt.t, pt.i, pt.channel, pt.type));
            }
            return pts_corrected;
        }

        // The undistorted points are expressed in the IMU/body frame at the reference time of the
        // scan: the lidar extrinsic has already been applied during the undistortion
        void publishPc(const int64_t t, const std::vector<Pointd>& pc)
        {
            sensor_msgs::msg::PointCloud2 pc_msg = ptsVecToPointCloud2MsgInternal(pc, "imu", rclcpp::Time(t));
            pc_pub_->publish(pc_msg);
        }

        // Same as publishPc, but with all the points of the scan instead of the features only
        void publishPcDense(const int64_t t, const std::vector<Pointd>& pc)
        {
            sensor_msgs::msg::PointCloud2 pc_msg = ptsVecToPointCloud2MsgInternal(pc, "imu", rclcpp::Time(t));
            pc_dense_pub_->publish(pc_msg);
        }

        // Pose of the IMU/body frame at the reference time of the scan ("imu_head" is the same
        // physical frame as "imu", it is only kept to mirror the lidar_scan_odometry node)
        void publishPose(const int64_t t, const Vec3& pos, const Vec3& rot)
        {
            const rclcpp::Time new_time(t);

            geometry_msgs::msg::TransformStamped transform_stamped;
            transform_stamped.header.stamp = new_time;
            transform_stamped.header.frame_id = "odom";
            transform_stamped.child_frame_id = "imu";
            transform_stamped.transform = mat4ToTransform(posRotToTransform(pos, rot));

            nav_msgs::msg::Odometry odom_msg;
            odom_msg.header.stamp = new_time;
            odom_msg.header.frame_id = "odom";
            odom_msg.child_frame_id = "imu_head";
            odom_msg.pose.pose.position.x = pos[0];
            odom_msg.pose.pose.position.y = pos[1];
            odom_msg.pose.pose.position.z = pos[2];
            odom_msg.pose.pose.orientation = transform_stamped.transform.rotation;

            if(publish_tf_)
            {
                // Relay the map to odom correction of the gp_map node (identity as long as none has
                // been received, which is the case when running the odometry on its own)
                br_mutex_.lock();
                geometry_msgs::msg::TransformStamped map_to_odom;
                if(odom_map_correction_msg_)
                {
                    map_to_odom = *odom_map_correction_msg_;
                }
                else
                {
                    map_to_odom.header.frame_id = "map";
                    map_to_odom.child_frame_id = "odom";
                    map_to_odom.transform = mat4ToTransform(Mat4::Identity());
                }
                map_to_odom.header.stamp = new_time;
                br_->sendTransform(map_to_odom);
                br_->sendTransform(transform_stamped);
                br_mutex_.unlock();
            }
            global_odom_pub_->publish(transform_stamped);
            odom_twist_pub_->publish(odom_msg);
        }

        std::unique_ptr<WheelGyroOdometry> odometry_;
        bool use_acc_slip_window_ = false;
        bool acc_in_m_s2_ = true;
        Mat4 T_imu_lidar_ = Mat4::Identity();

        bool undistort_pc_ = true;
        double time_field_multiplier_ = 1e-9;
        bool absolute_time_ = false;
        bool publish_tf_ = true;
        double odom_buffer_time_ = 5.0;
        double max_pc_wait_time_ = 2.0;

        // Feature extraction, only used by the undistortion thread (thus no mutex needed).
        // `median_dt_` caches the median time between two points of a lidar channel, it is only
        // estimated on the first usable scan (as in the lidar_scan_odometry node).
        bool extract_features_ = true;
        bool dense_pc_output_ = false;
        FeatureExtractionParams feature_params_;
        int64_t median_dt_ = -1;
        bool channel_warning_ = false;

        std::deque<OdomSample> odom_history_;
        int num_pc_waiting_ = 0;

        std::mutex data_mutex_;
        std::condition_variable odom_cv_;

        std::mutex pc_mutex_;
        std::condition_variable pc_cv_;
        std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> pending_pc_;

        std::atomic<bool> running_{true};
        std::thread thread_;

        rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr encoder_sub_;
        rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyr_sub_;
        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;
        rclcpp::Subscription<geometry_msgs::msg::TransformStamped>::SharedPtr odom_map_correction_sub_;

        rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_pub_;
        rclcpp::Publisher<geometry_msgs::msg::TransformStamped>::SharedPtr global_odom_pub_;
        rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_twist_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_dense_pub_;

        std::unique_ptr<tf2_ros::TransformBroadcaster> br_;
        std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_br_;

        std::mutex br_mutex_;
        geometry_msgs::msg::TransformStamped::SharedPtr odom_map_correction_msg_;
};


int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<WheelGyroOdometryNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
