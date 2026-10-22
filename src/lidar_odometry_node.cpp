#include "rclcpp/rclcpp.hpp"
#include "ros_utils.h"
#include "lice/utils.h"
#include "lice/types.h"
#include "lice/math_utils.h"
#include "lice/lidar_odometry.h"
#include <algorithm>
#include <memory>
#include <thread>

#include "sensor_msgs/msg/point_cloud2.hpp"
#include "geometry_msgs/msg/transform_stamped.hpp"
#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "tf2_ros/transform_broadcaster.hpp"
#include "tf2_ros/static_transform_broadcaster.hpp"
#include "sensor_msgs/msg/imu.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include <message_filters/subscriber.hpp>
#include <message_filters/time_synchronizer.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <rclcpp/serialization.hpp>
#include <fstream>
#include <map>



// Frame the data association debug output is published in. The residuals of a registration are
// written in the frame of its state, which is the identity at the ANCHOR TIME of that state, not the
// odometry frame, so the associations cannot be drawn in "odom" without putting them in the wrong
// place. They get their own frame, broadcast at every registration as the pose the state is anchored
// at, which is the last pose published before it: the pairs are then drawn on the vehicle, where they
// were measured.
const char* kAssociationFrame = "association_debug";

// Line colour per feature type, as set by the feature extraction: 1 planar, 2 edge, 3 rough,
// kIntensityFeature intensity
inline std::array<float, 3> associationColor(const int type)
{
    switch(type)
    {
        case 1: return {0.2f, 0.9f, 0.3f};  // planar, green
        case 2: return {0.95f, 0.25f, 0.2f};  // edge, red
        case 3: return {0.3f, 0.5f, 1.0f};  // rough, blue
        case kIntensityFeature: return {1.0f, 0.8f, 0.1f};  // intensity, yellow
        case kSmallEdgeToward: return {0.1f, 0.9f, 0.9f};  // small edge toward the lidar, cyan
        case kSmallEdgeAway: return {0.9f, 0.2f, 0.9f};  // small edge away from the lidar, magenta
        default: return {1.0f, 1.0f, 1.0f};
    }
}


class LidarOdometryNode : public rclcpp::Node, public LidarOdometryPublisher
{
    public:
        LidarOdometryNode()
            : rclcpp::Node("lidar_odometry")
        {
            RCLCPP_INFO(this->get_logger(), "Starting lidar_odometry node");

            // Read the parameters that are passed to the lidar odometry code
            LidarOdometryParams params;
            params.dense_pc_output = readFieldBool(this, "dense_pc_output", false);
            params.min_range = readFieldDouble(this, "min_range", 1.0);
            params.max_range = readFieldDouble(this, "max_range", 150.0);
            params.min_feature_dist = readFieldDouble(this, "min_feature_dist", 0.05);
            params.max_feature_dist = readFieldDouble(this, "max_feature_dist", 1.5);
            params.max_feature_range = readFieldDouble(this, "max_feature_range", params.max_range);
            params.feature_voxel_size = readFieldDouble(this, "feature_voxel_size", 0.3);
            params.loss_function_scale = readFieldDouble(this, "loss_function_scale", 1.0);
            params.gyr_std = readFieldDouble(this, "gyr_std", 0.005);
            params.acc_std = readFieldDouble(this, "acc_std", 0.02);
            params.lidar_std = readFieldDouble(this, "lidar_std", 0.02);
            params.g = readFieldDouble(this, "g", 9.80);
            params.intensity_threshold = readFieldDouble(this, "minimum_intensity", -1.0);
            // Threads of the ceres solver. The default of 4 is capped by what the host has, as in
            // gp_map. `hardware_concurrency` is allowed to return 0 when it cannot tell, in which
            // case the default stands. Fewer threads cost less CPU for a longer optimisation.
            const unsigned int hw_threads = std::thread::hardware_concurrency();
            const int default_num_threads = (hw_threads > 0)
                ? std::min<int>(4, static_cast<int>(hw_threads))
                : 4;
            params.num_threads = std::max(1, readFieldInt(this, "num_threads", default_num_threads));
            RCLCPP_INFO(this->get_logger(), "Optimisation running on %d thread(s) (%u reported by the host)", params.num_threads, hw_threads);
            std::string mode = readFieldString(this, "mode", "imu");
            if(kLidarOdometryModeMap.find(mode) != kLidarOdometryModeMap.end())
            {
                params.mode = kLidarOdometryModeMap.at(mode);
                mode_ = params.mode;
            }
            else
            {
                RCLCPP_ERROR(this->get_logger(), "Invalid mode parameter: %s. Options are 'imu', 'gyr', 'no_imu'. Using 'imu' mode.", mode.c_str());
                throw std::runtime_error("Invalid mode parameter for LidarOdometryNode");
            }

            {
                params.calib_px = readRequiredFieldDouble(this, "calib_px");
                params.calib_py = readRequiredFieldDouble(this, "calib_py");
                params.calib_pz = readRequiredFieldDouble(this, "calib_pz");
                params.calib_rx = readRequiredFieldDouble(this, "calib_rx");
                params.calib_ry = readRequiredFieldDouble(this, "calib_ry");
                params.calib_rz = readRequiredFieldDouble(this, "calib_rz");
            }

            params.max_associations_per_type = readFieldInt(this, "max_associations_per_type", 1000);

            params.unsorted_pc = readFieldBool(this, "unsorted_pc", false);

            params.planar_only = readFieldBool(this, "planar_only", false);
            params.use_intensity = readFieldBool(this, "use_intensity", false);
            params.velocity_prior_std = readFieldDouble(this, "velocity_prior_std", -1.0);
            params.feature_dump_path = readFieldString(this, "feature_dump_path", "");
            params.use_small_edges = readFieldBool(this, "use_small_edges", false);

            params.publish_associations = readFieldBool(this, "publish_associations", false);
            params.scan_observability_log_path = readFieldString(this, "scan_observability_log_path", "");
            params.intensity_min_consecutive_scans = readFieldInt(this, "intensity_min_consecutive_scans", 1);

            pc_scale_ = readFieldDouble(this, "point_cloud_scale", 1.0);


            // Read the broken channels
            std::string broken_channels_str = readFieldString(this, "broken_channels", "");
            if(!broken_channels_str.empty())
            {
                std::stringstream ss(broken_channels_str);
                std::string token;
                while(std::getline(ss, token, ','))
                {
                    int channel = std::stoi(token);
                    broken_channels_.insert(channel);
                    RCLCPP_INFO(this->get_logger(), "Adding broken channel: %d (ignoring data from this lidar channel)", channel);
                }
            }

            // Read parameters for pre p
            acc_in_m_s2_ = readFieldBool(this, "acc_in_m_per_s2", true);
            invert_imu_ = readFieldBool(this, "invert_imu", true);

            time_field_multiplier_ = readFieldDouble(this, "point_time_multiplier", 1e-9);
            absolute_time_ = readFieldBool(this, "absolute_time", false);

            // Offline: the bag read by the node itself (see runOffline), its topics named here
            bag_path_ = readFieldString(this, "bag_path", "");
            bag_acc_topic_ = readFieldString(this, "bag_acc_topic", "");
            bag_gyr_topic_ = readFieldString(this, "bag_gyr_topic", "");
            bag_lidar_topic_ = readFieldString(this, "bag_lidar_topic", "");
            trajectory_path_ = readFieldString(this, "trajectory_path", "");

            lidar_odometry_ = std::make_shared<LidarOdometry>(params, this);

            odom_pub_ = this->create_publisher<geometry_msgs::msg::TransformStamped>("/undistortion_delta_transform", 10);
            global_odom_pub_ = this->create_publisher<geometry_msgs::msg::TransformStamped>("/undistortion_pose", 10);
            odom_twist_pub_ = this->create_publisher<nav_msgs::msg::Odometry>("/end_of_scan_odom", 10);
            odom_twist_only_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>("/end_of_scan_odom_twist", 10);
            odom_twist_start_pub_ = this->create_publisher<geometry_msgs::msg::TwistStamped>("/start_of_scan_twist", 10);
            pc_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_scan_undistorted", 10);
            submap_intensity_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_odometry/submap_intensity", 10);
            submap_away_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_odometry/submap_small_edge_away", 10);
            submap_toward_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_odometry/submap_small_edge_toward", 10);
            if(params.publish_associations)
            {
                assoc_marker_pub_ = this->create_publisher<visualization_msgs::msg::Marker>("/lidar_odometry/associations", 10);
                assoc_source_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_odometry/association_source", 10);
                assoc_target_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_odometry/association_target", 10);
                RCLCPP_INFO(this->get_logger(), "Publishing the data associations on /lidar_odometry/associations (lines), /lidar_odometry/association_source and /lidar_odometry/association_target, in the '%s' frame", kAssociationFrame);
            }
            if(params.dense_pc_output)
            {
                pc_dense_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>("/lidar_scan_undistorted_dense", 10);
            }

            if(bag_path_.empty())
            {
                acc_sub_ = this->create_subscription<sensor_msgs::msg::Imu>("/imu/acc", 100, std::bind(&LidarOdometryNode::accCallback, this, std::placeholders::_1));
                gyr_sub_ = this->create_subscription<sensor_msgs::msg::Imu>("/imu/gyr", 100, std::bind(&LidarOdometryNode::gyrCallback, this, std::placeholders::_1));

                lidar_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>("/lidar_raw_points", 100, std::bind(&LidarOdometryNode::pcCallback, this, std::placeholders::_1));
            }

            odom_map_correction_sub_ = this->create_subscription<geometry_msgs::msg::TransformStamped>("/odom_map_correction", 10, std::bind(&LidarOdometryNode::odomMapCorrectionCallback, this, std::placeholders::_1));

            rclcpp::node_interfaces::NodeTopicsInterface::SharedPtr node_topics_handle = this->get_node_topics_interface();
            br_ = std::make_unique<tf2_ros::TransformBroadcaster>(*this, tf2_ros::DynamicBroadcasterQoS(), rclcpp::PublisherOptions());

            // The odometry publishes the pose of the IMU/body frame, broadcast the lidar extrinsic
            // so that the raw point clouds (which are in the physical lidar frame) can be located
            static_br_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
            {
                Vec3 calib_pos, calib_rot;
                calib_pos << params.calib_px, params.calib_py, params.calib_pz;
                calib_rot << params.calib_rx, params.calib_ry, params.calib_rz;
                geometry_msgs::msg::TransformStamped imu_to_lidar;
                imu_to_lidar.header.stamp = this->now();
                imu_to_lidar.header.frame_id = "imu";
                imu_to_lidar.child_frame_id = "lidar";
                imu_to_lidar.transform = mat4ToTransform(posRotToTransform(calib_pos, calib_rot));
                static_br_->sendTransform(imu_to_lidar);
            }

            if(bag_path_.empty())
            {
                thread_ = lidar_odometry_->runThread();
            }
            else
            {
                lidar_odometry_->setSynchronousPublish(true);
            }
        }

        ~LidarOdometryNode()
        {
            if(thread_)
            {
                lidar_odometry_->stop();
                thread_->join();
            }
        }

        bool isOffline() const { return !bag_path_.empty(); }

        // Offline run: the messages of the bag in the order they were recorded, each optimisation run as soon
        // as its data is in (in this thread, before the next message is read), so that no scan is ever dropped
        // or skipped and the result does not depend on the speed of the machine. The odometry poses are written
        // to trajectory_path (the format of gp_map's trajectory.csv) at the end
        void runOffline()
        {
            const std::string acc_topic = bag_acc_topic_;
            const std::string gyr_topic = bag_gyr_topic_.empty() ? bag_acc_topic_ : bag_gyr_topic_;
            if(acc_topic.empty() || bag_lidar_topic_.empty())
            {
                throw std::runtime_error("Offline run: bag_acc_topic (or bag_gyr_topic) and bag_lidar_topic are required with bag_path");
            }
            rosbag2_cpp::Reader reader;
            reader.open(bag_path_);
            rclcpp::Serialization<sensor_msgs::msg::Imu> imu_serialization;
            rclcpp::Serialization<sensor_msgs::msg::PointCloud2> pc_serialization;
            size_t nb_scans = 0;
            StopWatch sw;
            sw.start();
            while(rclcpp::ok() && reader.has_next())
            {
                auto bag_msg = reader.read_next();
                const std::string& topic = bag_msg->topic_name;
                if((topic != acc_topic) && (topic != gyr_topic) && (topic != bag_lidar_topic_))
                {
                    continue;
                }
                rclcpp::SerializedMessage serialized(*bag_msg->serialized_data);
                if(topic == bag_lidar_topic_)
                {
                    auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
                    pc_serialization.deserialize_message(&serialized, msg.get());
                    pcCallback(msg);
                    ++nb_scans;
                }
                else
                {
                    auto msg = std::make_shared<sensor_msgs::msg::Imu>();
                    imu_serialization.deserialize_message(&serialized, msg.get());
                    if(topic == acc_topic)
                    {
                        accCallback(msg);
                    }
                    if(topic == gyr_topic)
                    {
                        gyrCallback(msg);
                    }
                }
                while(lidar_odometry_->step())
                {
                }
            }
            const double elapsed = sw.stop();
            RCLCPP_INFO(this->get_logger(), "Offline run: %zu scans read in %.1f s", nb_scans, elapsed*1e-3);
            writeTrajectory();
        }

        void writeTrajectory()
        {
            if(trajectory_path_.empty())
            {
                return;
            }
            std::ofstream file(trajectory_path_, std::ios::out | std::ios::trunc);
            file << "timestamp, x, y, z, r0, r1, r2" << std::endl;
            std::lock_guard<std::mutex> lock(trajectory_mutex_);
            for(const auto& [t, pose] : trajectory_)
            {
                file << t << ", " << std::fixed << std::setprecision(6) << pose.first[0] << ", " << pose.first[1] << ", " << pose.first[2]
                     << ", " << pose.second[0] << ", " << pose.second[1] << ", " << pose.second[2] << std::endl;
                file.unsetf(std::ios::fixed);
            }
            RCLCPP_INFO(this->get_logger(), "Wrote %zu poses to %s", trajectory_.size(), trajectory_path_.c_str());
        }


        // The estimated state is the pose of the IMU/body frame, the lidar extrinsic is never
        // composed into it (the "imu" frame is related to the physical lidar by the static
        // imu -> lidar transform broadcast in the constructor)
        void publishTransform(const int64_t t, const Vec3& pos, const Vec3& rot)
        {
            if(!trajectory_path_.empty())
            {
                std::lock_guard<std::mutex> lock(trajectory_mutex_);
                trajectory_[t] = {pos, rot};
            }
            rclcpp::Time new_time(t);

            // Send a TF transform
            geometry_msgs::msg::TransformStamped transformStamped;
            transformStamped.header.stamp = new_time;
            transformStamped.header.frame_id = "odom";
            transformStamped.child_frame_id = "imu";
            transformStamped.transform.translation.x = pos[0];
            transformStamped.transform.translation.y = pos[1];
            transformStamped.transform.translation.z = pos[2];

            Eigen::AngleAxisd aa = Eigen::AngleAxisd(rot.norm(), rot.normalized());
            Eigen::Quaterniond q(aa);
            transformStamped.transform.rotation.x = q.x();
            transformStamped.transform.rotation.y = q.y();
            transformStamped.transform.rotation.z = q.z();
            transformStamped.transform.rotation.w = q.w();

            //static tf2_ros::TransformBroadcaster br;
            mutex_br_.lock();
            geometry_msgs::msg::TransformStamped temp_msg;
            if(odom_map_correction_msg_)
            {
                temp_msg = *odom_map_correction_msg_;
            }
            else
            {
                temp_msg.header.frame_id = "map";
                temp_msg.child_frame_id = "odom";
                temp_msg.transform = mat4ToTransform(Mat4::Identity());
            }
            temp_msg.header.stamp = new_time;
            br_->sendTransform(temp_msg);
            br_->sendTransform(transformStamped);
            global_odom_pub_->publish(transformStamped);
            // The associations of the NEXT registration are written in the frame of a state anchored
            // at this very pose (publishAssociations runs before the next publishTransform), so this
            // is what places them in the world
            last_published_pos_ = pos;
            last_published_rot_ = rot;
            mutex_br_.unlock();
        }
        // Pose and twist of the IMU/body frame at the end of the scan ("imu_head" is the same
        // physical frame as "imu", only queried at a later timestamp)
        void publishGlobalOdom(const int64_t t, const Vec3& pos, const Vec3& rot, const Vec3& vel, const Vec3& ang_vel)
        {
            rclcpp::Time new_time(t);

            nav_msgs::msg::Odometry odom_msg;
            odom_msg.header.stamp = new_time;
            odom_msg.header.frame_id = "odom";
            odom_msg.child_frame_id = "imu_head";
            odom_msg.pose.pose.position.x = pos[0];
            odom_msg.pose.pose.position.y = pos[1];
            odom_msg.pose.pose.position.z = pos[2];

            Eigen::AngleAxisd aa = Eigen::AngleAxisd(rot.norm(), rot.normalized());
            Eigen::Quaterniond q(aa);
            odom_msg.pose.pose.orientation.x = q.x();
            odom_msg.pose.pose.orientation.y = q.y();
            odom_msg.pose.pose.orientation.z = q.z();
            odom_msg.pose.pose.orientation.w = q.w();

            odom_msg.twist.twist.linear.x = vel[0];
            odom_msg.twist.twist.linear.y = vel[1];
            odom_msg.twist.twist.linear.z = vel[2];

            odom_msg.twist.twist.angular.x = ang_vel[0];
            odom_msg.twist.twist.angular.y = ang_vel[1];
            odom_msg.twist.twist.angular.z = ang_vel[2];

            for (size_t i = 0; i < 36; ++i)
            {
                if (i % 6 == 0)
                {
                    odom_msg.pose.covariance[i] = 1;
                    odom_msg.twist.covariance[i] = 1;
                }
                else
                {
                    odom_msg.pose.covariance[i] = 0.0;
                    odom_msg.twist.covariance[i] = 0.0;
                }
            }

            geometry_msgs::msg::TwistStamped twist_msg;
            twist_msg.twist.linear.x = vel[0];
            twist_msg.twist.linear.y = vel[1];
            twist_msg.twist.linear.z = vel[2];
            twist_msg.twist.angular.x = ang_vel[0];
            twist_msg.twist.angular.y = ang_vel[1];
            twist_msg.twist.angular.z = ang_vel[2];

            twist_msg.header.stamp = new_time;
            twist_msg.header.frame_id = "imu_head";

            odom_twist_pub_->publish(odom_msg);
            odom_twist_only_pub_->publish(twist_msg);


            geometry_msgs::msg::TransformStamped global_transform;
            global_transform.header.stamp = new_time;
            global_transform.header.frame_id = "odom";
            global_transform.child_frame_id = "imu_head";
            global_transform.transform.translation.x = pos[0];
            global_transform.transform.translation.y = pos[1];
            global_transform.transform.translation.z = pos[2];
            global_transform.transform.rotation.x = q.x();
            global_transform.transform.rotation.y = q.y();
            global_transform.transform.rotation.z = q.z();
            global_transform.transform.rotation.w = q.w();

            // Publish the global odometry transform

            mutex_br_.lock();
            br_->sendTransform(global_transform);
            mutex_br_.unlock();
        }

        // Twist of the IMU/body frame at the beginning of the scan
        void publishTwist(const int64_t t, const Vec3& linear, const Vec3& angular)
        {
            rclcpp::Time new_time(t);
            geometry_msgs::msg::TwistStamped twist_msg;
            twist_msg.header.stamp = new_time;
            twist_msg.header.frame_id = "imu";
            twist_msg.twist.linear.x = linear[0];
            twist_msg.twist.linear.y = linear[1];
            twist_msg.twist.linear.z = linear[2];
            twist_msg.twist.angular.x = angular[0];
            twist_msg.twist.angular.y = angular[1];
            twist_msg.twist.angular.z = angular[2];

            odom_twist_start_pub_->publish(twist_msg);
        }

        // The undistorted points are expressed in the IMU/body frame at the scan reference time:
        // the lidar extrinsic has already been applied during the undistortion
        void publishPc(const int64_t t, const std::vector<Pointd>& pc)
        {
            rclcpp::Time new_time(t);
            sensor_msgs::msg::PointCloud2 pc_msg = ptsVecToPointCloud2MsgInternal(pc, "imu", new_time);
            mutex_pc_.lock();
            pc_pub_->publish(pc_msg);
            mutex_pc_.unlock();
        }

        void publishPcDense(const int64_t t, const std::vector<Pointd>& pc)
        {
            if(!pc_dense_pub_)
            {
                RCLCPP_WARN(this->get_logger(), "Dense point cloud publisher is not initialized, skipping dense point cloud publishing");
                return;
            }
            rclcpp::Time new_time(t);
            sensor_msgs::msg::PointCloud2 pc_msg = ptsVecToPointCloud2MsgInternal(pc, "imu", new_time);
            mutex_pc_.lock();
            pc_dense_pub_->publish(pc_msg);
            mutex_pc_.unlock();
        }

        // The local map of the point-to-point features, one cloud per type, at every scan
        void publishLocalMap(const int64_t t, const std::vector<Pointd>& map_pts) override
        {
            rclcpp::Time new_time(t);
            {
                std::lock_guard<std::mutex> lock(mutex_br_);
                geometry_msgs::msg::TransformStamped odom_to_assoc;
                odom_to_assoc.header.stamp = new_time;
                odom_to_assoc.header.frame_id = "odom";
                odom_to_assoc.child_frame_id = kAssociationFrame;
                odom_to_assoc.transform = mat4ToTransform(posRotToTransform(last_published_pos_, last_published_rot_));
                br_->sendTransform(odom_to_assoc);
            }
            std::vector<Pointd> intensity, away, toward;
            for(const auto& p : map_pts)
            {
                if(p.type == kIntensityFeature)
                {
                    intensity.push_back(p);
                }
                else if(p.type == kSmallEdgeAway)
                {
                    away.push_back(p);
                }
                else if(p.type == kSmallEdgeToward)
                {
                    toward.push_back(p);
                }
            }
            std::lock_guard<std::mutex> lock(mutex_pc_);
            submap_intensity_pub_->publish(ptsVecToPointCloud2MsgInternal(intensity, kAssociationFrame, new_time));
            submap_away_pub_->publish(ptsVecToPointCloud2MsgInternal(away, kAssociationFrame, new_time));
            submap_toward_pub_->publish(ptsVecToPointCloud2MsgInternal(toward, kAssociationFrame, new_time));
        }

        // Draw the data associations of one registration: a line per pair, coloured by feature type,
        // plus the two projected feature clouds they were taken from. What to look for is whether the
        // lines are short and consistent (a rigid motion) or long, crossed and pointing every which
        // way (the correspondences are wrong, and no amount of solving will fix that).
        void publishAssociations(
                const int64_t t
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& features
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_features
                , const std::vector<DataAssociation>& associations) override
        {
            if(!assoc_marker_pub_)
            {
                return;
            }
            rclcpp::Time new_time(t);

            // Put the frame the pairs live in where the state that produced them is anchored
            {
                mutex_br_.lock();
                const Vec3 pos = last_published_pos_;
                const Vec3 rot = last_published_rot_;
                geometry_msgs::msg::TransformStamped odom_to_assoc;
                odom_to_assoc.header.stamp = new_time;
                odom_to_assoc.header.frame_id = "odom";
                odom_to_assoc.child_frame_id = kAssociationFrame;
                odom_to_assoc.transform = mat4ToTransform(posRotToTransform(pos, rot));
                br_->sendTransform(odom_to_assoc);
                mutex_br_.unlock();
            }

            visualization_msgs::msg::Marker marker;
            marker.header.stamp = new_time;
            marker.header.frame_id = kAssociationFrame;
            marker.ns = "associations";
            marker.id = 0;
            marker.type = visualization_msgs::msg::Marker::LINE_LIST;
            marker.action = visualization_msgs::msg::Marker::ADD;
            marker.scale.x = 0.02;
            marker.pose.orientation.w = 1.0;
            marker.points.reserve(2*3*associations.size());
            marker.colors.reserve(2*3*associations.size());

            for(const auto& association: associations)
            {
                if((association.pc_id < 0) || ((size_t)association.pc_id >= sparse_features.size()))
                {
                    continue;
                }
                const Vec3 source = sparse_features.at(association.pc_id)->at(association.feature_id).vec3();
                const std::array<float, 3> rgb = associationColor(association.type);
                std_msgs::msg::ColorRGBA color;
                color.r = rgb[0];
                color.g = rgb[1];
                color.b = rgb[2];
                color.a = 1.0;

                for(const auto& target_id: association.target_ids)
                {
                    if((target_id.first < 0) || ((size_t)target_id.first >= features.size()))
                    {
                        continue;
                    }
                    const Vec3 target = features.at(target_id.first)->at(target_id.second).vec3();
                    geometry_msgs::msg::Point from, to;
                    from.x = source[0];
                    from.y = source[1];
                    from.z = source[2];
                    to.x = target[0];
                    to.y = target[1];
                    to.z = target[2];
                    marker.points.push_back(from);
                    marker.points.push_back(to);
                    marker.colors.push_back(color);
                    marker.colors.push_back(color);
                }
            }

            mutex_pc_.lock();
            assoc_marker_pub_->publish(marker);
            if(!sparse_features.empty() && assoc_source_pub_)
            {
                assoc_source_pub_->publish(ptsVecToPointCloud2MsgInternal(
                        *sparse_features.back(), kAssociationFrame, new_time));
            }
            if(!features.empty() && assoc_target_pub_)
            {
                // With the local map, the point-to-point targets are the map points (see publishLocalMap)
                std::vector<Pointd> geometric;
                for(const auto& p : *features.front())
                {
                    if(!kPointFeaturesLocalMap || !isPointToPointType(p.type))
                    {
                        geometric.push_back(p);
                    }
                }
                assoc_target_pub_->publish(ptsVecToPointCloud2MsgInternal(
                        geometric, kAssociationFrame, new_time));
            }
            mutex_pc_.unlock();
        }


    private:
        std::shared_ptr<LidarOdometry> lidar_odometry_;

        rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr acc_sub_;
        rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr gyr_sub_;
        rclcpp::Subscription<geometry_msgs::msg::TransformStamped>::SharedPtr odom_map_correction_sub_;

        rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr lidar_sub_;

        rclcpp::Publisher<geometry_msgs::msg::TransformStamped>::SharedPtr odom_pub_;
        rclcpp::Publisher<geometry_msgs::msg::TransformStamped>::SharedPtr global_odom_pub_;
        rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_twist_pub_;
        rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr odom_twist_only_pub_;
        rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr odom_twist_start_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_pub_;

        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pc_dense_pub_;

        // Only created when `publish_associations` is set (see publishAssociations)
        rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr assoc_marker_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr assoc_source_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr assoc_target_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr submap_intensity_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr submap_away_pub_;
        rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr submap_toward_pub_;

        LidarOdometryMode mode_ = LidarOdometryMode::IMU;

        std::unique_ptr<tf2_ros::TransformBroadcaster> br_;
        std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_br_;

        std::mutex mutex_br_;
        std::mutex mutex_pc_;

        // Last pose sent by publishTransform, which is where the state of the next registration is
        // anchored (guarded by mutex_br_, see publishAssociations)
        Vec3 last_published_pos_ = Vec3::Zero();
        Vec3 last_published_rot_ = Vec3::Zero();

        int scan_count_ = 0;
        bool invert_imu_ = false;
        double pc_scale_ = 1.0;

        bool first_gyr_ = true;
        bool first_acc_ = true;
        rclcpp::Time last_gyr_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
        rclcpp::Time last_acc_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);

        bool acc_in_m_s2_ = true;
        double time_field_multiplier_ = 1e-9; // Default to seconds
        bool absolute_time_ = false;

        geometry_msgs::msg::TransformStamped::SharedPtr odom_map_correction_msg_;

        std::set<int> broken_channels_;
        std::shared_ptr<std::thread> thread_;

        std::string bag_path_, bag_acc_topic_, bag_gyr_topic_, bag_lidar_topic_;
        // The pose published at each time (the last one when it is published again), written to trajectory_path_
        std::string trajectory_path_;
        std::mutex trajectory_mutex_;
        std::map<int64_t, std::pair<Vec3, Vec3> > trajectory_;

        void odomMapCorrectionCallback(const geometry_msgs::msg::TransformStamped::SharedPtr msg)
        {
            mutex_br_.lock();
            // Save the correction
            odom_map_correction_msg_ = msg;
            mutex_br_.unlock();
        }


        void pcCallback(const sensor_msgs::msg::PointCloud2::ConstSharedPtr pc_msg)
        {
            if( ((first_acc_ || first_gyr_) && (mode_ == LidarOdometryMode::IMU)) || (first_gyr_ && (mode_ == LidarOdometryMode::GYR)) )
            {
                RCLCPP_WARN(this->get_logger(), "Received point cloud before IMU messages, ignoring the point cloud");
                return;
            }
            auto [incoming_pts, temp_has_intensity, temp_has_channel, is_2d] = pointCloud2MsgToPtsVec<double>(pc_msg, time_field_multiplier_, true, broken_channels_, absolute_time_);
            std::shared_ptr<std::vector<Pointd>> incoming_pts_ptr = std::make_shared<std::vector<Pointd>>(std::move(incoming_pts));
            rclcpp::Time header_time(pc_msg->header.stamp);
            RCLCPP_INFO(this->get_logger(), "Received point cloud with %zu points at time %f, spanning %f seconds", incoming_pts_ptr->size(), header_time.seconds(), (incoming_pts_ptr->back().t - incoming_pts_ptr->front().t)*1e-9);

            
            // Scale the point cloud if needed
            if(pc_scale_ != 1.0)
            {
                for(auto& pt : *incoming_pts_ptr)
                {
                    pt.x *= pc_scale_;
                    pt.y *= pc_scale_;
                    pt.z *= pc_scale_;
                }
            }
            lidar_odometry_->setIs2D(is_2d);
            lidar_odometry_->addPc(incoming_pts_ptr, header_time.nanoseconds());
        }

        void accCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
        {
            rclcpp::Time header_time = msg->header.stamp;
            // For sanity check on the assumption that the message timestamp is always newer than the last one
            if(first_acc_)
            {
                first_acc_ = false;
                last_acc_time_ = header_time - rclcpp::Duration::from_seconds(0.1);
            }
            if(header_time <= last_acc_time_)
            {
                RCLCPP_WARN(this->get_logger(), "Received IMU acceleration message with timestamp %f that is not newer than the last one %f", header_time.seconds(), last_acc_time_.seconds());
                return;
            }
            last_acc_time_ = header_time;

            Vec3 acc;
            acc << msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z;
            if(!acc_in_m_s2_)
            {
                acc *= 9.81;
            }
            if (invert_imu_)
            {
                acc *= -1;
            }
            lidar_odometry_->addAccSample(acc, header_time.nanoseconds());
        }

        void gyrCallback(const sensor_msgs::msg::Imu::SharedPtr msg)
        {
            rclcpp::Time header_time = msg->header.stamp;
            // For sanity check on the assumption that the message timestamp is always newer than the last one
            if(first_gyr_)
            {
                first_gyr_ = false;
                last_gyr_time_ = header_time - rclcpp::Duration::from_seconds(0.1);
            }
            if(header_time <= last_gyr_time_)
            {
                RCLCPP_WARN(this->get_logger(), "Received IMU gyro message with timestamp %f that is not newer than the last one %f", header_time.seconds(), last_gyr_time_.seconds());
                return;
            }
            last_gyr_time_ = header_time;

            Vec3 gyr;
            gyr << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z;
            if (invert_imu_)
            {
                gyr *= -1;
            }
            lidar_odometry_->addGyroSample(gyr, header_time.nanoseconds());
        }
};


int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<LidarOdometryNode>();
    if(node->isOffline())
    {
        node->runOffline();
    }
    else
    {
        rclcpp::spin(node);
    }
    rclcpp::shutdown();
    return 0;
}

