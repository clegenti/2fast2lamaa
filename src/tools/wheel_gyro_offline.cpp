// Offline run of the wheel-gyro odometry (the WheelGyroOdometry core of the wheel_gyro_odometry node,
// with or without the slip window), without any ROS node: the LiDAR/IMU bag and the wheel encoder bag
// are read directly (merged by their receive timestamps) and fed in order, so the result only
// depends on the data and the parameters.
//
// usage: wheel_gyro_offline --bag DIR --encoder-bag DIR --out DIR [--params FILE] [name=value ...]
//   FILE: one "name=value" per line (# comments), the parameter names of the wheel_gyro_odometry node
//   (plus bag_imu_topic, bag_lidar_topic, bag_encoder_topic, max_duration). The name=value arguments
//   override the file.
// Output (in DIR): trajectory.csv, every odometry output of the node (the IMU pose in the odom frame,
// "timestamp, x, y, z, r0, r1, r2" as gp_map's trajectory.csv); with use_acc_slip_window also
// trajectory_nodes.csv (the newest node after each optimisation), trajectory_smoothed.csv (each node
// leaving the window), slip_diag.csv, slip_diag_smoothed.csv and, with slip_marg_self_check,
// marg_check.csv.

#include "lice/wheel_gyro_odometry.h"
#include "lice/math_utils.h"

#include <rosbag2_cpp/reader.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/time.hpp>
#include "sensor_msgs/msg/imu.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"
#include "sensor_msgs/msg/joint_state.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>


namespace
{

std::map<std::string, std::string> params;

void addParam(std::string line)
{
    const auto hash = line.find('#');
    if(hash != std::string::npos) line = line.substr(0, hash);
    const auto eq = line.find('=');
    if(eq == std::string::npos) return;
    auto trim = [](std::string s){
        s.erase(0, s.find_first_not_of(" \t\r\n"));
        s.erase(s.find_last_not_of(" \t\r\n") + 1);
        return s;
    };
    params[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
}

double getD(const std::string& k, const double def)
{
    auto it = params.find(k);
    return (it == params.end()) ? def : std::stod(it->second);
}

int getI(const std::string& k, const int def)
{
    auto it = params.find(k);
    return (it == params.end()) ? def : (int)std::stod(it->second);
}

bool getB(const std::string& k, const bool def)
{
    auto it = params.find(k);
    if(it == params.end()) return def;
    return (it->second == "1") || (it->second == "true") || (it->second == "True");
}

std::string getS(const std::string& k, const std::string& def)
{
    auto it = params.find(k);
    return (it == params.end()) ? def : it->second;
}

double reqD(const std::string& k)
{
    if(params.find(k) == params.end()) throw std::runtime_error("missing parameter " + k);
    return std::stod(params[k]);
}

void writePose(std::ofstream& f, const int64_t t, const Vec3& pos, const Mat3& rot)
{
    const Vec3 r = logMap(rot);
    f << t << ", " << std::fixed << std::setprecision(6) << pos[0] << ", " << pos[1] << ", " << pos[2]
      << ", " << std::setprecision(9) << r[0] << ", " << r[1] << ", " << r[2] << "\n";
    f.unsetf(std::ios::fixed);
}

// The parameters of the wheel_gyro_odometry node (same names and defaults)
WheelGyroOdometryParams nodeParams()
{
    WheelGyroOdometryParams p;
    p.wheel_scale = reqD("wheel_scale");
    p.encoder_wrap = getD("encoder_wrap_max", 16777216.0);
    p.T_wheel_imu = posRotToTransform(Vec3(reqD("wheel_calib_px"), reqD("wheel_calib_py"), reqD("wheel_calib_pz")),
                                      Vec3(reqD("wheel_calib_rx"), reqD("wheel_calib_ry"), reqD("wheel_calib_rz")));
    p.gyr_bias_init = Vec3(getD("gyr_bias_init_x", 0.0), getD("gyr_bias_init_y", 0.0), getD("gyr_bias_init_z", 0.0));
    p.bias_rule.enabled = getB("estimate_gyr_bias", true);
    p.bias_rule.zero_vel_time = getD("zero_vel_required_time", 3.0);
    p.bias_rule.bias_use_time = getD("bias_use_time", 2.0);
    p.bias_rule.bias_max_time = getD("bias_max_use_time", 10.0);
    p.bias_rule.margin_start = getD("bias_margin_start", -1.0);
    p.bias_rule.margin_end = getD("bias_margin_end", -1.0);
    p.bias_rule.min_use_time = getD("bias_min_use_time", -1.0);
    p.bias_rule.commit = getB("bias_commit", false);
    p.bias_rule.block_time = getD("bias_block_time", 0.5);
    p.bias_rule.max_block_dev = getD("bias_max_block_dev", 0.0);
    p.bias_rule.max_change = getD("bias_max_change", 0.0);
    p.bias_rule.axes = getS("bias_axes", "xyz");
    p.zero_vel_rot_thr = getD("zero_vel_rot_threshold", 1e-3);
    p.init_yaw = getD("init_yaw", 0.0);
    p.sensor_buffer_time = getD("sensor_buffer_time", 2.0);

    p.use_acc_slip_window = getB("use_acc_slip_window", false);
    WheelGyroSlipWindowOptions& o = p.slip;
    o.gravity_norm = getD("g", 9.81);
    o.window_duration = getD("slip_window_duration", 5.0);
    o.min_nodes = getI("slip_min_nodes", 3);
    o.max_iterations = getI("slip_max_iterations", 10);
    o.acc_noise_density = getD("slip_acc_noise_density", 0.05);    o.wheel_along_std_abs = getD("slip_wheel_along_std_abs", 0.005);
    o.wheel_along_std_rel = getD("slip_wheel_along_std_rel", 0.01);
    o.nhc_lat_vel_std = getD("slip_nhc_lat_vel_std", 0.1);
    o.nhc_vert_vel_std = getD("slip_nhc_vert_vel_std", 0.1);
    o.wheel_factor = getS("slip_wheel_factor", "axis");
    o.wheel_loss = getS("slip_wheel_loss", "cauchy");
    o.wheel_loss_scale = getD("slip_wheel_loss_scale", 3.0);
    o.nhc_loss_scale = getD("slip_nhc_loss_scale", 1.0);
    o.acc_bias_prior_std = getD("slip_acc_bias_prior_std", 0.2);
    o.acc_bias_walk_std = getD("slip_acc_bias_walk_std", 1e-3);
    o.gravity_prior_std = getD("slip_gravity_prior_std", 0.1);
    o.gravity_walk_std = getD("slip_gravity_walk_std", 1e-4);
    o.init_vel_std = getD("slip_init_vel_std", 0.5);
    o.stop_speed_threshold = getD("slip_stop_speed_threshold", 0.25);
    o.marginalise = getB("slip_marginalise", true);
    o.use_acc = getB("slip_use_acc", true);
    o.marg_self_check = getB("slip_marg_self_check", false);
    o.bias_rule = p.bias_rule;
    o.bias_rule.enabled = getB("slip_estimate_gyr_bias", true);
    o.bias_rule.margin_start = getD("slip_bias_margin_start", 1.5);
    o.bias_rule.margin_end = getD("slip_bias_margin_end", 1.5);
    o.bias_rule.min_use_time = getD("slip_bias_min_use_time", 2.0);
    o.bias_rule.axes = getS("slip_bias_axes", "xyz");
    return p;
}

} // namespace


int main(int argc, char** argv)
{
    std::string bag, enc_bag, out;
    std::vector<std::string> overrides;
    for(int i = 1; i < argc; ++i)
    {
        const std::string a = argv[i];
        if(a == "--bag" && i + 1 < argc) bag = argv[++i];
        else if(a == "--encoder-bag" && i + 1 < argc) enc_bag = argv[++i];
        else if(a == "--out" && i + 1 < argc) out = argv[++i];
        else if(a == "--params" && i + 1 < argc)
        {
            std::ifstream f(argv[++i]);
            if(!f)
            {
                std::cerr << "Cannot read " << argv[i] << std::endl;
                return 1;
            }
            std::string line;
            while(std::getline(f, line)) addParam(line);
        }
        else overrides.push_back(a);
    }
    for(const auto& o : overrides) addParam(o);
    if(bag.empty() || enc_bag.empty() || out.empty())
    {
        std::cerr << "usage: wheel_gyro_offline --bag DIR --encoder-bag DIR --out DIR [--params FILE] [name=value ...]" << std::endl;
        return 1;
    }

    const WheelGyroOdometryParams p = nodeParams();
    const bool acc_in_m_s2 = getB("acc_in_m_per_s2", true);
    const std::string imu_topic = getS("bag_imu_topic", "/imu/data");
    const std::string lidar_topic = getS("bag_lidar_topic", "/velodyne_points");
    const std::string enc_topic = getS("bag_encoder_topic", "/wheel_encoder");
    const double max_duration = getD("max_duration", 0.0);
    {
        std::ofstream f(out + "/params_used.txt");
        f << "bag=" << bag << "\nencoder_bag=" << enc_bag << "\n";
        for(const auto& [k, v] : params) f << k << "=" << v << "\n";
    }

    WheelGyroOdometry odometry(p);
    std::ofstream traj(out + "/trajectory.csv"), traj_nodes, traj_smoothed;
    traj << "timestamp, x, y, z, r0, r1, r2\n";
    odometry.on_odom = [&](const WheelGyroOdometry::Output& o){ writePose(traj, o.t, o.pos, o.rot); };
    WheelGyroSlipWindow* slip = odometry.slipWindow();
    if(slip)
    {
        traj_nodes.open(out + "/trajectory_nodes.csv");
        traj_nodes << "timestamp, x, y, z, r0, r1, r2\n";
        traj_smoothed.open(out + "/trajectory_smoothed.csv");
        traj_smoothed << "timestamp, x, y, z, r0, r1, r2\n";
        slip->on_newest = [&](const WheelGyroSlipWindow::State& s){ writePose(traj_nodes, s.t, s.pos, s.rot); };
        slip->on_marginalised = [&](const WheelGyroSlipWindow::State& s){ writePose(traj_smoothed, s.t, s.pos, s.rot); };
        slip->diag_log.open(out + "/slip_diag.csv");
        slip->diag_log << WheelGyroSlipWindow::kDiagHeader << ",nodes,solve_ms,iterations\n";
        slip->diag_smoothed_log.open(out + "/slip_diag_smoothed.csv");
        slip->diag_smoothed_log << WheelGyroSlipWindow::kDiagHeader << "\n";
        if(p.slip.marg_self_check)
        {
            slip->marg_log.open(out + "/marg_check.csv");
            slip->marg_log << "t,kept_dims,rel_err_H,rel_err_b,rel_err_linear_model\n";
        }
    }

    rosbag2_cpp::Reader reader_main, reader_enc;
    reader_main.open(bag);
    reader_enc.open(enc_bag);
    rclcpp::Serialization<sensor_msgs::msg::Imu> imu_ser;
    rclcpp::Serialization<sensor_msgs::msg::PointCloud2> pc_ser;
    rclcpp::Serialization<sensor_msgs::msg::JointState> enc_ser;
    std::shared_ptr<rosbag2_storage::SerializedBagMessage> next_main, next_enc;
    auto fetch = [](rosbag2_cpp::Reader& r, std::shared_ptr<rosbag2_storage::SerializedBagMessage>& m){
        m = r.has_next() ? r.read_next() : nullptr;
    };
    fetch(reader_main, next_main);
    fetch(reader_enc, next_enc);
    const auto t_wall = std::chrono::steady_clock::now();
    size_t nb_imu = 0, nb_enc = 0, nb_scans = 0;
    int64_t t_first_lidar = -1;
    while(next_main || next_enc)
    {
        const bool take_enc = next_enc && (!next_main || (next_enc->recv_timestamp < next_main->recv_timestamp));
        auto msg = take_enc ? next_enc : next_main;
        if(take_enc) fetch(reader_enc, next_enc); else fetch(reader_main, next_main);
        const std::string& topic = msg->topic_name;
        if((topic != enc_topic) && (topic != imu_topic) && (topic != lidar_topic))
        {
            continue;
        }
        rclcpp::SerializedMessage serialized(*msg->serialized_data);
        if(topic == enc_topic)
        {
            sensor_msgs::msg::JointState m;
            enc_ser.deserialize_message(&serialized, &m);
            if(m.position.empty()) continue;
            odometry.addEncoder(rclcpp::Time(m.header.stamp).nanoseconds(), m.position[0]);
            ++nb_enc;
        }
        else if(topic == imu_topic)
        {
            sensor_msgs::msg::Imu m;
            imu_ser.deserialize_message(&serialized, &m);
            const Vec3 gyr(m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z);
            Vec3 acc(m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z);
            if(!acc_in_m_s2) acc *= 9.81;
            odometry.addImu(rclcpp::Time(m.header.stamp).nanoseconds(), gyr, acc);
            ++nb_imu;
        }
        else
        {
            // Only the timestamps of the scans are used, by the slip window
            if(!slip) continue;
            sensor_msgs::msg::PointCloud2 m;
            pc_ser.deserialize_message(&serialized, &m);
            const int64_t t = rclcpp::Time(m.header.stamp).nanoseconds();
            if(t_first_lidar < 0) t_first_lidar = t;
            if((max_duration > 0.0) && ((double)(t - t_first_lidar)*1e-9 > max_duration)) break;
            odometry.addLidarTime(t);
            ++nb_scans;
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall).count();
    if(slip)
    {
        slip->finish();
        std::cout << "Slip window: " << slip->numNodes() << " nodes, mean solve " << slip->totalSolveMs()/std::max<size_t>(1, slip->numNodes())
                  << " ms, final gyr bias " << slip->gyrBias().transpose() << ", bias updates accepted " << slip->biasRule().nb_accepted
                  << " rejected " << slip->biasRule().nb_rejected << std::endl;
    }
    else
    {
        std::cout << "Final gyr bias " << odometry.gyrBias().transpose() << ", bias updates accepted " << odometry.biasRule().nb_accepted
                  << " rejected " << odometry.biasRule().nb_rejected << std::endl;
    }
    std::cout << nb_imu << " imu, " << nb_enc << " encoder, " << nb_scans << " scans read in " << wall << " s" << std::endl;
    return 0;
}
