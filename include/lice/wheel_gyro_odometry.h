#pragma once

// Wheel encoder + gyroscope odometry (the core of the wheel_gyro_odometry node, without ROS so that it
// can also be run offline, see src/tools/wheel_gyro_offline.cpp).
//
// The encoder count is unwrapped, and the encoder and the gyroscope (not assumed to be synchronised)
// are integrated over the union of their timestamps, both signals being interpolated at each step:
// the wheel frame moves along its y axis by the encoder distance and rotates with the gyroscope. The
// gyroscope bias is estimated when the encoder does not tick (gyr_bias_stop_rule.h). Each integration
// step gives an odometry output (pose of the IMU frame in the odom frame, the IMU frame at the first
// step), through `on_odom`.
//
// With `use_acc_slip_window`, the accelerometer is fused with the wheel in a sliding window over the
// LiDAR scan timestamps (wheel_gyro_slip_window.h) that down-weights the wheel when it slips. The
// outputs are then the window's state, integrated with the IMU from the newest optimised node up to
// each step (same orientation source: the gyroscope; same odom frame: the window starts at the
// wheel-gyro pose), and the gyroscope bias is the window's (its own rule, the stationary condition
// also requiring the optimised speed below stop_speed_threshold). Before the window has its first
// node, the outputs are the wheel-gyro ones.
//
// Not thread safe: the caller serialises the calls.

#include "lice/types.h"
#include "lice/gyr_bias_stop_rule.h"
#include "lice/wheel_gyro_slip_window.h"

#include <deque>
#include <functional>
#include <memory>
#include <vector>

struct WheelGyroOdometryParams
{
    double wheel_scale = 1.0;           // m per encoder count
    double encoder_wrap = 16777216.0;   // the encoder counter rolls over there
    Mat4 T_wheel_imu = Mat4::Identity();
    Vec3 gyr_bias_init = Vec3::Zero();
    GyrBiasRuleParams bias_rule;        // the wheel-gyro integration's gyroscope bias
    double zero_vel_rot_thr = 1e-3;     // rad, rotation increments discarded while not ticking
    double init_yaw = 0.0;
    double sensor_buffer_time = 2.0;    // s
    // Slip-aware window (off: the plain wheel-gyro odometry)
    bool use_acc_slip_window = false;
    WheelGyroSlipWindowOptions slip;
};

class WheelGyroOdometry
{
    public:
        // Pose of the IMU frame in the odom frame, its velocity and angular velocity in the IMU frame
        struct Output
        {
            int64_t t = 0;
            Vec3 pos = Vec3::Zero();
            Mat3 rot = Mat3::Identity();
            Vec3 vel_imu = Vec3::Zero();
            Vec3 ang_vel_imu = Vec3::Zero();
        };

        explicit WheelGyroOdometry(const WheelGyroOdometryParams& params);

        std::function<void(const Output&)> on_odom;

        // Inputs. False when the reading is dropped (timestamp not increasing). The accelerometer is
        // only used by the slip window
        bool addEncoder(const int64_t t, const double raw_count);
        bool addImu(const int64_t t, const Vec3& gyr, const Vec3& acc = Vec3::Zero());
        // Timestamp of a LiDAR scan (a node of the slip window)
        void addLidarTime(const int64_t t);

        // The slip window, null when not used
        WheelGyroSlipWindow* slipWindow() { return slip_.get(); }
        const Vec3& gyrBias() const { return gyr_bias_; }
        const GyrBiasStopRule& biasRule() const { return bias_rule_; }

    private:
        struct EncoderSample
        {
            int64_t t = 0;
            double count = 0.0;
        };
        struct GyrSample
        {
            int64_t t = 0;
            Vec3 ang_vel = Vec3::Zero();
        };
        struct PoseSample
        {
            int64_t t = 0;
            Vec3 pos = Vec3::Zero();
            Mat3 rot = Mat3::Identity();
        };

        void integrateOdometry();
        void pushOdom(const int64_t t, const Vec3& vel_wheel, const Vec3& ang_vel_wheel);
        // The outputs of an integration are given to on_odom once the slip window has the same data
        void emit(std::vector<Output>& outputs);
        void trimBuffers();
        // Wheel-gyro pose of the IMU at t (from the recent outputs), for the slip window's first node
        bool wheelGyroPose(const int64_t t, Vec3& pos, Mat3& rot) const;

        WheelGyroOdometryParams p_;
        Mat4 T_imu_wheel_ = Mat4::Identity();
        Mat4 T_wheel_imu_ = Mat4::Identity();

        Vec3 gyr_bias_ = Vec3::Zero();
        GyrBiasStopRule bias_rule_;

        // Encoder unwrapping state
        bool has_encoder_ = false;
        double last_raw_count_ = 0.0;
        double unwrapped_count_ = 0.0;

        // Odometry state (pose of the wheel frame in the odom frame)
        bool odom_initialised_ = false;
        int64_t current_time_ = 0;
        Vec3 pos_ = Vec3::Zero();
        Mat3 rot_ = Mat3::Identity();

        std::deque<EncoderSample> encoder_samples_;
        std::deque<GyrSample> gyr_samples_;
        std::vector<Output>* pending_ = nullptr;

        // Slip window, the recent wheel-gyro poses (its first node), and the last correction applied to
        // the wheel-gyro pose (used when the window cannot predict a step)
        std::unique_ptr<WheelGyroSlipWindow> slip_;
        std::deque<PoseSample> recent_poses_;
        Mat4 slip_correction_ = Mat4::Identity();
};
