#pragma once

// Slip-aware sliding window of the wheel-gyro odometry: the wheel encoder fused with the
// accelerometer, so that wheel slip (the encoder disagreeing with the accelerometer) loses weight.
//
// Orientation: not estimated. It is the gyroscope integration alone (as in the wheel-gyro odometry),
// the gyroscope bias coming from the "update when stopped" rule (gyr_bias_stop_rule.h), "stopped"
// meaning no encoder tick AND the optimised speed of the newest node below stop_speed_threshold.
//
// One node per LiDAR scan timestamp (only the timestamps are used, no registration), the window
// covering `window_duration` seconds. States: position p and velocity v of the IMU frame (odom frame)
// of each node; accelerometer bias ba (constant over the window, random walk across
// marginalisations); gravity g (odom frame, fixed norm, sphere manifold: it absorbs the tilt of the
// gyro-integrated frame). Factors between consecutive nodes i, j:
//   - accelerometer preintegration (velocity and position, rotated with the fixed gyro rotations), as
//     the LPM preintegration: the rotated acceleration piecewise linear and integrated in closed form,
//     exactly linear in ba;
//   - wheel-gyro frame-to-frame translation: the encoder displacement integrated with the gyro
//     rotations, expressed in the wheel frame at i (along-track sigma proportional to the distance,
//     lateral/vertical sigma proportional to the interval's duration), under a robust loss (Cauchy by
//     default, scale in standard deviations of the whitened residual): when the wheel and the
//     accelerometer disagree, the wheel factor loses weight and the accelerometer drives the state.
//     `wheel_factor = "split"` uses two factors (along-track, lateral/vertical) with their own loss,
//     `wheel_factor = "axis"` (default) one factor per axis (along-track, lateral, vertical) with its own
//     loss: scale 3 along-track (rough roads) and 1 laterally/vertically.
// Marginalisation: the oldest node's [p v] leaving the window is removed with the Schur complement of
// every factor connected to it (linearised at the current estimate, the robust losses as their IRLS
// weight sqrt(rho')). The result is a dense Gaussian prior in square-root information form with a
// fixed linearisation point on [p v] of the new oldest node, ba and g (11D: g in a fixed orthonormal
// tangent basis at its linearisation point), and a random walk of ba and g is added. The problem is
// linear but for the gravity sphere and the robust losses, so no first-estimate Jacobians. The gauge
// (position) is fixed by a prior on the first node's position.
//
// Not thread safe: the caller serialises the calls.

#include "lice/types.h"
#include "lice/gyr_bias_stop_rule.h"

#include <deque>
#include <memory>
#include <vector>
#include <string>
#include <functional>
#include <fstream>

struct WheelGyroSlipWindowOptions
{
    double wheel_scale = 1.0;           // m per encoder count
    Mat4 T_imu_wheel = Mat4::Identity();
    double gravity_norm = 9.81;         // m/s^2
    double window_duration = 5.0;       // s
    int min_nodes = 3;
    int max_iterations = 10;
    double acc_noise_density = 0.05;    // m/s^2/sqrt(Hz)
    double wheel_along_std_abs = 0.005; // m per interval
    double wheel_along_std_rel = 0.01;  // ratio of the interval's distance
    double nhc_lat_vel_std = 0.1;       // m/s (times the interval's duration)
    double nhc_vert_vel_std = 0.1;      // m/s
    std::string wheel_factor = "axis";  // joint: one 3D factor; split: along-track + lateral/vertical; axis: one per axis
    std::string wheel_loss = "cauchy";  // cauchy, huber or none
    double wheel_loss_scale = 3.0;      // standard deviations (joint factor, or along-track when split/axis)
    double nhc_loss_scale = 1.0;        // lateral/vertical (split/axis)
    double acc_bias_prior_std = 0.2;    // m/s^2, zero-mean prior on the first node
    double acc_bias_walk_std = 1e-3;    // m/s^2/sqrt(s)
    double gravity_prior_std = 0.1;     // rad, on the first node
    double gravity_walk_std = 1e-4;     // rad/sqrt(s)
    double init_vel_std = 0.5;          // m/s
    double anchor_pos_std = 1e-3;       // m, first node
    bool marginalise = true;            // false: a simple prior from the previous solution (comparison)
    bool use_acc = true;                // false: no accelerometer factor (wheel-gyro only, for checks)
    double stop_speed_threshold = 0.25; // m/s
    double zero_vel_rot_thr = 1e-3;     // rad, rotation increments discarded while stopped
    Vec3 gyr_bias_init = Vec3::Zero();
    GyrBiasRuleParams bias_rule;
    bool marg_self_check = false;       // check each marginalisation prior (marg_log)
};

class WheelGyroSlipWindow
{
    public:
        // Pose and velocity of the IMU frame in the odom frame
        struct State
        {
            int64_t t = 0;
            Vec3 pos = Vec3::Zero();
            Mat3 rot = Mat3::Identity();
            Vec3 vel = Vec3::Zero();
        };

        explicit WheelGyroSlipWindow(const WheelGyroSlipWindowOptions& options);
        ~WheelGyroSlipWindow();

        // Pose of the IMU frame in the odom frame at the first node, to express the window in the
        // caller's odom frame. Default: identity
        std::function<bool(const int64_t t, Vec3& pos, Mat3& rot)> initial_pose;
        // The newest node after each optimisation, and each node leaving the window (final estimate)
        std::function<void(const State&)> on_newest;
        std::function<void(const State&)> on_marginalised;
        // Optional logs (csv, written when open): per node diagnostics (newest after each optimisation,
        // and the final one), and the marginalisation self check
        std::ofstream diag_log;
        std::ofstream diag_smoothed_log;
        std::ofstream marg_log;
        static const char* kDiagHeader;

        // Inputs, in increasing time order per stream (older or equal timestamps are dropped). The
        // encoder count is already unwrapped
        void addImu(const int64_t t, const Vec3& acc, const Vec3& gyr);
        void addEncoder(const int64_t t, const double count);
        void addLidarTime(const int64_t t);

        // The pose and velocity at t (at or after the oldest node), integrated from the newest node at
        // or before t with the buffered IMU and encoder data. False if not available (yet)
        bool predict(const int64_t t, State& state);

        // Optimised speed of the newest node, and the current gyroscope bias
        double lastSpeed() const { return last_speed_; }
        const Vec3& gyrBias() const { return gyr_bias_; }
        const GyrBiasStopRule& biasRule() const { return bias_rule_; }
        bool initialised() const { return !nodes_.empty(); }

        // The remaining window into on_marginalised (end of the data)
        void finish();

        size_t numNodes() const { return nb_nodes_total_; }
        double totalSolveMs() const { return total_solve_ms_; }

    private:
        struct ImuSample
        {
            int64_t t = 0;
            Vec3 acc = Vec3::Zero();
            Vec3 gyr = Vec3::Zero();
        };
        struct EncoderSample
        {
            int64_t t = 0;
            double count = 0.0;
        };
        // Everything integrated between two consecutive nodes
        struct Preint
        {
            double dt = 0.0;
            Mat3 dR = Mat3::Identity();     // IMU rotation from i to j (gyro, bias removed)
            Vec3 dv = Vec3::Zero();         // in the IMU frame at i, dv(ba) = dv - Jv*ba
            Vec3 dp = Vec3::Zero();         // dp(ba) = dp - Jp*ba
            Mat3 Jv = Mat3::Zero();
            Mat3 Jp = Mat3::Zero();
            Vec3 dpw = Vec3::Zero();        // wheel displacement in the wheel frame at i
            double dist = 0.0;              // signed encoder distance
            bool stopped = false;           // every step of the interval was stationary
        };
        struct Node
        {
            int64_t t = 0;
            Mat3 R = Mat3::Identity();      // fixed (gyro)
            double p[3] = {0, 0, 0};
            double v[3] = {0, 0, 0};
            Preint pre;                     // from the previous node (unused for the first)
            bool has_pre = false;
            Vec3 gyr_end = Vec3::Zero();    // bias corrected angular velocity at t
        };
        // Square-root information prior: r = J dx + r0, dx = [p-p0, v-v0, ba-ba0, B^T (g-g0)/|g0|]
        struct Prior
        {
            Vec3 p0 = Vec3::Zero(), v0 = Vec3::Zero(), ba0 = Vec3::Zero(), g0 = Vec3::Zero();
            Eigen::Matrix<double, 3, 2> B = Eigen::Matrix<double, 3, 2>::Zero();
            Eigen::Matrix<double, 11, 11> J = Eigen::Matrix<double, 11, 11>::Zero();
            Eigen::Matrix<double, 11, 1> r0 = Eigen::Matrix<double, 11, 1>::Zero();
        };
        struct Factor;

        WheelGyroSlipWindowOptions opt_;
        Mat3 R_iw_ = Mat3::Identity();
        Vec3 t_iw_ = Vec3::Zero();

        std::deque<ImuSample> imu_;
        std::deque<EncoderSample> enc_;
        std::deque<int64_t> pending_;

        std::deque<std::unique_ptr<Node>> nodes_;
        double ba_[3] = {0, 0, 0};
        double g_[3] = {0, 0, 0};
        Prior prior_;

        Vec3 gyr_bias_ = Vec3::Zero();
        GyrBiasStopRule bias_rule_;
        double last_speed_ = 0.0;

        size_t nb_nodes_total_ = 0;
        double total_solve_ms_ = 0.0;
        int nb_marg_ = 0;

        void tryProcess();
        void trimBuffers();
        Vec3 gyrAt(const int64_t t) const;
        void initFirstNode(const int64_t t);
        void addNode(const int64_t t);
        // Integration over [t0, t1]; the bias rule is only fed when update_bias
        Preint integrate(const int64_t t0, const int64_t t1, const bool update_bias);
        Vec3 wheelSigmas(const Preint& pre) const;
        void intervalFactors(const size_t j, std::vector<Factor>& out);
        void priorFactor(std::vector<Factor>& out);
        int solve();
        void marginaliseOldest();
        Vec3 wheelResiduals(const size_t j) const;
        double lossWeight(const double whitened_norm, const double scale) const;
        void writeDiag(std::ofstream& f, const Node& n, const size_t j, const double ms, const int it, const bool newest);
        State toState(const Node& n) const;
};
