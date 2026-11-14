#include "lice/wheel_gyro_odometry.h"
#include "lice/math_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace
{

const int64_t kNanoToSec = 1000000000;

// Get the first timestamp of the buffer that is strictly after the given one
// (returns the max int64_t if there is none)
template <typename T>
inline int64_t nextTimeAfter(const std::deque<T>& data, const int64_t t)
{
    auto it = std::upper_bound(data.begin(), data.end(), t,
            [](const int64_t& a, const T& b){ return a < b.t; });
    if(it == data.end())
    {
        return std::numeric_limits<int64_t>::max();
    }
    return it->t;
}

// Linearly interpolate the value of a time-sorted buffer at the given timestamp.
// Returns false if the timestamp is not covered by the buffer.
template <typename T, typename V, typename ValueFn>
inline bool interpolateSamples(const std::deque<T>& data, const int64_t t, ValueFn value_fn, V& output)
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
            [](const T& a, const int64_t& b){ return a.t < b; });
    if(it->t == t)
    {
        output = value_fn(*it);
        return true;
    }
    // The range check above guarantees that `it` is neither the first nor the past-the-end iterator
    const T& s1 = *it;
    const T& s0 = *(it - 1);
    const double dt = (double)(s1.t - s0.t);
    if(dt <= 0.0)
    {
        return false;
    }
    const double alpha = (double)(t - s0.t) / dt;
    output = value_fn(s0) + alpha * (value_fn(s1) - value_fn(s0));
    return true;
}

} // namespace


WheelGyroOdometry::WheelGyroOdometry(const WheelGyroOdometryParams& params)
    : p_(params)
{
    T_wheel_imu_ = p_.T_wheel_imu;
    T_imu_wheel_ = T_wheel_imu_.inverse();
    gyr_bias_ = p_.gyr_bias_init;
    bias_rule_ = GyrBiasStopRule(p_.bias_rule);
    if(p_.use_acc_slip_window)
    {
        p_.slip.T_imu_wheel = T_imu_wheel_;
        p_.slip.wheel_scale = p_.wheel_scale;
        p_.slip.zero_vel_rot_thr = p_.zero_vel_rot_thr;
        p_.slip.gyr_bias_init = p_.gyr_bias_init;
        slip_ = std::make_unique<WheelGyroSlipWindow>(p_.slip);
        // The window starts at the wheel-gyro pose so that both are in the same odom frame
        slip_->initial_pose = [this](const int64_t t, Vec3& pos, Mat3& rot){ return this->wheelGyroPose(t, pos, rot); };
    }
}

bool WheelGyroOdometry::addEncoder(const int64_t t, const double raw_count)
{
    // The unwrapping state is only updated for the readings that are actually used
    if(!encoder_samples_.empty() && (t <= encoder_samples_.back().t))
    {
        return false;
    }

    if(encoder_samples_.empty() && !has_encoder_)
    {
        has_encoder_ = true;
        last_raw_count_ = raw_count;
        unwrapped_count_ = raw_count;
    }
    else
    {
        // Unwrap the encoder count (the encoder counter rolls over at `encoder_wrap`)
        double diff = raw_count - last_raw_count_;
        if(std::abs(diff) > (0.5*p_.encoder_wrap))
        {
            diff -= std::copysign(p_.encoder_wrap, diff);
        }
        unwrapped_count_ += diff;
        last_raw_count_ = raw_count;
    }

    encoder_samples_.push_back({t, unwrapped_count_});
    std::vector<Output> outputs;
    pending_ = &outputs;
    this->integrateOdometry();
    pending_ = nullptr;
    if(slip_)
    {
        slip_->addEncoder(t, unwrapped_count_);
    }
    this->emit(outputs);
    return true;
}

bool WheelGyroOdometry::addImu(const int64_t t, const Vec3& gyr, const Vec3& acc)
{
    if(!gyr_samples_.empty() && (t <= gyr_samples_.back().t))
    {
        return false;
    }

    GyrSample sample;
    sample.t = t;
    sample.ang_vel = gyr;
    gyr_samples_.push_back(sample);
    std::vector<Output> outputs;
    pending_ = &outputs;
    this->integrateOdometry();
    pending_ = nullptr;
    if(slip_)
    {
        slip_->addImu(t, acc, gyr);
    }
    this->emit(outputs);
    return true;
}

void WheelGyroOdometry::addLidarTime(const int64_t t)
{
    if(slip_)
    {
        slip_->addLidarTime(t);
    }
}

// Integrate the wheel encoder and the gyroscope up to the last timestamp both sensors cover.
// The two sensors are not assumed to be synchronised: the integration steps through the
// union of the two sets of timestamps and interpolates both signals at each step.
void WheelGyroOdometry::integrateOdometry()
{
    if((encoder_samples_.size() < 2) || (gyr_samples_.size() < 2))
    {
        return;
    }

    const int64_t t_limit = std::min(encoder_samples_.back().t, gyr_samples_.back().t);

    if(!odom_initialised_)
    {
        const int64_t t_start = std::max(encoder_samples_.front().t, gyr_samples_.front().t);
        if(t_start >= t_limit)
        {
            return;
        }
        odom_initialised_ = true;
        current_time_ = t_start;
        // The odom frame is the IMU frame at the first integration step, as in the
        // lidar_scan_odometry node. The state being the pose of the wheel frame, it is
        // initialised at T_imu_wheel so that the first published IMU pose is the identity.
        // `init_yaw` rotates the odom frame on top of that.
        const Mat4 T_odom_wheel_init = posRotToTransform(Vec3::Zero(), Vec3(0.0, 0.0, p_.init_yaw)) * T_imu_wheel_;
        pos_ = T_odom_wheel_init.block<3, 1>(0, 3);
        rot_ = T_odom_wheel_init.block<3, 3>(0, 0);
        this->pushOdom(current_time_, Vec3::Zero(), Vec3::Zero());
    }

    // With the slip window, the gyroscope bias is the window's, and the platform is only considered
    // stationary if the window's speed is low as well
    if(slip_)
    {
        gyr_bias_ = slip_->gyrBias();
    }

    while(current_time_ < t_limit)
    {
        const int64_t next_time = std::min({nextTimeAfter(encoder_samples_, current_time_),
                                            nextTimeAfter(gyr_samples_, current_time_),
                                            t_limit});
        if(next_time <= current_time_)
        {
            break;
        }
        const double dt = (double)(next_time - current_time_) / (double)kNanoToSec;

        double count_0 = 0.0;
        double count_1 = 0.0;
        Vec3 gyr_0 = Vec3::Zero();
        Vec3 gyr_1 = Vec3::Zero();
        auto get_count = [](const EncoderSample& s){ return s.count; };
        auto get_ang_vel = [](const GyrSample& s){ return s.ang_vel; };
        if(!interpolateSamples(encoder_samples_, current_time_, get_count, count_0)
            || !interpolateSamples(encoder_samples_, next_time, get_count, count_1)
            || !interpolateSamples(gyr_samples_, current_time_, get_ang_vel, gyr_0)
            || !interpolateSamples(gyr_samples_, next_time, get_ang_vel, gyr_1))
        {
            break;
        }

        // Mean angular velocity over the step, in the IMU frame then in the wheel frame
        const Vec3 gyr_raw = 0.5*(gyr_0 + gyr_1);
        const Vec3 ang_vel_imu = gyr_raw - gyr_bias_;
        const Vec3 ang_vel_wheel = T_wheel_imu_.block<3, 3>(0, 0) * ang_vel_imu;

        // The encoder measures the travelled distance along the y axis of the wheel frame
        const double dist = (count_1 - count_0) * p_.wheel_scale;
        Vec3 ang = ang_vel_wheel * dt;

        const bool stopped = (dist == 0.0) && (!slip_ || (slip_->lastSpeed() < p_.slip.stop_speed_threshold));
        if(stopped)
        {
            // The encoder did not tick: the platform is considered stationary
            if(!slip_)
            {
                bias_rule_.stopped(next_time, gyr_raw, gyr_bias_);
            }
            if(ang.norm() < p_.zero_vel_rot_thr)
            {
                ang = Vec3::Zero();
            }
        }
        else if(!slip_)
        {
            bias_rule_.moving(gyr_bias_);
        }

        // The position is integrated with the orientation at the beginning of the step
        pos_ += rot_ * Vec3(0.0, dist, 0.0);
        rot_ = rot_ * expMap(ang);

        this->pushOdom(next_time, Vec3(0.0, dist/dt, 0.0), ang_vel_wheel);
        current_time_ = next_time;
    }

    this->trimBuffers();
}

// The odometry output at the current state (the velocities given in the wheel frame)
void WheelGyroOdometry::pushOdom(const int64_t t, const Vec3& vel_wheel, const Vec3& ang_vel_wheel)
{
    const Mat4 T_odom_wheel = posRotToTransform(pos_, logMap(rot_));
    const Mat4 T_odom_imu = T_odom_wheel * T_wheel_imu_;

    Output out;
    out.t = t;
    out.pos = T_odom_imu.block<3, 1>(0, 3);
    out.rot = T_odom_imu.block<3, 3>(0, 0);

    // Velocity of the IMU origin, expressed in the IMU frame
    const Mat3 R_imu_wheel = T_imu_wheel_.block<3, 3>(0, 0);
    const Vec3 p_wheel_imu = T_wheel_imu_.block<3, 1>(0, 3);
    out.vel_imu = R_imu_wheel * (vel_wheel + ang_vel_wheel.cross(p_wheel_imu));
    out.ang_vel_imu = R_imu_wheel * ang_vel_wheel;

    if(slip_)
    {
        recent_poses_.push_back({t, out.pos, out.rot});
        while((recent_poses_.size() > 2) && (recent_poses_[1].t < t - (int64_t)(p_.sensor_buffer_time*kNanoToSec)))
        {
            recent_poses_.pop_front();
        }
    }
    if(pending_)
    {
        pending_->push_back(out);
    }
}

// The outputs of an integration, once the slip window has been given the same data: with the window,
// the pose and velocity are replaced by the window's prediction
void WheelGyroOdometry::emit(std::vector<Output>& outputs)
{
    for(auto& out : outputs)
    {
        if(slip_ && slip_->initialised())
        {
            WheelGyroSlipWindow::State s;
            Mat4 T_wheel_gyro = Mat4::Identity();
            T_wheel_gyro.block<3, 3>(0, 0) = out.rot;
            T_wheel_gyro.block<3, 1>(0, 3) = out.pos;
            if(slip_->predict(out.t, s))
            {
                Mat4 T = Mat4::Identity();
                T.block<3, 3>(0, 0) = s.rot;
                T.block<3, 1>(0, 3) = s.pos;
                slip_correction_ = T * T_wheel_gyro.inverse();
                out.pos = s.pos;
                out.rot = s.rot;
                out.vel_imu = s.rot.transpose() * s.vel;
            }
            else
            {
                // Not covered by the window (should not happen): the last correction
                const Mat4 T = slip_correction_ * T_wheel_gyro;
                out.pos = T.block<3, 1>(0, 3);
                out.rot = T.block<3, 3>(0, 0);
                out.vel_imu = out.rot.transpose() * (slip_correction_.block<3, 3>(0, 0) * T_wheel_gyro.block<3, 3>(0, 0) * out.vel_imu);
            }
        }
        if(on_odom)
        {
            on_odom(out);
        }
    }
}

// Drop the raw readings that have already been integrated
void WheelGyroOdometry::trimBuffers()
{
    const int64_t t_min = current_time_ - (int64_t)(p_.sensor_buffer_time*kNanoToSec);
    while((encoder_samples_.size() > 2) && (encoder_samples_[1].t < t_min))
    {
        encoder_samples_.pop_front();
    }
    while((gyr_samples_.size() > 2) && (gyr_samples_[1].t < t_min))
    {
        gyr_samples_.pop_front();
    }
}

bool WheelGyroOdometry::wheelGyroPose(const int64_t t, Vec3& pos, Mat3& rot) const
{
    if(recent_poses_.empty() || (t < recent_poses_.front().t))
    {
        return false;
    }
    auto it = std::lower_bound(recent_poses_.begin(), recent_poses_.end(), t,
            [](const PoseSample& a, const int64_t& b){ return a.t < b; });
    if(it == recent_poses_.end())
    {
        // Past the integration (by less than a sample): the last pose
        pos = recent_poses_.back().pos;
        rot = recent_poses_.back().rot;
        return true;
    }
    if((it->t == t) || (it == recent_poses_.begin()))
    {
        pos = it->pos;
        rot = it->rot;
        return true;
    }
    const PoseSample& s1 = *it;
    const PoseSample& s0 = *(it - 1);
    const double alpha = (double)(t - s0.t) / (double)(s1.t - s0.t);
    pos = s0.pos + alpha * (s1.pos - s0.pos);
    rot = Eigen::Quaterniond(s0.rot).slerp(alpha, Eigen::Quaterniond(s1.rot)).normalized().toRotationMatrix();
    return true;
}
