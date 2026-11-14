#pragma once

// Gyroscope bias "update when stopped" rule of the wheel-gyro odometry (used by WheelGyroOdometry and
// by the slip window, see wheel_gyro_odometry.h). With the default parameters it is the original rule
// of the wheel_gyro_odometry node: once the stationary window is longer than zero_vel_time, the bias
// is set at every stationary sample to the mean of the samples between front + m and back - m,
// m = (zero_vel_time - bias_use_time)/2, and the window is capped to bias_max_time.
//
// Extensions (all off by default):
//   margin_start / margin_end (s): separate margins at the two edges (< 0: the default m). The
//       window is then required to be longer than margin_start + margin_end + min_use_time
//       (min_use_time < 0: bias_use_time, i.e. the old zero_vel_time requirement when the margins
//       are the default ones).
//   commit: do not touch the bias during the stop, compute it once when the stop ends (from the
//       samples up to the stop's end - margin_end).
//   max_block_dev (rad/s): stationarity gate. The used samples are split in blocks of block_time
//       seconds; the update is rejected when a block mean is further than this from the overall mean
//       (the vehicle was turning, however slowly, during part of the window).
//   max_change (rad/s): the update is rejected when it differs from the bias in use before the stop
//       by more than this.
//   axes: the components of the bias that are updated ("xyz", or e.g. "z"), the others are kept.
// A rejected update leaves the bias at its last accepted value.

#include "lice/types.h"

#include <deque>
#include <string>
#include <cmath>

struct GyrBiasRuleParams
{
    bool enabled = true;
    double zero_vel_time = 3.0;
    double bias_use_time = 2.0;
    double bias_max_time = 10.0;
    double margin_start = -1.0;
    double margin_end = -1.0;
    double min_use_time = -1.0;
    bool commit = false;
    double block_time = 0.5;
    double max_block_dev = 0.0;
    double max_change = 0.0;
    std::string axes = "xyz";
};

class GyrBiasStopRule
{
    public:
        GyrBiasStopRule() = default;
        explicit GyrBiasStopRule(const GyrBiasRuleParams& p) : p_(p)
        {
            const double m = 0.5*(p.zero_vel_time - p.bias_use_time);
            ms_ = (int64_t)(((p.margin_start < 0.0) ? m : p.margin_start)*kNs);
            me_ = (int64_t)(((p.margin_end < 0.0) ? m : p.margin_end)*kNs);
            const double use = (p.min_use_time < 0.0) ? p.bias_use_time : p.min_use_time;
            // Old rule: window > zero_vel_time = 2m + bias_use_time
            required_ = ms_ + me_ + (int64_t)(use*kNs);
        }

        int nb_accepted = 0;
        int nb_rejected = 0;

        // A stationary integration step ending at t with the raw (mean) gyroscope reading
        void stopped(const int64_t t, const Vec3& gyr_raw, Vec3& bias)
        {
            if(!p_.enabled) return;
            if(window_.empty()) bias_before_ = bias;
            window_.push_back({t, gyr_raw});
            if(!p_.commit)
            {
                update(bias);
                // Limit the length of the accumulation window (old rule: t - bias_max - 2m)
                const int64_t t_drop = t - (int64_t)(p_.bias_max_time*kNs) - ms_ - me_;
                while(!window_.empty() && window_.front().first < t_drop) window_.pop_front();
            }
        }

        // A moving integration step: the stop (if any) is over
        void moving(Vec3& bias)
        {
            if(p_.enabled && p_.commit && !window_.empty())
            {
                // Only the last bias_max_time seconds of usable samples
                const int64_t t_keep = window_.back().first - me_ - (int64_t)(p_.bias_max_time*kNs) - ms_;
                while(!window_.empty() && window_.front().first < t_keep) window_.pop_front();
                update(bias);
            }
            window_.clear();
        }

    private:
        static constexpr double kNs = 1e9;
        GyrBiasRuleParams p_;
        int64_t ms_ = 0, me_ = 0, required_ = 0;
        std::deque<std::pair<int64_t, Vec3>> window_;
        Vec3 bias_before_ = Vec3::Zero();

        void update(Vec3& bias)
        {
            if(window_.size() < 2) return;
            const int64_t window_time = window_.back().first - window_.front().first;
            if(window_time <= required_) return;
            const int64_t t_min = window_.front().first + ms_;
            const int64_t t_max = window_.back().first - me_;
            Vec3 sum = Vec3::Zero();
            int num = 0;
            for(const auto& s : window_)
            {
                if(s.first >= t_min && s.first <= t_max) { sum += s.second; ++num; }
            }
            if(num == 0) return;
            const Vec3 mean = sum/(double)num;
            if(p_.max_block_dev > 0.0)
            {
                const int64_t block = (int64_t)(p_.block_time*kNs);
                int64_t b0 = t_min;
                while(b0 + block <= t_max)
                {
                    Vec3 bs = Vec3::Zero();
                    int bn = 0;
                    for(const auto& s : window_)
                    {
                        if(s.first >= b0 && s.first < b0 + block) { bs += s.second; ++bn; }
                    }
                    if(bn > 0 && (bs/(double)bn - mean).norm() > p_.max_block_dev)
                    {
                        ++nb_rejected;
                        return;
                    }
                    b0 += block;
                }
            }
            if(p_.max_change > 0.0 && (mean - bias_before_).norm() > p_.max_change)
            {
                ++nb_rejected;
                return;
            }
            for(int k = 0; k < 3; ++k)
            {
                if(p_.axes.find((char)('x' + k)) != std::string::npos) bias[k] = mean[k];
            }
            ++nb_accepted;
        }
};
