#include "lice/wheel_gyro_slip_window.h"
#include "lice/math_utils.h"

#include <ceres/ceres.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>

namespace
{

const int64_t kNanoToSec = 1000000000;
constexpr int kPriorDim = 11;   // tangent of [p(3) v(3) ba(3) g(2)]

using Mat32 = Eigen::Matrix<double, 3, 2>;

template <typename T>
inline int64_t nextTimeAfter(const std::deque<T>& data, const int64_t t)
{
    auto it = std::upper_bound(data.begin(), data.end(), t, [](const int64_t& a, const T& b){ return a < b.t; });
    return (it == data.end()) ? std::numeric_limits<int64_t>::max() : it->t;
}

// Linear interpolation in a time-sorted buffer, false if t is not covered
template <typename T, typename V, typename ValueFn>
inline bool interpolateSamples(const std::deque<T>& data, const int64_t t, ValueFn value_fn, V& output)
{
    if(data.size() < 2 || t < data.front().t || t > data.back().t)
    {
        return false;
    }
    auto it = std::lower_bound(data.begin(), data.end(), t, [](const T& a, const int64_t& b){ return a.t < b; });
    if(it->t == t)
    {
        output = value_fn(*it);
        return true;
    }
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

// Orthonormal basis of the plane orthogonal to g
inline Mat32 tangentBasis(const Vec3& g)
{
    const Vec3 n = g.normalized();
    const Vec3 a = (std::abs(n.x()) < 0.9) ? Vec3::UnitX() : Vec3::UnitY();
    const Vec3 b1 = (a - n*n.dot(a)).normalized();
    Mat32 B;
    B.col(0) = b1;
    B.col(1) = n.cross(b1);
    return B;
}

// Accelerometer preintegration between two nodes, the rotation of the first node fixed (gyro)
struct AccFactor
{
    double dt;
    Mat3 Ri_T;
    Vec3 dv, dp;
    Mat3 Jv, Jp;
    Eigen::Matrix<double, 6, 6> sqrt_info;   // on [rp; rv]
    template <typename T>
    bool operator()(const T* pi, const T* vi, const T* pj, const T* vj, const T* ba, const T* g, T* r) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> Pi(pi), Vi(vi), Pj(pj), Vj(vj), Ba(ba), G(g);
        const T Tt = T(dt);
        const Eigen::Matrix<T, 3, 3> Rt = Ri_T.cast<T>();
        Eigen::Matrix<T, 6, 1> e;
        e.template head<3>() = Rt * (Pj - Pi - Vi*Tt - T(0.5)*G*Tt*Tt) - (dp.cast<T>() - Jp.cast<T>()*Ba);
        e.template tail<3>() = Rt * (Vj - Vi - G*Tt) - (dv.cast<T>() - Jv.cast<T>()*Ba);
        Eigen::Map<Eigen::Matrix<T, 6, 1>> R(r);
        R = sqrt_info.cast<T>() * e;
        return true;
    }
};

// Wheel-gyro frame-to-frame translation in the wheel frame at i (orientations fixed):
// e = R_wi^T (p_wj - p_wi) - dpw with p_w = p + R t_iw, whitened/selected by W (N x 3)
template <int N>
struct WheelFactor
{
    Mat3 Rwi_T;
    Vec3 lever_i, lever_j;
    Vec3 dpw;
    Eigen::Matrix<double, N, 3> W;
    template <typename T>
    bool operator()(const T* pi, const T* pj, T* r) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> Pi(pi), Pj(pj);
        const Eigen::Matrix<T, 3, 1> e = Rwi_T.cast<T>() * (Pj + lever_j.cast<T>() - Pi - lever_i.cast<T>()) - dpw.cast<T>();
        Eigen::Map<Eigen::Matrix<T, N, 1>> R(r);
        R = W.template cast<T>() * e;
        return true;
    }
};

// The marginalisation prior (see WheelGyroSlipWindow::Prior)
struct PriorFactor
{
    Vec3 p0, v0, ba0, g0;
    Mat32 B;
    Eigen::Matrix<double, kPriorDim, kPriorDim> J;
    Eigen::Matrix<double, kPriorDim, 1> r0;
    template <typename T>
    bool operator()(const T* p, const T* v, const T* ba, const T* g, T* r) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> P(p), V(v), Ba(ba), G(g);
        Eigen::Matrix<T, kPriorDim, 1> dx;
        dx.template segment<3>(0) = P - p0.cast<T>();
        dx.template segment<3>(3) = V - v0.cast<T>();
        dx.template segment<3>(6) = Ba - ba0.cast<T>();
        dx.template segment<2>(9) = B.transpose().cast<T>() * (G - g0.cast<T>()) / T(g0.norm());
        Eigen::Map<Eigen::Matrix<T, kPriorDim, 1>> R(r);
        R = J.cast<T>() * dx + r0.cast<T>();
        return true;
    }
};

ceres::LossFunction* makeLoss(const std::string& type, const double scale)
{
    if(type == "cauchy") return new ceres::CauchyLoss(scale);
    if(type == "huber") return new ceres::HuberLoss(scale);
    return nullptr;
}

} // namespace


struct WheelGyroSlipWindow::Factor
{
    std::unique_ptr<ceres::CostFunction> cost;
    std::unique_ptr<ceres::LossFunction> loss;
    std::vector<double*> blocks;
};

// wheel_*_weight: the robust loss weight rho'(s) of the wheel factor(s) at the reported estimate (the
// joint factor gives the same value in both columns)
const char* WheelGyroSlipWindow::kDiagHeader = "t,wheel_speed,opt_speed,opt_along_speed,opt_lat_speed,opt_vert_speed,wheel_along_res,wheel_along_weight,nhc_lat_res,nhc_vert_res,nhc_weight,ba_x,ba_y,ba_z,g_x,g_y,g_z,bg_x,bg_y,bg_z,stopped";


WheelGyroSlipWindow::WheelGyroSlipWindow(const WheelGyroSlipWindowOptions& options)
    : opt_(options)
{
    R_iw_ = opt_.T_imu_wheel.block<3, 3>(0, 0);
    t_iw_ = opt_.T_imu_wheel.block<3, 1>(0, 3);
    gyr_bias_ = opt_.gyr_bias_init;
    bias_rule_ = GyrBiasStopRule(opt_.bias_rule);
}

WheelGyroSlipWindow::~WheelGyroSlipWindow() = default;

void WheelGyroSlipWindow::addImu(const int64_t t, const Vec3& acc, const Vec3& gyr)
{
    if(!imu_.empty() && t <= imu_.back().t)
    {
        return;
    }
    imu_.push_back({t, acc, gyr});
    tryProcess();
}

void WheelGyroSlipWindow::addEncoder(const int64_t t, const double count)
{
    if(!enc_.empty() && t <= enc_.back().t)
    {
        return;
    }
    enc_.push_back({t, count});
    tryProcess();
}

void WheelGyroSlipWindow::addLidarTime(const int64_t t)
{
    if(!pending_.empty() && t <= pending_.back())
    {
        return;
    }
    pending_.push_back(t);
    tryProcess();
}

void WheelGyroSlipWindow::finish()
{
    for(const auto& n : nodes_)
    {
        if(on_marginalised) on_marginalised(toState(*n));
    }
}

// A node is created once both the IMU and the encoder cover its timestamp
void WheelGyroSlipWindow::tryProcess()
{
    while(!pending_.empty() && imu_.size() >= 2 && enc_.size() >= 2)
    {
        const int64_t t = pending_.front();
        if(t > imu_.back().t || t > enc_.back().t)
        {
            return;
        }
        pending_.pop_front();
        if(nodes_.empty())
        {
            if(t < imu_.front().t || t < enc_.front().t)
            {
                continue;
            }
            initFirstNode(t);
        }
        else
        {
            if(t <= nodes_.back()->t)
            {
                continue;
            }
            addNode(t);
        }
        trimBuffers();
    }
}

// Keep the data from 1 s before the newest node (the predictions integrate from the newest node)
void WheelGyroSlipWindow::trimBuffers()
{
    const int64_t t_min = nodes_.back()->t - kNanoToSec;
    while(imu_.size() > 2 && imu_[1].t < t_min) imu_.pop_front();
    while(enc_.size() > 2 && enc_[1].t < t_min) enc_.pop_front();
}

Vec3 WheelGyroSlipWindow::gyrAt(const int64_t t) const
{
    Vec3 w = Vec3::Zero();
    interpolateSamples(imu_, t, [](const ImuSample& s){ return s.gyr; }, w);
    return w - gyr_bias_;
}

void WheelGyroSlipWindow::initFirstNode(const int64_t t)
{
    auto n = std::make_unique<Node>();
    n->t = t;
    Vec3 p0 = Vec3::Zero();
    Mat3 R0 = Mat3::Identity();
    if(initial_pose && !initial_pose(t, p0, R0))
    {
        p0 = Vec3::Zero();
        R0 = Mat3::Identity();
    }
    n->R = R0;
    for(int k = 0; k < 3; ++k) n->p[k] = p0[k];

    // Gravity from the mean specific force over the last 0.5 s (f = R^T (a - g), a ~ 0)
    Vec3 f = Vec3::Zero();
    int nb = 0;
    for(const auto& s : imu_)
    {
        if(s.t <= t && s.t >= t - kNanoToSec/2)
        {
            f += s.acc;
            ++nb;
        }
    }
    f = (nb == 0) ? imu_.back().acc : Vec3(f/(double)nb);
    const Vec3 g = -(R0*f).normalized() * opt_.gravity_norm;
    for(int k = 0; k < 3; ++k) g_[k] = g[k];

    // Initial velocity from the encoder over the last 0.1 s
    auto get_count = [](const EncoderSample& s){ return s.count; };
    const int64_t t0 = std::max(enc_.front().t, t - kNanoToSec/10);
    double c0 = 0.0, c1 = 0.0, speed = 0.0;
    if(t0 < t && interpolateSamples(enc_, t0, get_count, c0) && interpolateSamples(enc_, t, get_count, c1))
    {
        speed = (c1 - c0)*opt_.wheel_scale / ((double)(t - t0)*1e-9);
    }
    const Vec3 v = R0 * R_iw_ * Vec3(0.0, speed, 0.0);
    for(int k = 0; k < 3; ++k) n->v[k] = v[k];
    n->gyr_end = gyrAt(t);
    last_speed_ = std::abs(speed);

    // Anchor (gauge) and initial velocity, bias and gravity priors
    prior_ = Prior();
    prior_.p0 = p0;
    prior_.v0 = v;
    prior_.g0 = g;
    prior_.B = tangentBasis(g);
    Eigen::Matrix<double, kPriorDim, 1> s;
    s << Vec3::Constant(opt_.anchor_pos_std), Vec3::Constant(opt_.init_vel_std),
         Vec3::Constant(opt_.acc_bias_prior_std), Eigen::Vector2d::Constant(opt_.gravity_prior_std);
    prior_.J = s.cwiseInverse().asDiagonal();

    nodes_.push_back(std::move(n));
    ++nb_nodes_total_;
    writeDiag(diag_log, *nodes_.back(), 0, 0.0, 0, true);
    if(on_newest) on_newest(toState(*nodes_.back()));
}

// Integrate the IMU and the encoder over [t0, t1] (union of the sample times, both linearly
// interpolated, as the wheel-gyro odometry), the stationary steps feeding the gyroscope bias rule
WheelGyroSlipWindow::Preint WheelGyroSlipWindow::integrate(const int64_t t0, const int64_t t1, const bool update_bias)
{
    Preint pre;
    pre.dt = (double)(t1 - t0)*1e-9;
    pre.stopped = true;
    Mat3 dR = Mat3::Identity();
    auto get_count = [](const EncoderSample& s){ return s.count; };
    auto get_gyr = [](const ImuSample& s){ return s.gyr; };
    auto get_acc = [](const ImuSample& s){ return s.acc; };
    int64_t t = t0;
    while(t < t1)
    {
        const int64_t tn = std::min({nextTimeAfter(enc_, t), nextTimeAfter(imu_, t), t1});
        if(tn <= t)
        {
            break;
        }
        const double dt = (double)(tn - t)*1e-9;
        double c0 = 0, c1 = 0;
        Vec3 w0, w1, a0, a1;
        if(!interpolateSamples(enc_, t, get_count, c0) || !interpolateSamples(enc_, tn, get_count, c1)
            || !interpolateSamples(imu_, t, get_gyr, w0) || !interpolateSamples(imu_, tn, get_gyr, w1)
            || !interpolateSamples(imu_, t, get_acc, a0) || !interpolateSamples(imu_, tn, get_acc, a1))
        {
            break;
        }
        const Vec3 gyr_raw = 0.5*(w0 + w1);
        const double dist = (c1 - c0)*opt_.wheel_scale;
        const bool stopped = (dist == 0.0) && (last_speed_ < opt_.stop_speed_threshold);
        if(update_bias)
        {
            if(stopped) bias_rule_.stopped(tn, gyr_raw, gyr_bias_); else bias_rule_.moving(gyr_bias_);
        }
        pre.stopped = pre.stopped && stopped;

        Vec3 ang = (gyr_raw - gyr_bias_)*dt;
        if(stopped && ang.norm() < opt_.zero_vel_rot_thr)
        {
            ang = Vec3::Zero();
        }

        // Wheel: displacement along the wheel y axis, with the rotation at the beginning of the step
        pre.dpw += R_iw_.transpose() * dR * R_iw_ * Vec3(0.0, dist, 0.0);
        pre.dist += dist;
        // Accelerometer (as the LPM preintegration): the acceleration rotated at both ends of the step,
        // linear over the step and integrated in closed form, the bias through the Jacobians
        const Mat3 dR1 = dR * expMap(ang);
        const Vec3 ar0 = dR * a0;
        const Vec3 ar1 = dR1 * a1;
        pre.dp += pre.dv*dt + (2.0*ar0 + ar1)*(dt*dt/6.0);
        pre.Jp += pre.Jv*dt + (2.0*dR + dR1)*(dt*dt/6.0);
        pre.dv += 0.5*(ar0 + ar1)*dt;
        pre.Jv += 0.5*(dR + dR1)*dt;
        dR = dR1;
        t = tn;
    }
    pre.dR = dR;
    return pre;
}

bool WheelGyroSlipWindow::predict(const int64_t t, State& state)
{
    if(nodes_.empty())
    {
        return false;
    }
    // The newest node at or before t
    int idx = (int)nodes_.size() - 1;
    while(idx >= 0 && nodes_[idx]->t > t) --idx;
    if(idx < 0)
    {
        return false;
    }
    const Node& n = *nodes_[idx];
    if(imu_.empty() || enc_.empty() || t > imu_.back().t || t > enc_.back().t || n.t < imu_.front().t || n.t < enc_.front().t)
    {
        return false;
    }
    const Preint pre = integrate(n.t, t, false);
    const Vec3 g(g_), ba(ba_), p(n.p), v(n.v);
    state.t = t;
    state.rot = n.R * pre.dR;
    state.pos = p + v*pre.dt + 0.5*g*pre.dt*pre.dt + n.R*(pre.dp - pre.Jp*ba);
    state.vel = v + g*pre.dt + n.R*(pre.dv - pre.Jv*ba);
    return true;
}

void WheelGyroSlipWindow::addNode(const int64_t t)
{
    Node& prev = *nodes_.back();
    auto n = std::make_unique<Node>();
    n->t = t;
    n->pre = integrate(prev.t, t, true);
    n->has_pre = true;
    n->gyr_end = gyrAt(t);
    n->R = prev.R * n->pre.dR;

    // Prediction: position from the wheel, velocity from the accelerometer
    const Vec3 pi(prev.p), vi(prev.v), ba(ba_), g(g_);
    const Vec3 pj = pi + prev.R*t_iw_ + prev.R*R_iw_*n->pre.dpw - n->R*t_iw_;
    Vec3 vj = vi + g*n->pre.dt + prev.R*(n->pre.dv - n->pre.Jv*ba);
    if(!opt_.use_acc)
    {
        vj = (pj - pi)/n->pre.dt;
    }
    for(int k = 0; k < 3; ++k)
    {
        n->p[k] = pj[k];
        n->v[k] = vj[k];
    }
    nodes_.push_back(std::move(n));
    ++nb_nodes_total_;

    const auto t_start = std::chrono::steady_clock::now();
    const int iterations = solve();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    total_solve_ms_ += ms;
    last_speed_ = Vec3(nodes_.back()->v).norm();
    writeDiag(diag_log, *nodes_.back(), nodes_.size() - 1, ms, iterations, true);
    if(on_newest) on_newest(toState(*nodes_.back()));

    while((int)nodes_.size() > opt_.min_nodes && (double)(nodes_.back()->t - nodes_.front()->t)*1e-9 > opt_.window_duration)
    {
        marginaliseOldest();
    }
}

// Whitening of the wheel displacement error [lateral (x), along (y), vertical (z)]
Vec3 WheelGyroSlipWindow::wheelSigmas(const Preint& pre) const
{
    return Vec3(std::max(1e-4, opt_.nhc_lat_vel_std*pre.dt),
                opt_.wheel_along_std_abs + opt_.wheel_along_std_rel*std::abs(pre.dist),
                std::max(1e-4, opt_.nhc_vert_vel_std*pre.dt));
}

// The factors of the interval ending at node j (index in the window, j >= 1)
void WheelGyroSlipWindow::intervalFactors(const size_t j, std::vector<Factor>& out)
{
    Node& a = *nodes_[j - 1];
    Node& b = *nodes_[j];
    const Preint& pre = b.pre;
    if(opt_.use_acc)
    {
        // White accelerometer noise: covariance of [dp, dv]
        const double T = pre.dt;
        const double s2 = opt_.acc_noise_density*opt_.acc_noise_density;
        Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
        cov.block<3, 3>(0, 0) = Mat3::Identity()*s2*T*T*T/3.0;
        cov.block<3, 3>(0, 3) = Mat3::Identity()*s2*T*T/2.0;
        cov.block<3, 3>(3, 0) = Mat3::Identity()*s2*T*T/2.0;
        cov.block<3, 3>(3, 3) = Mat3::Identity()*s2*T;
        const Eigen::Matrix<double, 6, 6> L = Eigen::Matrix<double, 6, 6>(cov.inverse()).llt().matrixL();
        Factor f;
        f.cost.reset(new ceres::AutoDiffCostFunction<AccFactor, 6, 3, 3, 3, 3, 3, 3>(
                    new AccFactor{T, a.R.transpose(), pre.dv, pre.dp, pre.Jv, pre.Jp, L.transpose()}));
        f.blocks = {a.p, a.v, b.p, b.v, ba_, g_};
        out.push_back(std::move(f));
    }
    const Mat3 Rwi_T = (a.R*R_iw_).transpose();
    const Vec3 li = a.R*t_iw_;
    const Vec3 lj = b.R*t_iw_;
    const Vec3 sig = wheelSigmas(pre);
    if(opt_.wheel_factor == "axis")
    {
        // One factor per wheel axis (lateral, along-track, vertical), each with its own loss
        for(int k = 0; k < 3; ++k)
        {
            Eigen::Matrix<double, 1, 3> Wk = Eigen::Matrix<double, 1, 3>::Zero();
            Wk(0, k) = 1.0/sig[k];
            Factor fk;
            fk.cost.reset(new ceres::AutoDiffCostFunction<WheelFactor<1>, 1, 3, 3>(new WheelFactor<1>{Rwi_T, li, lj, pre.dpw, Wk}));
            fk.loss.reset(makeLoss(opt_.wheel_loss, (k == 1) ? opt_.wheel_loss_scale : opt_.nhc_loss_scale));
            fk.blocks = {a.p, b.p};
            out.push_back(std::move(fk));
        }
    }
    else if(opt_.wheel_factor == "split")
    {
        Eigen::Matrix<double, 1, 3> Wa = Eigen::Matrix<double, 1, 3>::Zero();
        Wa(0, 1) = 1.0/sig[1];
        Factor fa;
        fa.cost.reset(new ceres::AutoDiffCostFunction<WheelFactor<1>, 1, 3, 3>(new WheelFactor<1>{Rwi_T, li, lj, pre.dpw, Wa}));
        fa.loss.reset(makeLoss(opt_.wheel_loss, opt_.wheel_loss_scale));
        fa.blocks = {a.p, b.p};
        out.push_back(std::move(fa));
        Eigen::Matrix<double, 2, 3> Wn = Eigen::Matrix<double, 2, 3>::Zero();
        Wn(0, 0) = 1.0/sig[0];
        Wn(1, 2) = 1.0/sig[2];
        Factor fn;
        fn.cost.reset(new ceres::AutoDiffCostFunction<WheelFactor<2>, 2, 3, 3>(new WheelFactor<2>{Rwi_T, li, lj, pre.dpw, Wn}));
        fn.loss.reset(makeLoss(opt_.wheel_loss, opt_.nhc_loss_scale));
        fn.blocks = {a.p, b.p};
        out.push_back(std::move(fn));
    }
    else
    {
        const Mat3 W = sig.cwiseInverse().asDiagonal();
        Factor f;
        f.cost.reset(new ceres::AutoDiffCostFunction<WheelFactor<3>, 3, 3, 3>(new WheelFactor<3>{Rwi_T, li, lj, pre.dpw, W}));
        f.loss.reset(makeLoss(opt_.wheel_loss, opt_.wheel_loss_scale));
        f.blocks = {a.p, b.p};
        out.push_back(std::move(f));
    }
}

void WheelGyroSlipWindow::priorFactor(std::vector<Factor>& out)
{
    Node& n = *nodes_.front();
    Factor f;
    f.cost.reset(new ceres::AutoDiffCostFunction<PriorFactor, kPriorDim, 3, 3, 3, 3>(
                new PriorFactor{prior_.p0, prior_.v0, prior_.ba0, prior_.g0, prior_.B, prior_.J, prior_.r0}));
    f.blocks = {n.p, n.v, ba_, g_};
    out.push_back(std::move(f));
}

int WheelGyroSlipWindow::solve()
{
    std::vector<Factor> factors;
    priorFactor(factors);
    for(size_t j = 1; j < nodes_.size(); ++j)
    {
        intervalFactors(j, factors);
    }

    ceres::Problem::Options problem_options;
    problem_options.cost_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(problem_options);
    for(auto& n : nodes_)
    {
        problem.AddParameterBlock(n->p, 3);
        problem.AddParameterBlock(n->v, 3);
    }
    problem.AddParameterBlock(ba_, 3);
    problem.AddParameterBlock(g_, 3, new ceres::SphereManifold<3>());
    for(auto& f : factors)
    {
        problem.AddResidualBlock(f.cost.get(), f.loss.get(), f.blocks);
    }
    if(!opt_.use_acc)
    {
        for(auto& n : nodes_) problem.SetParameterBlockConstant(n->v);
        problem.SetParameterBlockConstant(ba_);
        problem.SetParameterBlockConstant(g_);
    }
    ceres::Solver::Options options;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    options.max_num_iterations = opt_.max_iterations;
    options.num_threads = 1;
    options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    return (int)summary.iterations.size();
}

// Schur complement of the factors connected to the oldest node's [p v] into a new prior on the next
// node's [p v], ba and g
void WheelGyroSlipWindow::marginaliseOldest()
{
    Node& n0 = *nodes_[0];
    Node& n1 = *nodes_[1];
    const double dt01 = (double)(n1.t - n0.t)*1e-9;

    // Columns [p0 v0 | p1 v1 ba g] = 6 | 11. Gravity tangent: g = g0 + |g0| B0 dg, B0 at the current
    // estimate (the new prior's linearisation point)
    struct Col { double* block; bool gravity; int col; };
    const std::vector<Col> cols = {{n0.p, false, 0}, {n0.v, false, 3}, {n1.p, false, 6}, {n1.v, false, 9}, {ba_, false, 12}, {g_, true, 15}};
    constexpr int kM = 6;
    constexpr int kN = 17;
    const Vec3 g_now(g_);
    const Mat32 B_now = tangentBasis(g_now);

    std::vector<Factor> factors;
    priorFactor(factors);
    intervalFactors(1, factors);

    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(kN, kN);
    Eigen::VectorXd b = Eigen::VectorXd::Zero(kN);
    for(auto& f : factors)
    {
        const int m = f.cost->num_residuals();
        const size_t nb = f.blocks.size();
        std::vector<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> Ja(nb);
        std::vector<double*> jac_ptrs(nb);
        for(size_t k = 0; k < nb; ++k)
        {
            Ja[k].resize(m, f.cost->parameter_block_sizes()[k]);
            jac_ptrs[k] = Ja[k].data();
        }
        Eigen::VectorXd r(m);
        std::vector<const double*> params(f.blocks.begin(), f.blocks.end());
        f.cost->Evaluate(params.data(), r.data(), jac_ptrs.data());
        // Robust loss linearised as its IRLS weight
        double w = 1.0;
        if(f.loss)
        {
            double rho[3];
            f.loss->Evaluate(r.squaredNorm(), rho);
            w = std::sqrt(std::max(rho[1], 0.0));
        }
        Eigen::MatrixXd J = Eigen::MatrixXd::Zero(m, kN);
        for(size_t k = 0; k < nb; ++k)
        {
            auto it = std::find_if(cols.begin(), cols.end(), [&](const Col& c){ return c.block == f.blocks[k]; });
            if(it == cols.end())
            {
                throw std::runtime_error("WheelGyroSlipWindow: unknown parameter block in the marginalisation");
            }
            if(it->gravity)
            {
                J.block(0, it->col, m, 2) = Ja[k] * (g_now.norm()*B_now);
            }
            else
            {
                J.block(0, it->col, m, 3) = Ja[k];
            }
        }
        J *= w;
        r *= w;
        H += J.transpose()*J;
        b += J.transpose()*r;
    }

    // Schur complement on n0's [p v] (pseudo-inverse for safety)
    const Eigen::MatrixXd Hmm = H.topLeftCorner(kM, kM);
    const Eigen::MatrixXd Hmk = H.topRightCorner(kM, kN - kM);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_m(0.5*(Hmm + Hmm.transpose()));
    const double tol_m = 1e-12*std::max(1.0, es_m.eigenvalues().maxCoeff());
    Eigen::VectorXd inv_m = es_m.eigenvalues();
    for(int i = 0; i < inv_m.size(); ++i) inv_m(i) = (inv_m(i) > tol_m) ? 1.0/inv_m(i) : 0.0;
    const Eigen::MatrixXd Hmm_inv = es_m.eigenvectors()*inv_m.asDiagonal()*es_m.eigenvectors().transpose();
    Eigen::MatrixXd Hk = H.bottomRightCorner(kN - kM, kN - kM) - Hmk.transpose()*Hmm_inv*Hmk;
    Eigen::VectorXd bk = b.tail(kN - kM) - Hmk.transpose()*Hmm_inv*b.head(kM);

    if(!opt_.marginalise)
    {
        // Comparison mode: a simple prior from the current solution, the position held (very stiff),
        // the velocity, bias and gravity loosely
        Eigen::Matrix<double, kPriorDim, 1> s;
        s << Vec3::Constant(1e-4), Vec3::Constant(0.1), Vec3::Constant(0.05), Eigen::Vector2d::Constant(0.01);
        Hk = s.cwiseInverse().cwiseAbs2().asDiagonal();
        bk.setZero();
    }

    // Random walk of [ba, g] over the interval: the prior on y becomes one on y' = y + w
    {
        const int y = 6;
        const int ny = 5;
        Eigen::VectorXd qd(ny);
        qd << Vec3::Constant(opt_.acc_bias_walk_std*opt_.acc_bias_walk_std*dt01), Eigen::Vector2d::Constant(opt_.gravity_walk_std*opt_.gravity_walk_std*dt01);
        // A vanishing walk is skipped (its inverse would be ill-conditioned)
        if(qd.minCoeff() > 1e-14)
        {
            const Eigen::MatrixXd Qi = qd.cwiseInverse().asDiagonal();
            const int nr = kPriorDim - ny;
            const Eigen::MatrixXd S_inv = (Hk.block(y, y, ny, ny) + Qi).inverse();
            const Eigen::MatrixXd Hry = Hk.block(0, y, nr, ny);
            Eigen::MatrixXd Hn(kPriorDim, kPriorDim);
            Hn.topLeftCorner(nr, nr) = Hk.topLeftCorner(nr, nr) - Hry*S_inv*Hry.transpose();
            Hn.block(0, y, nr, ny) = Hry*S_inv*Qi;
            Hn.block(y, 0, ny, nr) = Hn.block(0, y, nr, ny).transpose();
            Hn.block(y, y, ny, ny) = Qi - Qi*S_inv*Qi;
            Eigen::VectorXd bn(kPriorDim);
            bn.head(nr) = bk.head(nr) - Hry*S_inv*bk.tail(ny);
            bn.tail(ny) = Qi*S_inv*bk.tail(ny);
            Hk = Hn;
            bk = bn;
        }
    }

    // Back to a square-root information residual: J^T J = Hk, J^T r0 = bk
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_k(0.5*(Hk + Hk.transpose()));
    const double tol_k = 1e-12*std::max(1.0, es_k.eigenvalues().maxCoeff());
    Prior p;
    p.p0 = Vec3(n1.p);
    p.v0 = Vec3(n1.v);
    p.ba0 = Vec3(ba_);
    p.g0 = g_now;
    p.B = B_now;
    int kept = 0;
    for(int i = 0; i < kPriorDim; ++i)
    {
        const double ev = es_k.eigenvalues()(i);
        if(ev <= tol_k) continue;
        const double s = std::sqrt(ev);
        const Eigen::VectorXd u = es_k.eigenvectors().col(i);
        p.J.row(kept) = s*u.transpose();
        p.r0(kept) = u.dot(bk)/s;
        ++kept;
    }

    // The node leaving the window: its final estimate (and the diagnostics of the interval ending at
    // the next node, the last one it takes part in)
    writeDiag(diag_smoothed_log, n1, 1, 0.0, 0, false);
    if(on_marginalised) on_marginalised(toState(n0));

    if(opt_.marg_self_check && marg_log.is_open())
    {
        // (1) the square-root form reproduces the Schur complement; (2) the prior residual matches its
        // linear model when the kept blocks are moved (g along its sphere)
        const double e_H = (p.J.transpose()*p.J - Hk).norm()/std::max(1e-12, Hk.norm());
        const double e_b = (p.J.transpose()*p.r0 - bk).norm()/std::max(1e-12, bk.norm());
        PriorFactor pf{p.p0, p.v0, p.ba0, p.g0, p.B, p.J, p.r0};
        double pp[3], v[3], ba[3], g[3];
        Eigen::Matrix<double, kPriorDim, 1> dx = Eigen::Matrix<double, kPriorDim, 1>::Zero();
        for(int i = 0; i < 9; ++i) dx(i) = 1e-3*std::sin(1.0 + i + nb_marg_);
        for(int k = 0; k < 3; ++k)
        {
            pp[k] = n1.p[k] + dx(k);
            v[k] = n1.v[k] + dx(3 + k);
            ba[k] = ba_[k] + dx(6 + k);
        }
        const Eigen::Vector2d dg(1e-3, -2e-3);
        const Vec3 gp = (p.g0 + p.g0.norm()*p.B*dg).normalized()*p.g0.norm();
        for(int k = 0; k < 3; ++k) g[k] = gp[k];
        dx(9) = dg(0);
        dx(10) = dg(1);
        double r[kPriorDim];
        pf(pp, v, ba, g, r);
        const Eigen::Matrix<double, kPriorDim, 1> lin = p.J*dx + p.r0;
        const double e_lin = (Eigen::Map<Eigen::Matrix<double, kPriorDim, 1>>(r) - lin).norm()/std::max(1e-12, (p.J*dx).norm());
        marg_log << n0.t << "," << kept << "," << e_H << "," << e_b << "," << e_lin << "\n";
    }
    ++nb_marg_;

    prior_ = p;
    nodes_.pop_front();
}

// Whitened wheel residuals [lateral, along, vertical] of the interval ending at node j
Vec3 WheelGyroSlipWindow::wheelResiduals(const size_t j) const
{
    const Node& a = *nodes_[j - 1];
    const Node& b = *nodes_[j];
    const Vec3 pwi = Vec3(a.p) + a.R*t_iw_;
    const Vec3 pwj = Vec3(b.p) + b.R*t_iw_;
    const Vec3 e = (a.R*R_iw_).transpose()*(pwj - pwi) - b.pre.dpw;
    return e.cwiseQuotient(wheelSigmas(b.pre));
}

double WheelGyroSlipWindow::lossWeight(const double whitened_norm, const double scale) const
{
    std::unique_ptr<ceres::LossFunction> loss(makeLoss(opt_.wheel_loss, scale));
    if(!loss)
    {
        return 1.0;
    }
    double rho[3];
    loss->Evaluate(whitened_norm*whitened_norm, rho);
    return rho[1];
}

void WheelGyroSlipWindow::writeDiag(std::ofstream& f, const Node& n, const size_t j, const double ms, const int it, const bool newest)
{
    if(!f.is_open())
    {
        return;
    }
    const Vec3 v(n.v);
    const Vec3 v_w = (n.R*R_iw_).transpose()*(v + n.R*(n.gyr_end.cross(t_iw_)));
    double wheel_speed = 0.0;
    Vec3 res = Vec3::Zero();
    bool stopped = false;
    if(n.has_pre && j >= 1)
    {
        wheel_speed = n.pre.dist/n.pre.dt;
        res = wheelResiduals(j);
        stopped = n.pre.stopped;
    }
    double w_along = 1.0, w_nhc = 1.0;
    if(opt_.wheel_factor == "axis")
    {
        // The diagnostics have a single lateral/vertical weight: the smaller of the two
        w_along = lossWeight(std::abs(res[1]), opt_.wheel_loss_scale);
        w_nhc = std::min(lossWeight(std::abs(res[0]), opt_.nhc_loss_scale), lossWeight(std::abs(res[2]), opt_.nhc_loss_scale));
    }
    else if(opt_.wheel_factor == "split")
    {
        w_along = lossWeight(std::abs(res[1]), opt_.wheel_loss_scale);
        w_nhc = lossWeight(std::hypot(res[0], res[2]), opt_.nhc_loss_scale);
    }
    else
    {
        w_along = w_nhc = lossWeight(res.norm(), opt_.wheel_loss_scale);
    }
    f << n.t << std::setprecision(8) << "," << wheel_speed << "," << v.norm() << "," << v_w[1] << "," << v_w[0] << "," << v_w[2]
      << "," << res[1] << "," << w_along << "," << res[0] << "," << res[2] << "," << w_nhc
      << "," << ba_[0] << "," << ba_[1] << "," << ba_[2] << "," << g_[0] << "," << g_[1] << "," << g_[2]
      << "," << gyr_bias_[0] << "," << gyr_bias_[1] << "," << gyr_bias_[2] << "," << (int)stopped;
    if(newest)
    {
        f << "," << nodes_.size() << "," << ms << "," << it;
    }
    f << "\n";
}

WheelGyroSlipWindow::State WheelGyroSlipWindow::toState(const Node& n) const
{
    State s;
    s.t = n.t;
    s.pos = Vec3(n.p);
    s.rot = n.R;
    s.vel = Vec3(n.v);
    return s;
}
