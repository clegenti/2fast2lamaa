#include "lice/lidar_odometry.h"
#include "lice/scan_observability.h"
#include "lice/math_utils.h"
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <array>
#include <memory>
#include "nanoflann.hpp"
#include "ankerl/unordered_dense.h"
#include <ctime>
#include <set>


// ---- Conditioning of the target triplets/pairs a data association is built on -------------------
//
// The neighbours of a feature are overwhelmingly its own scanline: along a ring the points are
// centimetres apart, while the next ring is half a metre away at range. Taking the closest ones
// therefore gives three (or two) collinear points, and a plane or a line fitted through those says
// nothing about the motion across them. The residual is not merely noisy, it is blind: for a triplet
// on one scanline `v1 x v2` is a vanishing, arbitrarily oriented vector, so the point-to-plane
// distance stays near zero whatever the pose does.

// Two targets count as coming from different scanlines when their ring differs. Sensors that report
// no ring fall back on the sampling time: more than this apart is a different part of the sweep.
const int64_t kMinTargetTimeSpread = 5000000; // 5 ms in nanoseconds

// Smallest |v1 x v2|/(|v1||v2|) accepted for a planar triplet, which is the sine of the angle at
// their common vertex and exactly the quantity that normalises the normal in
// DataAssociation::computeResidual. 0.2 keeps the triplet at least ~11.5 degrees off collinear.
const double kMinPlanarSine = 0.2;

// How many neighbours to pull out of the kd tree as candidates. Enough of them are needed for a
// second scanline to be within reach at all: on a 16 beam sensor the six closest neighbours of a
// point are all its own ring.
const int kPlanarCandidates = 16;
const int kEdgeCandidates = 12;

// Leaf size of the kd tree of the target features: 32 was the fastest to build and search against
// 10 and 16, on target clouds of 2.6k to 118k points
const size_t kFeatureTreeLeafSize = 32;

namespace
{

// Target features of one type, contiguous as nanoflann reads them, with their indexes in the
// feature cloud. The coordinates go through float, as the jk tree used before got them (vec3f), so
// the neighbours found are the same
struct FeatureCloud
{
    std::vector<std::array<double, 3> > pts;
    std::vector<int> ids;
    size_t kdtree_get_point_count() const { return pts.size(); }
    double kdtree_get_pt(const size_t idx, const size_t dim) const { return pts[idx][dim]; }
    template<class BBox> bool kdtree_get_bbox(BBox&) const { return false; }
};

typedef nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<double, FeatureCloud>, FeatureCloud, 3, uint32_t> FeatureIndex;

// The index keeps a reference to its cloud, so the two live together (and must not move once built)
struct FeatureTree
{
    FeatureCloud cloud;
    std::unique_ptr<FeatureIndex> index;
};

} // namespace




LidarOdometry::LidarOdometry(const LidarOdometryParams& params, LidarOdometryPublisher* node)
    : params_(params)
    , node_(node)
{
    params_.association_filter_lin_quantum = 1.5*params_.feature_voxel_size;

    // Initialize the state variables and current position and rotation
    state_blocks_.resize(4, Vec3::Zero());
    current_pos_ = Vec3::Zero();
    current_rot_ = Vec3::Zero();


    // Initialize the state calibration vector
    Vec3 temp;
    temp << params_.calib_rx, params_.calib_ry, params_.calib_rz;
    ceres::AngleAxisToQuaternion<double>(temp.data(), state_calib_.data());
    state_calib_[4] = params_.calib_px;
    state_calib_[5] = params_.calib_py;
    state_calib_[6] = params_.calib_pz;

    // Initialize the loss function
    loss_function_ = new ceres::CauchyLoss(params_.loss_function_scale);

    // Initialize the sensor noise
    imu_data_.acc_var = params_.acc_std*params_.acc_std;
    imu_data_.gyr_var = params_.gyr_std*params_.gyr_std;
    // The lidar residuals are divided by lidar_std: loss_function_scale is in standard deviations (the Cauchy
    // saturates at loss_function_scale*lidar_std metres)
    lidar_weight_ = 1.0/params_.lidar_std;
}


void LidarOdometry::addPc(const std::shared_ptr<std::vector<Pointd>>& pc, const int64_t t)
{
    bool has_imu_data = true;
    imu_mutex_.lock();
    if(params_.mode == LidarOdometryMode::IMU)
    {
        if((imu_data_.acc.size() == 0) || (imu_data_.gyr.size() == 0) || (imu_data_.acc[0].t > nanosToImuTime(t)) || (imu_data_.gyr[0].t > nanosToImuTime(t)))
        {
            has_imu_data = false;
        }
    }
    else if(params_.mode == LidarOdometryMode::GYR)
    {
        if((imu_data_.gyr.size() == 0) || (imu_data_.gyr[0].t > nanosToImuTime(t)))
        {
            has_imu_data = false;
        }
    }
    else
    {
        first_ = false; // In NO_IMU mode, we don't care about IMU data
    }
    imu_mutex_.unlock();

    mutex_.lock();
    // Keep track of a time offset to deal with ugpm::ImuData coded with doubles
    if(first_ || !has_imu_data)
    {
        mutex_.unlock();
        return;
    }
    if(last_pc_time_ >= 0)
    {
        scan_time_sum_ += (t - last_pc_time_);
        scan_count_++;
    }
    last_pc_time_ = t;
    mutex_.unlock();

    // In the subscriber's callback (not the odometry thread): a scan that takes longer than the
    // scan period here holds the next messages back
    StopWatch sw;
    sw.start();
    splitAndFeatureExtraction(pc, t);
    sw.stop();
    sw.print("Lidar feature extraction time");
}

void LidarOdometry::addAccSample(const Vec3& acc, const int64_t t)
{
    // Keep track of a time offset to deal with ugpm::ImuData coded with doubles
    mutex_.lock();
    if(first_)
    {
        first_ = false;
        imu_time_offset_ = t;
    }
    mutex_.unlock();
    ugpm::ImuSample imu_sample;
    imu_sample.data[0] = acc[0];
    imu_sample.data[1] = acc[1];
    imu_sample.data[2] = acc[2];
    imu_sample.t = nanosToImuTime(t);

    imu_mutex_.lock();
    imu_data_.acc.push_back(imu_sample);
    imu_mutex_.unlock();
    notifyNewData(true);
}

void LidarOdometry::addGyroSample(const Vec3& gyro, const int64_t t)
{
    mutex_.lock();
    // Keep track of a time offset to deal with ugpm::ImuData coded with doubles
    if(first_)
    {
        first_ = false;
        imu_time_offset_ = t;
    }
    mutex_.unlock();
    ugpm::ImuSample imu_sample;
    imu_sample.data[0] = gyro[0];
    imu_sample.data[1] = gyro[1];
    imu_sample.data[2] = gyro[2];
    imu_sample.t = nanosToImuTime(t);

    imu_mutex_.lock();
    imu_data_.gyr.push_back(imu_sample);
    imu_mutex_.unlock();
    notifyNewData(true);
}

void LidarOdometry::stop()
{
    mutex_.lock();
    running_ = false;
    mutex_.unlock();
    notifyNewData(false);
}

void LidarOdometry::notifyNewData(const bool imu_sample)
{
    bool notify = true;
    {
        std::lock_guard<std::mutex> lock(data_cv_mutex_);
        data_version_++;
        if(imu_sample)
        {
            notify = wake_on_imu_;
        }
    }
    if(notify)
    {
        data_cv_.notify_one();
    }
}

std::shared_ptr<std::thread> LidarOdometry::runThread()
{
    return std::make_shared<std::thread>(&LidarOdometry::run, this);
}



bool LidarOdometry::step()
{
    // Check if there is enough point clouds chunks and enough IMU data to run the optimisation
    mutex_.lock();
    int64_t last_time_t = imu_time_offset_;
    int64_t scan_period = (scan_count_ > 0) ? (int64_t)(scan_time_sum_ / scan_count_) : 100000000;
    mutex_.unlock();
    imu_mutex_.lock();
    if( (params_.mode == LidarOdometryMode::IMU) && (imu_data_.acc.size() > 0) && (imu_data_.gyr.size() > 0))
    {
         last_time_t += std::min((int64_t)(imu_data_.acc.back().t * 1e9), (int64_t)(imu_data_.gyr.back().t * 1e9));
    }
    else if( (params_.mode == LidarOdometryMode::GYR) && (imu_data_.gyr.size() > 0))
    {
         last_time_t += (int64_t)(imu_data_.gyr.back().t * 1e9);
    }
    imu_mutex_.unlock();
    size_t id_to_run = 1;
    pc_mutex_.lock();
    bool has_data = false;
    if(params_.mode == LidarOdometryMode::IMU)
    {
        has_data = (imu_data_.acc.size() > 0) && (imu_data_.gyr.size() > 0) && (pc_chunk_features_.size() > id_to_run) && (pc_chunks_t_[id_to_run] + scan_period) <= last_time_t;
    }
    else if(params_.mode == LidarOdometryMode::GYR)
    {
        has_data = (imu_data_.gyr.size() > 0) && (pc_chunk_features_.size() > id_to_run) && (pc_chunks_t_[id_to_run] + scan_period) <= last_time_t;
    }
    else // NO_IMU
    {
        has_data = (pc_chunk_features_.size() > id_to_run);
    }
    // A chunk is there, only the IMU data to cover it is missing
    const bool waiting_for_imu = !has_data && (pc_chunk_features_.size() > id_to_run);
    pc_mutex_.unlock();
    if(!has_data)
    {
        std::lock_guard<std::mutex> lock(data_cv_mutex_);
        last_waiting_for_imu_ = waiting_for_imu;
        return false;
    }
    StopWatch sw;
    sw.start();
    optimise();
    sw.stop();
    sw.print("Lidar odometry overall optimisation time");
    return true;
}

void LidarOdometry::run()
{
    std::cout << "Starting lidar odometry thread" << std::endl;
    running_ = true;
    while(running_)
    {
        // Read before checking the data: whatever changes after this, even before the wait below,
        // makes the wait return at once
        uint64_t seen_version;
        {
            std::lock_guard<std::mutex> lock(data_cv_mutex_);
            seen_version = data_version_;
        }
        if(!step())
        {
            std::unique_lock<std::mutex> lock(data_cv_mutex_);
            wake_on_imu_ = last_waiting_for_imu_;
            data_cv_.wait(lock, [&]{ return data_version_ != seen_version; });
            wake_on_imu_ = false;
        }
    }
    std::cout << "Stopping lidar odometry thread" << std::endl;
}


double LidarOdometry::nanosToImuTime(const int64_t nanos) const
{
    return nanosToSeconds(nanos, imu_time_offset_);
}


void LidarOdometry::splitAndFeatureExtraction(std::shared_ptr<std::vector<Pointd> > pc, const int64_t t)
{
    // The extraction itself is shared with the other nodes that publish undistorted scans (see
    // lice/lidar_feature_extraction.h). `median_dt_` is a member so that it is only estimated once.
    std::shared_ptr<std::vector<Pointd> > output(new std::vector<Pointd>());
    std::shared_ptr<std::vector<Pointd> > sparse_features(new std::vector<Pointd>());
    std::vector<Pointd> intensity_features;
    std::vector<Pointd> small_edge_features;
    if(!extractLidarFeatures(*pc, toFeatureExtractionParams(params_, is_2d_), median_dt_, *output, sparse_features.get(),
                params_.use_advanced_features ? &intensity_features : nullptr,
                params_.use_advanced_features ? &small_edge_features : nullptr))
    {
        return;
    }
    // The small edges are, like the intensity features, all targets and all sources (not published)
    if(!small_edge_features.empty())
    {
        sparse_features->insert(sparse_features->end(), small_edge_features.begin(), small_edge_features.end());
        output->insert(output->end(), small_edge_features.begin(), small_edge_features.end());
    }
    // The intensity features join the other features (the targets, and what is published) and the
    // sparse ones (the sources), all of them, not downsampled: an intensity feature is a point of an
    // edge, and the voxel downsampling of the edges kept one per feature_voxel_size along it (the cap of
    // max_associations_per_type still applies to the sources)
    if(!intensity_features.empty())
    {
        sparse_features->insert(sparse_features->end(), intensity_features.begin(), intensity_features.end());
        output->insert(output->end(), intensity_features.begin(), intensity_features.end());
    }


    pc_mutex_.lock();
    if( pc_chunks_t_.size() > 0 
        && (t <= pc_chunks_t_.back()))
    {
        throw std::runtime_error("LidarOdometry::extractEdgeFeatures: New point cloud chunk has a timestamp older than the last one.");
    }
    pc_chunk_features_sparse_.push_back(sparse_features);
    pc_chunk_features_.push_back(output);
    pc_chunks_.push_back(pc);
    pc_chunks_t_.push_back(t);
    pc_mutex_.unlock();
    notifyNewData(false);
    return;
}




std::tuple<std::vector<std::shared_ptr<std::vector<Pointd> > >, std::vector<std::shared_ptr<std::vector<Pointd> > >, ugpm::ImuData, int64_t, int64_t> LidarOdometry::getDataForOptimisation()
{
    pc_mutex_.lock();
    int64_t t0 = pc_chunks_t_.at(0);
    int64_t t1 = pc_chunks_t_.at(1);
    // Get the first and third chunks of point clouds as features
    std::vector<std::shared_ptr<std::vector<Pointd> > > features;
    std::vector<std::shared_ptr<std::vector<Pointd> > > sparse_features;
    
    features.push_back(pc_chunk_features_.at(0));
    sparse_features.push_back(pc_chunk_features_sparse_.at(0));
    features.push_back(pc_chunk_features_.at(1));
    sparse_features.push_back(pc_chunk_features_sparse_.at(1));
    if(features.at(0)->size() == 0 || features.at(1)->size() == 0)
    {
        throw std::runtime_error("LidarOdometry::getDataForOptimisation: No features available for optimisation.");
    }
    pc_mutex_.unlock();

    // Only get the data from the IMU that is relevant for the optimisation
    mutex_.lock();
    int64_t margin = (int64_t)(scan_time_sum_ / (2*scan_count_));
    mutex_.unlock();
    ugpm::ImuData imu_data;
    if(params_.mode != LidarOdometryMode::NO_IMU)
    {
        imu_mutex_.lock();
        if(params_.mode == LidarOdometryMode::GYR)
        {
            imu_data = imu_data_.get(nanosToImuTime(t0 - margin), std::min(imu_data_.gyr.back().t, nanosToImuTime(t1 + 3*margin)));
        }
        else // IMU
        {
            imu_data = imu_data_.get(nanosToImuTime(t0 - margin), std::min(std::max(imu_data_.acc.back().t, imu_data_.gyr.back().t), nanosToImuTime(t1 + 3*margin)));
        }
        imu_mutex_.unlock();
    }

    if(is_2d_)
    {
        for(size_t i = 0; i < imu_data.gyr.size(); ++i)
        {
            imu_data.gyr[i].data[0] = 0.0;
            imu_data.gyr[i].data[1] = 0.0;
        }
    }

    return {features, sparse_features, imu_data, t0, t1};
}





bool LidarOdometry::isSaturated(const std::vector<ugpm::ImuSample>& samples, const double min_abs, const double min_duration)
{
    for(int k = 0; k < 3; ++k)
    {
        int run = 1;
        size_t run_start = 0;
        for(size_t i = 1; i < samples.size(); ++i)
        {
            const double v = samples[i].data[k];
            if((v == samples[i-1].data[k]) && (std::abs(v) >= min_abs))
            {
                ++run;
            }
            else
            {
                run = 1;
                run_start = i;
            }
            if((run >= kSaturationRun) && (samples[i].t - samples[run_start].t > min_duration))
            {
                return true;
            }
        }
    }
    return false;
}


bool LidarOdometry::isClipped(const std::vector<ugpm::ImuSample>& samples, const size_t i, const int axis) const
{
    const double v = samples[i].data[axis];
    const bool eq_prev = (i > 0) && (samples[i-1].data[axis] == v);
    const bool eq_next = (i + 1 < samples.size()) && (samples[i+1].data[axis] == v);
    return (eq_prev || eq_next) && (std::abs(v) >= kGyrSaturationMin) && (std::abs(v) >= (1.0 - kClipLevelTolerance)*gyr_max_abs_[axis]);
}


ugpm::ImuData LidarOdometry::addClipExcess(const ugpm::ImuData& imu_data, const double excess) const
{
    ugpm::ImuData output = imu_data;
    for(size_t i = 0; i < imu_data.gyr.size(); ++i)
    {
        for(int k = 0; k < 3; ++k)
        {
            if(isClipped(imu_data.gyr, i, k))
            {
                output.gyr[i].data[k] += std::copysign(excess, imu_data.gyr[i].data[k]);
            }
        }
    }
    return output;
}


void LidarOdometry::clipGridSearch(ugpm::ImuData& imu_data, State& state, const int64_t t0
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& features
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_features
        , const std::set<int>& types)
{
    // Every hypothesis starts from the window's initial state
    const std::vector<Vec3> initial_blocks = state_blocks_;
    std::vector<double> excesses;
    std::vector<double> costs;
    std::vector<int> nb_res;
    for(double excess = 0.0; excess <= kClipGridMax + 1e-9; excess += kClipGridStep)
    {
        state_blocks_ = initial_blocks;
        State hypothesis(addClipExcess(imu_data, excess), nanosToImuTime(t0), 200.0, window_mode_);
        for(int k = 0; k < kClipGridSolves; ++k)
        {
            createProblemAssociateAndOptimise(features, sparse_features, hypothesis, types, 10);
        }
        excesses.push_back(excess);
        costs.push_back(last_solve_cost_);
        nb_res.push_back(last_solve_nb_res_);
    }
    state_blocks_ = initial_blocks;

    // The cost of a residual at max_feature_dist (Cauchy loss of scale loss_function_scale on the residuals divided by
    // lidar_std) for each association a hypothesis has fewer than the one with the most
    const double c = params_.loss_function_scale;
    const double s = params_.max_feature_dist/params_.lidar_std;
    const double missing_cost = 0.5*c*c*std::log1p(s*s/(c*c));
    const int max_nb_res = *std::max_element(nb_res.begin(), nb_res.end());
    std::vector<double> scores(excesses.size());
    size_t best = 0;
    for(size_t h = 0; h < excesses.size(); ++h)
    {
        scores[h] = costs[h] + missing_cost*(max_nb_res - nb_res[h]);
        if(scores[h] < scores[best])
        {
            best = h;
        }
    }
    // A flat or noisy landscape (e.g. the clipped samples only in the window's margins): no excess
    if(scores[best] > (1.0 - kClipGridMinGain)*scores[0])
    {
        best = 0;
    }
    if(best > 0)
    {
        imu_data = addClipExcess(imu_data, excesses[best]);
        state = State(imu_data, nanosToImuTime(t0), 200.0, window_mode_);
    }
}


void LidarOdometry::optimise()
{

    // Get the data for optimisation
    auto [features, sparse_features, imu_data, t0, t1] = getDataForOptimisation();

    // Clipped gyroscope (see kClipGrid)
    clip_window_ = false;
    if(kClipGrid && (params_.mode == LidarOdometryMode::IMU))
    {
        for(const auto& s : imu_data.gyr)
        {
            for(int k = 0; k < 3; ++k)
            {
                gyr_max_abs_[k] = std::max(gyr_max_abs_[k], std::abs(s.data[k]));
            }
        }
        for(size_t i = 0; (i < imu_data.gyr.size()) && !clip_window_; ++i)
        {
            for(int k = 0; k < 3; ++k)
            {
                clip_window_ = clip_window_ || isClipped(imu_data.gyr, i, k);
            }
        }
        clip_window_ = clip_window_ && !first_optimisation_;
    }

    // The window's mode (see kSaturationRun): degraded where the gyroscope saturates, unless the clipped samples are
    // handled by the grid search (kClipGrid)
    window_mode_ = params_.mode;
    if(!first_optimisation_ && !clip_window_ && (params_.mode == LidarOdometryMode::IMU) && isSaturated(imu_data.gyr, kGyrSaturationMin, kGyrSaturationMinDuration))
    {
        window_mode_ = LidarOdometryMode::NO_IMU;
    }
    // In NO_IMU, the gyroscope bias block is the angular velocity: the mean of the window's gyroscope samples without
    // the bias, or the previous window's at this start if there is no sample
    if((window_mode_ == LidarOdometryMode::NO_IMU) && (params_.mode != LidarOdometryMode::NO_IMU))
    {
        state_blocks_[1] = next_ang_vel_;
        const double t_start = nanosToImuTime(t0);
        Vec3 sum = Vec3::Zero();
        int n = 0;
        for(const auto& s : imu_data.gyr)
        {
            if(s.t >= t_start)
            {
                sum += Vec3(s.data[0], s.data[1], s.data[2]);
                ++n;
            }
        }
        if(n > 0)
        {
            const Vec3 gyr_bias = (bias_count_ >= kBiasInitCount) ? gyr_bias_filt_ : ((bias_count_ > 0) ? Vec3(gyr_bias_sum_/bias_count_) : Vec3::Zero());
            state_blocks_[1] = sum/n - gyr_bias;
        }
    }
    // A dynamic window (see kGyrBiasLockGyrMin): the gyroscope bias held at the filter mean
    gyr_locked_ = false;
    if((window_mode_ == LidarOdometryMode::IMU) && !first_optimisation_ && (bias_count_ >= kBiasInitCount))
    {
        double max_gyr = 0.0;
        for(const auto& s : imu_data.gyr)
        {
            max_gyr = std::max(max_gyr, Vec3(s.data[0], s.data[1], s.data[2]).norm());
        }
        gyr_locked_ = (max_gyr > kGyrBiasLockGyrMin);
    }
    State state(imu_data, nanosToImuTime(t0), 200.0, window_mode_);

    // Initialize the state on the first optimisation
    if(first_optimisation_)
    {
        initState(imu_data);
        current_time_ = t0;
    }


    // Before the solve: the weak directions of the scan, for gp_map's registration
    const std::vector<Pointd> observability_pts = computeScanObservability(state, t1);
    // The window's gravity held at the batch's (see kGravityBatch), in the frame of the window's start
    gravity_fixed_ = false;
    if(kGravityBatch && gravity_batch_done_ && (window_mode_ == LidarOdometryMode::IMU) && !is_2d_ && !first_optimisation_)
    {
        current_pose_mutex_.lock();
        const Mat3 R_w = ugpm::expMap(current_rot_);
        current_pose_mutex_.unlock();
        state_blocks_[2] = R_w.transpose()*gravity_world_;
        gravity_fixed_ = true;
    }
    if(gyr_locked_)
    {
        state_blocks_[1] = gyr_bias_filt_;
    }

    if(params_.use_advanced_features)
    {
        features[0] = targetsWithLocalMap(features[0], state, t0);
    }

    std::set<int> types = kTypes;
    if(params_.planar_only)
    {
        types = {1};
        // The edge features in the weakly observable sections only (use_advanced_features)
        if(params_.use_advanced_features && weak_observability_ && (trans_eig1_ >= kWeakEdgesMinSecondEig))
        {
            types.insert(2);
            types.insert(3);
        }
    }
    // The intensity features and the small edges: point-to-point (point-to-line on a line of the local map)
    // (only in the weakly observable sections)
    if(params_.use_advanced_features && weak_observability_)
    {
        types.insert(kIntensityFeature);
        types.insert(kSmallEdgeToward);
        types.insert(kSmallEdgeAway);
    }
    // Create the problem and optimise
    if(first_optimisation_)
    {
        double save_max_feature_dist = params_.max_feature_dist;
        ceres::LossFunction* save_loss_function = loss_function_;
        params_.max_feature_dist = 5.0;
        loss_function_ = new ceres::CauchyLoss(5.0);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        createProblemAssociateAndOptimise(features, sparse_features, state, types, 5, true);
        params_.max_feature_dist = save_max_feature_dist;
        delete loss_function_;
        loss_function_ = save_loss_function;
    }

    // Clipped gyroscope: the excess rate of the clipped samples from a grid search (see kClipGrid)
    if(clip_window_ && (window_mode_ == LidarOdometryMode::IMU))
    {
        clipGridSearch(imu_data, state, t0, features, sparse_features, types);
    }

    // The final optimisation: with the intensity features, in kIntensityReassociationSteps solves, the
    // intensity features associated again before each with the state as it is
    const bool has_point_to_point = types.count(kIntensityFeature) || types.count(kSmallEdgeToward);
    const int steps = has_point_to_point ? kIntensityReassociationSteps : 1;
    // Every solve but the last gets kIntensityStepIterations of the 25 iterations, the last one the rest
    const int step_iter = steps > 1 ? kIntensityStepIterations : 25;
    const int last_iter = std::max(1, 25 - (steps - 1)*step_iter);
    auto finalSolve = [&]()
    {
        std::vector<DataAssociation> associations = createProblemAssociateAndOptimise(features, sparse_features, state, types, steps > 1 ? step_iter : last_iter);
        const std::vector<DataAssociation> first = associations;
        for(int step = 1; step < steps; ++step)
        {
            const int iter = (step == steps - 1) ? last_iter : step_iter;
            associations = createProblemAssociateAndOptimise(features, sparse_features, state, types, iter, false, &first);
        }
        return associations;
    };
    gyr_prior_active_ = false;
    std::vector<DataAssociation> final_associations = finalSolve();
    // In a weakly observable section: a gyroscope bias far from its filter, the window solved again from the filter's
    // mean with a prior of the filter's mean and std (see kWeakGyrBiasOutlierStd)
    if(params_.use_advanced_features && weak_observability_ && (bias_count_ >= kBiasInitCount) && (window_mode_ == LidarOdometryMode::IMU) && !gyr_locked_
            && ((state_blocks_[1] - gyr_bias_filt_).array().abs() > kWeakGyrBiasOutlierStd*gyr_bias_var_.array().sqrt().max(kWeakGyrBiasOutlierMinStd)).any())
    {
        gyr_prior_active_ = true;
        state_blocks_[1] = gyr_bias_filt_;
        final_associations = finalSolve();
    }

    // The gravity batch's node of this window (the pose at the window's start, before this window moves it to t1)
    if(kGravityBatch && !first_optimisation_)
    {
        gravityBatchUpdate(imu_data, t0, t1);
    }

    // The pose at t1 from this window's own solve: the pose at t0 (the previous window's t1), then the window's
    // motion to t1 (as the local map is moved with)
    if(!first_optimisation_)
    {
        const auto [p1, r1] = state.query(nanosToImuTime(t1), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
        current_pose_mutex_.lock();
        std::tie(current_pos_, current_rot_) = combineTransforms(current_pos_, current_rot_, p1, r1);
        current_time_ = t1;
        current_pose_mutex_.unlock();
    }

    publishResults(state, observability_pts);

    if(params_.use_advanced_features)
    {
        updateLocalMap(state, *features[1], t1);
    }

    //printState();

    prepareNextState(state);

    
    first_optimisation_ = false;
}


std::vector<Pointd> LidarOdometry::computeScanObservability(const State& state, const int64_t t1)
{
    std::shared_ptr<std::vector<Pointd> > raw;
    pc_mutex_.lock();
    raw = pc_chunks_.at(1);
    pc_mutex_.unlock();
    if(!raw || raw->empty())
    {
        return {};
    }
    // Undistorted with the predicted state, into the frame of the IMU at the start of the scan
    const std::vector<std::shared_ptr<std::vector<Pointd> > > projected = projectPoints({raw}, state, state_blocks_, state_calib_);
    const auto [p1, r1] = state.query(nanosToImuTime(t1), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    const Mat3 R1_t = expMap(r1).transpose();
    std::vector<Vec3> pts(projected[0]->size());
    for(size_t i = 0; i < pts.size(); ++i)
    {
        pts[i] = R1_t*(projected[0]->at(i).vec3() - p1);
    }
    const ScanObservability obs = analyseScanObservability(*raw, pts);
    // The weakly observable sections (see kWeakObsEnter): hysteresis on the weakest translation eigenvalue
    if(obs.num_tiles > 0)
    {
        recent_weakest_eig_.push_back({t1, obs.trans_eigenvalues[0]});
        trans_eig1_ = obs.trans_eigenvalues[1];
        while(!recent_weakest_eig_.empty() && (t1 - recent_weakest_eig_.front().first > (int64_t)(kWeakObsWindow*1e9)))
        {
            recent_weakest_eig_.pop_front();
        }
        double e0 = std::numeric_limits<double>::max();
        for(const auto& [t, e] : recent_weakest_eig_)
        {
            e0 = std::min(e0, e);
        }
        if(!weak_observability_ && (e0 < kWeakObsEnter))
        {
            weak_observability_ = true;
        }
        else if(weak_observability_ && (e0 > kWeakObsExit))
        {
            weak_observability_ = false;
        }
    }

    // The translation directions as points of the published scan (eigenvalues in increasing order: rank 0
    // is the weakest)
    std::vector<Pointd> info;
    if(obs.num_tiles > 0)
    {
        for(int k = 0; k < 3; ++k)
        {
            info.push_back(Pointd(Vec3(obs.trans_directions.col(k)), t1, obs.trans_eigenvalues[k], k, kObservabilityInfo));
        }
    }
    // Whether gp_map registers with the intensity features of this scan (no direction: ignored as one)
    if(params_.use_advanced_features)
    {
        info.push_back(Pointd(Vec3::Zero(), t1, weak_observability_ ? 1.0 : 0.0, kObservabilityFlagChannel, kObservabilityInfo));
    }
    return info;
}


void LidarOdometry::initState(const ugpm::ImuData& imu_data)
{
    if(params_.mode != LidarOdometryMode::IMU)
    {
        return;
    }

    // Create the state times and the K_inv matrix
    Vec3 acc_temp;
    acc_temp[0] = imu_data.acc[0].data[0];
    acc_temp[1] = imu_data.acc[0].data[1];
    acc_temp[2] = imu_data.acc[0].data[2];

    acc_temp.normalize();
    acc_temp *= -params_.g;

    state_blocks_[2] = acc_temp;

}



namespace
{

// Whether two target points were measured by different scanlines: a different ring when the sensor
// reports one, and otherwise a sampling time far enough apart to be a different part of the sweep
// (see kMinTargetTimeSpread)
inline bool differentScanlines(const Pointd& a, const Pointd& b)
{
    if((a.channel != kNoChannel) && (b.channel != kNoChannel))
    {
        return a.channel != b.channel;
    }
    return std::abs(a.t - b.t) > kMinTargetTimeSpread;
}


// How well conditioned the plane through three points is: the sine of the angle at `a`, between the
// two edges leaving it. Zero when the three are collinear, one when they are perpendicular. This is
// the same v1/v2 pair DataAssociation::computeResidual builds its normal from.
inline double planarSine(const Vec3& a, const Vec3& b, const Vec3& c)
{
    const Vec3 v1 = b - a;
    const Vec3 v2 = c - a;
    const double norms = v1.norm()*v2.norm();
    if(norms < 1e-9)
    {
        return 0.0;
    }
    return v1.cross(v2).norm()/norms;
}


} // namespace


std::vector<DataAssociation> LidarOdometry::createProblemAssociateAndOptimise(
        const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
        , State& state
        , const std::set<int>& types
        , const int nb_iter
        , bool vel_only
        , const std::vector<DataAssociation>* fixed_associations)
{
    // Perform the optimisation
    ceres::Solver::Options options;
    options.minimizer_progress_to_stdout = false;
    options.max_num_iterations = nb_iter;
    options.num_threads = params_.num_threads;
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
    options.function_tolerance = 1e-4;


    // Project the features to the state times. Only the targets of the first point cloud and the
    // sources of the last one are used, by the association and by publishAssociations alike
    std::vector<std::shared_ptr<std::vector<Pointd> > > projected_features = projectPoints(
        pts,
        state,
        state_blocks_,
        state_calib_,
        0);
    std::vector<std::shared_ptr<std::vector<Pointd> > > projected_sparse_features = projectPoints(
        sparse_pts,
        state,
        state_blocks_,
        state_calib_,
        (int)sparse_pts.size() - 1);

    // The previous scan's point-to-point features registered to the local map too (kPreviousScanToMapWeight): projected
    // with the state as the newest scan's, associated to the targets but its own copy in the map (masked by their
    // type, so that the target indexes stay those of pts.front()). The associations have pc_id 0: the residuals
    // undistort their sources with the state, as those of the newest scan
    const bool previous_to_map = (sparse_pts.size() >= 2) && (target_is_previous_scan_.size() == pts.front()->size());
    std::vector<std::shared_ptr<std::vector<Pointd> > > previous_sources, masked_targets;
    if(previous_to_map)
    {
        previous_sources = projectPoints({sparse_pts.front()}, state, state_blocks_, state_calib_, 0);
        projected_sparse_features.front() = previous_sources[0];
        auto masked = std::make_shared<std::vector<Pointd> >(*projected_features.front());
        for(size_t j = 0; j < masked->size(); ++j)
        {
            if(target_is_previous_scan_[j])
            {
                (*masked)[j].type = kMaskedTarget;
            }
        }
        masked_targets = {masked};
    }
    auto previousScanAssociations = [&](const std::set<int>& types_in)
    {
        std::set<int> p2p_types;
        for(const int type : types_in)
        {
            if(isPointToPointType(type))
            {
                p2p_types.insert(type);
            }
        }
        if(!previous_to_map || p2p_types.empty())
        {
            return std::vector<DataAssociation>();
        }
        // One target cloud and one source cloud: pc_id and the target cloud id are both 0
        return getDataAssociations(p2p_types, masked_targets, previous_sources);
    };


    std::vector<DataAssociation> data_associations;
    if(fixed_associations != nullptr)
    {
        // The other associations kept, the point-to-point ones (intensity, small edges) made again with the current state
        std::set<int> point_to_point_types;
        for(const int type : types)
        {
            if(isPointToPointType(type))
            {
                point_to_point_types.insert(type);
            }
        }
        for(const auto& a : *fixed_associations)
        {
            if(!isPointToPointType(a.type))
            {
                data_associations.push_back(a);
            }
        }
        const std::vector<DataAssociation> intensity = getDataAssociations(point_to_point_types, projected_features, projected_sparse_features);
        data_associations.insert(data_associations.end(), intensity.begin(), intensity.end());
        const std::vector<DataAssociation> previous = previousScanAssociations(point_to_point_types);
        data_associations.insert(data_associations.end(), previous.begin(), previous.end());
    }
    else
    {
        data_associations = getDataAssociations(types, projected_features, projected_sparse_features);
        const std::vector<DataAssociation> previous = previousScanAssociations(types);
        data_associations.insert(data_associations.end(), previous.begin(), previous.end());
    }

    // What the solver is about to be fed, for the eyes
    if(params_.publish_associations)
    {
        if((node_ != nullptr) && !pts.empty() && !pts.back()->empty())
        {
            node_->publishAssociations(pts.back()->back().t, projected_features,
                    projected_sparse_features, data_associations);
        }
    }

    ceres::Problem::Options pb_options;
    pb_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    // With the state cache, the lidar residuals are evaluated from the state data the callback
    // gathers once per evaluation (see LidarResiduals). Declared before the problem, whose cost
    // functions refer to it, so that it outlives them.
    std::unique_ptr<LidarResiduals> lidar_residuals;
    std::unique_ptr<StateCacheCallback> state_cache_callback;
    // (the state cache follows the IMU mode's model: the other modes evaluate the state point by point)
    if(window_mode_ == LidarOdometryMode::IMU)
    {
        lidar_residuals = std::make_unique<LidarResiduals>(state);
        state_cache_callback = std::make_unique<StateCacheCallback>(state, state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3], lidar_residuals.get());
        state_cache_callback->PrepareForEvaluation(true, true);
        pb_options.evaluation_callback = state_cache_callback.get();
    }



    ceres::Problem problem(pb_options);
    addBlocks(problem, vel_only);
    addLidarResiduals(problem, data_associations, pts, sparse_pts, state, lidar_residuals.get());

    if(window_mode_ == LidarOdometryMode::IMU)
    {
        ZeroPrior* prior = new ZeroPrior(3, 1.0);
        problem.AddResidualBlock(prior, NULL, state_blocks_[0].data());
    }
    if((velocityPriorStd() > 0.0) && has_velocity_prior_)
    {
        problem.AddResidualBlock(new VectorPrior(velocity_prior_, velocityPriorStd()), NULL, state_blocks_[3].data());
    }
    // The gyroscope bias tied to the (frozen) filter in the weakly observable sections (see kWeakGyrBiasOutlierStd)
    if(gyr_prior_active_)
    {
        problem.AddResidualBlock(new DiagonalPrior(gyr_bias_filt_, gyr_bias_var_.cwiseSqrt().cwiseMax(kWeakGyrBiasPriorMinStd)), NULL, state_blocks_[1].data());
    }

    // Solve the problem
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    //std::cout << summary.FullReport() << std::endl;
    last_solve_cost_ = summary.final_cost;
    last_solve_nb_res_ = problem.NumResiduals();

    return data_associations;
}



std::vector<std::shared_ptr<std::vector<Pointd> > > LidarOdometry::projectPoints(
        const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts,
        const State& state,
        const std::vector<Vec3>& state_blocks,
        const Vec7& state_calib,
        const int only_chunk) const
{
    // Prepare the output vector
    std::vector<std::shared_ptr<std::vector<Pointd> > > output(pts.size());

    // Convert the extrinsic calibration state to R and t. The adapter is required: the raw pointer
    // overload of QuaternionToRotation writes row-major, unlike the other ceres rotation functions,
    // and R_calib is column-major, so without it this was the transpose of the calibration. That
    // went unnoticed because both launch file calibrations are rotations by (nearly) pi, which are
    // (nearly) symmetric: exact for os1, 0.03 degrees for Boreas; a 90 degree mount would be 180
    // degrees off. The residuals rotate with the quaternion directly, and were not affected.
    Mat3 R_calib;
    ceres::QuaternionToRotation<double>(state_calib.data(), ceres::ColumnMajorAdapter3x3(R_calib.data()));
    Vec3 t_calib = state_calib.segment<3>(4);

    // The points are only projected for the data association, so each one takes the pose of the
    // state time closest to it rather than one interpolated at its own time: at most half a state
    // period away (2.5 ms at 200 Hz), a few centimetres at range while rotating fast, against a
    // neighbour search of max_feature_dist. That leaves one matrix product per point instead of
    // an interpolation and an angle-axis rotation (a sincos). The residuals and the published
    // clouds keep the interpolated poses. Each state pose is combined with the calibration once:
    // p_W = R_k (R_calib p_L + t_calib) + p_k
    const std::vector<std::pair<Vec3, Mat3> > state_poses = state.statePoses(state_blocks[0], state_blocks[1], state_blocks[2], state_blocks[3]);
    std::vector<Mat3> R_W_L(state_poses.size());
    std::vector<Vec3> t_W_L(state_poses.size());
    for(size_t k = 0; k < state_poses.size(); ++k)
    {
        R_W_L[k] = state_poses[k].second * R_calib;
        t_W_L[k] = state_poses[k].second * t_calib + state_poses[k].first;
    }

    // Project each point cloud to the state times
    for(size_t i = 0; i < pts.size(); ++i)
    {
        output[i] = std::make_shared<std::vector<Pointd> >();
        if((only_chunk >= 0) && ((int)i != only_chunk))
        {
            continue;
        }
        output[i]->resize(pts[i]->size());

        for(size_t j = 0; j < pts[i]->size(); ++j)
        {
            const Pointd& pt = pts[i]->at(j);
            const int k = state.closestStateId(nanosToImuTime(pt.t));
            const Vec3 p_W = R_W_L[k] * pt.vec3() + t_W_L[k];
            output[i]->at(j) = Pointd(p_W, pt.t, pt.i, pt.channel, pt.type);
        }
    }
    return output;
}



std::vector<DataAssociation> LidarOdometry::getDataAssociations(
        const std::set<int>& types
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts)
{
    // Prepare the output vector and precompute the maximum distance parameter
    std::vector<DataAssociation> data_associations;
    
    std::shared_ptr<std::vector<Pointd> > source_features = sparse_pts.back();
    std::shared_ptr<std::vector<Pointd> > target_features = pts.front();
    int target_id = 0;
    int pc_id = pts.size() - 1;
    data_associations.reserve(source_features->size());

    // Precompute the maximum distance parameter
    double max_dist2 = params_.max_feature_dist*params_.max_feature_dist;

    // Create the kd tree for each feature type. Sized once: a tree must not move after it is built
    std::vector<FeatureTree> feature_trees(types.size());
    std::map<int, int> tree_types;
    int counter = 0;
    for(const auto type: types)
    {
        tree_types[type] = counter;
        counter++;
    }

    // Do the kd tree creation in parallel threads
    std::vector<std::thread> threads;
    // Anonymous function to create a kd tree for a given type
    auto createKdTree = [&](int type, FeatureTree& tree, std::shared_ptr<std::vector<Pointd> > features)
    {
        for(size_t j = 0; j < features->size(); ++j)
        {
            if(features->at(j).type == type)
            {
                Vec3f p = features->at(j).vec3f();
                tree.cloud.pts.push_back({p[0], p[1], p[2]});
                tree.cloud.ids.push_back((int)j);
            }
        }
        if(!tree.cloud.pts.empty())
        {
            tree.index = std::make_unique<FeatureIndex>(3, tree.cloud, nanoflann::KDTreeSingleIndexAdaptorParams(kFeatureTreeLeafSize));
        }
    };
    // Launch the threads
    for(const auto type: types)
    {
        if(type != 3)
        {
            threads.push_back(std::thread(createKdTree, type, std::ref(feature_trees[tree_types[type]]), target_features));
        }
    }
    // Join the threads
    for(auto& thread: threads)
    {
        thread.join();
    }


    std::map<int, std::vector<std::vector<int>>> temp_type_to_ids;
    std::map<int, std::vector<int>> source_downsampled_ids;
    for(size_t i = 0; i < source_features->size(); ++i)
    {
        if(types.find(source_features->at(i).type) == types.end())
        {
            continue;
        }
        if(temp_type_to_ids.find(source_features->at(i).type) == temp_type_to_ids.end())
        {
            temp_type_to_ids[source_features->at(i).type] = std::vector<std::vector<int>>(8);
            source_downsampled_ids[source_features->at(i).type] = std::vector<int>();
        }
        Vec3 p = source_features->at(i).vec3();
        int quadrant = (p[0] >= 0)*4 + (p[1] >= 0)*2 + (p[2] >= 0);
        temp_type_to_ids[source_features->at(i).type][quadrant].push_back(i);
    }

    // Sort the quadrants by number of points, smallest first: each one is capped at its share of the
    // remaining budget, so the small ones take all they have and leave the rest to the larger ones.
    // Largest first capped every quadrant at about an eighth of the budget before the small ones
    // turned out not to use theirs, and that budget was lost
    for(auto& [type, ids]: temp_type_to_ids)
    {
        std::sort(ids.begin(), ids.end(), [](const std::vector<int>& a, const std::vector<int>& b) { return a.size() < b.size(); });
    }


    // The random choices of the sources are seeded from the source chunk (its first point's time and
    // the type): the same sources at every association of a window (the intensity re-associations
    // compare like with like), and the same from one run to the next
    const uint64_t window_seed = source_features->empty() ? 0 : (uint64_t)source_features->front().t;

    // For each type, cap the number of candidate sources to 2*params_.max_associations_per_type
    for(const auto& [type, quadrants]: temp_type_to_ids)
    {
        std::mt19937 rng((uint32_t)(window_seed ^ (window_seed >> 32)) + 7919u*(uint32_t)type);
        const size_t budget = 2*params_.max_associations_per_type;
        for(size_t i = 0; i < quadrants.size(); i++)
        {
            int cap = (int)((budget - source_downsampled_ids[type].size()) / (quadrants.size() - i));
            if(cap <= 0)
                break;
            if(quadrants[i].size() > (size_t)(cap))
            {
                std::vector<int> sampled_ids;
                sampled_ids.reserve(cap);
                std::sample(quadrants[i].begin(), quadrants[i].end(), std::back_inserter(sampled_ids), cap, rng);
                source_downsampled_ids[type].insert(source_downsampled_ids[type].end(), sampled_ids.begin(), sampled_ids.end());
            }
            else
            {
                source_downsampled_ids[type].insert(source_downsampled_ids[type].end(), quadrants[i].begin(), quadrants[i].end());
            }
        }
        // The search below stops at max_associations_per_type successes: in a random order, the
        // first ones found are a uniform random subset of all the successes, as the shuffle and cap
        // of the associations used to give, without searching for the candidates dropped after.
        // Without the shuffle, the candidates are grouped by quadrant and the first ones would win
        std::shuffle(source_downsampled_ids[type].begin(), source_downsampled_ids[type].end(), rng);
    }


    
    // Create a hashmap to store the previous associations
    std::map<int, std::vector<DataAssociation>> associations_per_type;
    for(const auto& type: types)
    {
        associations_per_type[type] = std::vector<DataAssociation>();
    }
    // Anonymous function to find the associations for a given type
    auto findAssociations = [&](int type, const std::vector<int>& ids, int pc_id, int target_id, std::vector<DataAssociation>& associations, const FeatureTree& tree, std::shared_ptr<std::vector<Pointd> > source, std::shared_ptr<std::vector<Pointd> > target)
    {
        // The k closest targets within max_feature_dist, closest first, as indexes in the target
        // features. Buffers reused for every search: nn is only valid until the next one
        std::array<uint32_t, std::max(kPlanarCandidates, kEdgeCandidates)> nn_idx;
        std::array<double, std::max(kPlanarCandidates, kEdgeCandidates)> nn_dist2;
        std::vector<int> nn;
        nn.reserve(nn_idx.size());
        auto search = [&](const Vec3& p, const size_t k)
        {
            const size_t nb_found = tree.index->rknnSearch(p.data(), k, nn_idx.data(), nn_dist2.data(), max_dist2);
            nn.clear();
            for(size_t m = 0; m < nb_found; ++m)
            {
                nn.push_back(tree.cloud.ids[nn_idx[m]]);
            }
        };
        for(size_t i = 0; i < ids.size(); ++i)
        {
            if(associations.size() >= params_.max_associations_per_type)
            {
                break;
            }
            Vec3 temp_feature = source->at(ids[i]).vec3();

            if(type == 1)
            {
                search(temp_feature, kPlanarCandidates);

                if(nn.size() < 3)
                    continue;


                int target_feature_id = nn[0];

                const Pointd& point_1 = target->at(target_feature_id);
                Vec3 candidate_1 = point_1.vec3();
                int candidate_2_id = 1;
                // Get the second candidate at a distance greater than params_.min_feature_dist from
                // the first
                while(((size_t)(candidate_2_id) < nn.size())&&
                    ((candidate_1 - target->at(nn[candidate_2_id]).vec3()).norm() < params_.min_feature_dist))
                {
                    candidate_2_id++;
                }

                if((size_t)(candidate_2_id) >= nn.size())
                    continue;

                const Pointd& point_2 = target->at(nn[candidate_2_id]);
                Vec3 candidate_2 = point_2.vec3();

                // Get the third candidate: far enough from BOTH of the first two, spanning a second
                // scanline together with them, and far enough off their line for the normal of the
                // plane to mean anything. Any one of those failing rules the candidate out, hence the
                // disjunction: a triplet on a single scanline is collinear, and its point-to-plane
                // residual is blind to the motion (see kMinPlanarSine).
                int candidate_3_id = candidate_2_id + 1;
                while((size_t)(candidate_3_id) < nn.size())
                {
                    const Pointd& point_3 = target->at(nn[candidate_3_id]);
                    const Vec3 candidate_3 = point_3.vec3();
                    const bool far_enough = ((candidate_1 - candidate_3).norm() >= params_.min_feature_dist)
                            && ((candidate_2 - candidate_3).norm() >= params_.min_feature_dist);
                    const bool spans_scanlines = differentScanlines(point_1, point_2)
                            || differentScanlines(point_1, point_3)
                            || differentScanlines(point_2, point_3);
                    const bool well_conditioned =
                            planarSine(candidate_1, candidate_2, candidate_3) >= kMinPlanarSine;
                    if(far_enough && spans_scanlines && well_conditioned)
                    {
                        break;
                    }
                    candidate_3_id++;
                }

                if((size_t)(candidate_3_id) < nn.size())
                {
                    DataAssociation data_association;
                    data_association.pc_id = pc_id;
                    data_association.feature_id = ids[i];
                    data_association.type = type;
                    data_association.target_ids.push_back(std::make_pair(target_id, nn[0]));
                    data_association.target_ids.push_back(std::make_pair(target_id, nn[candidate_2_id]));
                    data_association.target_ids.push_back(std::make_pair(target_id, nn[candidate_3_id]));

                    associations.push_back(data_association);
                }

            }
            else if((type == 2))
            {
                search(temp_feature, kEdgeCandidates);

                if(nn.size() < 2)
                    continue;


                int target_feature_id = nn[0];

                const Pointd& point_1 = target->at(target_feature_id);
                Vec3 candidate_1 = point_1.vec3();
                // Get the second candidate at a distance greater than params_.min_feature_dist from
                // the first AND off its scanline: two edge points of one scanline lie along that
                // scanline, not along the physical edge, so the line they define is the wrong one and
                // the point-to-line residual measures nothing.
                int candidate_2_id = 1;
                while(((size_t)(candidate_2_id) < nn.size())&&
                    (((candidate_1 - target->at(nn[candidate_2_id]).vec3()).norm() < params_.min_feature_dist)
                     || !differentScanlines(point_1, target->at(nn[candidate_2_id]))))
                {
                    candidate_2_id++;
                }

                if((size_t)(candidate_2_id) < nn.size())
                {
                    DataAssociation data_association;
                    data_association.pc_id = pc_id;
                    data_association.feature_id = ids[i];
                    data_association.type = type;
                    data_association.target_ids.push_back(std::make_pair(target_id, nn[0]));
                    data_association.target_ids.push_back(std::make_pair(target_id, nn[candidate_2_id]));
                    associations.push_back(data_association);
                }
            }
            else if(isPointToPointType(type))
            {
                // Point to point: the closest feature of the same type of the target within max_feature_dist
                search(temp_feature, 1);
                if(nn.empty())
                    continue;

                DataAssociation data_association;
                data_association.pc_id = pc_id;
                data_association.feature_id = ids[i];
                data_association.type = type;
                data_association.target_ids.push_back(std::make_pair(target_id, nn[0]));
                // Point to line where the local map is a line (see kLineVoxelSize): the voxel of the closest target (a
                // point of the local map) decides, the partner along its line
                const int first = nn[0];
                if((target_is_map_.size() == target->size()) && target_is_map_[first])
                {
                    const Vec3 p0 = target->at(first).vec3();
                    const LineVoxel* v = lineVoxelAt(type, p0);
                    if((v != nullptr) && v->line)
                    {
                        const Vec3 dir = R_wm_.transpose()*v->dir;
                        search(p0, kLinePartnerCandidates);
                        int partner = -1;
                        double best = kPointToLineMinSeparation;
                        for(const int q : nn)
                        {
                            if((q == first) || !target_is_map_[q])
                                continue;
                            const Vec3 d = target->at(q).vec3() - p0;
                            const double along = std::abs(d.dot(dir));
                            if((d.norm() >= kPointToLineMinSeparation) && (along >= best))
                            {
                                best = along;
                                partner = q;
                            }
                        }
                        if(partner >= 0)
                        {
                            data_association.target_ids.push_back(std::make_pair(target_id, partner));
                        }
                    }
                }
                associations.push_back(data_association);
            }
        }
    };

    // Launch the threads to find the associations for each type
    std::vector<std::thread> assoc_threads;
    for(const auto& [type, ids]: source_downsampled_ids)
    {
        if(!feature_trees[tree_types[type]].index)
            continue;
        assoc_threads.push_back(std::thread(findAssociations, type, ids, pc_id, target_id, std::ref(associations_per_type[type]), std::cref(feature_trees[tree_types[type]]), source_features, target_features));
    }
    // Join the threads
    for(auto& thread: assoc_threads)
    {
        thread.join();
    }
    // Already capped at max_associations_per_type per type by the search
    for(const auto& pair: associations_per_type)
    {
        const auto& assocs = pair.second;
        data_associations.insert(data_associations.end(), assocs.begin(), assocs.end());
    }

    return data_associations;
}






void LidarOdometry::addBlocks(ceres::Problem& problem, bool vel_only)
{
    // Add the state variables
    problem.AddParameterBlock(state_blocks_[0].data(), 3);
    ceres::SphereManifold<3>* sphere = new ceres::SphereManifold<3>();
    problem.AddParameterBlock(state_blocks_[2].data(), 3, sphere);
    if(is_2d_)
    {
        // Lock the z component of velocity
        std::vector<int> constant_dims = {2};
        ceres::SubsetManifold* vel_manifold = new ceres::SubsetManifold(3, constant_dims);
        problem.AddParameterBlock(state_blocks_[3].data(), 3, vel_manifold);
        // Lock the x and y component of gyro bias
        constant_dims = {0, 1};
        ceres::SubsetManifold* gyr_manifold = new ceres::SubsetManifold(3, constant_dims);
        problem.AddParameterBlock(state_blocks_[1].data(), 3, gyr_manifold);
    }
    else
    {
        problem.AddParameterBlock(state_blocks_[1].data(), 3);
        problem.AddParameterBlock(state_blocks_[3].data(), 3);
    }

    if(vel_only)
    {
        problem.SetParameterBlockConstant(state_blocks_[0].data());
        problem.SetParameterBlockConstant(state_blocks_[1].data());
        problem.SetParameterBlockConstant(state_blocks_[2].data());
    }

    if(window_mode_ != LidarOdometryMode::IMU)
    {
        problem.SetParameterBlockConstant(state_blocks_[0].data());
        problem.SetParameterBlockConstant(state_blocks_[2].data());
    }
    if(gyr_locked_ && !vel_only)
    {
        problem.SetParameterBlockConstant(state_blocks_[1].data());
    }
    if(gravity_fixed_ && !vel_only)
    {
        problem.SetParameterBlockConstant(state_blocks_[2].data());
    }
}



void LidarOdometry::addLidarResiduals(ceres::Problem& problem
        , const std::vector<DataAssociation>& data_associations
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
        , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
        , const State& state
        , LidarResiduals* lidar_residuals
        )
{
    // Add the residuals
    for(size_t i = 0; i < data_associations.size(); ++i)
    {
        ceres::CostFunction* cost_function;
        const int assoc_type = data_associations[i].type;
        double weight = (assoc_type == kIntensityFeature) ? lidar_weight_*kIntensityResidualWeight
                : ((assoc_type == kSmallEdgeToward) || (assoc_type == kSmallEdgeAway)) ? lidar_weight_*kSmallEdgeResidualWeight
                : lidar_weight_;
        // The previous scan's point-to-point residuals to the local map
        if(isPointToPointType(assoc_type) && (data_associations[i].pc_id != (int)sparse_pts.size() - 1))
        {
            weight *= kPreviousScanToMapWeight;
        }
        if(lidar_residuals != nullptr)
        {
            const size_t id = lidar_residuals->addResidual(data_associations[i], pts, sparse_pts, weight, imu_time_offset_, state_calib_);
            cost_function = new LidarResidualCostFunction(*lidar_residuals, id);
        }
        else
        {
            cost_function = new LidarNoCalCostFunction(state, data_associations[i], pts, sparse_pts, weight, imu_time_offset_, state_calib_);
        }

        problem.AddResidualBlock(cost_function, loss_function_, state_blocks_[0].data(), state_blocks_[1].data(), state_blocks_[2].data(), state_blocks_[3].data());
    }

}





void LidarOdometry::printState()
{
    if(params_.mode == LidarOdometryMode::IMU)
    {
        std::cout << "State: " << std::endl;
        std::cout << "    acc_bias: " << state_blocks_[0].transpose() << std::endl;
        std::cout << "    gyr_bias: " << state_blocks_[1].transpose() << std::endl;
        std::cout << "    acc_bias std: " << acc_bias_var_.cwiseSqrt().transpose() << std::endl;
        std::cout << "    gyr_bias std: " << gyr_bias_var_.cwiseSqrt().transpose() << std::endl;
        std::cout << "    gravity: " << state_blocks_[2].transpose() << std::endl;
        std::cout << "    vel: " << state_blocks_[3].transpose() << std::endl;
    }
    else if(params_.mode == LidarOdometryMode::GYR)
    {
        std::cout << "State: " << std::endl;
        std::cout << "    gyr_bias: " << state_blocks_[1].transpose() << std::endl;
        std::cout << "    vel: " << state_blocks_[3].transpose() << std::endl;
    }
    else // NO_IMU
    {
        std::cout << "State: " << std::endl;
        std::cout << "    ang_vel: " << state_blocks_[1].transpose() << std::endl;
        std::cout << "    vel: " << state_blocks_[3].transpose() << std::endl;
    }
}



std::vector<Pointd> LidarOdometry::undistortPointFeatures(const std::vector<Pointd>& features, const State& state) const
{
    Mat3 R_calib;
    ceres::QuaternionToRotation<double>(state_calib_.data(), ceres::ColumnMajorAdapter3x3(R_calib.data()));
    const Vec3 t_calib = state_calib_.segment<3>(4);
    std::vector<size_t> ids;
    std::vector<double> times;
    for(size_t j = 0; j < features.size(); ++j)
    {
        if(isPointToPointType(features[j].type))
        {
            ids.push_back(j);
            times.push_back(nanosToImuTime(features[j].t));
        }
    }
    std::vector<Pointd> output;
    if(ids.empty())
    {
        return output;
    }
    const std::vector<std::pair<Vec3, Vec3> > poses = state.queryApprox(times, state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    output.reserve(ids.size());
    for(size_t k = 0; k < ids.size(); ++k)
    {
        const Pointd& p = features[ids[k]];
        const Vec3 p_I = R_calib*p.vec3() + t_calib;
        Vec3 p_W;
        ceres::AngleAxisRotatePoint<double>(poses[k].second.data(), p_I.data(), p_W.data());
        p_W += poses[k].first;
        output.push_back(Pointd(p_W, p.t, p.i, p.channel, p.type));
    }
    return output;
}


std::shared_ptr<std::vector<Pointd> > LidarOdometry::targetsWithLocalMap(const std::shared_ptr<std::vector<Pointd> >& chunk, const State& state, const int64_t t0)
{
    if(local_map_t_ != t0)
    {
        // First window, or the map does not continue from the previous one: start again from the previous scan
        local_map_.clear();
        local_map_.push_back({t0, undistortPointFeatures(*chunk, state)});
        local_map_t_ = t0;
        // The line voxel map starts again in the frame of this map
        line_voxels_.clear();
        R_wm_ = Mat3::Identity();
        p_wm_ = Vec3::Zero();
        std::vector<std::pair<int, GridIndex> > changed;
        lineVoxelChange(local_map_.back(), 1, changed);
        lineVoxelClassify(changed);
    }
    auto targets = std::make_shared<std::vector<Pointd> >();
    size_t nb_map = 0;
    for(const auto& scan : local_map_)
    {
        nb_map += scan.pts.size();
    }
    if(node_ != nullptr)
    {
        std::vector<Pointd> map_pts;
        map_pts.reserve(nb_map);
        for(const auto& scan : local_map_)
        {
            map_pts.insert(map_pts.end(), scan.pts.begin(), scan.pts.end());
        }
        node_->publishLocalMap(t0, map_pts);
    }
    targets->reserve(chunk->size() + nb_map);
    target_is_previous_scan_.clear();
    target_is_map_.clear();
    for(const auto& p : *chunk)
    {
        if(!isPointToPointType(p.type))
        {
            targets->push_back(p);
            target_is_previous_scan_.push_back(0);
            target_is_map_.push_back(0);
        }
    }
    // The map points at t0, where the state is the identity: lidar frame p_L = R_calib^T (p_I - t_calib)
    Mat3 R_calib;
    ceres::QuaternionToRotation<double>(state_calib_.data(), ceres::ColumnMajorAdapter3x3(R_calib.data()));
    const Vec3 t_calib = state_calib_.segment<3>(4);
    for(const auto& scan : local_map_)
    {
        for(const auto& p : scan.pts)
        {
            targets->push_back(Pointd(Vec3(R_calib.transpose()*(p.vec3() - t_calib)), t0, p.i, p.channel, p.type));
            target_is_previous_scan_.push_back(scan.t == t0);
            target_is_map_.push_back(1);
        }
    }
    return targets;
}


GridIndex LidarOdometry::lineVoxelKey(const Vec3& w) const
{
    return GridIndex((int)std::floor(w[0]/kLineVoxelSize), (int)std::floor(w[1]/kLineVoxelSize), (int)std::floor(w[2]/kLineVoxelSize));
}


void LidarOdometry::lineVoxelChange(LocalMapScan& scan, const int sign, std::vector<std::pair<int, GridIndex> >& changed)
{
    if(sign > 0)
    {
        scan.world.resize(scan.pts.size());
        for(size_t j = 0; j < scan.pts.size(); ++j)
        {
            scan.world[j] = R_wm_*scan.pts[j].vec3() + p_wm_;
        }
    }
    for(size_t j = 0; j < scan.pts.size() && j < scan.world.size(); ++j)
    {
        auto& voxels = line_voxels_[scan.pts[j].type];
        const Vec3& w = scan.world[j];
        const GridIndex k = lineVoxelKey(w);
        auto it = voxels.find(k);
        if(it == voxels.end())
        {
            if(sign < 0)
                continue;
            it = voxels.emplace(k, LineVoxel()).first;
        }
        LineVoxel& v = it->second;
        v.n += sign;
        v.sum += (double)sign*w;
        v.outer += (double)sign*w*w.transpose();
        changed.push_back({scan.pts[j].type, k});
        if(v.n <= 0)
        {
            voxels.erase(it);
        }
    }
}


void LidarOdometry::lineVoxelClassify(const std::vector<std::pair<int, GridIndex> >& changed)
{
    const int reach = (int)std::ceil(kLineNeighbourRadius/kLineVoxelSize);
    const double r2 = kLineNeighbourRadius*kLineNeighbourRadius;
    std::set<std::pair<int, GridIndex> > changed_set(changed.begin(), changed.end());
    std::map<int, ankerl::unordered_dense::set<GridIndex> > dirty;
    for(const auto& [type, k] : changed_set)
    {
        auto& d = dirty[type];
        for(int dx = -reach; dx <= reach; ++dx)
            for(int dy = -reach; dy <= reach; ++dy)
                for(int dz = -reach; dz <= reach; ++dz)
                    d.insert(GridIndex(std::get<0>(k) + dx, std::get<1>(k) + dy, std::get<2>(k) + dz));
    }
    for(const auto& [type, keys] : dirty)
    {
        auto& voxels = line_voxels_[type];
        for(const GridIndex& k : keys)
        {
            auto it = voxels.find(k);
            if(it == voxels.end())
                continue;
            LineVoxel& v = it->second;
            const Vec3 c = v.sum/(double)v.n;
            int n = 0;
            Vec3 sum = Vec3::Zero();
            Mat3 outer = Mat3::Zero();
            for(int dx = -reach; dx <= reach; ++dx)
                for(int dy = -reach; dy <= reach; ++dy)
                    for(int dz = -reach; dz <= reach; ++dz)
                    {
                        const auto jt = voxels.find(GridIndex(std::get<0>(k) + dx, std::get<1>(k) + dy, std::get<2>(k) + dz));
                        if(jt == voxels.end())
                            continue;
                        const LineVoxel& u = jt->second;
                        if((u.sum/(double)u.n - c).squaredNorm() > r2)
                            continue;
                        n += u.n;
                        sum += u.sum;
                        outer += u.outer;
                    }
            v.line = false;
            if(n < kLineMinNeighbours)
                continue;
            const Vec3 mean = sum/(double)n;
            const Mat3 cov = outer/(double)n - mean*mean.transpose();
            const Eigen::SelfAdjointEigenSolver<Mat3> eig(cov);
            const Vec3 l = eig.eigenvalues();       // ascending
            if(l[2] >= kLineEigenRatio*std::max(l[1], 1e-12))
            {
                v.line = true;
                v.dir = eig.eigenvectors().col(2);
            }
        }
    }
}


const LidarOdometry::LineVoxel* LidarOdometry::lineVoxelAt(const int type, const Vec3& p_map) const
{
    const auto t = line_voxels_.find(type);
    if(t == line_voxels_.end())
        return nullptr;
    const auto it = t->second.find(lineVoxelKey(R_wm_*p_map + p_wm_));
    return (it == t->second.end()) ? nullptr : &it->second;
}


void LidarOdometry::updateLocalMap(const State& state, const std::vector<Pointd>& chunk, const int64_t t1)
{
    // The newest scan in the frame at t0, then everything in the frame at t1: p' = R^T (p - pos)
    local_map_.push_back({t1, undistortPointFeatures(chunk, state)});
    std::vector<std::pair<int, GridIndex> > changed;
    lineVoxelChange(local_map_.back(), 1, changed);
    auto [pos, rot] = state.query(nanosToImuTime(t1), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    const Mat3 R_t = ugpm::expMap(rot).transpose();
    const int64_t duration = (int64_t)(kLocalMapDuration*1e9);
    while(!local_map_.empty() && (t1 - local_map_.front().t >= duration))
    {
        lineVoxelChange(local_map_.front(), -1, changed);
        local_map_.pop_front();
    }
    // The map's frame moves to t1: p_old = R_t^T p' + pos
    p_wm_ = p_wm_ + R_wm_*pos;
    R_wm_ = R_wm_*R_t.transpose();
    lineVoxelClassify(changed);
    for(auto& scan : local_map_)
    {
        for(auto& p : scan.pts)
        {
            p.setVec3(R_t*(p.vec3() - pos));
        }
    }
    local_map_t_ = t1;
}


void LidarOdometry::prepareNextState(const State& state)
{
    pc_mutex_.lock();
    int64_t next_query_time = pc_chunks_t_.at(1);
    pc_mutex_.unlock();

    auto [next_pos, next_rot] = state.query(nanosToImuTime(next_query_time), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    Mat3 R = ugpm::expMap(next_rot);

    // This window's velocity at the next window's start, in the frame there (the body frame at that time, as
    // the next window's velocity is): the next window's prior (kWeakVelocityPriorStd). Computed before the
    // biases are updated below, with the ones this window was solved with
    const auto next_twist = state.queryTwist(nanosToImuTime(next_query_time), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    const Vec3 next_vel = (window_mode_ == LidarOdometryMode::NO_IMU) ? Vec3(R.transpose()*state_blocks_[3]) : next_twist.first;
    next_ang_vel_ = next_twist.second;
    if(params_.use_advanced_features)
    {
        velocity_prior_ = next_vel;
        has_velocity_prior_ = true;
    }

    if((params_.mode != LidarOdometryMode::NO_IMU) && (window_mode_ != LidarOdometryMode::IMU))
    {
        // A degraded window (see kSaturationRun): no bias filter update; the next window starts from the filtered
        // biases (the gyroscope bias block held the angular velocity in NO_IMU), gravity and velocity moved to its frame
        const Vec3 acc0 = (bias_count_ >= kBiasInitCount) ? acc_bias_filt_ : ((bias_count_ > 0) ? Vec3(acc_bias_sum_/bias_count_) : Vec3::Zero());
        const Vec3 gyr0 = (bias_count_ >= kBiasInitCount) ? gyr_bias_filt_ : ((bias_count_ > 0) ? Vec3(gyr_bias_sum_/bias_count_) : Vec3::Zero());
        state_blocks_[0] = acc0;
        state_blocks_[1] = gyr0;
        state_blocks_[2] = R.transpose()*state_blocks_[2];
        state_blocks_[3] = (window_mode_ == LidarOdometryMode::NO_IMU) ? Vec3(R.transpose()*state_blocks_[3]) : next_vel;
        last_bias_time_ = next_query_time;
        mutex_.lock();
        int64_t margin = (int64_t)(scan_time_sum_ / (2*scan_count_));
        mutex_.unlock();
        imu_mutex_.lock();
        imu_data_ = imu_data_.get(nanosToImuTime(pc_chunks_t_.at(0) - margin), std::numeric_limits<double>::max());
        imu_mutex_.unlock();
    }
    else if(params_.mode != LidarOdometryMode::NO_IMU)
    {


        if(bias_count_ < kBiasInitCount)
        {
            acc_bias_sum_ += state_blocks_[0];
            gyr_bias_sum_ += state_blocks_[1];
            acc_bias_sq_sum_ += state_blocks_[0].cwiseProduct(state_blocks_[0]);
            gyr_bias_sq_sum_ += state_blocks_[1].cwiseProduct(state_blocks_[1]);
            bias_count_++;

            if(bias_count_ == kBiasInitCount)
            {
                // Initialise the low pass filters with the mean of the first values
                acc_bias_filt_ = acc_bias_sum_ / bias_count_;
                gyr_bias_filt_ = gyr_bias_sum_ / bias_count_;
                acc_bias_var_ = (acc_bias_sq_sum_ / bias_count_ - acc_bias_filt_.cwiseProduct(acc_bias_filt_)).cwiseMax(0.0);
                gyr_bias_var_ = (gyr_bias_sq_sum_ / bias_count_ - gyr_bias_filt_.cwiseProduct(gyr_bias_filt_)).cwiseMax(0.0);
                state_blocks_[0] = acc_bias_filt_;
                state_blocks_[1] = gyr_bias_filt_;
            }
            else
            {
                state_blocks_[0] = Vec3::Zero();
                state_blocks_[1] = Vec3::Zero();
            }
        }
        else
        {
            const double dt = (next_query_time - last_bias_time_) * 1e-9;
            const double alpha = dt / (kBiasTimeConstant + dt);
            const Vec3 acc_diff = state_blocks_[0] - acc_bias_filt_;
            const Vec3 gyr_diff = state_blocks_[1] - gyr_bias_filt_;
            // A window solved again with the gyroscope bias prior, or with its gyroscope bias held, does not update the
            // gyroscope bias filter
            // A window with clipped gyroscope samples (see kClipGrid) updates neither filter
            const bool gyr_frozen = gyr_prior_active_ || gyr_locked_ || clip_window_;
            // Exponentially weighted variance, using the deviation from the previous filtered value
            if(!clip_window_)
            {
                acc_bias_var_ = (1.0 - alpha) * (acc_bias_var_ + alpha * acc_diff.cwiseProduct(acc_diff));
                acc_bias_filt_ += alpha * acc_diff;
            }
            if(!gyr_frozen)
            {
                gyr_bias_var_ = (1.0 - alpha) * (gyr_bias_var_ + alpha * gyr_diff.cwiseProduct(gyr_diff));
                gyr_bias_filt_ += alpha * gyr_diff;
            }
            state_blocks_[0] = acc_bias_filt_;
            state_blocks_[1] = gyr_bias_filt_;
        }
        last_bias_time_ = next_query_time;

        if(params_.mode == LidarOdometryMode::IMU)
        {
            state_blocks_[2] = R.transpose()*state_blocks_[2];
            state_blocks_[3] = R.transpose()*state_blocks_[3];
        }

        mutex_.lock();
        int64_t margin = (int64_t)(scan_time_sum_ / (2*scan_count_));
        mutex_.unlock();
        imu_mutex_.lock();
        imu_data_ = imu_data_.get(nanosToImuTime(pc_chunks_t_.at(0) - margin), std::numeric_limits<double>::max());
        imu_mutex_.unlock();
    }
    else
    {
        state_blocks_[3] = R.transpose()*state_blocks_[3];
    }

    // Remove the first 2 chunks of point clouds and features
    int n_to_remove = 1;
    pc_mutex_.lock();
    pc_chunks_.erase(pc_chunks_.begin(), pc_chunks_.begin() + n_to_remove);
    pc_chunk_features_.erase(pc_chunk_features_.begin(), pc_chunk_features_.begin() + n_to_remove);
    pc_chunk_features_sparse_.erase(pc_chunk_features_sparse_.begin(), pc_chunk_features_sparse_.begin() + n_to_remove);
    pc_chunks_t_.erase(pc_chunks_t_.begin(), pc_chunks_t_.begin() + n_to_remove);
    pc_mutex_.unlock();

}


void LidarOdometry::publishResults(const State& state, const std::vector<Pointd>& observability_pts)
{
    int id_to_run = 1;
    pc_mutex_.lock();
    int64_t anchor_t = pc_chunks_t_.at(id_to_run);
    int64_t t1 = pc_chunks_t_.at(1);
    pc_mutex_.unlock();

    auto [pos_t1, rot_t1] = state.query(nanosToImuTime(t1), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    auto [inv_pos_t1, inv_rot_t1] = invertTransform(pos_t1, rot_t1);


    if(node_ != nullptr) node_->publishTransform(current_time_, current_pos_, current_rot_);

    if(first_optimisation_)
    {

        current_pose_mutex_.lock();
        std::tie(current_pos_, current_rot_) = combineTransforms(current_pos_, current_rot_, inv_pos_t1, inv_rot_t1);
        current_time_ = t1;
        if(node_ != nullptr) node_->publishTransform(current_time_, current_pos_, current_rot_);
        current_pose_mutex_.unlock();
    }

    // Publish the velocity at the current time
    auto [current_twist_linear, current_twist_angular] = state.queryTwist(nanosToImuTime(t1), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    if(node_ != nullptr) node_->publishTwist(t1, current_twist_linear, current_twist_angular);
    
    // Publish the odometry at the end of the scan
    int64_t end_t = anchor_t + (int64_t)(scan_time_sum_ / scan_count_);
    auto [pos_end, rot_end] = state.query(nanosToImuTime(end_t), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    auto [increment_pos, increment_rot] = combineTransforms(inv_pos_t1, inv_rot_t1, pos_end, rot_end);
    auto [current_end_pos, current_end_rot] = combineTransforms(current_pos_, current_rot_, increment_pos, increment_rot);
    auto [twist_linear, twist_angular] = state.queryTwist(nanosToImuTime(end_t), state_blocks_[0], state_blocks_[1], state_blocks_[2], state_blocks_[3]);
    if(node_ != nullptr) node_->publishGlobalOdom(end_t, current_end_pos, current_end_rot, twist_linear, twist_angular);


    pc_mutex_.lock();
    // Launch the correction of the point clouds in a separate thread
    if(params_.dense_pc_output)
    {
        std::thread dense_correction_thread(&LidarOdometry::correctAndPublishPc, this, pc_chunks_,pc_chunks_t_, state, state_blocks_, state_calib_, true, std::vector<Pointd>());
        dense_correction_thread.detach();
    }
    const std::vector<std::shared_ptr<std::vector<Pointd> > > to_publish = pc_chunk_features_;
    if(synchronous_publish_)
    {
        // Outside of pc_mutex_ (correctAndPublishPc does not need it: it got copies of the chunks)
        const std::vector<int64_t> chunks_t = pc_chunks_t_;
        pc_mutex_.unlock();
        correctAndPublishPc(to_publish, chunks_t, state, state_blocks_, state_calib_, false, observability_pts);
        pc_mutex_.lock();
    }
    else
    {
        std::thread correction_thread(&LidarOdometry::correctAndPublishPc, this, to_publish, pc_chunks_t_, state, state_blocks_, state_calib_, false,
                observability_pts);
        correction_thread.detach();
    }


    pc_mutex_.unlock();

}



void LidarOdometry::correctAndPublishPc(
        const std::vector<std::shared_ptr<std::vector<Pointd> > > pts,
        const std::vector<int64_t> pc_chunks_t,
        const State state,
        const std::vector<Vec3> state_blocks,
        const Vec7 state_calib,
        const bool dense,
        const std::vector<Pointd> extra_pts)
{
    int64_t current_t;
    current_pose_mutex_.lock();
    current_t = current_time_;
    current_pose_mutex_.unlock();

    int64_t end_t = pc_chunks_t.at(1);
    end_t += (int64_t)(scan_time_sum_ / scan_count_);
    if(end_t < current_t)
    {
        std::cout << "Skipping point cloud correction, current time is " << current_t << " and end time is " << end_t << std::endl;
        return;
    }
    

    // The chunk published and the frame it is expressed in: the newest scan at t1
    const int chunk_id = 1;
    const int64_t anchor_t = pc_chunks_t.at(chunk_id);
    auto [pos_t1, rot_t1] = state.query(nanosToImuTime(anchor_t), state_blocks[0], state_blocks[1], state_blocks[2], state_blocks[3]);

    auto [inv_pos_t1, inv_rot_t1] = invertTransform(pos_t1, rot_t1);

    Vec3 r_calib;
    ceres::QuaternionToAngleAxis<double>(state_calib.data(), r_calib.data());
    Vec3 t_calib = state_calib.segment<3>(4);

    // Both are the same for every point of the scan, so they are turned into rotation matrices once
    const Mat3 R_calib = expMap(r_calib);
    const Mat3 R_inv_t1 = expMap(inv_rot_t1);

    // Correct the points of chuncks 1 and 2 and publish them
    std::vector<Pointd> pc_corrected;
    pc_corrected.reserve(pts.at(chunk_id)->size());
    for(int i = chunk_id; i < chunk_id + 1; ++i)
    {
        std::vector<double> chunk_t;
        chunk_t.reserve(pts.at(i)->size());
        for(size_t j = 0; j < pts.at(i)->size(); ++j)
        {
            chunk_t.push_back(nanosToImuTime(pts.at(i)->at(j).t));
        }
        std::vector<std::pair<Vec3, Vec3>> poses = state.queryApprox(chunk_t, state_blocks[0], state_blocks[1], state_blocks[2], state_blocks[3]);

        for(size_t j = 0; j < pts.at(i)->size(); ++j)
        {
            // The edge features of use_advanced_features with planar_only are the odometry's only: not published
            if(!dense && params_.planar_only && params_.use_advanced_features && ((pts.at(i)->at(j).type == 2) || (pts.at(i)->at(j).type == 3)))
            {
                continue;
            }
            // The point in the frame at t1, R_inv_t1 * (R_j * (R_calib * p_L + t_calib) + pos_j) +
            // inv_pos_t1: the three transforms applied in turn. Composing them as angle-axis vectors
            // instead cost six conversions to and from rotation matrices per point, two of them of
            // the per-scan constants above, and was a tenth of the node's cpu.
            const Vec3 p_I = R_calib * pts.at(i)->at(j).vec3() + t_calib;
            Vec3 p_W;
            ceres::AngleAxisRotatePoint<double>(poses[j].second.data(), p_I.data(), p_W.data());
            p_W += poses[j].first;
            const Vec3 p_t1 = R_inv_t1 * p_W + inv_pos_t1;
            pc_corrected.push_back(Pointd(p_t1, pts.at(i)->at(j).t, pts.at(i)->at(j).i, pts.at(i)->at(j).channel, pts.at(i)->at(j).type));
        }

    }

                


    if(dense)
    {
        if(node_ != nullptr) node_->publishPcDense(pc_chunks_t.at(1), pc_corrected);
    }
    else
    {
        // Sort the point cloud by time
        std::sort(pc_corrected.begin(), pc_corrected.end(), [](const Pointd& a, const Pointd& b) {
            return a.t < b.t;
        });
        pc_corrected.insert(pc_corrected.end(), extra_pts.begin(), extra_pts.end());
        if(node_ != nullptr) node_->publishPc(anchor_t, pc_corrected);
    }

}





// The residual of gp_map's gravity initialisation (GravityBiasCostFunctor in submap_manager.cpp): the IMU
// preintegrated between two poses against the poses, with the gravity (world frame), the biases (the preintegration's
// correction, as the odometry's state) and the velocities (world frame) of the two poses
struct OdometryGravityBiasCostFunctor
{
    OdometryGravityBiasCostFunctor(const ugpm::PreintMeas& preint_meas, const Mat4& pose_A, const Mat4& pose_B, const double delta_t)
        : preint_meas_(preint_meas), pose_A_(pose_A), pose_B_(pose_B), delta_t_(delta_t) {}

    template<typename T>
    bool operator()(const T* const gravity, const T* const bias_acc, const T* const bias_gyr, const T* const vel_A, const T* const vel_B, T* residuals) const
    {
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> gravity_vec(gravity);
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> bias_acc_vec(bias_acc);
        Eigen::Map<const Eigen::Matrix<T, 3, 1>> bias_gyr_vec(bias_gyr);
        Eigen::Map<Eigen::Matrix<T, 9, 1>> residuals_vec(residuals);
        const Eigen::Matrix<T, 3, 1> p_A = pose_A_.block(0, 3, 3, 1).cast<T>();
        const Eigen::Matrix<T, 3, 1> p_B = pose_B_.block(0, 3, 3, 1).cast<T>();
        const Eigen::Matrix<T, 3, 3> R_A = pose_A_.block(0, 0, 3, 3).cast<T>();
        const Eigen::Matrix<T, 3, 3> R_B = pose_B_.block(0, 0, 3, 3).cast<T>();
        const Eigen::Matrix<T, 3, 1> v_A(vel_A[0], vel_A[1], vel_A[2]);
        const Eigen::Matrix<T, 3, 1> v_B(vel_B[0], vel_B[1], vel_B[2]);
        Eigen::Matrix<T, 3, 1> delta_r_correction = preint_meas_.d_delta_R_d_bw.template cast<T>()*bias_gyr_vec;
        Eigen::Matrix<T, 3, 3> delta_R_correction;
        ceres::AngleAxisToRotationMatrix(delta_r_correction.data(), delta_R_correction.data());
        const Eigen::Matrix<T, 3, 3> delta_R = preint_meas_.delta_R.template cast<T>()*delta_R_correction;
        const Eigen::Matrix<T, 3, 1> delta_v = preint_meas_.delta_v.template cast<T>() + preint_meas_.d_delta_v_d_bf.template cast<T>()*bias_acc_vec + preint_meas_.d_delta_v_d_bw.template cast<T>()*bias_gyr_vec;
        const Eigen::Matrix<T, 3, 1> delta_p = preint_meas_.delta_p.template cast<T>() + preint_meas_.d_delta_p_d_bf.template cast<T>()*bias_acc_vec + preint_meas_.d_delta_p_d_bw.template cast<T>()*bias_gyr_vec;
        Eigen::Matrix<T, 3, 3> rot_error = R_A.transpose()*R_B*delta_R.transpose();
        Eigen::Matrix<T, 3, 1> rot_error_vec;
        ceres::RotationMatrixToAngleAxis(rot_error.data(), rot_error_vec.data());
        residuals_vec.template block<3,1>(0,0) = rot_error_vec;
        residuals_vec.template block<3,1>(3,0) = R_A.transpose()*(p_B - p_A - v_A*delta_t_ - T(0.5)*gravity_vec*delta_t_*delta_t_) - delta_p;
        residuals_vec.template block<3,1>(6,0) = R_A.transpose()*(v_B - v_A - gravity_vec*delta_t_) - delta_v;
        return true;
    }

    private:
        const ugpm::PreintMeas& preint_meas_;
        const Mat4& pose_A_;
        const Mat4& pose_B_;
        const double delta_t_;
};


void LidarOdometry::gravityBatchUpdate(const ugpm::ImuData& imu_data, const int64_t t0, const int64_t t1)
{
    // A gap (a window not in IMU mode, or not contiguous): the buffer started again
    if((window_mode_ != LidarOdometryMode::IMU) || is_2d_ || (!gravity_nodes_.empty() && (gravity_nodes_.back().t1 != t0)))
    {
        gravity_nodes_.clear();
    }
    if((window_mode_ != LidarOdometryMode::IMU) || is_2d_)
    {
        return;
    }
    GravityNode node;
    node.t0 = t0;
    node.t1 = t1;
    current_pose_mutex_.lock();
    node.pose.block<3,3>(0,0) = ugpm::expMap(current_rot_);
    node.pose.block<3,1>(0,3) = current_pos_;
    current_pose_mutex_.unlock();
    node.vel = node.pose.block<3,3>(0,0)*state_blocks_[3];
    ugpm::PreintOption opts;
    opts.type = ugpm::PreintType::LPM;
    opts.correlate = false;
    ugpm::ImuPreintegration preint(imu_data, nanosToImuTime(t0), nanosToImuTime(t1), opts, ugpm::PreintPrior(), false, 1);
    node.preint = preint.get();
    gravity_nodes_.push_back(node);
    while((gravity_nodes_.size() > 1) && ((t0 - gravity_nodes_.front().t0)*1e-9 > kGravityBatchMaxTime))
    {
        gravity_nodes_.pop_front();
    }

    const bool due = !gravity_batch_done_ || ((t0 - gravity_batch_last_t_)*1e-9 >= kGravityBatchUpdate);
    if(!due || (gravity_nodes_.size() < 3))
    {
        return;
    }
    // The most recent span that covers the thresholds: walked back from the newest node
    double rot = 0.0;
    double trans = 0.0;
    size_t first = gravity_nodes_.size() - 1;
    bool covered = false;
    while(first > 0)
    {
        const Mat4& a = gravity_nodes_[first - 1].pose;
        const Mat4& b = gravity_nodes_[first].pose;
        rot += logMap(a.block<3,3>(0,0).transpose()*b.block<3,3>(0,0)).norm();
        trans += (b.block<3,1>(0,3) - a.block<3,1>(0,3)).norm();
        --first;
        if(((t0 - gravity_nodes_[first].t0)*1e-9 >= kGravityBatchMinTime) && (rot >= kGravityBatchMinRot*M_PI/180.0) && (trans >= kGravityBatchMinTrans))
        {
            covered = true;
            break;
        }
    }
    // Before the first batch, the whole buffer once it spans kGravityBatchMaxTime even if not covered
    const bool fallback = !gravity_batch_done_ && ((t0 - gravity_nodes_.front().t0)*1e-9 >= kGravityBatchMaxTime - 0.05);
    if(covered || fallback)
    {
        const bool ok = gravityBatchSolve(covered ? first : 0);
        gravity_batch_done_ = gravity_batch_done_ || ok;
        gravity_batch_last_t_ = t0;
    }
    else if(gravity_batch_done_)
    {
        gravity_batch_last_t_ = t0;
    }
}


bool LidarOdometry::gravityBatchSolve(const size_t first)
{
    std::vector<GravityNode> nodes(gravity_nodes_.begin() + first, gravity_nodes_.end());
    const int n = (int)nodes.size();
    if(n < 3)
    {
        return false;
    }
    // Initial guess: the previous batch's gravity (else the current window's, in the world frame), the filtered biases
    current_pose_mutex_.lock();
    const Mat3 R_w = ugpm::expMap(current_rot_);
    current_pose_mutex_.unlock();
    Vec3 gravity = gravity_batch_done_ ? gravity_world_ : Vec3(R_w*state_blocks_[2]);
    Vec3 ba = acc_bias_filt_;
    Vec3 bg = gyr_bias_filt_;
    std::vector<Vec3> vels(n);
    for(int i = 0; i < n; ++i)
    {
        vels[i] = nodes[i].vel;
    }
    ceres::Problem problem;
    problem.AddParameterBlock(gravity.data(), 3, new ceres::SphereManifold<3>());
    problem.AddParameterBlock(ba.data(), 3);
    problem.AddParameterBlock(bg.data(), 3);
    for(int i = 0; i < n; ++i)
    {
        problem.AddParameterBlock(vels[i].data(), 3);
    }
    for(int i = 1; i < n; ++i)
    {
        const double dt = (nodes[i].t0 - nodes[i-1].t0)*1e-9;
        auto* cost = new ceres::AutoDiffCostFunction<OdometryGravityBiasCostFunctor, 9, 3, 3, 3, 3, 3>(
                new OdometryGravityBiasCostFunctor(nodes[i-1].preint, nodes[i-1].pose, nodes[i].pose, dt));
        problem.AddResidualBlock(cost, nullptr, gravity.data(), ba.data(), bg.data(), vels[i-1].data(), vels[i].data());
    }
    // The windows' acc bias prior: without it, the gravity and the acc bias trade off (tens of degrees of tilt)
    problem.AddResidualBlock(new ZeroPrior(3, 1.0), NULL, ba.data());
    ceres::Solver::Options options;
    options.max_num_iterations = 100;
    options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    if(!summary.IsSolutionUsable() || !gravity.allFinite() || !ba.allFinite())
    {
        return false;
    }
    const Vec3 g_ref = gravity_batch_done_ ? gravity_world_ : Vec3(R_w*state_blocks_[2]);
    const double angle = std::acos(std::clamp(gravity.normalized().dot(g_ref.normalized()), -1.0, 1.0))*180.0/M_PI;
    if(angle > kGravityBatchMaxAngle)
    {
        std::cout << std::setprecision(6) << "Gravity batch rejected: " << angle << " deg from the reference" << std::endl;
        return false;
    }
    if(!gravity_batch_done_)
    {
        std::cout << std::setprecision(6) << "Gravity batch: " << n << " windows over " << (nodes.back().t0 - nodes.front().t0)*1e-9
                  << " s, gravity " << gravity.transpose() << ", acc bias " << ba.transpose() << std::endl;
    }
    gravity_world_ = gravity.normalized()*state_blocks_[2].norm();
    return true;
}
