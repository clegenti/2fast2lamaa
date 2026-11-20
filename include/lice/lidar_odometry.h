#pragma once

#include "types.h"
#include <array>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <deque>
#include <fstream>
#include "preint/preint.h"
#include "lice/utils.h"
#include "lice/cost_functions.h"
#include "lice/state.h"
#include "ankerl/unordered_dense.h"
#include "lice/pointcloud_utils.h"
#include "lice/lidar_feature_extraction.h"


#include <ceres/ceres.h>
#include <ceres/rotation.h>


const double kAssociationFilterAngQuantum = 1.0;
//const double kAssociationFilterLinQuantum = 0.75;

const int kMaxNbAssociationPerBin = 3;

// Weight of the intensity feature residuals, relative to the other lidar residuals (use_advanced_features)
const double kIntensityResidualWeight = 1.0;
// Weight of the small edge residuals, relative to the other lidar residuals (use_advanced_features)
const double kSmallEdgeResidualWeight = 1.0;
// The point-to-point associations (intensity, small edges) are made again as the state moves: the final
// optimisation of each window runs as this many solves, the point-to-point features projected with the current
// state and associated again before each, the planar and edge associations kept from the first
const int kIntensityReassociationSteps = 5;
// Iterations of each of these solves but the last (of the final optimisation's 25), the last taking the rest
const int kIntensityStepIterations = 5;
// The point-to-point features (intensity and small edges) of the newest scan are registered to a local map: the
// point-to-point features of the scans of the last kLocalMapDuration seconds, each undistorted with the state it was
// last estimated with, in the frame of the previous scan (the state's first time, t0)
const double kLocalMapDuration = 1.0; // s
// The point-to-point features of the previous scan (the window's first part, t0 to t1) are registered to the local
// map as well, its own copy in the map left out, as those of the newest scan are: the window's first part is then
// tied to the map, not only to the newest scan. The weight of those residuals, relative to the newest scan's of the
// same type
const double kPreviousScanToMapWeight = 1.0;
// Aids switched on in the weakly observable sections only (with use_advanced_features): a hysteresis on the minimum,
// over the last kWeakObsWindow seconds, of the weakest translation eigenvalue (trace 1) of each new scan's geometry
// (computeScanObservability, before the solve), a section starting below kWeakObsEnter and ending above
// kWeakObsExit. Inside one: the advanced features are registered, the velocity prior is on (kWeakVelocityPriorStd)
// and the gyroscope bias is checked against its filter, the window solved again with a prior when off (see
// kWeakGyrBiasOutlierStd); outside, the three are off. The intensity features and the small edges are always
// extracted, kept in the local map and published; gp_map registers with them only in the weak sections, as told by
// the kObservabilityInfo point of channel kObservabilityFlagChannel (its value 1: point feature registration on)
const double kWeakObsEnter = 0.02;
const double kWeakObsExit = 0.03;
const double kWeakObsWindow = 2.0;                      // s
// The gyroscope bias held constant at the filter mean in the dynamic windows (IMU mode, filter initialised): a sample
// of the window with an angular velocity norm above kGyrBiasLockGyrMin. Such a window does not update the filter
const double kGyrBiasLockGyrMin = 2.0;                  // rad/s
// The edge features of use_advanced_features (with planar_only) only where the scan has two dominant plane
// directions (a corridor, a tunnel: the second smallest translation eigenvalue at least this share of the
// information; about 0.4-0.5 in the tunnels, below 0.1 on open ground, where a single plane leaves two weak
// directions)
const double kWeakEdgesMinSecondEig = 0.15;
const double kWeakVelocityPriorStd = 0.1;               // m/s
// In the weakly observable sections, once the gyroscope bias filter is initialised: the window is solved without a
// gyroscope bias prior, and when its gyroscope bias ends up further than kWeakGyrBiasOutlierStd times the filter's std
// (at least kWeakGyrBiasOutlierMinStd) from the filter's mean (any axis), it is reset to that mean and the window
// solved again with a prior of the filter's mean and std (per axis, at least kWeakGyrBiasPriorMinStd); such a window
// does not update the filter, the others do
const double kWeakGyrBiasOutlierStd = 3.0;
const double kWeakGyrBiasOutlierMinStd = 2e-3;          // rad/s
const double kWeakGyrBiasPriorMinStd = 1e-4;            // rad/s
// IMU saturation: per window (configured mode IMU), the gyroscope is saturated when kSaturationRun consecutive
// samples of one axis are strictly equal and at least kGyrSaturationMin in magnitude (the floor keeps the quantised
// values of a still sensor out), the run lasting more than kGyrSaturationMinDuration (shorter peaks: the window stays
// in IMU mode). The window is then solved in NO_IMU mode (constant linear and angular velocity), its angular velocity
// starting from the mean of its gyroscope samples (clipped ones included) minus the filtered bias. The bias filters
// are only updated by the windows solved in IMU mode
const int kSaturationRun = 4;
const double kGyrSaturationMin = 1.0;                   // rad/s
const double kGyrSaturationMinDuration = 0.06;          // s
// Clipped gyroscope (kClipGrid): a window with clipped samples (2 or more strictly equal consecutive values of at
// least kGyrSaturationMin on an axis, at the largest magnitude seen so far on that axis within kClipLevelTolerance:
// the positive and negative clips differ slightly) is solved in IMU mode instead of NO_IMU. The clipped samples miss
// the excess of the true rate (about 40 deg/s at the ENWIDE OS0's 250 deg/s), which the lidar alone does not pull
// back: a grid of excess rates, 0 to kClipGridMax by kClipGridStep and moved away from zero, is added to them, each
// hypothesis solved kClipGridSolves times (association and solve), and the one of the lowest final cost (plus, per
// association fewer than the hypothesis with the most, the cost of a residual at max_feature_dist) is kept, unless it
// is less than kClipGridMinGain (relative) better than no excess. The bias filters are not updated by these windows
const bool kClipGrid = true;
const double kClipLevelTolerance = 1e-3;
const double kClipGridMax = 100.0*M_PI/180.0;           // rad/s
const double kClipGridStep = 10.0*M_PI/180.0;           // rad/s
const int kClipGridSolves = 2;
const double kClipGridMinGain = 0.02;
// The type given to the targets left out of an association (no feature has it)
const int kMaskedTarget = -1000;
// The point-to-point features matched to a line where the local map is a line there, from a voxel map of the local
// map's point-to-point features: voxels of kLineVoxelSize in a fixed frame, each holding the count, the sum and the
// sum of the outer products of its points, incremented when a scan enters the local map and decremented when it
// leaves; after each change, a voxel is a line when the points of the voxels whose centroid is within
// kLineNeighbourRadius of its centroid (at least kLineMinNeighbours) have a largest variance at least kLineEigenRatio
// times the second. At the association, the voxel of the closest target decides, and the partner is, of its
// kLinePartnerCandidates nearest map targets, the one furthest along the line (at least kPointToLineMinSeparation
// away): the source is matched to the line through the two. Elsewhere the association stays point to point
const double kLineNeighbourRadius = 0.5;                // m
const int kLineMinNeighbours = 5;
const double kLineEigenRatio = 4.0;
const double kLineVoxelSize = 0.25;                     // m
const int kLinePartnerCandidates = 10;
const double kPointToLineMinSeparation = 0.05;          // m
// The gravity held constant in the IMU windows at a world-frame estimate from a batch (the equations of gp_map's
// gravity initialisation): the odometry's own poses at the window starts, the IMU preintegrated between them, solving
// for the gravity, the biases and the velocities. First run once the buffered windows span kGravityBatchMinTime,
// kGravityBatchMinRot of cumulated rotation and kGravityBatchMinTrans of cumulated translation (or kGravityBatchMaxTime
// without), then again every kGravityBatchUpdate on the most recent span covering the same thresholds (within the last
// kGravityBatchMaxTime). Before the first batch, the gravity is estimated per window. The batch has the windows' acc
// bias prior (zero, std 1), and is rejected (the previous gravity kept) when its gravity is further than
// kGravityBatchMaxAngle from the reference: the previous batch's, or the current window's for the first batch
const bool kGravityBatch = true;
const double kGravityBatchMinTime = 10.0;               // s
const double kGravityBatchMinRot = 45.0;                // deg
const double kGravityBatchMinTrans = 2.0;               // m
const double kGravityBatchMaxTime = 60.0;               // s
const double kGravityBatchUpdate = 5.0;                 // s
const double kGravityBatchMaxAngle = 20.0;              // deg

struct LidarOdometryParams
{
    bool dense_pc_output = false; // If true, also output dense point cloud
    double min_range = 1.0;
    double max_range = 150.0;
    double min_feature_dist = 0.05;
    double max_feature_dist = 0.5;
    double max_feature_range = 150.0;
    double feature_voxel_size = 0.3;
    double loss_function_scale = 1.0;
    uint32_t max_associations_per_type = 500;
    double g = 9.80;
    double calib_px = 0.0;
    double calib_py = 0.0;
    double calib_pz = 0.0;
    double calib_rx = 0.0;
    double calib_ry = 0.0;
    double calib_rz = 0.0;

    double gyr_std = 0.005;
    double acc_std = 0.02;
    double lidar_std = 0.02;

    int num_threads = 4;

    double intensity_threshold = -1.0; // If > 0, only use points with intensity above this threshold for feature extraction

    double association_filter_lin_quantum = 0.45;

    bool unsorted_pc = false; // If true, the incoming point clouds are not sorted by time

    bool planar_only = false; // If true, only use planar features (no edge features)

    // If true, the features meant for the weakly observable sections (see kWeakObsEnter) are used:
    //  - the intensity features (see extractSpikeIntensityFeatures), registered with a point-to-point residual
    //    to the closest intensity feature of the local map (weighted by kIntensityResidualWeight), and published
    //    with the other features with the type kIntensityFeature;
    //  - the small geometric edges (see extractSmallEdgeFeatures), in two categories, the points that stand out
    //    of their surface toward the lidar (kSmallEdgeToward) and away from it (kSmallEdgeAway), registered as the
    //    intensity features (weighted by kSmallEdgeResidualWeight) and published;
    //  - with planar_only, the edge features, extracted all the same and registered in the weakly observable
    //    sections only (see kWeakEdgesMinSecondEig); they are not published (gp_map gets what it gets with
    //    planar_only)
    bool use_advanced_features = false;

    // If true, every registration publishes the data associations it is about to solve for, and
    // reports how far apart the associated points are before and after the solve. Meant for working
    // out why a registration does not move: the cost can look busy while the pairs it is made of are
    // wrong. Off by default, as it projects the features one extra time and publishes two clouds and
    // a line per association at every scan.
    bool publish_associations = false;

    LidarOdometryMode mode = LidarOdometryMode::IMU;
};


// Gather the subset of the parameters that the shared feature extraction needs
inline FeatureExtractionParams toFeatureExtractionParams(const LidarOdometryParams& params, const bool is_2d)
{
    FeatureExtractionParams output;
    output.min_range = params.min_range;
    output.max_feature_range = params.max_feature_range;
    output.feature_voxel_size = params.feature_voxel_size;
    output.intensity_threshold = params.intensity_threshold;
    output.planar_only = params.planar_only && !params.use_advanced_features;
    output.edges_keep_planar = params.planar_only && params.use_advanced_features;
    output.unsorted_pc = params.unsorted_pc;
    output.is_2d = is_2d;
    return output;
}




class LidarOdometryPublisher
{
    public:
        virtual void publishTransform(const int64_t t, const Vec3& pos, const Vec3& rot) = 0;
        virtual void publishPc(const int64_t t, const std::vector<Pointd>& pc) = 0;
        virtual void publishGlobalOdom(const int64_t t, const Vec3& pos, const Vec3& rot, const Vec3& vel, const Vec3& ang_vel) = 0;
        virtual void publishPcDense(const int64_t t, const std::vector<Pointd>& pc) = 0;
        virtual void publishTwist(const int64_t t, const Vec3& linear, const Vec3& angular) = 0;

        // The local map of the point-to-point features (IMU frame at t0), at every scan. Not pure
        virtual void publishLocalMap(const int64_t t, const std::vector<Pointd>& map_pts)
        {
            (void)t; (void)map_pts;
        }

        // The data associations a registration is about to solve for, in the frame the residuals are
        // written in (the state frame, which is the identity at the anchor time of the state, NOT the
        // odometry frame). `features` and `sparse_features` are the two chunks already projected to
        // that frame; the source of an association is `sparse_features[pc_id][feature_id]` and its
        // targets are `features[target_ids[k].first][target_ids[k].second]`, the same convention as
        // LidarNoCalCostFunction. Not pure: a node that does not care about it does nothing.
        virtual void publishAssociations(
                const int64_t t
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& features
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_features
                , const std::vector<DataAssociation>& associations)
        {
            (void)t; (void)features; (void)sparse_features; (void)associations;
        }
};





class LidarOdometry
{

    public:

        LidarOdometry(const LidarOdometryParams& params, LidarOdometryPublisher* node);

        void addPc(const std::shared_ptr<std::vector<Pointd>>& pc, const int64_t t);

        void addAccSample(const Vec3& acc, const int64_t t);
        void addGyroSample(const Vec3& gyro, const int64_t t);

        void stop();
        void run();
        std::shared_ptr<std::thread> runThread();
        // One optimisation if the data for it is there (what run() does in a loop): whether it ran. For an
        // offline run that feeds the data itself and calls this until it returns false, with no thread
        bool step();
        // The point cloud correction and publishing in the calling thread instead of a detached one (offline:
        // the scans are published in order, and none is skipped because the next optimisation got ahead)
        void setSynchronousPublish(const bool synchronous) { synchronous_publish_ = synchronous; }

        void setIs2D(const bool is_2d)
        {
            is_2d_ = is_2d;
            if(is_2d_ && (params_.mode == LidarOdometryMode::IMU))
            {
                throw std::runtime_error("LidarOdometry::setIs2D: Cannot set is_2d flag when using IMU mode");
            }
        }


        // Destructor
        ~LidarOdometry()
        {
            delete loss_function_;
        }

    private:

        LidarOdometryParams params_;
        LidarOdometryPublisher* node_;

        // Flag to indicate if the node is running
        bool running_ = false;
        bool synchronous_publish_ = false;
        bool last_waiting_for_imu_ = false;   // under data_cv_mutex_

        // Mutex to access the incoming data (point clouds and IMU)
        std::mutex mutex_;
        std::mutex imu_mutex_;
        std::mutex pc_mutex_;

        // Wakes run() when new data may let it optimise, instead of it polling every millisecond
        // (about a thousand wake-ups a second while idle). data_version_ counts the changes, so one
        // made between run() checking for data and it going to sleep is not missed. An IMU sample
        // only wakes run() when a point cloud chunk waits for IMU data (wake_on_imu_), otherwise
        // it would wake at the IMU rate. All three are guarded by data_cv_mutex_.
        std::mutex data_cv_mutex_;
        std::condition_variable data_cv_;
        uint64_t data_version_ = 0;
        bool wake_on_imu_ = false;

        // Estimate the average scan time
        int64_t last_pc_time_ = -1;
        int64_t scan_time_sum_ = 0;
        int scan_count_ = 0;

        // Storing the incoming point clouds
        std::vector<std::shared_ptr<std::vector<Pointd> > > pc_;
        std::vector<int64_t> pc_t_;

        // Storing the incoming IMU data
        ugpm::ImuData imu_data_;
        // Storing an time offset to interact with the UGPM data structure
        bool first_ = true;
        int64_t imu_time_offset_ = 0;
        bool is_2d_ = false;

        // Storing the chunks of point clouds
        std::vector<std::shared_ptr<std::vector<Pointd> > > pc_chunks_;
        std::vector<std::shared_ptr<std::vector<Pointd> > > pc_chunk_features_;
        std::vector<std::shared_ptr<std::vector<Pointd> > > pc_chunk_features_sparse_;
        std::vector<int64_t> pc_chunks_t_;

        ////// Variables to perform scan splitting (from raw point cloud chunks)
        int64_t median_dt_ = -1;


        // Current odometry state
        Vec3 current_pos_ = Vec3::Zero();
        Vec3 current_rot_ = Vec3::Zero();
        std::mutex current_pose_mutex_;
        int64_t current_time_ = 0;

        // State variables (blocks in ceres)
        // acc_bias, gyr_bias, gravity, vel
        std::vector<Vec3> state_blocks_;
        Vec7 state_calib_;

        // Optimisation related flags and objects
        bool first_optimisation_ = true;
        ceres::LossFunction* loss_function_;
        double lidar_weight_ = 1.0;


        // For bias initialisation
        Vec3 acc_bias_sum_ = Vec3::Zero();
        Vec3 gyr_bias_sum_ = Vec3::Zero();
        int bias_count_ = 0;
        // Low pass filter of the biases (used once bias_count_ reaches the init count)
        Vec3 acc_bias_filt_ = Vec3::Zero();
        // The velocity prior of the next window (see kWeakVelocityPriorStd), in the frame of its start, from the
        // previous window's state; whether there is one yet
        Vec3 velocity_prior_ = Vec3::Zero();
        bool has_velocity_prior_ = false;
        Vec3 gyr_bias_filt_ = Vec3::Zero();
        // Per-component variance of the estimates around the filtered value
        Vec3 acc_bias_sq_sum_ = Vec3::Zero();
        Vec3 gyr_bias_sq_sum_ = Vec3::Zero();
        Vec3 acc_bias_var_ = Vec3::Zero();
        Vec3 gyr_bias_var_ = Vec3::Zero();
        int64_t last_bias_time_ = 0;
        static constexpr int kBiasInitCount = 10;
        static constexpr double kBiasTimeConstant = 20.0; // seconds



        // Function to convert point cloud times to IMU data times
        double nanosToImuTime(const int64_t nanos) const;



        // Split the point cloud into chunks and downsample to get the features
        void splitAndFeatureExtraction(std::shared_ptr<std::vector<Pointd> > pc, const int64_t t);

        // Signal run() that the incoming data changed (see data_cv_)
        void notifyNewData(const bool imu_sample);


        // Get the data for optimisation: features and IMU data
        std::tuple<std::vector<std::shared_ptr<std::vector<Pointd> > >, std::vector<std::shared_ptr<std::vector<Pointd> > >, ugpm::ImuData, int64_t, int64_t> getDataForOptimisation();

        // Perform the data association and optimisation
        void optimise();

        // Initialise the state
        void initState(const ugpm::ImuData& imu_data);

        // The weak geometry of the newest scan (chunk 1), undistorted with the state as predicted
        // (before the optimisation), in the frame of the IMU at t1 (the frame of the published scan):
        // the kObservabilityInfo points appended to the published scan for gp_map
        std::vector<Pointd> computeScanObservability(const State& state, const int64_t t1);


        // Sub function of optimise() that does the heavy lifting: data association and optimisation
        std::vector<DataAssociation> createProblemAssociateAndOptimise(
                const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
                , State& state
                , const std::set<int>& types
                , const int nb_iter=50
                , bool vel_only = false
                // When given: these associations (the geometric ones of a previous solve) are kept, and only the
                // point-to-point features (intensity, small edges) are associated again
                , const std::vector<DataAssociation>* fixed_associations = nullptr
                );


        // Helper function to project points using the continuous preintegrated state
        // With only_chunk >= 0, only that point cloud is projected and the others are left empty
        std::vector<std::shared_ptr<std::vector<Pointd> > > projectPoints(
            const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts,
            const State& state,
            const std::vector<Vec3>& state_blocks,
            const Vec7& state_calib,
            const int only_chunk = -1) const;


        std::vector<DataAssociation> getDataAssociations(
                const std::set<int>& types
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts);


        // Add the state blocks to the problem
        void addBlocks(ceres::Problem& problem, bool vel_only);

        // Add the lidar residuals to the problem
        void addLidarResiduals(
                ceres::Problem& problem
                , const std::vector<DataAssociation>& data_associations
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
                , const State& state
                // When given, the residuals are evaluated from its state data (LidarResidualCostFunction),
                // otherwise each queries the state itself (LidarNoCalCostFunction, without the state cache)
                , LidarResiduals* lidar_residuals
                );
        


        // Helper function to print the current state
        void printState();


        // Prepare the state blocks for the next optimisation
        void prepareNextState(const State& state);

        // The local map of the point-to-point features (see kLocalMapDuration): one entry per scan,
        // its points in the IMU frame (the calibration applied) of the frame at `local_map_t_` (the
        // t0 of the next optimisation: -1 when empty). Only touched by the optimisation thread
        struct LocalMapScan
        {
            int64_t t;
            std::vector<Pointd> pts;
            // The points in the fixed frame of the line voxel map, as inserted
            std::vector<Vec3> world;
        };
        std::deque<LocalMapScan> local_map_;
        // Per target of the last targetsWithLocalMap call: whether it is the previous scan's own copy in the local map
        // (left out of the previous scan's associations, see kPreviousScanToMapWeight)
        std::vector<char> target_is_previous_scan_;
        // Per target of the last targetsWithLocalMap call: whether it is a point of the local map
        std::vector<char> target_is_map_;
        // The line voxel map (see kLineVoxelSize): per point-to-point type, the voxels in a fixed frame; the pose of the
        // local map's frame (local_map_t_) in it
        struct LineVoxel
        {
            int n = 0;
            Vec3 sum = Vec3::Zero();
            Mat3 outer = Mat3::Zero();
            bool line = false;
            Vec3 dir = Vec3::Zero();
        };
        std::map<int, ankerl::unordered_dense::map<GridIndex, LineVoxel> > line_voxels_;
        Mat3 R_wm_ = Mat3::Identity();
        Vec3 p_wm_ = Vec3::Zero();
        GridIndex lineVoxelKey(const Vec3& w) const;
        // Adds (sign 1, filling scan.world) or removes (sign -1) a scan of the local map, listing the voxels changed
        void lineVoxelChange(LocalMapScan& scan, const int sign, std::vector<std::pair<int, GridIndex> >& changed);
        // The line test of the voxels within kLineNeighbourRadius of the changed ones
        void lineVoxelClassify(const std::vector<std::pair<int, GridIndex> >& changed);
        // The voxel of a point of the local map's frame (nullptr if none)
        const LineVoxel* lineVoxelAt(const int type, const Vec3& p_map) const;
        // In a weakly observable section (see kWeakObsEnter), as of the current window
        bool weak_observability_ = false;
        // The second smallest translation eigenvalue of the newest scan (share of its information, see kWeakEdgesMinSecondEig)
        double trans_eig1_ = 0.0;
        // The current window's solve has the gyroscope bias prior (see kWeakGyrBiasOutlierStd), after a first solve flagged it
        bool gyr_prior_active_ = false;
        // The gravity batch (see kGravityBatch): one node per IMU window, the pose and the velocity (world frame) at the
        // window's start and the IMU preintegrated over the window
        struct GravityNode
        {
            int64_t t0 = 0;
            int64_t t1 = 0;
            Mat4 pose = Mat4::Identity();
            Vec3 vel = Vec3::Zero();
            ugpm::PreintMeas preint;
        };
        std::deque<GravityNode> gravity_nodes_;
        // The batch's gravity (world frame), held in the IMU windows once gravity_batch_done_
        Vec3 gravity_world_ = Vec3::Zero();
        bool gravity_batch_done_ = false;
        int64_t gravity_batch_last_t_ = 0;
        // The current window's gravity held constant at gravity_world_
        bool gravity_fixed_ = false;
        // The node buffer updated with the current window, and the batch run when due
        void gravityBatchUpdate(const ugpm::ImuData& imu_data, const int64_t t0, const int64_t t1);
        // The batch over the nodes from first on: false if not usable
        bool gravityBatchSolve(const size_t first);
        // The window's gyroscope bias held at the filter mean (see kGyrBiasLockGyrMin)
        bool gyr_locked_ = false;
        // The mode of the current window (see kSaturationRun: degraded from params_.mode on IMU saturation)
        LidarOdometryMode window_mode_ = LidarOdometryMode::IMU;
        // The angular velocity at the next window's start (body frame there), the starting value of a NO_IMU window
        Vec3 next_ang_vel_ = Vec3::Zero();
        // Whether one of the samples has kSaturationRun strictly equal values of at least min_abs on an axis, the run
        // lasting more than min_duration (s, from its first sample to its last)
        static bool isSaturated(const std::vector<ugpm::ImuSample>& samples, const double min_abs, const double min_duration = 0.0);
        // Clipped gyroscope (see kClipGrid): the largest magnitude seen so far per axis, whether the current window has
        // clipped samples (and does not update the bias filters), and the final cost and number of residuals of the
        // last createProblemAssociateAndOptimise
        Vec3 gyr_max_abs_ = Vec3::Zero();
        bool clip_window_ = false;
        double last_solve_cost_ = 0.0;
        int last_solve_nb_res_ = 0;
        // Whether the sample is clipped: in a run of 2 or more strictly equal values at the largest magnitude seen
        bool isClipped(const std::vector<ugpm::ImuSample>& samples, const size_t i, const int axis) const;
        // The samples with the clipped ones moved away from zero by excess
        ugpm::ImuData addClipExcess(const ugpm::ImuData& imu_data, const double excess) const;
        // The grid search of kClipGrid: the window's IMU data with the excess of the best hypothesis, its state rebuilt
        void clipGridSearch(ugpm::ImuData& imu_data, State& state, const int64_t t0
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& features
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_features
                , const std::set<int>& types);
        // The weakest translation eigenvalue of the recent scans (time ns, value), over kWeakObsWindow
        std::deque<std::pair<int64_t, double> > recent_weakest_eig_;
        // The velocity prior std of the current window (<= 0: none)
        double velocityPriorStd() const { return (params_.use_advanced_features && weak_observability_) ? kWeakVelocityPriorStd : -1.0; }
        int64_t local_map_t_ = -1;
        // The point-to-point features of `features`, in the IMU frame at the first time of `state`
        std::vector<Pointd> undistortPointFeatures(const std::vector<Pointd>& features, const State& state) const;
        // The targets of the optimisation: the chunk's features but the point-to-point ones, and the
        // points of the local map, as lidar points at the first time of the state (where the state pose
        // is the identity), so that the residuals treat them as they do any other target. Seeds the
        // local map with the chunk if it is not expressed in the frame at t0
        std::shared_ptr<std::vector<Pointd> > targetsWithLocalMap(const std::shared_ptr<std::vector<Pointd> >& chunk, const State& state, const int64_t t0);
        // After the optimisation: adds the newest scan (`chunk`, scan at t1), expresses the map in the
        // frame at t1 (the next t0) and drops the scans older than kLocalMapDuration
        void updateLocalMap(const State& state, const std::vector<Pointd>& chunk, const int64_t t1);

        // Publish the odometry results and launch the point cloud correction/publishing thread
        void publishResults(const State& state, const std::vector<Pointd>& observability_pts = std::vector<Pointd>());



        // Correct the point cloud chunks and publish them
        void correctAndPublishPc(
            const std::vector<std::shared_ptr<std::vector<Pointd> > > pc_chunks,
            const std::vector<int64_t> pc_chunks_t,
            const State state,
            const std::vector<Vec3> state_blocks,
            const Vec7 state_calib,
            const bool dense = false,
            // Appended to the published scan as they are (the kObservabilityInfo points)
            const std::vector<Pointd> extra_pts = std::vector<Pointd>());



        // To check if useful        
        // Helper function to project points with R and t
        std::vector<std::shared_ptr<std::vector<Pointd> > > projectPoints(
            const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts,
            const Vec3& pos,
            const Vec3& rot);

        void prepareSubmap(const State state, const std::vector<std::shared_ptr<std::vector<Pointd> > > pcs, const std::vector<double> pcs_t, std::vector<Vec3> state_blocks, Vec7 state_calib);



};


