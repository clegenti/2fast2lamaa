#pragma once

#include "types.h"
#include <condition_variable>
#include <mutex>
#include <thread>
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

// Weight of the intensity feature residuals, relative to the other lidar residuals (use_intensity)
const double kIntensityResidualWeight = 1.0;
// Share of the intensity associations kept, the best ones by angular distance (the angle between the
// source feature and its target seen from the sensor at the source's time): it does not penalise the
// far features, which a metric distance would (the same angular error is more metres there), while
// they are the ones that constrain the rotation and, in a tunnel, the joints of the lining seen across
// its axis. At a half, about a quarter of the pairs kept are loose (more than 10 cm from the right
// target with good poses), which the robust loss takes; a quarter was worse on the ENWIDE Ouster.
// Only with kIntensityAdaptiveDetection
const double kIntensityAssociationKeep = 0.5;
// At most this many intensity features of a scan are association sources (a random subset): the
// adaptive detection keeps 1000 or more on the Livox, too many loose pairs for the point-to-point
// residuals. Only with kIntensityAdaptiveDetection
const size_t kIntensityMaxSources = 300;
// The intensity associations are made again as the state moves: the final optimisation of each window
// runs as this many solves (sharing its iterations), the intensity features projected with the current
// state and associated again before each, the planar and edge associations kept from the first. One
// line per solve on stdout ("INTENSITY_REASSOC ...") tells how much the associations change
const int kIntensityReassociationSteps = 5;
// Whether the intensity features are downsampled (feature_voxel_size, as the edges) before being
// association sources. They are always all targets and all published
const bool kIntensityDownsampleSources = false;

struct LidarOdometryParams
{
    bool dense_pc_output = false; // If true, also output dense point cloud
    double min_range = 1.0;
    double max_range = 150.0;
    double min_feature_dist = 0.05;
    double max_feature_dist = 0.5;
    double max_feature_range = 150.0;
    double feature_voxel_size = 0.3;
    double loss_function_scale = 0.25;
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

    // If true, the intensity features (see extractIntensityFeatures) are extracted, used by the
    // registration with a point-to-point residual to the closest intensity feature of the previous
    // chunk (weighted by kIntensityResidualWeight), and published with the other features with the
    // type kIntensityFeature
    bool use_intensity = false;

    // If true, every registration publishes the data associations it is about to solve for, and
    // reports how far apart the associated points are before and after the solve. Meant for working
    // out why a registration does not move: the cost can look busy while the pairs it is made of are
    // wrong. Off by default, as it projects the features one extra time and publishes two clouds and
    // a line per association at every scan.
    bool publish_associations = false;

    // If not empty, the weak geometry of every scan (see lice/scan_observability.h: the scan
    // undistorted with the initial guess of its state, divided into azimuth-elevation tiles, the
    // spread of the tile normals) is written to this CSV file
    std::string scan_observability_log_path = "";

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
    output.planar_only = params.planar_only;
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
        // The intensity noise of the sensor per direction, for the intensity features (use_intensity)
        IntensityNoiseMap intensity_noise_map_;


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

        State prev_state_;
        std::vector<Vec3> prev_state_blocks_;
        Vec7 prev_state_calib_;


        // For bias initialisation
        Vec3 acc_bias_sum_ = Vec3::Zero();
        Vec3 gyr_bias_sum_ = Vec3::Zero();
        int bias_count_ = 0;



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
        // the kObservabilityInfo points appended to the published scan for gp_map, and written to
        // params_.scan_observability_log_path when it is set
        std::vector<Pointd> computeScanObservability(const State& state, const int64_t t1);
        std::ofstream scan_observability_log_;


        // Sub function of optimise() that does the heavy lifting: data association and optimisation
        std::vector<DataAssociation> createProblemAssociateAndOptimise(
                const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
                , State& state
                , const std::set<int>& types
                , const int nb_iter=50
                , bool vel_only = false
                // When given: these associations (the non-intensity ones of a previous solve) are kept,
                // and only the intensity features are associated again
                , const std::vector<DataAssociation>* fixed_associations = nullptr
                // >= 0: the solve's index among the re-associations of the window, for the log
                , const int reassociation_step = -1
                );
        // The intensity associations of the previous solve of the window, for the log
        std::vector<DataAssociation> previous_intensity_associations_;


        // Helper function to project points using the continuous preintegrated state
        // With only_chunk >= 0, only that point cloud is projected and the others are left empty
        std::vector<std::shared_ptr<std::vector<Pointd> > > projectPoints(
            const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts,
            const State& state,
            const std::vector<Vec3>& state_blocks,
            const Vec7& state_calib,
            const int only_chunk = -1,
            // When given (with only_chunk), the position of the sensor for each point of that chunk
            std::vector<Vec3>* origins = nullptr) const;


        // `source_origins`, when given: the position of the sensor for each source (the last sparse
        // chunk), for the angular distance of the intensity associations (kIntensityAssociationKeep)
        std::vector<DataAssociation> getDataAssociations(
                const std::set<int>& types
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& pts
                , const std::vector<std::shared_ptr<std::vector<Pointd> > >& sparse_pts
                , const std::vector<Vec3>* source_origins = nullptr);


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

        // Update the current pose
        void updateCurrentPose(const int64_t t0, const int64_t t1);

        // Publish the odometry results and launch the point cloud correction/publishing thread
        void publishResults(const State& state, const std::vector<Pointd>& observability_pts = std::vector<Pointd>());

        // The intensity features of the newest chunk with an association in the last optimisation
        // (keyed by time and channel): the only ones published with the undistorted scan
        std::set<std::pair<int64_t, int> > associated_intensity_;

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


