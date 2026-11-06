#pragma once

#include "lice/types.h"
#include "lice/pointcloud_utils.h"

#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <functional>
#include <vector>


// Multiples of the median time between two consecutive points of a channel, used to detect the
// scanline discontinuities and the occlusions in the edge extraction
const double kFeatureTimeThrFactor = 1.5;
const double kFeatureTimeThrFarFactor = 100.0;
// The points closer than that (times the minimum range) are not considered as features
const double kFeatureMinRangeFactor = 1.1;
// Intensity features: two consecutive points of a channel are on the same surface (an intensity change
// between them is texture, not a depth discontinuity) if their ranges differ by at most this. Fixed,
// independent of feature_voxel_size
const double kIntensityRangeJump = 0.20; // m
// The spike detection of the intensity features (see extractSpikeIntensityFeatures). Per point j,
// d = |sqrt(I(j)) - median of sqrt(I) over the 2*kIntensitySpikeHalf+1 points around it|; a feature where d >
// kIntensitySpikeK times the median d of the kIntensitySpikeLocalHalf points on each side along the channel (scale
// free: the units of the intensity cancel out, and the square root evens out the noise of dim and bright surfaces;
// the threshold follows the local noise, lower on a clean wall than on a cluttered floor). A window is refused if a
// consecutive link in it has a range jump larger than kIntensityRangeJump, or if it spans more than
// kIntensitySpikeSpreadFactor times its number of intervals times the median time step (not contiguous)
const int kIntensitySpikeHalf = 25;
const double kIntensitySpikeK = 6.0;
const double kIntensitySpikeSpreadFactor = 1.15;
// (0: the median d of the whole channel)
const int kIntensitySpikeLocalHalf = 100;
// The candidates spread in space: at most kIntensityBinMaxFeatures per kIntensityBinDeg x kIntensityBinDeg direction
// bin of the sensor frame (the best scores). A single strong structure (a dark pipe along a tunnel) cannot take all
// the features, and the Livox's channels, which each sweep the whole field of view, are treated like the others
const double kIntensityBinDeg = 2.0;
const int kIntensityBinMaxFeatures = 2;

// Non-repetitive (rosette) scan patterns, as the Livox's. No intensity feature within kRosetteCentreDeg
// of the centre of the pattern (the sensor's x axis) on a non-spinning sensor (a single channel or none,
// or channels that each sweep most of the field of view in elevation, see isNonSpinning): the range and
// intensity noise is several times higher there. And none where the scan path turns, at the outer lobes
// of the pattern: where the scan direction (azimuth and elevation steps between consecutive points of the
// channel) kRosetteTurnHalfWindow points before and after a point differ by more than kRosetteTurnDeg.
// The turn test never fires on a spinning lidar's rings (a constant scan direction)
const double kRosetteCentreDeg = 5.0;
const double kRosetteTurnDeg = 20.0;
const int kRosetteTurnHalfWindow = 5;

// Small geometric edges (see extractSmallEdgeFeatures): for each point of a channel, the largest symmetric window of
// 2*kSmallEdgeMinHalf..2*kSmallEdgeChordMaxHalf points whose chord stays at most kSmallEdgeChord long (an edge needs
// one of at least 2*kSmallEdgeChordMinHalf+1 points: fewer, the points are too sparse for the chord, at the end of
// the detectable range: the noise of runway_d's outer rings); the distance of the point to that chord, its side
// (toward or away from the lidar) the feature's type. A feature when it is the largest within +-kSmallEdgeMinHalf
// points and at least max(kSmallEdgeFloor, kSmallEdgeK times its median over the +-kSmallEdgeNoiseHalf points around
// it on the channel), the local range noise
const double kSmallEdgeFloor = 0.06;
const double kSmallEdgeK = 4.0;
const double kSmallEdgeChord = 0.5;
const int kSmallEdgeMinHalf = 5;
const int kSmallEdgeChordMinHalf = 7;
const int kSmallEdgeChordMaxHalf = 10;
const int kSmallEdgeNoiseHalf = 50;
// true: no small edges on a non-spinning (rosette) sensor, where a channel's curved path across the field of view
// passes for edges (isNonSpinning)
const bool kSmallEdgeSpinningOnly = true;

// Threads of the per-channel extraction (OpenMP), same result for any number. 2 roughly halves the latency
// of the channel loop for little extra CPU (the thread wake-ups and the merge of the per-channel buffers)
const int kFeatureExtractionThreads = 2;


// Parameters of the lidar feature extraction. Subset of LidarOdometryParams with the same meaning
// and the same ROS parameter names, kept in a separate structure so that the nodes that do not run
// the lidar odometry can share the extraction.
struct FeatureExtractionParams
{
    double min_range = 1.0;
    double max_feature_range = 150.0;
    double feature_voxel_size = 0.3;
    double intensity_threshold = -1.0; // If > 0, only keep the points with an intensity above it
    bool planar_only = false;          // If true, do not extract the edge features
    // With the edges extracted: true leaves the planar features as with planar_only (the edge points and the points
    // the edge test refuses stay planar candidates)
    bool edges_keep_planar = false;
    bool unsorted_pc = false;          // If true, the incoming point cloud is not sorted by time
    bool is_2d = false;                // If true, the whole cloud is treated as a single channel
};


// Whether the channels come from a non-spinning (rosette) sensor: a single channel or none, or channels
// whose elevation span is, for the median one, at least half the cloud's (a spinning lidar's channels
// each stay at one elevation, the Livox's each sweep the whole field of view)
inline bool isNonSpinning(const std::vector<std::vector<Pointd> >& channels)
{
    if(channels.size() <= 1)
    {
        return true;
    }
    std::vector<double> spans;
    double el_min = std::numeric_limits<double>::infinity(), el_max = -std::numeric_limits<double>::infinity();
    for(const auto& channel : channels)
    {
        if(channel.empty())
        {
            continue;
        }
        double c_min = std::numeric_limits<double>::infinity(), c_max = -std::numeric_limits<double>::infinity();
        for(const auto& p : channel)
        {
            const double el = std::atan2(p.z, std::sqrt(p.x*p.x + p.y*p.y));
            c_min = std::min(c_min, el);
            c_max = std::max(c_max, el);
        }
        spans.push_back(c_max - c_min);
        el_min = std::min(el_min, c_min);
        el_max = std::max(el_max, c_max);
    }
    if(spans.size() <= 1)
    {
        return true;
    }
    std::nth_element(spans.begin(), spans.begin() + spans.size()/2, spans.end());
    return spans[spans.size()/2] >= 0.5*(el_max - el_min);
}


// Per point of a channel (sorted by time), whether an intensity feature there is refused for a rosette
// scan pattern (see kRosetteCentreDeg): near the centre of the pattern when `non_spinning`, and where
// the scan path turns
inline std::vector<char> rosetteRejected(const std::vector<Pointd>& channel, const bool non_spinning)
{
    const size_t n = channel.size();
    std::vector<char> rejected(n, 0);
    if(non_spinning)
    {
        const double cos_centre = std::cos(kRosetteCentreDeg*M_PI/180.0);
        for(size_t j = 0; j < n; ++j)
        {
            const double r = std::sqrt(channel[j].x*channel[j].x + channel[j].y*channel[j].y + channel[j].z*channel[j].z);
            rejected[j] = (r > 0.0) && (channel[j].x > cos_centre*r);
        }
    }
    const size_t h = (size_t)kRosetteTurnHalfWindow;
    if(n < 2*h + 1)
    {
        return rejected;
    }
    // Scan direction of the step j -> j+1: (azimuth step times cos(elevation), elevation step)
    std::vector<double> az(n), el(n);
    for(size_t j = 0; j < n; ++j)
    {
        az[j] = std::atan2(channel[j].y, channel[j].x);
        el[j] = std::atan2(channel[j].z, std::sqrt(channel[j].x*channel[j].x + channel[j].y*channel[j].y));
    }
    std::vector<double> su(n - 1), sv(n - 1);
    for(size_t j = 0; j + 1 < n; ++j)
    {
        double d_az = az[j+1] - az[j];
        d_az -= 2.0*M_PI*std::round(d_az/(2.0*M_PI));
        su[j] = d_az*std::cos(el[j+1]);
        sv[j] = el[j+1] - el[j];
    }
    const double cos_turn = std::cos(kRosetteTurnDeg*M_PI/180.0);
    for(size_t j = h; j + h < n; ++j)
    {
        const size_t a = j - h, b = j + h - 1;
        const double na = std::sqrt(su[a]*su[a] + sv[a]*sv[a]), nb = std::sqrt(su[b]*su[b] + sv[b]*sv[b]);
        if((na <= 0.0) || (nb <= 0.0))
        {
            continue;
        }
        if((su[a]*su[b] + sv[a]*sv[b]) < cos_turn*na*nb)
        {
            rejected[j] = 1;
        }
    }
    return rejected;
}


// rosetteRejected(channel, non_spinning)[j], computed for the point j alone (the same tests), for the
// detections that only need it at their few features
inline bool rosetteRejectedAt(const std::vector<Pointd>& channel, const bool non_spinning, const size_t j)
{
    const size_t n = channel.size();
    if(non_spinning)
    {
        const double cos_centre = std::cos(kRosetteCentreDeg*M_PI/180.0);
        const double r = std::sqrt(channel[j].x*channel[j].x + channel[j].y*channel[j].y + channel[j].z*channel[j].z);
        if((r > 0.0) && (channel[j].x > cos_centre*r))
        {
            return true;
        }
    }
    const size_t h = (size_t)kRosetteTurnHalfWindow;
    if((n < 2*h + 1) || (j < h) || (j + h >= n))
    {
        return false;
    }
    // Scan direction of the step k -> k+1 (as in rosetteRejected)
    auto az = [&](const size_t k) { return std::atan2(channel[k].y, channel[k].x); };
    auto el = [&](const size_t k) { return std::atan2(channel[k].z, std::sqrt(channel[k].x*channel[k].x + channel[k].y*channel[k].y)); };
    auto step = [&](const size_t k, double& su, double& sv)
    {
        const double el_k = el(k), el_k1 = el(k+1);
        double d_az = az(k+1) - az(k);
        d_az -= 2.0*M_PI*std::round(d_az/(2.0*M_PI));
        su = d_az*std::cos(el_k1);
        sv = el_k1 - el_k;
    };
    double su_a, sv_a, su_b, sv_b;
    step(j - h, su_a, sv_a);
    step(j + h - 1, su_b, sv_b);
    const double cos_turn = std::cos(kRosetteTurnDeg*M_PI/180.0);
    const double na = std::sqrt(su_a*su_a + sv_a*sv_a), nb = std::sqrt(su_b*su_b + sv_b*sv_b);
    if((na <= 0.0) || (nb <= 0.0))
    {
        return false;
    }
    return (su_a*su_b + sv_a*sv_b) < cos_turn*na*nb;
}


// The scores (jump of intensity) and the failures of the intensity threshold or of the rosette rejection
// of the candidates pushed in the output, when the best ones are selected before these tests
struct IntensityScores
{
    std::vector<double> score;
    std::vector<char> fail;
};

inline void pushIntensityFeature(const Pointd& p, const double score, const bool rejected
        , const FeatureExtractionParams& params, std::vector<Pointd>& output, IntensityScores* sc)
{
    const bool fail = rejected || (params.intensity_threshold > 0.0 && p.i < params.intensity_threshold);
    if(sc == nullptr)
    {
        if(fail)
        {
            return;
        }
    }
    else
    {
        sc->score.push_back(score);
        sc->fail.push_back(fail);
    }
    output.push_back(p);
    output.back().type = kIntensityFeature;
}

// Replaces the value `out` of the sorted vector `sorted` by `in`, keeping it sorted
inline void slideSortedWindow(std::vector<double>& sorted, const double out, const double in)
{
    size_t k = std::lower_bound(sorted.begin(), sorted.end(), out) - sorted.begin();
    if(in > out)
    {
        for(; (k + 1 < sorted.size()) && (sorted[k + 1] < in); ++k)
        {
            sorted[k] = sorted[k + 1];
        }
    }
    else
    {
        for(; (k > 0) && (sorted[k - 1] > in); --k)
        {
            sorted[k] = sorted[k - 1];
        }
    }
    sorted[k] = in;
}


// Intensity features of one channel (sorted by time, `ranges` its point ranges) with the spike detection
// (see kIntensitySpikeHalf), appended to `output` with their score d/median(d) in `sc`. `rejected` (may be
// empty): whether a point fails after the selection (rosette)
inline void extractSpikeIntensityFeatures(
        const std::vector<Pointd>& channel
        , const std::vector<double>& ranges
        , const FeatureExtractionParams& params
        , const int64_t median_dt
        , const double min_range
        , std::vector<Pointd>& output
        , const std::function<bool(size_t)>& rejected = nullptr
        , IntensityScores* sc = nullptr)
{
    const size_t n = channel.size();
    const size_t h = (size_t)kIntensitySpikeHalf;
    const size_t w = 2*h + 1;
    if(n < w)
    {
        return;
    }
    std::vector<double> v(n);
    for(size_t j = 0; j < n; ++j)
    {
        v[j] = std::sqrt(std::max(0.0, (double)channel[j].i));
    }
    // Prefix count of the range jumps between consecutive points
    std::vector<int> jumps(n, 0);
    for(size_t j = 1; j < n; ++j)
    {
        jumps[j] = jumps[j-1] + ((std::abs(ranges[j] - ranges[j-1]) > kIntensityRangeJump) ? 1 : 0);
    }
    const double max_spread = kIntensitySpikeSpreadFactor*(double)median_dt*(double)(w - 1);
    std::vector<double> d(n, -1.0);
    // The w values around j, sorted and slid along the channel (its middle element is the median)
    std::vector<double> window(v.begin(), v.begin() + w);
    std::sort(window.begin(), window.end());
    std::vector<double> valid;
    valid.reserve(n);
    for(size_t j = h; j + h < n; ++j)
    {
        if(j > h)
        {
            slideSortedWindow(window, v[j - h - 1], v[j + h]);
        }
        if((ranges[j] < min_range) || (ranges[j] > params.max_feature_range))
        {
            continue;
        }
        if(jumps[j + h] - jumps[j - h] > 0)
        {
            continue; // A range jump in the window
        }
        if((double)(channel[j + h].nanos() - channel[j - h].nanos()) > max_spread)
        {
            continue; // Not contiguous points
        }
        d[j] = std::abs(v[j] - window[h]);
        valid.push_back(d[j]);
    }
    if(valid.size() < 10)
    {
        return;
    }
    std::nth_element(valid.begin(), valid.begin() + valid.size()/2, valid.end());
    const double med = valid[valid.size()/2];
    if(med <= 0.0)
    {
        return;
    }
    // The reference deviation of each point: the median d of the kIntensitySpikeLocalHalf points on each side
    // (kIntensitySpikeLocalHalf > 0) or of the whole channel. The local median is only computed for the points whose
    // d could pass with a local deviation down to a quarter of the channel's (the others are far below any)
    const int L = kIntensitySpikeLocalHalf;
    std::vector<double> local;
    // For the local tests: K*d (K*d < d[j] for every point without a d, as d = -1), and the prefix counts of
    // the points with a d and of those with d == 0
    std::vector<double> kd(n);
    std::vector<int> valid_cum(n + 1, 0), zero_cum(n + 1, 0);
    if(L > 0)
    {
        for(size_t q = 0; q < n; ++q)
        {
            kd[q] = kIntensitySpikeK*d[q];
            valid_cum[q + 1] = valid_cum[q] + (d[q] >= 0.0);
            zero_cum[q + 1] = zero_cum[q] + (d[q] == 0.0);
        }
    }
    for(size_t j = h; j + h < n; ++j)
    {
        if(d[j] < 0.0)
        {
            continue;
        }
        double ref = med;
        if(L > 0)
        {
            if(d[j] <= kIntensitySpikeK*0.25*med)
            {
                continue; // Cannot pass even with a local deviation of a quarter of the channel's
            }
            // The test against the local median m (the element size/2 of the sorted local d) without sorting:
            // K*m < d[j] iff at least size/2 + 1 local values x have K*x < d[j] (K*x is non-decreasing in x), and
            // m == 0 iff at least size/2 + 1 of them are 0. The median itself is only computed for the points
            // that pass, for their score
            const size_t lo = (j > (size_t)L) ? j - L : 0, hi = std::min(n, j + L + 1);
            const size_t count = valid_cum[hi] - valid_cum[lo];
            const size_t zeros = zero_cum[hi] - zero_cum[lo];
            size_t below_all = 0;
            for(size_t q = lo; q < hi; ++q)
            {
                below_all += (kd[q] < d[j]);
            }
            const size_t below = below_all - ((hi - lo) - count);
            if((count >= 10) && (zeros < count/2 + 1))
            {
                if(below < count/2 + 1)
                {
                    continue;
                }
                local.clear();
                for(size_t q = lo; q < hi; ++q)
                {
                    if(d[q] >= 0.0)
                    {
                        local.push_back(d[q]);
                    }
                }
                std::nth_element(local.begin(), local.begin() + local.size()/2, local.end());
                ref = local[local.size()/2];
            }
        }
        if(d[j] <= kIntensitySpikeK*ref)
        {
            continue;
        }
        pushIntensityFeature(channel[j], d[j]/ref, rejected && rejected(j), params, output, sc);
    }
}


// The small geometric edges of a channel (sorted by time), appended to `output` with the type kSmallEdgeToward
// (the point stands out of the chord of its window toward the lidar, a protruding edge) or kSmallEdgeAway
// (away from the lidar, a recess). See kSmallEdgeFloor. The distance is the full distance to
// the chord (no surface normal at this stage). `rejected`, if not null: the points refused for a rosette
// scan pattern (see rosetteRejected)
inline void extractSmallEdgeFeatures(
        const std::vector<Pointd>& channel
        , const FeatureExtractionParams& params
        , const int64_t time_thr
        , const double min_range
        , std::vector<Pointd>& output
        , const std::vector<char>* rejected = nullptr)
{
    const int n = (int)channel.size();
    const int min_half = kSmallEdgeMinHalf;
    if(n < 2*min_half + 1)
    {
        return;
    }
    std::vector<Vec3> P(n);
    for(int j = 0; j < n; ++j)
    {
        P[j] = channel[j].vec3();
    }
    // A time gap between two points (of more than twice the threshold of the other features) separates
    // two parts of the channel: no window spans one
    std::vector<int> gaps(n, 0);
    for(int j = 1; j < n; ++j)
    {
        gaps[j] = gaps[j-1] + ((channel[j].nanos() - channel[j-1].nanos() > 2*time_thr) ? 1 : 0);
    }
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> dist(n, nan);
    std::vector<char> sign(n, 0);
    // The distance of the point j to the chord of its window of half size h, and its side
    const auto measure = [&](const int j, const int h)
    {
        const Vec3 chord = P[j + h] - P[j - h];
        const Vec3 u = chord / std::max(chord.norm(), 1e-9);
        const Vec3 v = P[j] - P[j - h];
        const Vec3 perp = v - v.dot(u)*u;
        dist[j] = perp.norm();
        sign[j] = (perp.dot(P[j]) < 0.0) ? 1 : -1;
    };
    for(int j = min_half; j < n - min_half; ++j)
    {
        // The largest window whose chord stays within kSmallEdgeChord (none: skipped)
        const int max_h = std::min(kSmallEdgeChordMaxHalf, std::min(j, n - 1 - j));
        int best = -1;
        for(int h = min_half; h <= max_h; ++h)
        {
            if((gaps[j + h] != gaps[j - h]) || ((P[j + h] - P[j - h]).norm() > kSmallEdgeChord))
            {
                break;
            }
            best = h;
        }
        if(best >= kSmallEdgeChordMinHalf)
        {
            measure(j, best);
        }
    }

    std::vector<double> window;
    window.reserve(2*kSmallEdgeNoiseHalf + 1);
    for(int j = min_half; j < n - min_half; ++j)
    {
        if(!(dist[j] >= kSmallEdgeFloor))
        {
            continue;
        }
        if(params.is_2d || ((rejected != nullptr) && (*rejected)[j]))
        {
            continue;
        }
        const double range = P[j].norm();
        if((range < min_range) || (range > params.max_feature_range))
        {
            continue;
        }
        // The largest within +-min_half points (a tie keeps both)
        bool largest = true;
        for(int m = std::max(0, j - min_half); (m <= std::min(n - 1, j + min_half)) && largest; ++m)
        {
            largest = !(dist[m] > dist[j]);
        }
        if(!largest)
        {
            continue;
        }
        window.clear();
        for(int m = std::max(0, j - kSmallEdgeNoiseHalf); m <= std::min(n - 1, j + kSmallEdgeNoiseHalf); ++m)
        {
            if(std::isfinite(dist[m]))
            {
                window.push_back(dist[m]);
            }
        }
        std::nth_element(window.begin(), window.begin() + window.size()/2, window.end());
        double median = window[window.size()/2];
        if(window.size() % 2 == 0)
        {
            median = 0.5*(median + *std::max_element(window.begin(), window.begin() + window.size()/2));
        }
        if(dist[j] < std::max(kSmallEdgeFloor, kSmallEdgeK*median))
        {
            continue;
        }
        output.push_back(channel[j]);
        output.back().type = (sign[j] > 0) ? kSmallEdgeToward : kSmallEdgeAway;
    }
}


// Extract the lidar features of a raw point cloud, in the lidar frame (the edge detection relies on
// the per-channel scanline ordering and on the ranges as measured by the sensor).
// `pc` is sorted in place by timestamp if `params.unsorted_pc` is set.
// `median_dt` caches the median time between two consecutive points of a channel: it must be
// initialised to -1 by the caller and kept across the calls (it is only estimated once).
// `features` is filled with the edge (type 2) and the downsampled planar (type 1) features.
// `sparse_features`, if not null, is filled with a coarser subset (used as ICP source/target).
// `intensity_features`, if not null, is filled with the intensity features (type kIntensityFeature,
// see FeatureExtractionParams). They are kept apart from `features`, which the registration uses.
// `small_edge_features`, if not null, is filled with the small geometric edges (types kSmallEdgeToward and
// kSmallEdgeAway, see extractSmallEdgeFeatures), kept apart as well.
// Returns false if nothing could be extracted (empty cloud, or unusable point timestamps).
inline bool extractLidarFeatures(
        std::vector<Pointd>& pc
        , const FeatureExtractionParams& params
        , int64_t& median_dt
        , std::vector<Pointd>& features
        , std::vector<Pointd>* sparse_features = nullptr
        , std::vector<Pointd>* intensity_features = nullptr
        , std::vector<Pointd>* small_edge_features = nullptr)
{
    features.clear();
    if(small_edge_features != nullptr)
    {
        small_edge_features->clear();
    }
    if(intensity_features != nullptr)
    {
        intensity_features->clear();
    }
    if(pc.size() == 0)
    {
        return false;
    }


    // Sort the points by time
    if(params.unsorted_pc)
    {
        std::sort(pc.begin(), pc.end(), [](const Pointd& a, const Pointd& b) { return a.t < b.t; });
    }

    double threshold = params.feature_voxel_size;


    // Split the point cloud into channels and remove points too close
    std::vector<std::vector<Pointd> > channels;
    if(params.is_2d)
    {
        channels.push_back(pc);
    }
    else
    {
        bool has_channel = pc.at(0).channel != kNoChannel;
        if(!has_channel)
        {
            throw std::runtime_error("extractLidarFeatures: Point cloud does not have a channel. Current implementation requires point clouds to be split by channel.");
        }
        else
        {
            channels = splitChannels(pc, params.min_range, params.max_feature_range);
        }
    }


    // Get the median time between points in each channel
    if(median_dt < 0.0)
    {
        // Get the median Dt for all channels
        std::vector<int64_t> dt;
        for(size_t i = 0; i < channels.size(); ++i)
        {
            if(channels[i].size() < 3)
            {
                continue;
            }
            dt.push_back(getMedianDt(channels[i]));
        }
        if(dt.empty())
        {
            return false;
        }
        std::sort(dt.begin(), dt.end());
        median_dt = dt[dt.size()/2];
        if(median_dt <= 0.0)
        {
            dt.clear();
            for(size_t i = 0; i < channels.size(); ++i)
            {
                if(channels[i].size() < 3)
                {
                    continue;
                }
                dt.push_back(getMeanDt(channels[i]));
            }
            if(dt.empty())
            {
                return false;
            }
            std::sort(dt.begin(), dt.end());
            median_dt = dt[dt.size()/2];

        }
        if(median_dt <= 0.0)
        {
            std::cout << "ERROR !!!!!!!!!!!!!!!!!!!!! extractLidarFeatures: Median dt is zero or negative, cannot compute features." << std::endl;
            return false;
        }
    }


    // Reserve for the worst case (every point kept): only the pages actually written get touched.
    // A point is at most one of an edge or a downsampling candidate, so the edges plus the
    // downsampled points appended at the end fit in features too
    size_t nb_channel_pts = 0;
    for(const auto& channel : channels)
    {
        nb_channel_pts += channel.size();
    }
    features.reserve(nb_channel_pts);
    int64_t time_thr = (int64_t)(median_dt * kFeatureTimeThrFactor);
    int64_t time_thr_far = (int64_t)(median_dt * kFeatureTimeThrFarFactor);
    double min_range = kFeatureMinRangeFactor * params.min_range;

    const bool non_spinning = ((intensity_features != nullptr) || (small_edge_features != nullptr)) && (!params.is_2d) && isNonSpinning(channels);
    const bool small_edges = (small_edge_features != nullptr) && (!params.is_2d) && !(kSmallEdgeSpinningOnly && isNonSpinning(channels));

    // For each channel, extract the edge features. The channels are independent: each one writes to its own
    // buffers, concatenated in the channel order after the loop, and draws from its own generator, seeded
    // from a single draw of pointSelectionRng() per scan, so that the result does not depend on the number
    // of threads nor on their scheduling
    struct ChannelFeatures
    {
        std::vector<Pointd> edges;
        std::vector<Pointd> downsample;
        std::vector<Pointd> intensity;
        IntensityScores isc;
        std::vector<Pointd> small_edges;
    };
    std::vector<ChannelFeatures> per_channel(channels.size());
    const uint64_t scan_seed = pointSelectionRng()();
    #pragma omp parallel for schedule(dynamic) num_threads(kFeatureExtractionThreads)
    for(size_t i = 0; i < channels.size(); ++i)
    {
        if(channels[i].size() < 3)
        {
            continue; // Not enough points to extract features
        }
        std::mt19937_64 rng(scan_seed + i);
        std::vector<Pointd>& features = per_channel[i].edges;
        std::vector<Pointd>& downsample = per_channel[i].downsample;

        std::vector<double> ranges(channels[i].size());
        for(size_t j = 0; j < channels[i].size(); ++j)
        {
            ranges[j] = std::sqrt(channels[i][j].x * channels[i][j].x +
                                  channels[i][j].y * channels[i][j].y +
                                  channels[i][j].z * channels[i][j].z);
        }

        if((intensity_features != nullptr) && (!params.is_2d))
        {
            // The spike detection only needs the rosette rejection at its features
            const std::vector<Pointd>& channel = channels[i];
            const std::function<bool(size_t)> rosette = [&channel, non_spinning](const size_t j) { return rosetteRejectedAt(channel, non_spinning, j); };
            extractSpikeIntensityFeatures(channel, ranges, params, median_dt, min_range, per_channel[i].intensity, rosette, &per_channel[i].isc);
        }

        if(small_edges)
        {
            const std::vector<char> rejected = rosetteRejected(channels[i], non_spinning);
            extractSmallEdgeFeatures(channels[i], params, time_thr, min_range, per_channel[i].small_edges, &rejected);
        }

        // Loop through the points in the channel
        Pointd last_point = channels[i].front();
        downsample.push_back(last_point);
        downsample.back().type = 1; // Set the type to 1 (planar)
        for(size_t j = 1; j < channels[i].size() - 1; ++j)
        {
            if(ranges[j] < min_range || ranges[j] > params.max_feature_range)
            {
                continue; // Skip points that are too close
            }


            if((!params.planar_only) && (!params.is_2d))
            {
                int64_t dt_1 = channels[i][j].nanos() - channels[i][j-1].nanos();
                int64_t dt_2 = channels[i][j+1].nanos() - channels[i][j].nanos();
                const bool no_edge_test = (dt_1 > time_thr && dt_2 > time_thr);
                if(no_edge_test && !params.edges_keep_planar)
                {
                    continue;
                }
                double delta_1 = ranges[j] - ranges[j-1];
                double delta_2 = ranges[j] - ranges[j+1];
                double min_delta = std::min(std::abs(delta_1), std::abs(delta_2));
                const bool jump = (min_delta > threshold);
                if(jump && !params.edges_keep_planar)
                {
                    continue;
                }
                double local_thr = std::max(5*min_delta, threshold);

                if(no_edge_test || jump)
                {
                    // (edges_keep_planar) no edge here, the point stays a planar candidate
                }
                else if( (dt_1 < time_thr)
                        && (std::abs(delta_1) < threshold)
                        && ((dt_2 > time_thr_far) || (delta_2 < -local_thr)) )
                {
                    if(params.intensity_threshold > 0.0 && channels[i][j].i < params.intensity_threshold)
                    {
                        continue; // Skip points that do not meet the intensity threshold
                    }
                    features.push_back(channels[i][j]);
                    features.back().type = 2; // Set the type to 2 (edge)
                    if(!params.edges_keep_planar)
                    {
                        continue;
                    }
                }
                else if( (dt_2 < time_thr)
                        && (std::abs(delta_2) < threshold)
                        && ((dt_1 > time_thr_far) || (delta_1 < -local_thr)) )
                {
                    if(params.intensity_threshold > 0.0 && channels[i][j].i < params.intensity_threshold)
                    {
                        continue; // Skip points that do not meet the intensity threshold
                    }
                    features.push_back(channels[i][j]);
                    features.back().type = 2; // Set the type to 2 (edge)
                    if(!params.edges_keep_planar)
                    {
                        continue;
                    }
                }
            }

            // Check the distance with the last point
            double distance = std::sqrt(
                (channels[i][j].x - last_point.x) * (channels[i][j].x - last_point.x) +
                (channels[i][j].y - last_point.y) * (channels[i][j].y - last_point.y) +
                (channels[i][j].z - last_point.z) * (channels[i][j].z - last_point.z));
            double rand_val = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if(distance > params.feature_voxel_size*(0.5 + rand_val))
            {
                if(params.intensity_threshold > 0.0 && channels[i][j].i < params.intensity_threshold)
                {
                    continue; // Skip points that do not meet the intensity threshold
                }
                last_point = channels[i][j];
                downsample.push_back(channels[i][j]);
                downsample.back().type = params.is_2d ? 2 : 1; // Set the type to 1 (planar) or 2 (edge) depending on is_2d
            }
        }
    }

    // The intensity candidates of the whole scan: their scores and failures, in the order of intensity_features
    // (selected over the whole scan below, see kIntensityBinMaxFeatures)
    std::vector<double> scan_scores;
    std::vector<char> scan_fail;
    std::vector<Pointd> downsample;
    downsample.reserve(nb_channel_pts);
    for(ChannelFeatures& c : per_channel)
    {
        features.insert(features.end(), c.edges.begin(), c.edges.end());
        downsample.insert(downsample.end(), c.downsample.begin(), c.downsample.end());
        if(intensity_features != nullptr)
        {
            intensity_features->insert(intensity_features->end(), c.intensity.begin(), c.intensity.end());
            scan_scores.insert(scan_scores.end(), c.isc.score.begin(), c.isc.score.end());
            scan_fail.insert(scan_fail.end(), c.isc.fail.begin(), c.isc.fail.end());
        }
        if(small_edge_features != nullptr)
        {
            small_edge_features->insert(small_edge_features->end(), c.small_edges.begin(), c.small_edges.end());
        }
    }

    // The intensity candidates of the scan: at most kIntensityBinMaxFeatures per direction bin, then the intensity
    // threshold and the rosette rejection
    if((intensity_features != nullptr) && !intensity_features->empty())
    {
        const size_t cnt = intensity_features->size();
        std::vector<int64_t> cell(cnt);
        const double inv_bin = 180.0/(M_PI*kIntensityBinDeg);
        for(size_t k = 0; k < cnt; ++k)
        {
            const Pointd& p = (*intensity_features)[k];
            const int64_t a = (int64_t)std::floor((std::atan2(p.y, p.x) + M_PI)*inv_bin);
            const int64_t e = (int64_t)std::floor((std::atan2(p.z, std::sqrt(p.x*p.x + p.y*p.y)) + M_PI/2.0)*inv_bin);
            cell[k] = a*100000 + e;
        }
        std::vector<size_t> order(cnt);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b){
            return (cell[a] != cell[b]) ? (cell[a] < cell[b]) : (scan_scores[a] > scan_scores[b]); });
        std::vector<size_t> sel;
        int in_cell = 0;
        for(size_t n = 0; n < cnt; ++n)
        {
            in_cell = ((n > 0) && (cell[order[n]] == cell[order[n-1]])) ? in_cell + 1 : 0;
            if(in_cell < kIntensityBinMaxFeatures)
            {
                sel.push_back(order[n]);
            }
        }
        std::sort(sel.begin(), sel.end());
        std::vector<Pointd> kept;
        kept.reserve(sel.size());
        for(const size_t k : sel)
        {
            if(!scan_fail[k])
            {
                kept.push_back((*intensity_features)[k]);
            }
        }
        intensity_features->swap(kept);
    }

    downsample = downsamplePointCloudSubset(downsample, params.feature_voxel_size);

    if(sparse_features != nullptr)
    {
        *sparse_features = downsamplePointCloudSubset(downsample, 2*params.feature_voxel_size);
        // Concatenate the edge features to the sparse features
        if((!params.planar_only) && (!params.is_2d))
        {
            std::vector<Pointd> edge_sparse_features = downsamplePointCloudSubset(features, params.feature_voxel_size);
            sparse_features->insert(sparse_features->end(), edge_sparse_features.begin(), edge_sparse_features.end());
        }
    }

    // Concatenate the downsampled features and the edge features
    features.insert(features.end(), downsample.begin(), downsample.end());

    return true;
}
