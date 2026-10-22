#pragma once

#include "lice/types.h"
#include "lice/pointcloud_utils.h"
#include "lice/scan_observability.h"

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
// Intensity features: the jump across a point (the difference between the intensities of its two
// neighbours) has to be at least this times the sum of the two. A contrast, independent of the
// intensity scale of the sensor
const double kIntensityFeatureContrast = 0.3;
// true: the window detection (see extractWindowIntensityFeatures) instead of the pair jump
// (extractIntensityFeatures). Ignored with the smoothed or adaptive detections
const bool kIntensityWindowDetection = false;
// true: the spike detection (see extractSpikeIntensityFeatures), instead of the window and pair detections.
// Per point j, d = |sqrt(I(j)) - median of sqrt(I) over the 2*kIntensitySpikeHalf+1 points around it|; a
// feature where d > kIntensitySpikeK times the channel's median d (scale free: the units of the intensity
// cancel out, and the square root evens out the noise of dim and bright surfaces). A window is refused if a
// consecutive link in it has a range jump larger than feature_voxel_size, or if it spans more than
// kIntensitySpikeSpreadFactor times its number of intervals times the median time step (not contiguous).
// The points seen at a grazing angle (kIntensityMaxIncidenceDeg, from the normals of the scan's sub-tiles)
// are refused before the cap of kIntensityMaxFeatures, so that their slots go to the others
const bool kIntensitySpikeDetection = true;
const int kIntensitySpikeHalf = 25;
const double kIntensitySpikeK = 6.0;
const double kIntensitySpikeSpreadFactor = 1.15;
// Only pulses, not steps: the point must stand beyond the median of the kIntensitySpikeHalf points on its left
// AND of those on its right, on the same side (darker than both, or brighter than both); its deviation is the
// smaller of the two. A step (the border between a dim and a bright area: the near-range response of the sensor
// on a wall) lies between its two sides and is refused. The noise reference (the threshold) stays the deviation
// from the median of the whole window.
// Off: with the gp_map registration it was worse on ENWIDE runway_s (the painted lines' edges are steps) and no
// better elsewhere
const bool kIntensitySpikePulse = false;
// The deviation d of a point compared with the median d of the kIntensitySpikeLocalHalf points on each side
// along the channel (the ones with a valid window), rather than of the whole channel (0): the threshold follows
// the local noise, lower on a clean wall than on a cluttered floor
const int kIntensitySpikeLocalHalf = 100;
// The kIntensityMaxFeatures budget of the spike detection spread in space rather than split between the
// channels: at most kIntensityBinMaxFeatures candidates per kIntensityBinDeg x kIntensityBinDeg direction
// bin of the sensor frame (the best scores), then the kIntensityMaxFeatures best of the scan. A single
// strong structure (a dark pipe along a tunnel) cannot take the whole budget, and the Livox's channels,
// which each sweep the whole field of view, are treated like the others
const bool kIntensityBinBudget = true;
// The spike detection refuses the points below this elevation (deg, sensor frame) before the cap, as the
// grazing ones (the floor around the operator of a handheld sensor); -90: none
const double kIntensityMinElevationDeg = -90.0;
const double kIntensityBinDeg = 2.0;
const int kIntensityBinMaxFeatures = 2;
// After the bins, only the kIntensityMaxFeatures best of the scan (true), or all the binned candidates (false: the
// bins alone limit the number)
const bool kIntensityBinGlobalCap = false;
// If > 0, the intensity features of a scan are limited to this number of highest-scoring candidates
// (the jump of intensity), split equally between the channels of the scan, selected before the intensity threshold and the rosette rejection
const size_t kIntensityMaxFeatures = 200;
// What the window detection tests between the kIntensityWindowHalf points on each side of a boundary:
//   0 mean:   |mean_R - mean_L| >= kIntensityFeatureContrast*(mean_R + mean_L)
//   1 median: the same with the medians (robust to a few speckle points)
//   2 tstat:  the relative contrast >= kIntensityWindowMinContrast and the Welch t-statistic
//             |mean_R - mean_L|/sqrt((var_L + var_R)/half) >= kIntensityWindowTStat
//   3 step:   the relative contrast >= kIntensityFeatureContrast and the jump >= kIntensityWindowStepRatio
//             times the larger of the two standard deviations (a plateau on each side)
const int kIntensityWindowMethod = 2;
const int kIntensityWindowHalf = 5;
const double kIntensityWindowMinContrast = 0.1;
const double kIntensityWindowTStat = 5.0;
const double kIntensityWindowStepRatio = 3.0;
// The 2*half points of a window must span less than this times 2*half times the median time step
const double kIntensityWindowSpreadFactor = 1.2;
// true: the jump between two consecutive points, the closer of the two kept (see extractIntensityFeatures);
// false: the jump across a point (between its two neighbours), that point kept, as before
const bool kIntensityPairJump = true;

// Alternative intensity feature detection (see extractSmoothedIntensityFeatures): the intensity is
// smoothed along each channel before the jumps are taken, and a jump has to stand out of the
// intensity noise as well. Fewer, better localised features, mostly on the Ouster (whose intensity
// is noisy: about 300 per scan instead of 1300 on GEODE beta). On GEODE it was neither better nor
// worse overall than the default detection, so it is off by default
const bool kIntensitySmoothedDetection = false;
// Its tests: the jump between the smoothed intensities of the two neighbours has to be at least
// kIntensitySmoothedContrast times their sum and kIntensitySmoothedSnr times the noise expected there
// (which grows as the square root of the intensity, with a scale estimated on each scan: see
// estimateIntensityNoise), and the largest within kIntensitySmoothedNmsRadius points along the channel
const double kIntensitySmoothedContrast = 0.1;
const double kIntensitySmoothedSnr = 2.0;
const int kIntensitySmoothedNmsRadius = 3;

// Adaptive intensity feature detection (see extractAdaptiveIntensityFeatures), the default: the
// threshold follows the local variation of the intensity rather than a fixed contrast. Along each
// channel, the differences between consecutive points on the same surface, relative to the intensity
// and to the noise of the sensor in their direction (IntensityNoiseMap), have a median over the
// kIntensityBaselineHalfWindow points on each side (the kIntensityBaselineGuard points around the
// candidate left out, so that an edge a few points wide does not raise its own threshold); a point is
// a feature when the jump across it is kIntensityAdaptiveK times that median, and the largest along
// the channel around it. Weak but clean edges (the joints of a tunnel lining) pass on smooth
// surfaces, the noise of clutter and of dark surfaces does not.
// Off: better on the Ouster (ENWIDE tunnel_s 1.2 m APE against 4.2 m for the fixed contrast) but it
// fails on the GEODE Livox looking along a tunnel (Shield_tunnel4_gamma 147 m against 2.6 m), the
// fixed contrast stays the best compromise. With it, the odometry also ranks the intensity
// associations (kIntensityAssociationKeep), caps the sources (kIntensityMaxSources) and publishes
// only the associated intensity features
const bool kIntensityAdaptiveDetection = false;
const double kIntensityAdaptiveK = 6.0;
const int kIntensityBaselineHalfWindow = 50;
const int kIntensityBaselineGuard = 3;
// Two consecutive points of a channel are on the same surface when the second is within that distance
// of the plane of the first's sub-tile (scan_observability.h), or the other way round; the range test
// of the edge extraction for the points without a planar normal. The range test alone rejects the
// consecutive points of a line running along a wall at a grazing angle (a third of the Livox's in a
// tunnel)
const double kIntensityPlaneTol = 0.05;
// The points seen at a grazing angle (incidence above this, from the sub-tile normal) are neither
// features nor part of a jump: their intensity hardly repeats from one scan to the next
const double kIntensityMaxIncidenceDeg = 75.0;
// The intensity features seen above kIntensityMaxIncidenceDeg are refused: by the spike detection before
// the selection, and by the odometry (default detection)
const bool kIntensityGrazingFilter = false;
// The radius within which an intensity feature of the previous scan continues a feature's run of
// consecutive scans (see LidarOdometryParams::intensity_min_consecutive_scans)
const double kIntensityRunRadius = 0.10;
// The noise map: direction bins (deg) and the differences a bin needs before its own value is used
const double kIntensityNoiseBinDeg = 2.0;
const int kIntensityNoiseMinSamples = 50;

// Non-repetitive (rosette) scan patterns, as the Livox's. No intensity feature within kRosetteCentreDeg
// of the centre of the pattern (the sensor's x axis) on a non-spinning sensor (a single channel or none,
// or channels that each sweep most of the field of view in elevation, see isNonSpinning): the range and
// intensity noise is several times higher there. And none where the scan path turns, at the outer lobes
// of the pattern: where the scan direction (azimuth and elevation steps between consecutive points of the
// channel) kRosetteTurnHalfWindow points before and after a point differ by more than kRosetteTurnDeg.
// The turn test never fires on a spinning lidar's rings (a constant scan direction)
const bool kRosetteRejection = true;
const double kRosetteCentreDeg = 5.0;
const double kRosetteTurnDeg = 20.0;
const int kRosetteTurnHalfWindow = 5;

// Small geometric edges (see extractSmallEdgeFeatures): for each point of a channel, the smallest symmetric
// window of at least 2*kSmallEdgeMinHalf points whose chord is at least kSmallEdgeChord long (skipped
// if the smallest window is already longer than kSmallEdgeMaxChordFactor*kSmallEdgeChord, and limited
// to 2*kSmallEdgeMaxHalf points); the distance of the point to that chord. A feature when it is the
// largest within +-kSmallEdgeMinHalf points and at least max(kSmallEdgeFloor, kSmallEdgeK times its median
// over the +-kSmallEdgeNoiseHalf points around it on the channel), the local range noise
const double kSmallEdgeFloor = 0.03;
const double kSmallEdgeK = 4.0;
const double kSmallEdgeChord = 0.5;
const double kSmallEdgeMaxChordFactor = 2.0;
const int kSmallEdgeMinHalf = 5;
const int kSmallEdgeMaxHalf = 50;
const int kSmallEdgeNoiseHalf = 50;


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

// Intensity features of one channel (sorted by time, `ranges` its point ranges), appended to
// `output`. The jump between two consecutive points j and j+1 is |i(j+1) - i(j)|, only defined when
// they are consecutive in time (as in the edge detection) and on the same surface (no range jump
// larger than `feature_voxel_size`: a depth discontinuity is a geometric edge, and the intensity change
// across it says nothing about the texture). A pair gives a feature if its jump passes
// kIntensityFeatureContrast (of the sum of the two intensities) and is a local maximum along the
// channel, so that a step spread over a few points gives one feature. The feature is the closer of the
// two points to the sensor: on a small step (the same surface allows up to feature_voxel_size) the far
// point is where the background reappears, which moves with the viewpoint, the near one stays put.
inline void extractIntensityFeatures(
        const std::vector<Pointd>& channel
        , const std::vector<double>& ranges
        , const FeatureExtractionParams& params
        , const int64_t time_thr
        , const double min_range
        , std::vector<Pointd>& output
        , const std::vector<char>* rejected = nullptr
        , IntensityScores* sc = nullptr)
{
    const size_t n = channel.size();
    if(!kIntensityPairJump)
    {
        // The jump across point j, |i(j+1) - i(j-1)|, j-1, j and j+1 consecutive and on the same surface;
        // the point j kept where the jump is a local maximum
        if(n < 3)
        {
            return;
        }
        std::vector<double> jumps3(n, 0.0);
        for(size_t j = 1; j < n - 1; ++j)
        {
            if(ranges[j] < min_range || ranges[j] > params.max_feature_range)
            {
                continue;
            }
            if((channel[j].nanos() - channel[j-1].nanos() > time_thr)
                    || (channel[j+1].nanos() - channel[j].nanos() > time_thr))
            {
                continue;
            }
            if((std::abs(ranges[j] - ranges[j-1]) > params.feature_voxel_size)
                    || (std::abs(ranges[j+1] - ranges[j]) > params.feature_voxel_size))
            {
                continue;
            }
            const double jump = std::abs((double)channel[j+1].i - (double)channel[j-1].i);
            const double sum = (double)channel[j+1].i + (double)channel[j-1].i;
            if((sum <= 0.0) || (jump < kIntensityFeatureContrast*sum))
            {
                continue;
            }
            jumps3[j] = jump;
        }
        for(size_t j = 1; j < n - 1; ++j)
        {
            if((jumps3[j] <= 0.0) || (jumps3[j] <= jumps3[j-1]) || (jumps3[j] < jumps3[j+1]))
            {
                continue;
            }
            pushIntensityFeature(channel[j], jumps3[j], (rejected != nullptr) && (*rejected)[j], params, output, sc);
        }
        return;
    }
    if(n < 2)
    {
        return;
    }
    // Per pair (j, j+1): 0 where the jump is not defined, or does not pass the thresholds
    const size_t m = n - 1;
    std::vector<double> jumps(m, 0.0);
    for(size_t j = 0; j < m; ++j)
    {
        if((ranges[j] < min_range) || (ranges[j] > params.max_feature_range)
                || (ranges[j+1] < min_range) || (ranges[j+1] > params.max_feature_range))
        {
            continue;
        }
        if(channel[j+1].nanos() - channel[j].nanos() > time_thr)
        {
            continue;
        }
        if(std::abs(ranges[j+1] - ranges[j]) > params.feature_voxel_size)
        {
            continue;
        }
        const double jump = std::abs((double)channel[j+1].i - (double)channel[j].i);
        const double sum = (double)channel[j+1].i + (double)channel[j].i;
        if((sum <= 0.0) || (jump < kIntensityFeatureContrast*sum))
        {
            continue;
        }
        jumps[j] = jump;
    }
    for(size_t j = 0; j < m; ++j)
    {
        // Strict on one side only, so that a plateau of two equal jumps keeps its first pair
        if((jumps[j] <= 0.0) || ((j > 0) && (jumps[j] <= jumps[j-1])) || ((j + 1 < m) && (jumps[j] < jumps[j+1])))
        {
            continue;
        }
        // The closer of the two points
        const size_t k = (ranges[j+1] < ranges[j]) ? j + 1 : j;
        pushIntensityFeature(channel[k], jumps[j], (rejected != nullptr) && (*rejected)[k], params, output, sc);
    }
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
// (see kIntensitySpikeDetection), appended to `output` with their score d/median(d) in `sc`. `excluded`
// (may be null): the points refused before the cap (grazing); `rejected` (may be empty): whether a point
// fails after it (rosette)
inline void extractSpikeIntensityFeatures(
        const std::vector<Pointd>& channel
        , const std::vector<double>& ranges
        , const FeatureExtractionParams& params
        , const int64_t median_dt
        , const double min_range
        , std::vector<Pointd>& output
        , const std::vector<char>* excluded = nullptr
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
        jumps[j] = jumps[j-1] + ((std::abs(ranges[j] - ranges[j-1]) > params.feature_voxel_size) ? 1 : 0);
    }
    const double max_spread = kIntensitySpikeSpreadFactor*(double)median_dt*(double)(w - 1);
    std::vector<double> d(n, -1.0);
    std::vector<double> pd(n, -1.0);     // the deviation tested: d, or the pulse deviation (kIntensitySpikePulse)
    // The w values around j, sorted and slid along the channel (its middle element is the median)
    std::vector<double> window(v.begin(), v.begin() + w);
    std::sort(window.begin(), window.end());
    std::vector<double> side(h);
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
        pd[j] = d[j];
        if(kIntensitySpikePulse)
        {
            std::copy(v.begin() + (j - h), v.begin() + j, side.begin());
            std::nth_element(side.begin(), side.begin() + h/2, side.end());
            const double dl = v[j] - side[h/2];
            std::copy(v.begin() + (j + 1), v.begin() + (j + h + 1), side.begin());
            std::nth_element(side.begin(), side.begin() + h/2, side.end());
            const double dr = v[j] - side[h/2];
            pd[j] = ((dl > 0.0) == (dr > 0.0)) ? std::min(std::abs(dl), std::abs(dr)) : 0.0;
        }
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
    // For the local tests: K*d (K*d < pd for every point without a d, as d = -1), and the prefix counts of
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
            if(pd[j] <= kIntensitySpikeK*0.25*med)
            {
                continue; // Cannot pass even with a local deviation of a quarter of the channel's
            }
            // The test against the local median m (the element size/2 of the sorted local d) without sorting:
            // K*m < pd iff at least size/2 + 1 local values x have K*x < pd (K*x is non-decreasing in x), and
            // m == 0 iff at least size/2 + 1 of them are 0. The median itself is only computed for the points
            // that pass, for their score
            const size_t lo = (j > (size_t)L) ? j - L : 0, hi = std::min(n, j + L + 1);
            const size_t count = valid_cum[hi] - valid_cum[lo];
            const size_t zeros = zero_cum[hi] - zero_cum[lo];
            const double pdj = pd[j];
            size_t below_all = 0;
            for(size_t q = lo; q < hi; ++q)
            {
                below_all += (kd[q] < pdj);
            }
            const size_t below = below_all - ((hi - lo) - count);
            if((count >= 10) && (zeros < count/2 + 1))
            {
                if(below < count/2 + 1)
                {
                    continue;
                }
                if((excluded != nullptr) && (*excluded)[j])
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
        if(pd[j] <= kIntensitySpikeK*ref)
        {
            continue;
        }
        if((excluded != nullptr) && (*excluded)[j])
        {
            continue;
        }
        pushIntensityFeature(channel[j], pd[j]/ref, rejected && rejected(j), params, output, sc);
    }
}


// Intensity features of one channel (sorted by time) with the window detection (see
// kIntensityWindowDetection and kIntensityWindowMethod). For each boundary between the points j and j+1,
// the kIntensityWindowHalf points on each side are compared. A window is only considered if
//  - all its points are within the feature ranges,
//  - no two consecutive points of it are further apart in time than `time_thr`, or in range than
//    `feature_voxel_size` (a depth jump: the intensity change across one says nothing about the texture),
//  - it spans less than kIntensityWindowSpreadFactor*(its number of points)*`median_dt` in time.
// As in the pair detection, the score of a boundary (the jump between the two means) must be a local
// maximum along the channel (a plateau keeps its first boundary), and the closer of the two points of
// the boundary is the feature.
inline void extractWindowIntensityFeatures(
        const std::vector<Pointd>& channel
        , const std::vector<double>& ranges
        , const FeatureExtractionParams& params
        , const int64_t time_thr
        , const int64_t median_dt
        , const double min_range
        , std::vector<Pointd>& output
        , const std::vector<char>* rejected = nullptr
        , IntensityScores* sc = nullptr)
{
    const size_t n = channel.size();
    const size_t w = (size_t)kIntensityWindowHalf;
    if(n < 2*w)
    {
        return;
    }
    const size_t m = n - 1;
    // Prefix count of the broken links (pair j, j+1), and of the points out of the ranges
    std::vector<int> bad_links(m + 1, 0), bad_pts(n + 1, 0);
    for(size_t j = 0; j < n; ++j)
    {
        bad_pts[j+1] = bad_pts[j] + ((ranges[j] < min_range) || (ranges[j] > params.max_feature_range) ? 1 : 0);
    }
    for(size_t j = 0; j < m; ++j)
    {
        const bool bad = (channel[j+1].nanos() - channel[j].nanos() > time_thr)
                || (std::abs(ranges[j+1] - ranges[j]) > params.feature_voxel_size);
        bad_links[j+1] = bad_links[j] + (bad ? 1 : 0);
    }
    const int64_t max_spread = (int64_t)(kIntensityWindowSpreadFactor*(double)(2*w)*(double)median_dt);

    std::vector<double> jumps(m, 0.0);
    std::vector<double> left(w), right(w);
    // Boundary j: the left window is the points j-w+1..j, the right one j+1..j+w
    for(size_t j = w - 1; j + w < n; ++j)
    {
        const size_t first = j + 1 - w, last = j + w;
        if((bad_pts[last+1] - bad_pts[first] > 0) || (bad_links[last] - bad_links[first] > 0))
        {
            continue;
        }
        if(channel[last].nanos() - channel[first].nanos() > max_spread)
        {
            continue;
        }
        for(size_t k = 0; k < w; ++k)
        {
            left[k] = (double)channel[first + k].i;
            right[k] = (double)channel[j + 1 + k].i;
        }
        double level_l, level_r;
        if(kIntensityWindowMethod == 1)
        {
            std::nth_element(left.begin(), left.begin() + w/2, left.end());
            std::nth_element(right.begin(), right.begin() + w/2, right.end());
            level_l = left[w/2];
            level_r = right[w/2];
        }
        else
        {
            level_l = std::accumulate(left.begin(), left.end(), 0.0)/w;
            level_r = std::accumulate(right.begin(), right.end(), 0.0)/w;
        }
        const double diff = std::abs(level_r - level_l);
        const double sum = level_r + level_l;
        if(sum <= 0.0)
        {
            continue;
        }
        const double rel = diff/sum;
        bool ok;
        if(kIntensityWindowMethod <= 1)
        {
            ok = rel >= kIntensityFeatureContrast;
        }
        else
        {
            // Unbiased variances around the means
            double mean_l = 0.0, mean_r = 0.0;
            for(size_t k = 0; k < w; ++k)
            {
                mean_l += left[k];
                mean_r += right[k];
            }
            mean_l /= w;
            mean_r /= w;
            double var_l = 0.0, var_r = 0.0;
            for(size_t k = 0; k < w; ++k)
            {
                var_l += (left[k] - mean_l)*(left[k] - mean_l);
                var_r += (right[k] - mean_r)*(right[k] - mean_r);
            }
            var_l /= (w - 1);
            var_r /= (w - 1);
            if(kIntensityWindowMethod == 2)
            {
                // No noise at all in the windows: an infinite statistic
                const double t_stat = diff/std::sqrt((var_l + var_r)/w);
                ok = (rel >= kIntensityWindowMinContrast) && (t_stat >= kIntensityWindowTStat);
            }
            else
            {
                ok = (rel >= kIntensityFeatureContrast) && (diff >= kIntensityWindowStepRatio*std::sqrt(std::max(var_l, var_r)));
            }
        }
        if(ok)
        {
            jumps[j] = diff;
        }
    }
    for(size_t j = 0; j < m; ++j)
    {
        if((jumps[j] <= 0.0) || ((j > 0) && (jumps[j] <= jumps[j-1])) || ((j + 1 < m) && (jumps[j] < jumps[j+1])))
        {
            continue;
        }
        const size_t k = (ranges[j+1] < ranges[j]) ? j + 1 : j;
        pushIntensityFeature(channel[k], jumps[j], (rejected != nullptr) && (*rejected)[k], params, output, sc);
    }
}


// Which consecutive points of a channel (sorted by time) are on the same surface, for the smoothed
// detection: links[j] when j and j+1 are consecutive in time, both within the feature ranges, and
// with no range jump larger than `feature_voxel_size` between them
inline std::vector<char> intensityLinks(
        const std::vector<Pointd>& channel
        , const FeatureExtractionParams& params
        , const int64_t time_thr
        , const double min_range)
{
    const size_t n = channel.size();
    std::vector<double> ranges(n);
    for(size_t j = 0; j < n; ++j)
    {
        ranges[j] = channel[j].vec3().norm();
    }
    std::vector<char> links(n, 0);
    for(size_t j = 0; j + 1 < n; ++j)
    {
        links[j] = (ranges[j] >= min_range) && (ranges[j] <= params.max_feature_range)
                && (ranges[j+1] >= min_range) && (ranges[j+1] <= params.max_feature_range)
                && (channel[j+1].nanos() - channel[j].nanos() <= time_thr)
                && (std::abs(ranges[j+1] - ranges[j]) <= params.feature_voxel_size);
    }
    return links;
}


// Noise scale of the intensities of a scan, for the noise model sigma(I) = scale * sqrt(I) (shot
// noise, whatever the unit of the sensor): the robust spread (1.4826 * median absolute value) of
// (I(j+1) - I(j)) / sqrt(I(j+1) + I(j)) over the linked pairs of all the channels. Most such pairs
// see the same texture, so their difference is noise; the few true jumps do not move the median.
// -1 if there are not enough pairs.
inline double estimateIntensityNoise(
        const std::vector<std::vector<Pointd> >& channels
        , const std::vector<std::vector<char> >& links)
{
    std::vector<double> d;
    for(size_t c = 0; c < channels.size(); ++c)
    {
        for(size_t j = 0; j + 1 < channels[c].size(); ++j)
        {
            const double sum = (double)channels[c][j].i + (double)channels[c][j+1].i;
            if(links[c][j] && (sum > 0.0))
            {
                d.push_back(std::abs((double)channels[c][j+1].i - (double)channels[c][j].i)/std::sqrt(sum));
            }
        }
    }
    if(d.size() < 100)
    {
        return -1.0;
    }
    std::nth_element(d.begin(), d.begin() + d.size()/2, d.end());
    return 1.4826*d[d.size()/2];
}


// Intensity features of one channel (sorted by time) with the smoothed detection (see
// kIntensitySmoothedDetection), appended to `output`. The intensity is first smoothed along the
// channel (binomial [1 4 6 4 1]/16, within the runs of linked points: see intensityLinks). The jump
// across point j is |Is(j+1) - Is(j-1)|, defined when j-1, j and j+1 are linked. A point is a feature
// if its jump passes the contrast and noise tests (`noise_scale` <= 0 skips the latter) and is the
// largest within kIntensitySmoothedNmsRadius linked points, so that a step gives one point.
inline void extractSmoothedIntensityFeatures(
        const std::vector<Pointd>& channel
        , const std::vector<char>& links
        , const FeatureExtractionParams& params
        , const double noise_scale
        , std::vector<Pointd>& output)
{
    const size_t n = channel.size();
    if(n < 3)
    {
        return;
    }
    // Smoothed intensity, the weights of the missing (unlinked) neighbours left out
    static const double kKernel[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
    std::vector<double> smoothed(n);
    for(size_t j = 0; j < n; ++j)
    {
        double sum = kKernel[2]*channel[j].i;
        double weight = kKernel[2];
        // Outwards on each side, as long as the points stay linked
        for(int k = 1; k <= 2 && j >= (size_t)k && links[j-k]; ++k)
        {
            sum += kKernel[2-k]*channel[j-k].i;
            weight += kKernel[2-k];
        }
        for(int k = 1; k <= 2 && j + k < n && links[j+k-1]; ++k)
        {
            sum += kKernel[2+k]*channel[j+k].i;
            weight += kKernel[2+k];
        }
        smoothed[j] = sum/weight;
    }
    // 0 where the jump is not defined, or does not pass the tests
    std::vector<double> jumps(n, 0.0);
    for(size_t j = 1; j < n - 1; ++j)
    {
        if(!links[j-1] || !links[j])
        {
            continue;
        }
        const double jump = std::abs(smoothed[j+1] - smoothed[j-1]);
        const double sum = smoothed[j+1] + smoothed[j-1];
        if((sum <= 0.0) || (jump < kIntensitySmoothedContrast*sum))
        {
            continue;
        }
        if((noise_scale > 0.0) && (jump < kIntensitySmoothedSnr*noise_scale*std::sqrt(sum)))
        {
            continue;
        }
        jumps[j] = jump;
    }
    for(size_t j = 1; j < n - 1; ++j)
    {
        if(jumps[j] <= 0.0)
        {
            continue;
        }
        // The largest within the radius, along the linked points. Strict before, not after, so that
        // a plateau of equal jumps keeps its first point
        bool is_max = true;
        for(int k = 1; is_max && k <= kIntensitySmoothedNmsRadius && j >= (size_t)k && links[j-k]; ++k)
        {
            is_max = jumps[j] > jumps[j-k];
        }
        for(int k = 1; is_max && k <= kIntensitySmoothedNmsRadius && j + k < n && links[j+k-1]; ++k)
        {
            is_max = jumps[j] >= jumps[j+k];
        }
        if(!is_max)
        {
            continue;
        }
        if(params.intensity_threshold > 0.0 && channel[j].i < params.intensity_threshold)
        {
            continue; // Skip points that do not meet the intensity threshold
        }
        output.push_back(channel[j]);
        output.back().type = kIntensityFeature;
    }
}


// Extract the lidar features of a raw point cloud, in the lidar frame (the edge detection relies on
// the per-channel scanline ordering and on the ranges as measured by the sensor).
// `pc` is sorted in place by timestamp if `params.unsorted_pc` is set.
// `median_dt` caches the median time between two consecutive points of a channel: it must be
// initialised to -1 by the caller and kept across the calls (it is only estimated once).
// The intensity noise of the sensor per direction of its frame: the typical relative difference
// |I(i+1) - I(i)| / mean(I) between consecutive points of a channel on the same surface, in
// kIntensityNoiseBinDeg bins of azimuth and elevation, learned from the scans as they come (an average
// of the per-scan medians of each bin, over about the last 50 scans). Flat on a spinning lidar, it
// rises where the sensor is noisier (three times at the centre of the Livox's rosette), so that the
// adaptive detection asks for proportionally larger jumps there. A bin with too little data takes the
// value of the whole sensor; 1 everywhere before the first scan (the threshold is then relative only).
class IntensityNoiseMap
{
    public:
        IntensityNoiseMap()
            : nb_az_((int)std::ceil(360.0/kIntensityNoiseBinDeg)), nb_el_((int)std::ceil(180.0/kIntensityNoiseBinDeg)),
              value_(nb_az_*nb_el_, 0.0), samples_(nb_az_*nb_el_, 0)
        {
        }

        int bin(const Vec3& p) const
        {
            const double az = std::atan2(p[1], p[0])*180.0/M_PI + 180.0;
            const double el = std::atan2(p[2], std::hypot(p[0], p[1]))*180.0/M_PI + 90.0;
            const int a = std::clamp((int)(az/kIntensityNoiseBinDeg), 0, nb_az_ - 1);
            const int e = std::clamp((int)(el/kIntensityNoiseBinDeg), 0, nb_el_ - 1);
            return a*nb_el_ + e;
        }

        // The noise in the direction of bin b
        double noise(const int b) const
        {
            if(overall_ <= 0.0)
            {
                return 1.0;
            }
            return (samples_[b] >= kIntensityNoiseMinSamples) ? value_[b] : overall_;
        }

        // A scan's relative differences, with the bins of their directions
        void update(const std::vector<int>& bins, const std::vector<double>& rel)
        {
            if(rel.empty())
            {
                return;
            }
            std::vector<std::vector<double> > per_bin(value_.size());
            for(size_t i = 0; i < rel.size(); ++i)
            {
                per_bin[bins[i]].push_back(rel[i]);
            }
            std::vector<double> all = rel;
            const double overall = median(all);
            scans_++;
            const double alpha = std::max(1.0/scans_, kRate);
            overall_ = (overall_ <= 0.0) ? overall : (1.0 - alpha)*overall_ + alpha*overall;
            for(size_t b = 0; b < per_bin.size(); ++b)
            {
                if(per_bin[b].size() < 5)
                {
                    continue;
                }
                const double m = median(per_bin[b]);
                const double a = std::max(1.0/(1.0 + samples_[b]/(double)per_bin[b].size()), kRate);
                value_[b] = (samples_[b] == 0) ? m : (1.0 - a)*value_[b] + a*m;
                samples_[b] += (int)per_bin[b].size();
            }
        }

    private:
        static double median(std::vector<double>& v)
        {
            std::nth_element(v.begin(), v.begin() + v.size()/2, v.end());
            return v[v.size()/2];
        }
        static constexpr double kRate = 0.02;   // about the last 50 scans
        int nb_az_, nb_el_;
        std::vector<double> value_;
        std::vector<int> samples_;
        double overall_ = -1.0;
        int scans_ = 0;
};


// Adaptive intensity features of the channels of a scan (see kIntensityAdaptiveDetection), appended
// to `output`. `normals` per point of the concatenated channels (zero when not planar), from the
// sub-tile analysis; `noise_map` the sensor's noise per direction (updated with this scan, after the
// detection), or none (relative threshold only).
inline void extractAdaptiveIntensityFeatures(
        const std::vector<std::vector<Pointd> >& channels
        , const std::vector<Vec3>& normals
        , const FeatureExtractionParams& params
        , const int64_t time_thr
        , IntensityNoiseMap* noise_map
        , std::vector<Pointd>& output)
{
    const double cos_graze = std::cos(kIntensityMaxIncidenceDeg*M_PI/180.0);
    // Integer intensities: a difference of one unit is the smallest there is, the baseline cannot be
    // below it (on smooth surfaces most differences are zero, and any change would pass)
    bool integer = true;
    for(size_t c = 0; c < channels.size() && integer; ++c)
    {
        for(const auto& p : channels[c])
        {
            if(p.i != std::round(p.i))
            {
                integer = false;
                break;
            }
        }
    }
    std::vector<int> upd_bins;
    std::vector<double> upd_rel;
    size_t offset = 0;
    const int w = kIntensityBaselineHalfWindow;
    std::vector<double> win;
    win.reserve(2*w);
    for(const auto& ch : channels)
    {
        const size_t n = ch.size();
        const size_t base_offset = offset;
        offset += n;
        if(n < (size_t)(2*w + 3))
        {
            continue;
        }
        std::vector<double> I(n), Z(n), r(n);
        std::vector<int> bins(n);
        std::vector<char> graze(n, 0);
        for(size_t j = 0; j < n; ++j)
        {
            const Vec3 p = ch[j].vec3();
            I[j] = ch[j].i;
            r[j] = p.norm();
            bins[j] = noise_map ? noise_map->bin(p) : 0;
            Z[j] = noise_map ? noise_map->noise(bins[j]) : 1.0;
            const Vec3& nrm = normals[base_offset + j];
            if((nrm.squaredNorm() > 0.0) && (std::abs(nrm.dot(p))/std::max(r[j], 1e-9) < cos_graze))
            {
                graze[j] = 1;
            }
        }
        // The links between consecutive points: close in time, on the same surface, not grazing
        std::vector<char> link(n - 1, 0);
        std::vector<double> e(n - 1, 0.0);
        for(size_t j = 0; j + 1 < n; ++j)
        {
            if((ch[j+1].nanos() - ch[j].nanos() > time_thr) || graze[j] || graze[j+1])
            {
                continue;
            }
            const Vec3& n0 = normals[base_offset + j];
            const Vec3& n1 = normals[base_offset + j + 1];
            bool same;
            if((n0.squaredNorm() > 0.0) || (n1.squaredNorm() > 0.0))
            {
                const Vec3 step = ch[j+1].vec3() - ch[j].vec3();
                same = ((n0.squaredNorm() > 0.0) && (std::abs(n0.dot(step)) <= kIntensityPlaneTol))
                        || ((n1.squaredNorm() > 0.0) && (std::abs(n1.dot(step)) <= kIntensityPlaneTol));
            }
            else
            {
                same = std::abs(r[j+1] - r[j]) <= params.feature_voxel_size;
            }
            if(!same)
            {
                continue;
            }
            const double im = std::max(0.5*(I[j] + I[j+1]), 1e-9);
            const double rel = std::abs(I[j+1] - I[j])/im;
            link[j] = 1;
            e[j] = rel/(0.5*(Z[j] + Z[j+1]));
            upd_bins.push_back(bins[j+1]);
            upd_rel.push_back(rel);
        }
        // The jumps across the points, relative to the intensity and the noise there
        std::vector<double> J(n, 0.0);
        for(size_t j = 1; j + 1 < n; ++j)
        {
            if(link[j-1] && link[j])
            {
                const double ij = std::max(0.5*(I[j+1] + I[j-1]), 1e-9);
                J[j] = std::abs(I[j+1] - I[j-1])/(ij*Z[j]);
            }
        }
        // The local maxima pass if they are kIntensityAdaptiveK times the baseline (computed for
        // them only)
        for(size_t j = 1; j + 1 < n; ++j)
        {
            if((J[j] <= 0.0) || (J[j] <= J[j-1]) || (J[j] < J[j+1]))
            {
                continue;
            }
            if(params.intensity_threshold > 0.0 && ch[j].i < params.intensity_threshold)
            {
                continue;
            }
            // Links j + o for o in [-w, w), the ones with |o + 0.5| < guard left out (link j-1 is
            // between j-1 and j)
            win.clear();
            for(int o = -w; o < w; ++o)
            {
                if(std::abs(o + 0.5) < kIntensityBaselineGuard)
                {
                    continue;
                }
                const long l = (long)j + o;
                if((l < 0) || (l >= (long)(n - 1)) || !link[l])
                {
                    continue;
                }
                win.push_back(e[l]);
            }
            if(win.size() < 4)
            {
                continue;
            }
            std::nth_element(win.begin(), win.begin() + win.size()/2, win.end());
            double base = win[win.size()/2];
            if(integer)
            {
                const double ij = std::max(0.5*(I[j+1] + I[j-1]), 1e-9);
                base = std::max(base, 1.0/(ij*Z[j]));
            }
            if(J[j] >= kIntensityAdaptiveK*base)
            {
                output.push_back(ch[j]);
                output.back().type = kIntensityFeature;
            }
        }
    }
    if(noise_map)
    {
        noise_map->update(upd_bins, upd_rel);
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
    for(int j = min_half; j < n - min_half; ++j)
    {
        if((P[j + min_half] - P[j - min_half]).norm() > kSmallEdgeMaxChordFactor*kSmallEdgeChord)
        {
            continue;
        }
        const int max_h = std::min(kSmallEdgeMaxHalf, std::min(j, n - 1 - j));
        for(int h = min_half; h <= max_h; ++h)
        {
            if(gaps[j + h] != gaps[j - h])
            {
                break;
            }
            const Vec3 chord = P[j + h] - P[j - h];
            const double length = chord.norm();
            if(length < kSmallEdgeChord)
            {
                continue;
            }
            const Vec3 u = chord / length;
            const Vec3 v = P[j] - P[j - h];
            const Vec3 perp = v - v.dot(u)*u;
            dist[j] = perp.norm();
            sign[j] = (perp.dot(P[j]) < 0.0) ? 1 : -1;
            break;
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
        , IntensityNoiseMap* intensity_noise_map = nullptr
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
    std::vector<Pointd> downsample;
    size_t nb_channel_pts = 0;
    for(const auto& channel : channels)
    {
        nb_channel_pts += channel.size();
    }
    downsample.reserve(nb_channel_pts);
    features.reserve(nb_channel_pts);
    std::uniform_real_distribution<double> uniform_01(0.0, 1.0);
    int64_t time_thr = (int64_t)(median_dt * kFeatureTimeThrFactor);
    int64_t time_thr_far = (int64_t)(median_dt * kFeatureTimeThrFarFactor);
    double min_range = kFeatureMinRangeFactor * params.min_range;

    const bool non_spinning = kRosetteRejection && ((intensity_features != nullptr) || (small_edge_features != nullptr)) && (!params.is_2d) && isNonSpinning(channels);

    // The spike detection refuses the grazing points before the cap: the normals of the scan's sub-tiles
    // (all the channels at once), split back per channel
    std::vector<std::vector<char> > grazing;
    if(kIntensityGrazingFilter && kIntensitySpikeDetection && !kIntensitySmoothedDetection && !kIntensityAdaptiveDetection && (intensity_features != nullptr) && (!params.is_2d))
    {
        std::vector<Vec3> all_p;
        all_p.reserve(nb_channel_pts);
        for(const auto& ch : channels)
        {
            for(const auto& p : ch)
            {
                all_p.push_back(p.vec3());
            }
        }
        const ScanObservability tiles = analyseScanObservability(all_p);
        const double cos_graze = std::cos(kIntensityMaxIncidenceDeg*M_PI/180.0);
        grazing.resize(channels.size());
        size_t k = 0;
        for(size_t i = 0; i < channels.size(); ++i)
        {
            grazing[i].assign(channels[i].size(), 0);
            for(size_t j = 0; j < channels[i].size(); ++j, ++k)
            {
                const Vec3& nrm = tiles.point_normals[k];
                const double r = all_p[k].norm();
                if((nrm.squaredNorm() > 0.5) && (r > 0.0))
                {
                    grazing[i][j] = (std::abs(nrm.dot(all_p[k]))/(nrm.norm()*r) < cos_graze) ? 1 : 0;
                }
                if((kIntensityMinElevationDeg > -90.0) && (r > 0.0) && (std::asin(all_p[k][2]/r) < kIntensityMinElevationDeg*M_PI/180.0))
                {
                    grazing[i][j] = 1;
                }
            }
        }
    }

    // For each channel, extract the edge features
    IntensityScores isc;
    // The candidates of the whole scan (kIntensityBinBudget): their scores and failures, in the order of
    // intensity_features
    const bool bin_budget = kIntensityBinBudget && kIntensitySpikeDetection && (kIntensityMaxFeatures > 0);
    std::vector<double> scan_scores;
    std::vector<char> scan_fail;
    const size_t channel_cap = std::max<size_t>(1, (kIntensityMaxFeatures + channels.size() - 1)/std::max<size_t>(1, channels.size()));
    for(size_t i = 0; i < channels.size(); ++i)
    {
        if(channels[i].size() < 3)
        {
            continue; // Not enough points to extract features
        }

        std::vector<double> ranges(channels[i].size());
        for(size_t j = 0; j < channels[i].size(); ++j)
        {
            ranges[j] = std::sqrt(channels[i][j].x * channels[i][j].x +
                                  channels[i][j].y * channels[i][j].y +
                                  channels[i][j].z * channels[i][j].z);
        }

        if((intensity_features != nullptr) && (!params.is_2d))
        {
            if(!kIntensitySmoothedDetection && !kIntensityAdaptiveDetection)
            {
                // The spike detection only needs the rosette rejection at its features
                const std::vector<char> rejected = (kRosetteRejection && !kIntensitySpikeDetection) ? rosetteRejected(channels[i], non_spinning) : std::vector<char>();
                isc.score.clear();
                isc.fail.clear();
                const size_t intensity_start = intensity_features->size();
                if(kIntensitySpikeDetection)
                {
                    const std::vector<Pointd>& channel = channels[i];
                    std::function<bool(size_t)> rosette;
                    if(kRosetteRejection)
                    {
                        rosette = [&channel, non_spinning](const size_t j) { return rosetteRejectedAt(channel, non_spinning, j); };
                    }
                    extractSpikeIntensityFeatures(channel, ranges, params, median_dt, min_range, *intensity_features
                            , grazing.empty() ? nullptr : &grazing[i], rosette, (kIntensityMaxFeatures > 0) ? &isc : nullptr);
                }
                else if(kIntensityWindowDetection)
                {
                    extractWindowIntensityFeatures(channels[i], ranges, params, time_thr, median_dt, min_range, *intensity_features, kRosetteRejection ? &rejected : nullptr, (kIntensityMaxFeatures > 0) ? &isc : nullptr);
                }
                else
                {
                    extractIntensityFeatures(channels[i], ranges, params, time_thr, min_range, *intensity_features, kRosetteRejection ? &rejected : nullptr, (kIntensityMaxFeatures > 0) ? &isc : nullptr);
                }
                if(bin_budget)
                {
                    // All kept for now, selected over the whole scan after the loop
                    scan_scores.insert(scan_scores.end(), isc.score.begin(), isc.score.end());
                    scan_fail.insert(scan_fail.end(), isc.fail.begin(), isc.fail.end());
                }
                else if(kIntensityMaxFeatures > 0)
                {
                    // The highest-scoring candidates of the channel, then the intensity threshold and the rosette rejection
                    const size_t cnt = isc.score.size();
                    std::vector<size_t> order(cnt);
                    std::iota(order.begin(), order.end(), 0);
                    if(cnt > channel_cap)
                    {
                        std::partial_sort(order.begin(), order.begin() + channel_cap, order.end()
                            , [&](size_t a, size_t b){ return isc.score[a] > isc.score[b]; });
                        order.resize(channel_cap);
                        std::sort(order.begin(), order.end());
                    }
                    std::vector<Pointd> kept;
                    for(const size_t k : order)
                    {
                        if(!isc.fail[k])
                        {
                            kept.push_back((*intensity_features)[intensity_start + k]);
                        }
                    }
                    intensity_features->resize(intensity_start);
                    intensity_features->insert(intensity_features->end(), kept.begin(), kept.end());
                }
            }
        }

        if((small_edge_features != nullptr) && (!params.is_2d))
        {
            const std::vector<char> rejected = kRosetteRejection ? rosetteRejected(channels[i], non_spinning) : std::vector<char>();
            extractSmallEdgeFeatures(channels[i], params, time_thr, min_range, *small_edge_features, kRosetteRejection ? &rejected : nullptr);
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
                if(dt_1 > time_thr && dt_2 > time_thr)
                {
                    continue;
                }
                double delta_1 = ranges[j] - ranges[j-1];
                double delta_2 = ranges[j] - ranges[j+1];
                double min_delta = std::min(std::abs(delta_1), std::abs(delta_2));
                if(min_delta > threshold)
                {
                    continue;
                }
                double local_thr = std::max(5*min_delta, threshold);

                if( (dt_1 < time_thr)
                        && (std::abs(delta_1) < threshold)
                        && ((dt_2 > time_thr_far) || (delta_2 < -local_thr)) )
                {
                    if(params.intensity_threshold > 0.0 && channels[i][j].i < params.intensity_threshold)
                    {
                        continue; // Skip points that do not meet the intensity threshold
                    }
                    features.push_back(channels[i][j]);
                    features.back().type = 2; // Set the type to 2 (edge)
                    continue;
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
                    continue;
                }
            }

            // Check the distance with the last point
            double distance = std::sqrt(
                (channels[i][j].x - last_point.x) * (channels[i][j].x - last_point.x) +
                (channels[i][j].y - last_point.y) * (channels[i][j].y - last_point.y) +
                (channels[i][j].z - last_point.z) * (channels[i][j].z - last_point.z));
            double rand_val = uniform_01(pointSelectionRng());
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

    // The spike candidates of the scan: at most kIntensityBinMaxFeatures per direction bin, then the
    // kIntensityMaxFeatures best, then the intensity threshold and the rosette rejection
    if(bin_budget && (intensity_features != nullptr) && !intensity_features->empty())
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
        if(kIntensityBinGlobalCap && (sel.size() > kIntensityMaxFeatures))
        {
            std::partial_sort(sel.begin(), sel.begin() + kIntensityMaxFeatures, sel.end()
                , [&](size_t a, size_t b){ return scan_scores[a] > scan_scores[b]; });
            sel.resize(kIntensityMaxFeatures);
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

    // The adaptive intensity detection: the normals of the scan's sub-tiles (all the channels at once)
    if(kIntensityAdaptiveDetection && !kIntensitySmoothedDetection && (intensity_features != nullptr) && (!params.is_2d))
    {
        std::vector<Pointd> all;
        std::vector<Vec3> all_p;
        for(const auto& ch : channels)
        {
            all.insert(all.end(), ch.begin(), ch.end());
        }
        all_p.reserve(all.size());
        for(const auto& p : all)
        {
            all_p.push_back(p.vec3());
        }
        const ScanObservability tiles = analyseScanObservability(all, all_p);
        extractAdaptiveIntensityFeatures(channels, tiles.point_normals, params, time_thr, intensity_noise_map, *intensity_features);
    }

    // The smoothed intensity detection: the noise scale is estimated over the whole scan first
    if(kIntensitySmoothedDetection && (intensity_features != nullptr) && (!params.is_2d))
    {
        std::vector<std::vector<char> > links(channels.size());
        for(size_t i = 0; i < channels.size(); ++i)
        {
            links[i] = intensityLinks(channels[i], params, time_thr, min_range);
        }
        const double noise_scale = estimateIntensityNoise(channels, links);
        for(size_t i = 0; i < channels.size(); ++i)
        {
            extractSmoothedIntensityFeatures(channels[i], links[i], params, noise_scale, *intensity_features);
        }
    }

    return true;
}
