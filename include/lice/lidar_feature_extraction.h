#pragma once

#include "lice/types.h"
#include "lice/pointcloud_utils.h"
#include "lice/scan_observability.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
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
        , const std::vector<char>* rejected = nullptr)
{
    const size_t n = channel.size();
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
        if(params.intensity_threshold > 0.0 && channel[k].i < params.intensity_threshold)
        {
            continue; // Skip points that do not meet the intensity threshold
        }
        if((rejected != nullptr) && (*rejected)[k])
        {
            continue; // The centre or a turn of a rosette scan pattern
        }
        output.push_back(channel[k]);
        output.back().type = kIntensityFeature;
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


// `features` is filled with the edge (type 2) and the downsampled planar (type 1) features.
// `sparse_features`, if not null, is filled with a coarser subset (used as ICP source/target).
// `intensity_features`, if not null, is filled with the intensity features (type kIntensityFeature,
// see FeatureExtractionParams). They are kept apart from `features`, which the registration uses.
// Returns false if nothing could be extracted (empty cloud, or unusable point timestamps).
inline bool extractLidarFeatures(
        std::vector<Pointd>& pc
        , const FeatureExtractionParams& params
        , int64_t& median_dt
        , std::vector<Pointd>& features
        , std::vector<Pointd>* sparse_features = nullptr
        , std::vector<Pointd>* intensity_features = nullptr
        , IntensityNoiseMap* intensity_noise_map = nullptr)
{
    features.clear();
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

    const bool non_spinning = kRosetteRejection && (intensity_features != nullptr) && (!params.is_2d) && isNonSpinning(channels);

    // For each channel, extract the edge features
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
                const std::vector<char> rejected = kRosetteRejection ? rosetteRejected(channels[i], non_spinning) : std::vector<char>();
                extractIntensityFeatures(channels[i], ranges, params, time_thr, min_range, *intensity_features, kRosetteRejection ? &rejected : nullptr);
            }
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
