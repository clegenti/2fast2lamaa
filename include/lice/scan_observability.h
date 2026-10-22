#pragma once

// Weak geometry of a scan: which directions a registration of it cannot constrain well.
//
// The scan is divided into azimuth-elevation tiles (in the lidar frame, around the sensor: no ring
// structure needed), each divided into sub-tiles, and the shape of each sub-tile's points is
// estimated by PCA (sqrt eigenvalues s0 <= s1 <= s2, the sensor noise taken out of s0, eigenvectors
// e0, e1, e2). Every sub-tile with enough points contributes, by its dimensionality, the
// information of a plane, a line and a scatter, each of trace 1; a tile's vote is shared by its
// sub-tiles (a tile is the mean of its local shapes: a curved wall gives normals perpendicular to
// its axis, which the shape of the whole tile, thick, would turn into a scatter). With the
// thickness against the width a = s0/s1 and the elongation b = s1/s2: planarity P = 1 - a,
// linearity L = a (1 - b), scattering S = a b (P + L + S = 1). Measured against the width rather
// than the largest extent (as the usual (s2 - s1)/s2, (s1 - s0)/s2, s0/s2), so that an elongated
// patch of plane (a tile seen at a grazing angle) stays a plane:
//   A = P e0 e0^T + L (I - e2 e2^T)/2 + S I/3
// A plane constrains the translation along its normal only, a line (pole, cable, edge) all but along
// itself, a scatter (vegetation, clutter, several surfaces in one tile) every direction. The
// rotation follows from the motion of the tile's centroid c (from the sensor), dp = -[c]x dtheta:
//   translation  A_t = 1/N sum A                         (trace 1: 1/3 each when isotropic)
//   rotation     A_r = sum [c]x^T A [c]x / sum |c|^2      ((c x n)(c x n)^T for a plane)
// (the sums over the sub-tiles, weighted by their share of their tile's vote, c their centroids)
// Small eigenvalues are weak directions. The normals of a corridor or a tunnel lie in a plane
// (perpendicular to its axis): the translation along the axis is weak. The rotation block catches
// what the spread of the normals does not: in a round tunnel, the roll about the axis moves every
// point along its surface.
// One vote per tile rather than per point: the near ground holds most points, not most information
// once the scan is downsampled for the registration.

#include "lice/types.h"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>


struct ScanObservabilityParams
{
    int azimuth_tiles = 36;             // over 360 degrees
    int elevation_tiles = 8;            // over the elevations the scan covers
    // Each tile is divided into sub-tiles, whose shapes (PCA) give the tile's information: the
    // local normals of a curved wall stay perpendicular to its axis, where the shape of the whole
    // tile would be thick (and taken for a scatter)
    int azimuth_subdivisions = 3;
    int elevation_subdivisions = 2;
    int min_points = 6;                 // per sub-tile
    double noise_std = 0.02;            // m, range noise, taken out of the thickness of a sub-tile
    double min_range = 0.5;
};


struct ScanObservability
{
    int num_tiles = 0;                  // tiles with a sub-tile of enough points (all contribute)
    // The tiles by their dominant dimensionality (the mean of their sub-tiles')
    int num_planar_tiles = 0;
    int num_linear_tiles = 0;
    int num_scattered_tiles = 0;
    // Eigenvalues (ascending) and eigenvectors (columns, in the same order) of A_t and A_r, in the
    // frame of the points given
    Vec3 trans_eigenvalues = Vec3::Zero();
    Mat3 trans_directions = Mat3::Identity();
    Vec3 rot_eigenvalues = Vec3::Zero();
    Mat3 rot_directions = Mat3::Identity();
    // The normal of each point's sub-tile (zero when it is not mostly planar), for later uses such
    // as the incidence angle of the point
    std::vector<Vec3> point_normals;
};


// `raw_at(i)` gives the point i's position as measured (the lidar frame: its azimuth and elevation),
// `pts` its position for the PCA (see analyseScanObservability), `n` the number of points
template <typename RawAt>
inline ScanObservability analyseScanObservabilityImpl(const size_t n, const RawAt& raw_at, const std::vector<Vec3>& pts,
        const ScanObservabilityParams& params)
{
    ScanObservability out;
    out.point_normals.assign(n, Vec3::Zero());
    if(n == 0)
    {
        return out;
    }

    // Azimuth and elevation, and the elevations covered
    std::vector<double> az(n), el(n);
    std::vector<char> valid(n, 0);
    double el_min = std::numeric_limits<double>::max();
    double el_max = std::numeric_limits<double>::lowest();
    for(size_t i = 0; i < n; ++i)
    {
        const Vec3 p = raw_at(i);
        const double r_xy = std::hypot(p[0], p[1]);
        if((p.norm() < params.min_range) || !pts[i].allFinite())
        {
            continue;
        }
        az[i] = std::atan2(p[1], p[0]);
        el[i] = std::atan2(p[2], r_xy);
        valid[i] = 1;
        el_min = std::min(el_min, el[i]);
        el_max = std::max(el_max, el[i]);
    }
    if(el_max <= el_min)
    {
        return out;
    }
    // Sums per sub-tile, in one pass
    const int az_cells = params.azimuth_tiles*params.azimuth_subdivisions;
    const int el_cells = params.elevation_tiles*params.elevation_subdivisions;
    const double el_step = (el_max - el_min)/el_cells*(1.0 + 1e-9);
    const double az_step = 2.0*M_PI/az_cells;
    const int num_cells = az_cells*el_cells;
    std::vector<int> count(num_cells, 0);
    std::vector<Vec3> sum(num_cells, Vec3::Zero());
    std::vector<Mat3> sum_sq(num_cells, Mat3::Zero());
    std::vector<int> cell_of(n, -1);
    for(size_t i = 0; i < n; ++i)
    {
        if(!valid[i])
        {
            continue;
        }
        const int a = std::clamp((int)((az[i] + M_PI)/az_step), 0, az_cells - 1);
        const int e = std::clamp((int)((el[i] - el_min)/el_step), 0, el_cells - 1);
        const int c = e*az_cells + a;
        cell_of[i] = c;
        count[c]++;
        sum[c] += pts[i];
        sum_sq[c] += pts[i]*pts[i].transpose();
    }
    auto tileOf = [&](const int cell)
    {
        const int a = cell % az_cells;
        const int e = cell / az_cells;
        return (e/params.elevation_subdivisions)*params.azimuth_tiles + a/params.azimuth_subdivisions;
    };

    // The information of each sub-tile with enough points: its shape, the sensor noise taken out of
    // its thickness
    const double noise_var = params.noise_std*params.noise_std;
    std::vector<Mat3> cell_info(num_cells, Mat3::Zero());
    std::vector<Vec3> cell_centroid(num_cells, Vec3::Zero());
    std::vector<Vec3> cell_shape(num_cells, Vec3::Zero());     // planarity, linearity, scattering
    std::vector<Vec3> normals(num_cells, Vec3::Zero());
    std::vector<char> cell_ok(num_cells, 0);
    const int num_tiles = params.azimuth_tiles*params.elevation_tiles;
    std::vector<int> tile_cells(num_tiles, 0);
    for(int c = 0; c < num_cells; ++c)
    {
        if(count[c] < params.min_points)
        {
            continue;
        }
        const Vec3 m = sum[c]/count[c];
        const Mat3 cov = sum_sq[c]/count[c] - m*m.transpose();
        Eigen::SelfAdjointEigenSolver<Mat3> eig(cov);
        Vec3 l = eig.eigenvalues().cwiseMax(0.0);
        l[0] = std::max(l[0] - noise_var, 0.0);
        const Vec3 sd = l.cwiseSqrt();
        if(sd[2] <= 0.0)
        {
            continue;
        }
        const Mat3 e = eig.eigenvectors();
        // Thickness against width (not against the largest extent, which would take an elongated
        // patch of plane, seen at a grazing angle, for a line), then elongation
        const double ta = (sd[1] > 0.0) ? std::min(sd[0]/sd[1], 1.0) : 1.0;
        const double tb = sd[1]/sd[2];
        const double pla = 1.0 - ta;
        const double lin = ta*(1.0 - tb);
        const double sca = ta*tb;
        cell_info[c] = pla*e.col(0)*e.col(0).transpose()
                + lin*0.5*(Mat3::Identity() - e.col(2)*e.col(2).transpose())
                + sca*Mat3::Identity()/3.0;
        cell_centroid[c] = m;
        cell_shape[c] = Vec3(pla, lin, sca);
        if((pla >= lin) && (pla >= sca))
        {
            normals[c] = e.col(0);
        }
        cell_ok[c] = 1;
        tile_cells[tileOf(c)]++;
    }

    // One vote per tile, shared by its sub-tiles
    Mat3 A_t = Mat3::Zero();
    Mat3 A_r = Mat3::Zero();
    double sq_dist = 0.0;
    std::vector<Vec3> tile_shape(num_tiles, Vec3::Zero());
    for(int c = 0; c < num_cells; ++c)
    {
        if(!cell_ok[c])
        {
            continue;
        }
        const int t = tileOf(c);
        const double w = 1.0/tile_cells[t];
        const Vec3& m = cell_centroid[c];
        Mat3 C;
        C <<    0.0, -m[2],  m[1],
               m[2],   0.0, -m[0],
              -m[1],  m[0],   0.0;
        A_t += w*cell_info[c];
        A_r += w*C.transpose()*cell_info[c]*C;
        sq_dist += w*m.squaredNorm();
        tile_shape[t] += w*cell_shape[c];
    }
    for(int t = 0; t < num_tiles; ++t)
    {
        if(tile_cells[t] == 0)
        {
            continue;
        }
        out.num_tiles++;
        const Vec3& sh = tile_shape[t];
        if((sh[0] >= sh[1]) && (sh[0] >= sh[2]))
        {
            out.num_planar_tiles++;
        }
        else if(sh[1] >= sh[2])
        {
            out.num_linear_tiles++;
        }
        else
        {
            out.num_scattered_tiles++;
        }
    }
    for(size_t i = 0; i < n; ++i)
    {
        if(cell_of[i] >= 0)
        {
            out.point_normals[i] = normals[cell_of[i]];
        }
    }
    if(out.num_tiles == 0)
    {
        return out;
    }
    A_t /= out.num_tiles;
    A_r /= std::max(sq_dist, 1e-9);

    Eigen::SelfAdjointEigenSolver<Mat3> eig_t(A_t);
    out.trans_eigenvalues = eig_t.eigenvalues();
    out.trans_directions = eig_t.eigenvectors();
    Eigen::SelfAdjointEigenSolver<Mat3> eig_r(A_r);
    out.rot_eigenvalues = eig_r.eigenvalues();
    out.rot_directions = eig_r.eigenvectors();
    return out;
}


// `raw` gives each point's azimuth and elevation (the lidar frame, as measured), `pts` its position
// for the PCA: the same points undistorted (with the initial guess) and expressed in a frame centred
// on the sensor (for the rotation block). The results are in the frame of `pts`.
inline ScanObservability analyseScanObservability(const std::vector<Pointd>& raw, const std::vector<Vec3>& pts,
        const ScanObservabilityParams& params = ScanObservabilityParams())
{
    return analyseScanObservabilityImpl(std::min(raw.size(), pts.size()), [&](const size_t i) { return raw[i].vec3(); }, pts, params);
}


// The same with the points as measured used for both (the lidar frame)
inline ScanObservability analyseScanObservability(const std::vector<Vec3>& pts,
        const ScanObservabilityParams& params = ScanObservabilityParams())
{
    return analyseScanObservabilityImpl(pts.size(), [&](const size_t i) -> const Vec3& { return pts[i]; }, pts, params);
}
