#include "lice/map_distance_field.h"
#include "lice/utils.h"
#include "lice/math_utils.h"
#include "happly/happly.h"

#include <iostream>
#include <algorithm>
#include <cstring>
#include <omp.h>
#include <eigen3/Eigen/Dense>


// Largest number of points handed to addPts in one go when loading a map from a file. It bounds the
// memory held on top of the points read from the file, which matters for the maps of tens of millions
// of points a localization run is given.
constexpr size_t kMaxPointsPerLoadChunk = 10000000;



// Function to solve the linear system with Eigen's cholesky decomposition
inline VecX solveKinvY(const MatX& K, const VecX& Y)
{
    Eigen::LLT<Eigen::MatrixXd> lltOfA(K);
    return lltOfA.solve(Y);
}


GPCellHyperparameters::GPCellHyperparameters(const double _lengthscale, const double _sz, const bool _use_weights)
{
    lengthscale = _lengthscale;
    inv_lengthscale2 = 1.0/(_lengthscale*_lengthscale);
    l2 = _lengthscale*_lengthscale;
    sz2 = _sz*_sz;
    two_l_2 = 2.0*_lengthscale*_lengthscale;
    two_beta_l_2 = 4.0*_lengthscale*_lengthscale;
    inv_2_l_2 = 1.0/two_l_2;
    inv_2_beta_l_2 = 1.0/two_beta_l_2;
    use_weights = _use_weights;
}



Cell::Cell(Vec3 pt, const double t, MapDistField* map_dist_field, const float intensity)
    : sum_(pt)
    , intensity_sum_(intensity)
    , first_time_(t)
    , map_(map_dist_field)
    , count_(1)
{
}

Cell::~Cell()
{
    lockCell();
    resetAlpha();
    unlockCell();
}



void Cell::addPt(const Vec3& pt, const float intensity)
{
    sum_ += pt;
    intensity_sum_ += intensity;
    count_++;
}

void Cell::setCount(int count)
{
    Vec3 pt = getPt();
    sum_ = pt * count;
    count_ = count;
    resetAlpha();
}



Vec3 Cell::getPt() const
{
    return sum_/count_;
}

float Cell::getIntensity() const
{
    return intensity_sum_/count_;
}


GridIndex Cell::getIndex() const
{
    auto pt = getPt();
    GridIndex index = map_->getGridIndex(pt); // to update bounds
    return index;
}



void Cell::resetAlpha()
{
    if(alpha_block_ != nullptr)
    {
        delete alpha_block_;
        alpha_block_ = nullptr;
    }
}

void Cell::getNeighbors(std::unordered_set<Cell*>& neighbors)
{
    std::vector<CellPtr> neighbors_vec = map_->getNeighborCells(getPt());
    for(auto& neighbor : neighbors_vec)
    {
        neighbors.insert(neighbor);
    }
}


VecX Cell::getWeights(const MatX& pts) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    if (!hp.use_weights)
    {
        return VecX::Ones(pts.rows()) * hp.sz2;
    }
    double max_count = pts.col(3).maxCoeff();
    VecX weights = (((1.0 + hp.sz2) * (1.0+((12.0*(pts.col(3)/max_count)).array()-6.0).exp()).inverse().matrix()).array() + hp.sz2).matrix();
    return weights;
}


void Cell::computeAlpha(bool clean_behind)
{
    lockCell();
    if(alpha_block_ == nullptr)
    {
        // Rebuilt for every cell the registration touches after the map changed, so the working
        // buffers are the thread's own and kept across fits: a fit only allocates what it stores
        // (the block, its weights and the neighbour points). The neighbour points are written
        // straight into the block, row-major, which is also what the kernel reads fastest.
        thread_local NeighborScratch scratch;
        // The cells are distinct, as the set this used to go through made them: the index holds each
        // occupied cell once. They come in the index's order, which depends on the map alone, where
        // the set's depended on the cells' addresses.
        map_->getNeighborCells(getPt(), scratch);
        const int n = (int)scratch.cells.size();

        alpha_block_ = new AlphaBlock();
        alpha_block_->neighbor_pts.resize(n, 3);
        scratch.counts.resize(n);
        for(int i = 0; i < n; ++i)
        {
            alpha_block_->neighbor_pts.row(i) = scratch.cells[i]->getPt().transpose();
            scratch.counts[i] = scratch.cells[i]->getCount();
        }

        scratch.kernel.resize((size_t)n*n);
        Eigen::Map<MatX> K(scratch.kernel.data(), n, n);
        kernelRQSelf(alpha_block_->neighbor_pts, K);
        // The noise term, as getWeights gives it, added to the diagonal in place
        const GPCellHyperparameters& hp = map_->cell_hyperparameters;
        const Eigen::Map<const VecX> counts(scratch.counts.data(), n);
        if(!hp.use_weights)
        {
            K.diagonal() += VecX::Ones(n) * hp.sz2;
        }
        else
        {
            const double max_count = counts.maxCoeff();
            K.diagonal() += (((1.0 + hp.sz2) * (1.0+((12.0*(counts/max_count)).array()-6.0).exp()).inverse().matrix()).array() + hp.sz2).matrix();
        }
        // Factorised where it is, with Eigen's unblocked Cholesky. The LLT class switches to its
        // blocked one from 32 x 32 up, which works through blocks of 8 with Eigen's matrix product
        // and triangular solve kernels, and costs 1.2 to 1.5 times more at the sizes of a
        // neighbourhood (16 to 96 cells). The solves are the two LLT::solveInPlace performs. As
        // before, a failed factorisation (a non-positive pivot) is not checked.
        Eigen::internal::llt_inplace<double, Eigen::Lower>::unblocked(K);
        alpha_block_->alpha = VecX::Ones(n);
        K.triangularView<Eigen::Lower>().solveInPlace(alpha_block_->alpha);
        K.triangularView<Eigen::Lower>().transpose().solveInPlace(alpha_block_->alpha);
        if(!clean_behind)
        {
            map_->cellToClean(getIndex());
        }
    }
    unlockCell();
}

MatX Cell::getNeighborPts(bool with_count)
{
    std::unordered_set<Cell*> neighbors;
    getNeighbors(neighbors);
    MatX pts(neighbors.size(), (with_count ? 4 : 3));
    int i = 0;
    for(auto& neighbor : neighbors)
    {
        pts.block(i, 0, 1, 3) = neighbor->getPt().transpose();
        if (with_count)
        {
            pts(i, 3) = neighbor->getCount();
        }
        i++;
    }
    return pts;
}



MatX Cell::kernelRQSelf(const MatX& X) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    const int n = X.rows();
    MatX K(n, n);
    for(int i = 0; i < n; i++)
    {
        // The diagonal is the kernel at zero distance, which the rational quadratic puts at 1
        K(i, i) = 1.0;
        for(int j = i + 1; j < n; j++)
        {
            double temp = 1.0 + ((X.row(i) - X.row(j)).squaredNorm()*hp.inv_2_beta_l_2);
            const double k = 1.0/(temp*temp);
            K(i, j) = k;
            K(j, i) = k;
        }
    }
    return K;
}

void Cell::kernelRQSelf(const Eigen::Matrix<double, Eigen::Dynamic, 3>& X, Eigen::Ref<MatX> K) const
{
    // Lower triangle only, a column at a time: the column of K and the coordinates of the other
    // points are then contiguous, and the inner loop (no reduction) runs on vector instructions
    const double c = map_->cell_hyperparameters.inv_2_beta_l_2;
    const int n = X.rows();
    const double* x = X.col(0).data();
    const double* y = X.col(1).data();
    const double* z = X.col(2).data();
    for(int i = 0; i < n; i++)
    {
        double* k = K.col(i).data();
        // The diagonal is the kernel at zero distance, which the rational quadratic puts at 1
        k[i] = 1.0;
        const double xi = x[i];
        const double yi = y[i];
        const double zi = z[i];
        for(int j = i + 1; j < n; j++)
        {
            const double dx = xi - x[j];
            const double dy = yi - y[j];
            const double dz = zi - z[j];
            const double temp = 1.0 + (dx*dx + dy*dy + dz*dz)*c;
            k[j] = 1.0/(temp*temp);
        }
    }
}

MatX Cell::kernelRQ(const MatX& X1, const MatX& X2) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    MatX K(X1.rows(), X2.rows());
    for(int i = 0; i < X1.rows(); i++)
    {
        for(int j = 0; j < X2.rows(); j++)
        {
            double temp = 1.0 + ((X1.row(i) - X2.row(j)).squaredNorm()*hp.inv_2_beta_l_2);
            K(i, j) = 1.0/(temp*temp);
        }
    }
    return K;
}



std::tuple<MatX, MatX, MatX, MatX> Cell::kernelRQAndDiff(const MatX& X1, const MatX& X2)
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    MatX K(X1.rows(), X2.rows());
    MatX K_diff_1(X1.rows(), X2.rows());
    MatX K_diff_2(X1.rows(), X2.rows());
    MatX K_diff_3(X1.rows(), X2.rows());
    for(int i = 0; i < X1.rows(); i++)
    {
        for(int j = 0; j < X2.rows(); j++)
        {
            double dist2 = (X1.row(i) - X2.row(j)).squaredNorm();
            Vec3 diff = X2.row(j) - X1.row(i);
            double temp = 1.0+(dist2*hp.inv_2_beta_l_2);
            double k = 1.0/(temp*temp);
            K(i, j) = k;
            temp = k/temp;
            K_diff_1(i, j) = diff[0]*hp.inv_lengthscale2*temp;
            K_diff_2(i, j) = diff[1]*hp.inv_lengthscale2*temp;
            K_diff_3(i, j) = diff[2]*hp.inv_lengthscale2*temp;
        }
    }
    return {K, K_diff_1, K_diff_2, K_diff_3};
}


double Cell::revertingRQ(const double& occ) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    if(occ <= 0)
    {
        return -1;
    }
    else if (occ >= 1)
    {
        return 0;
    }
    else
    {
        return std::sqrt((1.0/std::sqrt(occ) - 1) * hp.two_beta_l_2);
    }
}

std::pair<double, double> Cell::revertingRQAndDiff(const double& occ) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    if(occ <= 0)
    {
        return {1000, 0};
    }
    else if (occ >= 1)
    {
        return {0, 0};
    }
    else
    {
        double sqrt_occ = std::sqrt(occ);
        double dist = std::sqrt((1.0/sqrt_occ - 1)*hp.two_beta_l_2);
        double d_dist_d_occ = -hp.l2/(dist*occ*sqrt_occ);

        //double temp = (std::pow(occ, -hp.inv_beta) - 1) * hp.two_beta_l_2;
        //double dist = std::sqrt(temp);
        //double d_dist_d_occ = -hp.two_beta_l_2*std::pow(occ, -hp.inv_beta-1)*hp.inv_beta/(2.0*dist);

        return {dist, d_dist_d_occ};
    }
}


void Cell::testKernelAndRevert()
{
    std::cout << "Testing kernel and reverting function" << std::endl;
    // Create random points around the cell center
    int count_A = 10;
    int count_B = 1;
    MatX pts_A = MatX::Random(count_A, 3);
    MatX pts_B = MatX::Random(count_B, 3);
    auto [K, K_diff_1, K_diff_2, K_diff_3] = kernelRQAndDiff(pts_B, pts_A);
    std::cout << "K:\n" << K << std::endl;
    MatX K_diff_1_num(count_B, count_A);
    MatX K_diff_2_num(count_B, count_A);
    MatX K_diff_3_num(count_B, count_A);
    double eps = 1e-3;

    MatX pts_B_plus_1 = pts_B;
    pts_B_plus_1(0, 0) += eps;
    MatX pts_B_plus_2 = pts_B;
    pts_B_plus_2(0, 1) += eps;
    MatX pts_B_plus_3 = pts_B;
    pts_B_plus_3(0, 2) += eps;

    K_diff_1_num = (kernelRQ(pts_B_plus_1, pts_A) - K) / eps;
    K_diff_2_num = (kernelRQ(pts_B_plus_2, pts_A) - K) / eps;
    K_diff_3_num = (kernelRQ(pts_B_plus_3, pts_A) - K) / eps;

    std::cout << "K_diff_1:\n" << K_diff_1 << std::endl;
    std::cout << "K_diff_1_num:\n" << K_diff_1_num << std::endl;
    std::cout << "K_diff_2:\n" << K_diff_2 << std::endl;
    std::cout << "K_diff_2_num:\n" << K_diff_2_num << std::endl;
    std::cout << "K_diff_3:\n" << K_diff_3 << std::endl;
    std::cout << "K_diff_3_num:\n" << K_diff_3_num << std::endl;

    std::cout << "Max diff K diff 1: " << (K_diff_1 - K_diff_1_num).cwiseAbs().maxCoeff() << std::endl;
    std::cout << "Max diff K diff 2: " << (K_diff_2 - K_diff_2_num).cwiseAbs().maxCoeff() << std::endl;
    std::cout << "Max diff K diff 3: " << (K_diff_3 - K_diff_3_num).cwiseAbs().maxCoeff() << std::endl;


    int N = 10;
    VecX occs = VecX::Random(N).array().abs();
    VecX dists(N);
    VecX dists_2(N);
    VecX d_dists(N);
    VecX d_dists_num(N);
    eps = 1e-4;
    for(int i = 0; i < N; i++)
    {
        auto [dist, d_dist] = revertingRQAndDiff(occs(i));
        dists(i) = dist;
        d_dists(i) = d_dist;
        dists_2(i) = revertingRQ(occs(i)+eps);
        d_dists_num(i) = (dists_2(i) - dist) / eps;
    }
    std::cout << "occs:\n" << occs.transpose() << std::endl;
    std::cout << "dists:\n" << dists.transpose() << std::endl;
    std::cout << "dists_2:\n" << dists_2.transpose() << std::endl;
    std::cout << "d_dists:\n" << d_dists.transpose() << std::endl;
    std::cout << "d_dists_num:\n" << d_dists_num.transpose() << std::endl;
    std::cout << "Max diff d_dists: " << (d_dists - d_dists_num).cwiseAbs().maxCoeff() << std::endl;


    double test_dist = 0.8341;
    double test_occ = kernelRQ(Vec3(test_dist, 0, 0).transpose(), Vec3::Zero().transpose())(0,0);
    double test_dist_revert = revertingRQ(test_occ);
    std::cout << "Test dist: " << test_dist << ", test occ: " << test_occ << ", test dist revert: " << test_dist_revert << std::endl;

}



// Evaluate the GP occupancy at `pt` directly from the weights. Going through kernelRQ would build
// a 1xN kernel matrix and multiply it by alpha, allocating a temporary per intermediate result.
// Written on whole columns of the neighbour points, so that Eigen evaluates it a few neighbours at
// a time with vector instructions, its sum included (a loop sums one term after the other: the
// compiler may not reorder it into vector lanes without -ffast-math).
double Cell::occupancy(const Vec3& pt) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    const auto& nb = alpha_block_->neighbor_pts;
    const VecX& alpha = alpha_block_->alpha;
    const auto temp = 1.0 + ((nb.col(0).array() - pt[0]).square() + (nb.col(1).array() - pt[1]).square()
            + (nb.col(2).array() - pt[2]).square())*hp.inv_2_beta_l_2;
    return (alpha.array() / temp.square()).sum();
}

// Same as above, also accumulating the gradient of the occupancy. The kernel value and its three
// derivatives share the squared distance and a single division per neighbour, whose result is kept
// in a buffer of the thread's (the gradient takes three more sums over it).
std::pair<double, Vec3> Cell::occupancyAndGrad(const Vec3& pt) const
{
    const GPCellHyperparameters& hp = map_->cell_hyperparameters;
    const auto& nb = alpha_block_->neighbor_pts;
    const VecX& alpha = alpha_block_->alpha;
    const Eigen::Index n = nb.rows();
    thread_local std::vector<double> buffer;
    buffer.resize(n);
    Eigen::Map<Eigen::ArrayXd> inv_temp(buffer.data(), n);
    const auto dx = nb.col(0).array() - pt[0];
    const auto dy = nb.col(1).array() - pt[1];
    const auto dz = nb.col(2).array() - pt[2];
    inv_temp = 1.0/(1.0 + (dx.square() + dy.square() + dz.square())*hp.inv_2_beta_l_2);

    // k = 1/temp^2, and d/dpt of the rational quadratic kernel is a*(k/temp)*inv_lengthscale2 times
    // (neighbor - query)
    const double occ = (alpha.array()*inv_temp.square()).sum();
    const auto g = alpha.array()*inv_temp.cube()*hp.inv_lengthscale2;
    const Vec3 occ_grad((dx*g).sum(), (dy*g).sum(), (dz*g).sum());
    return {occ, occ_grad};
}

double Cell::getDist(const Vec3& pt)
{
    computeAlpha();
    double occ = occupancy(pt);
    if (occ < 0)
    {
        return (pt - getPt()).norm();
    }
    double dist = revertingRQ(occ);
    if (dist < 0)
    {
        return (pt - getPt()).norm();
    }
    return dist;
}

std::pair<double, Vec3> Cell::getDistAndGrad(const Vec3& pt)
{
    computeAlpha();
    auto [occ, occ_grad] = occupancyAndGrad(pt);
    if (occ <= 0)
    {
        Vec3 temp_vec = pt - getPt();
        double temp_dist = (temp_vec).norm();
        Vec3 temp_grad = temp_vec / temp_dist;
        return {temp_dist, temp_grad};
    }
    //double dist = revertingRQ(occ);
    auto[dist, d_dist_d_occ] = revertingRQAndDiff(occ);
    if (dist < 0)
    {
        Vec3 temp_vec = pt - getPt();
        double temp_dist = (temp_vec).norm();
        Vec3 temp_grad = temp_vec / temp_dist;
        return {temp_dist, temp_grad};
    }
    return {dist, d_dist_d_occ*occ_grad};
}


std::vector<Vec3> Cell::getNormals(const std::vector<Vec3>& pts, bool clean_behind)
{
    std::vector<Vec3> normals(pts.size());
    for(size_t i = 0; i < pts.size(); i++)
    {
        Vec3 occ_grad;
        {
            computeAlpha(clean_behind);
            occ_grad = occupancyAndGrad(pts[i]).second;
        }

        normals[i] = occ_grad.normalized();

        if(clean_behind)
        {
            resetAlpha();
        }
    }
    return normals;
}
        

double Cell::getUncertaintyProxy(){
    computeAlpha();
    return std::abs(alpha_block_->alpha.sum() - map_->cell_hyperparameters.uncertainty_proxy_calib);
}






GridIndex IntensityPointMap::key(const Vec3& p)
{
    return GridIndex((int)std::floor(p[0]/kIntensityGridCell), (int)std::floor(p[1]/kIntensityGridCell), (int)std::floor(p[2]/kIntensityGridCell));
}

void IntensityPointMap::clear()
{
    cells_.clear();
    pending_cells_.clear();
    size_ = 0;
    scan_ = 0;
}

IntensityPointMap::Entry* IntensityPointMap::within(const Vec3& p)
{
    // The cells the ball of kIntensityMinSpacing around p reaches (one to eight)
    const GridIndex lo = key(p - Vec3::Constant(kIntensityMinSpacing));
    const GridIndex hi = key(p + Vec3::Constant(kIntensityMinSpacing));
    const double spacing2 = kIntensityMinSpacing*kIntensityMinSpacing;
    for(int x = std::get<0>(lo); x <= std::get<0>(hi); ++x)
    {
        for(int y = std::get<1>(lo); y <= std::get<1>(hi); ++y)
        {
            for(int z = std::get<2>(lo); z <= std::get<2>(hi); ++z)
            {
                const auto it = cells_.find(GridIndex(x, y, z));
                if(it == cells_.end())
                {
                    continue;
                }
                for(Entry& e : it->second)
                {
                    if((e.p - p).squaredNorm() < spacing2)
                    {
                        return &e;
                    }
                }
            }
        }
    }
    return nullptr;
}

bool IntensityPointMap::insert(const Vec3& p)
{
    if(within(p) != nullptr)
    {
        return false;
    }
    cells_[key(p)].push_back({p, -1, scan_});
    ++size_;
    return true;
}

void IntensityPointMap::addScan(const std::vector<Vec3>& pts, const int min_consecutive_scans)
{
    ++scan_;
    for(const Vec3& p : pts)
    {
        Entry* e = within(p);
        if(e == nullptr)
        {
            const GridIndex k = key(p);
            const bool confirmed = (min_consecutive_scans <= 1);
            cells_[k].push_back({p, confirmed ? -1 : 1, scan_});
            ++size_;
            if(!confirmed)
            {
                pending_cells_.insert(k);
            }
        }
        else if((e->run > 0) && (e->last_scan != scan_))
        {
            // Seen in the scan after its last one (pending entries not seen in a scan are removed then)
            ++e->run;
            e->last_scan = scan_;
        }
    }
    // The buffer of pending entries: removed without a feature in this scan, confirmed once their run is long enough
    std::vector<GridIndex> done;
    for(const GridIndex& k : pending_cells_)
    {
        const auto it = cells_.find(k);
        if(it == cells_.end())
        {
            done.push_back(k);
            continue;
        }
        auto& v = it->second;
        bool still_pending = false;
        size_t kept = 0;
        for(size_t i = 0; i < v.size(); ++i)
        {
            Entry& e = v[i];
            if(e.run > 0)
            {
                if(e.last_scan != scan_)
                {
                    --size_;
                    continue;
                }
                if(e.run >= min_consecutive_scans)
                {
                    e.run = -1;
                }
                else
                {
                    still_pending = true;
                }
            }
            v[kept++] = e;
        }
        v.resize(kept);
        if(v.empty())
        {
            cells_.erase(it);
        }
        if(!still_pending)
        {
            done.push_back(k);
        }
    }
    for(const GridIndex& k : done)
    {
        pending_cells_.erase(k);
    }
}

std::pair<double, Vec3> IntensityPointMap::nearest(const Vec3& q) const
{
    // Shells of cells at Chebyshev distance 0, 1, ... from the query's cell: after shell k, every point not yet seen is
    // further than k cells (k*kIntensityGridCell, minus the query's offset in its cell), so the search stops once the
    // best distance is below that, or past kIntensityNnMaxDist
    const GridIndex k = key(q);
    const int kx = std::get<0>(k), ky = std::get<1>(k), kz = std::get<2>(k);
    const int max_shell = (int)std::ceil(kIntensityNnMaxDist/kIntensityGridCell) + 1;
    double best2 = kIntensityNnMaxDist*kIntensityNnMaxDist;
    const Vec3* best = nullptr;
    for(int r = 0; r <= max_shell; ++r)
    {
        for(int dx = -r; dx <= r; ++dx)
        {
            for(int dy = -r; dy <= r; ++dy)
            {
                for(int dz = -r; dz <= r; ++dz)
                {
                    if((std::abs(dx) != r) && (std::abs(dy) != r) && (std::abs(dz) != r))
                    {
                        continue; // Inside the shell: already seen
                    }
                    const auto it = cells_.find(GridIndex(kx + dx, ky + dy, kz + dz));
                    if(it == cells_.end())
                    {
                        continue;
                    }
                    for(const Entry& e : it->second)
                    {
                        const double d2 = (q - e.p).squaredNorm();
                        if(d2 < best2)
                        {
                            best2 = d2;
                            best = &e.p;
                        }
                    }
                }
            }
        }
        // The points of the next shells are at least r cells away from the query's cell, so at least
        // r*kIntensityGridCell from the query
        const double reach = r*kIntensityGridCell;
        if(best2 <= reach*reach)
        {
            break;
        }
    }
    if(best == nullptr)
    {
        return {kIntensityNnMaxDist, Vec3::Zero()};
    }
    const double d = std::sqrt(best2);
    return {d, (d > 1e-12) ? Vec3((q - *best)/d) : Vec3::Zero()};
}

void IntensityPointMap::eraseInBox(const Vec3& lo, const Vec3& hi)
{
    const GridIndex k0 = key(lo);
    const GridIndex k1 = key(hi);
    for(int x = std::get<0>(k0); x <= std::get<0>(k1); ++x)
    {
        for(int y = std::get<1>(k0); y <= std::get<1>(k1); ++y)
        {
            for(int z = std::get<2>(k0); z <= std::get<2>(k1); ++z)
            {
                const auto it = cells_.find(GridIndex(x, y, z));
                if(it == cells_.end())
                {
                    continue;
                }
                auto& v = it->second;
                const size_t before = v.size();
                v.erase(std::remove_if(v.begin(), v.end(), [&](const Entry& e) {
                    return (e.p.array() >= lo.array()).all() && (e.p.array() < hi.array()).all();
                }), v.end());
                size_ -= before - v.size();
                if(v.empty())
                {
                    cells_.erase(it);
                }
            }
        }
    }
}

std::vector<Vec3> IntensityPointMap::points(const bool confirmed_only) const
{
    std::vector<Vec3> out;
    out.reserve(size_);
    for(const auto& [k, v] : cells_)
    {
        for(const Entry& e : v)
        {
            if(!confirmed_only || (e.run < 0))
            {
                out.push_back(e.p);
            }
        }
    }
    return out;
}

size_t IntensityPointMap::numPending() const
{
    size_t n = 0;
    for(const GridIndex& k : pending_cells_)
    {
        const auto it = cells_.find(k);
        if(it != cells_.end())
        {
            for(const Entry& e : it->second)
            {
                n += (e.run > 0) ? 1 : 0;
            }
        }
    }
    return n;
}


MapDistField::MapDistField(const MapDistFieldOptions& options, GpMapPublisher* publisher, const bool with_intensity_field)
    : cell_size_(options.cell_size)
    , inv_cell_size_(1.0/options.cell_size)
    , cell_size_f_((float)options.cell_size)
    , half_cell_size_f_((float)options.cell_size/2.0)
    , opt_(options)
    , publisher_(publisher)
    , cell_hyperparameters(options.gp_lengthscale < 0 ? 2.0*options.cell_size : options.gp_lengthscale, options.gp_sigma_z, options.use_voxel_weights)
    , num_threads_(options.num_threads)
    , cells_(options.cell_size)
{
    // One staging list per thread of the OpenMP regions that build weight blocks, and a guaranteed
    // slot 0 for the calls made outside any of them (the calibration below is one of those). Sized
    // before it, since it builds a block.
    staged_cells_.resize(std::max(1, num_threads_));

    calibrateUncertaintyProxy();

    if(with_intensity_field)
    {
        if(kIntensityPointMap)
        {
            intensity_.reset(new IntensityPointMap());
            small_edge_toward_.reset(new IntensityPointMap());
            small_edge_away_.reset(new IntensityPointMap());
        }
        else
        {
            MapDistFieldOptions intensity_options = options;
            intensity_options.free_space_carving = false;
            intensity_field_.reset(new MapDistField(intensity_options, nullptr, false));
        }
    }
}

MapDistField::~MapDistField()
{
    cells_.forEach([](const vdb::VoxelCoord&, CellPtr cell, bool) { delete cell; });
}

void MapDistField::clear()
{
    cells_.forEach([](const vdb::VoxelCoord&, CellPtr cell, bool) { delete cell; });
    cells_.clear();
    free_space_cells_.clear();
    if(intensity_)
    {
        intensity_->clear();
    }
    for(IntensityPointMap* m : {small_edge_toward_.get(), small_edge_away_.get()})
    {
        if(m != nullptr)
        {
            m->clear();
        }
    }
    if(intensity_field_)
    {
        intensity_field_->clear();
    }
    path_length_ = 0.0;
    scan_counter_ = -1;
    prev_scan_.clear();
    prev_pose_ = Mat4::Identity();
    cells_to_clean_.clear();
    for(auto& thread_cells : staged_cells_)
    {
        thread_cells.clear();
    }
    travel_since_sweep_ = 0.0;
    has_sweep_position_ = false;
    last_sweep_position_ = Vec3::Zero();
}


void MapDistField::calibrateUncertaintyProxy()
{
    // Create a latice of points around 0 on the x y plane
    std::vector<Pointd> latice_points;
    double spacing = cell_size_ / 5.0;
    double max_range = cell_size_ * 5.0;
    double offset = opt_.min_range + 1.0;
    double save_min_range = opt_.min_range;
    opt_.min_range = 0.0; // To make sure all points are added
    for(double x = -max_range; x <= max_range; x += spacing)
    {
        for(double y = -max_range; y <= max_range; y += spacing)
        {
            latice_points.push_back(Pointd(x+offset, y, 0.0, 0.0));
            latice_points.back().type = 1;
        }
    }
    // Add the points to the map at time 0
    Mat4 pose = Mat4::Identity();
    addPts(latice_points, pose);
    // Query the alpha values for the cell at the origin
    CellPtr origin_cell = getClosestCell(Vec3(offset, 0.0, 0.0));
    VecX alpha = origin_cell->getAlpha();
    cell_hyperparameters.uncertainty_proxy_calib = alpha.sum();

    // Clear the map
    clear();
    opt_.min_range = save_min_range;
}

// Numerical floor on the standard deviation of a distance residual (meters). Not a model of the map
// uncertainty, which is taken as exact: it only keeps the Mahalanobis distance of a point with a
// vanishing covariance finite.
const double kMinPointStd = 1e-6;
// Below that gradient norm the distance field has no usable direction to project the covariance onto
const double kMinGradNorm = 1e-9;

// Inverse of the standard deviation of the distance residual of each point, obtained by propagating
// the position covariance of the point through the distance field query.
//
// The residual of a point is the scalar distance d(p) to the surface, so a position covariance
// propagates to first order as var(d) = grad_d^T Sigma_w grad_d, with Sigma_w = R Sigma R^T the
// covariance in the map frame. The distance field being eikonal, grad_d/||grad_d|| is the surface
// normal, so this is the covariance projected onto the normal: only the component of the position
// uncertainty along the normal moves the residual, the component tangent to the surface does not.
// That is exactly the behaviour wanted for triangulated landmarks, whose uncertainty is large along
// the viewing ray: a surface seen head-on down-weights the point, a surface seen at grazing incidence
// barely does.
//
// The projection depends on the pose, through the rotation of the covariance and through the normal
// itself. It is refreshed at every evaluation point of the solver by PointCovarianceCallback, or held
// at the pose given as prior when `point_covariances_per_iteration` is off.
void MapDistField::computePointInvStd(const std::vector<Pointd>& pts, const std::vector<Mat3>& pts_cov, const Mat4& pose, const bool use_field, std::vector<double>& inv_std, const double scan_scale)
{
    const Mat3 rot = pose.block<3,3>(0,0);
    const Vec3 pos = pose.block<3,1>(0,3);
    // Scaling a point by s scales its covariance by s^2, and the field has to be queried where the
    // scaled point actually is
    const double variance_scale = scan_scale*scan_scale;
    inv_std.assign(pts.size(), 1.0);
    #pragma omp parallel for num_threads(num_threads_)
    for(size_t i = 0; i < pts.size(); i++)
    {
        const Vec3 grad = queryDistFieldAndGrad(rot*(scan_scale*pts[i].vec3()) + pos, use_field, pts[i].type).second;
        const double grad_norm = grad.norm();
        double variance;
        if(grad_norm > kMinGradNorm)
        {
            // The normal is brought back in the frame of the points, so that the covariance does not
            // have to be rotated: n^T (R Sigma R^T) n = (R^T n)^T Sigma (R^T n)
            const Vec3 normal = rot.transpose()*(grad/grad_norm);
            variance = normal.dot(pts_cov[i]*normal);
        }
        else
        {
            // No direction to project onto (no cell anywhere near the point): fall back on the
            // direction agnostic mean variance
            variance = pts_cov[i].trace()/3.0;
        }
        inv_std[i] = 1.0/std::max(std::sqrt(std::max(variance_scale*variance, 0.0)), kMinPointStd);
    }
}

void PointCovarianceCallback::PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point)
{
    (void)evaluate_jacobians;
    if(!new_evaluation_point)
    {
        // Same point as the previous evaluation, the scaling still holds
        return;
    }
    // The optimised variable is a correction applied on top of the prior, the same composition as the
    // pose registerPts returns
    Mat4 correction = Mat4::Identity();
    correction.block<3,3>(0,0) = expMap(pose_correction_.segment<3>(3));
    correction.block<3,1>(0,3) = pose_correction_.segment<3>(0);
    const double scan_scale = (scan_scale_ != nullptr) ? *scan_scale_ : 1.0;
    map_->computePointInvStd(pts_, pts_cov_, prior_*correction, use_field_, inv_std_, scan_scale);
}

void MapDistField::setScanObservability(const std::vector<Vec3>& directions, const std::vector<double>& eigenvalues)
{
    weak_directions_.clear();
    weak_weights_.clear();
    for(size_t k = 0; (k < directions.size()) && (k < eigenvalues.size()); ++k)
    {
        const double weakness = std::clamp(1.0 - eigenvalues[k]/kWeakDirectionEigenvalue, 0.0, 1.0);
        const double norm = directions[k].norm();
        if((weakness > 0.0) && (norm > 1e-9))
        {
            weak_directions_.push_back(directions[k]/norm);
            weak_weights_.push_back(weakness);
        }
    }
}


Mat4 MapDistField::registerPts(const std::vector<Pointd>& pts, const Mat4& pose, const int64_t current_time, const bool approximate, const double loss_scale, const int max_iterations, GravityFactorFunctor* gravity_factor, const std::vector<Mat3>& pts_cov, const bool disable_odom_prior, Mat6* correction_cov)
{
    if(current_time != last_time_register_)
    {
        // A GP weight block only goes stale when the map changes, and registering does not change
        // it: `addPts` moves the centroids the blocks were fitted to, and it releases them itself.
        // Cleaning here as well meant every cell the registration touched was rebuilt on the next
        // scan even when the map had not moved at all, which is what a localization run does: it
        // never calls `addPts`, so its blocks stay valid for the whole run. Nothing releases them
        // there, so the eviction below is what bounds the memory instead.
        evictFarAlphas(pose.block<3,1>(0,3));
        if(intensity_field_)
        {
            intensity_field_->evictFarAlphas(pose.block<3,1>(0,3));
        }
    }
    Vec6 pose_correction_state = Vec6::Zero();

    // Scale of the scan, its own parameter block so that the pose block, its manifold and the priors
    // acting on it are left untouched. It starts from the estimate of the previous registration, which
    // is also what the prior below holds it to.
    const bool use_scale = opt_.use_scale_optimization;
    double scale_state = scale_;

    int num_neighbors_save = num_neighbors_;
    num_neighbors_ = 1;
    const int intensity_num_neighbors_save = intensity_field_ ? intensity_field_->num_neighbors_ : 0;
    if(intensity_field_)
    {
        intensity_field_->num_neighbors_ = 1;
    }

    // Per-point Mahalanobis scaling of the distance residuals, empty when the covariances are not
    // used. It is filled here so that the very first evaluation has it, and refreshed at every
    // evaluation point of the solver by the callback below.
    std::vector<double> inv_std;
    std::unique_ptr<PointCovarianceCallback> point_covariance_callback;
    if(opt_.use_point_covariances)
    {
        if(pts_cov.size() != pts.size())
        {
            std::cout << "MapDistField::registerPts: Warning: use_point_covariances is set but the scan carries " << pts_cov.size() << " covariances for " << pts.size() << " points. Registering without them." << std::endl;
        }
        else
        {
            computePointInvStd(pts, pts_cov, pose, !approximate, inv_std, scale_state);
            if(opt_.point_covariances_per_iteration)
            {
                point_covariance_callback = std::make_unique<PointCovarianceCallback>(this, pts, pts_cov, pose, pose_correction_state, !approximate, inv_std, use_scale ? &scale_state : nullptr);
            }
        }
    }

    ceres::Problem::Options pb_options;
    pb_options.evaluation_callback = point_covariance_callback.get();
    ceres::Problem problem(pb_options);
    if(is_2d_)
    {
        ceres::SubsetManifold* manifold = new ceres::SubsetManifold(6, {2, 3, 4});
        problem.AddParameterBlock(pose_correction_state.data(), 6, manifold);

    }
    else
    {
        problem.AddParameterBlock(pose_correction_state.data(), 6);
    }

    if(use_scale)
    {
        problem.AddParameterBlock(&scale_state, 1);
        ceres::CostFunction* scale_prior_cost = new ceres::AutoDiffCostFunction<ScalePriorFunctor, 1, 1>(
                new ScalePriorFunctor(scale_, opt_.scale_prior_weight));
        problem.AddResidualBlock(scale_prior_cost, nullptr, &scale_state);
    }

    if(gravity_factor)
    {
        gravity_factor->setPoseBase(pose);
        ceres::CostFunction* gravity_factor_cost = new ceres::AutoDiffCostFunction<GravityFactorFunctor, 1, 6>(gravity_factor);
        problem.AddResidualBlock(gravity_factor_cost, nullptr, pose_correction_state.data());
    }

    // Keep the solution close to the pose given as prior (the odometry), instead of only starting
    // from it. The correction is what is optimised, so the prior is a zero-prior on it.
    // Skipped when the caller is recovering from a prior pose it does not trust: the prior is a
    // zero-prior on the correction, so it would pull the solution back onto that very pose.
    if(opt_.use_odom_prior && !disable_odom_prior)
    {
        ceres::CostFunction* odom_prior_cost = new ceres::AutoDiffCostFunction<OdomPriorFunctor, 6, 6>(
                new OdomPriorFunctor(opt_.odom_prior_weight_pos, opt_.odom_prior_weight_rot));
        problem.AddResidualBlock(odom_prior_cost, nullptr, pose_correction_state.data());
    }

    std::vector<double> weights(pts.size(), 1.0);
    if(opt_.use_temporal_weights)
    {
        // The map is looked up where each point is in the map frame at the prior pose, as the cost
        // function places it before any correction: p_world = R_prior*(s*p) + t_prior. The points
        // are given in the scan frame, and used to be looked up there, which only coincides with
        // the map frame around the starting pose.
        const Mat3 R_prior = pose.block<3,3>(0,0);
        const Vec3 t_prior = pose.block<3,1>(0,3);
        const double prior_scale = use_scale ? scale_state : 1.0;
        #pragma omp parallel for num_threads(num_threads_)
        for(size_t i = 0; i < pts.size(); i++)
        {
            weights[i] = getMinTime(R_prior*(prior_scale*pts[i].vec3()) + t_prior);
        }
        double min_time = std::numeric_limits<double>::max();
        for(size_t i = 0; i < pts.size(); i++)
        {
            min_time = std::min(min_time, weights[i]);
        }
        if(current_time - min_time <= 0)
        {
            std::cout << "MapDistField::registerPts: Warning: current_time <= min_time (probably something funky with points' timestamps). Using uniform weights." << std::endl;
            for(size_t i = 0; i < pts.size(); i++)
            {
                weights[i] = 1.0;
            }
        }
        else
        {
            double coeff = -9.0/(current_time - min_time);
            for(size_t i = 0; i < pts.size(); i++)
            {
                weights[i] = 10.0 + (weights[i] - min_time)*coeff;
            }
        }
    }

    // The small edges, only when they are queried in the map of their side (they fall back on this one otherwise)
    for(size_t i = 0; i < pts.size(); i++)
    {
        if((smallEdgeMap(pts[i].type) != nullptr) && hasPointMap(pts[i].type))
        {
            weights[i] *= kSmallEdgeFieldWeight;
        }
    }
    // Only when they are queried in the intensity field (they fall back on this one otherwise)
    if(hasIntensityField())
    {
        for(size_t i = 0; i < pts.size(); i++)
        {
            if(pts[i].type == kIntensityFeature)
            {
                weights[i] *= kIntensityFieldWeight;
            }
        }
        // The count of the nearest cell of the intensity field (see kIntensityCountFull)
        if(!kIntensityPointMap && intensity_field_ && (kIntensityCountFull > 0))
        {
            const Mat3 R_prior = pose.block<3,3>(0,0);
            const Vec3 t_prior = pose.block<3,1>(0,3);
            const double prior_scale = use_scale ? scale_state : 1.0;
            for(size_t i = 0; i < pts.size(); i++)
            {
                if(pts[i].type != kIntensityFeature)
                {
                    continue;
                }
                const CellPtr cell = intensity_field_->getClosestCell(R_prior*(prior_scale*pts[i].vec3()) + t_prior);
                const int count = (cell != nullptr) ? cell->getCount() : 0;
                weights[i] *= (double)std::min(count, kIntensityCountFull)/(double)kIntensityCountFull;
            }
        }
    }

    // Along the weak directions of the scan: less weight on the geometric residuals, more on the intensity
    // ones (see kWeakDirectionEigenvalue). The direction of each residual is taken once, at the prior pose
    if(kWeakDirectionWeighting && !weak_directions_.empty())
    {
        const Mat3 R_prior = pose.block<3,3>(0,0);
        const Vec3 t_prior = pose.block<3,1>(0,3);
        const double prior_scale = use_scale ? scale_state : 1.0;
        const bool intensity_field = hasIntensityField();
        #pragma omp parallel for num_threads(num_threads_)
        for(size_t i = 0; i < pts.size(); i++)
        {
            const Vec3 grad = queryDistFieldAndGrad(R_prior*(prior_scale*pts[i].vec3()) + t_prior, !approximate, pts[i].type).second;
            const double grad_norm = grad.norm();
            if(grad_norm <= kMinGradNorm)
            {
                continue;
            }
            // In the frame of the points, the one of the directions
            const Vec3 n = R_prior.transpose()*(grad/grad_norm);
            double align = 0.0;
            for(size_t k = 0; k < weak_directions_.size(); ++k)
            {
                const double c = n.dot(weak_directions_[k]);
                align += weak_weights_[k]*c*c;
            }
            align = std::min(align, 1.0);
            if(intensity_field && (pts[i].type == kIntensityFeature))
            {
                weights[i] *= 1.0 + kWeakIntensityGain*align;
            }
            else
            {
                weights[i] *= 1.0 - (1.0 - kWeakGeometricMinWeight)*align;
            }
        }
    }

    auto temp_pose = pose;

    ceres::Solver::Options options;
    options.linear_solver_type = ceres::DENSE_NORMAL_CHOLESKY;
    options.max_num_iterations = max_iterations;
    options.function_tolerance = 1e-4;
    options.minimizer_progress_to_stdout = false;


    // Optimization with openMP in the cost function
    bool use_loss = (loss_scale > 0.0);
    RegistrationCostFunction* cost_function = new RegistrationCostFunction(pts, temp_pose, this, weights, loss_scale, !approximate, use_loss, num_threads_, inv_std.empty() ? nullptr : &inv_std, use_scale);
    if(use_scale)
    {
        // The order has to match the parameter block sizes the cost function declares
        problem.AddResidualBlock(cost_function, NULL, pose_correction_state.data(), &scale_state);
    }
    else
    {
        problem.AddResidualBlock(cost_function, NULL, pose_correction_state.data());
    }


    ceres::Solver::Summary summary;
    ceres::Solve(options, &problem, &summary);
    //std::cout << summary.BriefReport() << std::endl;

    if(correction_cov)
    {
        // Six parameters: the dense SVD of the Jacobian is cheap next to the one evaluation of the
        // residuals it needs, and gives a pseudo-inverse when a direction is not constrained
        ceres::Covariance::Options cov_options;
        cov_options.algorithm_type = ceres::DENSE_SVD;
        cov_options.null_space_rank = -1;
        cov_options.num_threads = num_threads_;
        ceres::Covariance covariance(cov_options);
        const std::vector<std::pair<const double*, const double*>> blocks = {{pose_correction_state.data(), pose_correction_state.data()}};
        correction_cov->setConstant(std::numeric_limits<double>::quiet_NaN());
        if(covariance.Compute(blocks, &problem))
        {
            Eigen::Matrix<double, 6, 6, Eigen::RowMajor> cov_rm;
            covariance.GetCovarianceBlock(pose_correction_state.data(), pose_correction_state.data(), cov_rm.data());
            *correction_cov = cov_rm;
        }
    }


    Mat3 R = expMap(pose_correction_state.segment<3>(3));
    Vec3 pos = pose_correction_state.segment<3>(0);


    Mat4 pose_correction = Mat4::Identity();
    pose_correction.block<3,3>(0,0) = R;
    pose_correction.block<3,1>(0,3) = pos;

    num_neighbors_ = num_neighbors_save;
    if(intensity_field_)
    {
        intensity_field_->num_neighbors_ = intensity_num_neighbors_save;
    }
    last_time_register_ = current_time;
    if(use_scale)
    {
        scale_ = scale_state;
    }

    return temp_pose*pose_correction;
}




void MapDistField::cellToClean(const GridIndex& index)
{
    // No lock: each thread of the surrounding OpenMP region appends to its own list, and
    // `mergeStagedCells` folds them in once the region is over. A cell builds its block at most
    // once per scan, so the lists cannot hold the same index twice.
    const int thread_id = omp_get_thread_num();
    if((thread_id < 0) || (thread_id >= (int)staged_cells_.size()))
    {
        // Outside any parallel region, or more threads than the map was sized for
        staged_cells_[0].push_back(index);
        return;
    }
    staged_cells_[thread_id].push_back(index);
}

void MapDistField::mergeStagedCells()
{
    for(auto& thread_cells : staged_cells_)
    {
        if(thread_cells.empty())
        {
            continue;
        }
        cells_to_clean_.insert(thread_cells.begin(), thread_cells.end());
        thread_cells.clear();
    }
}

void MapDistField::cleanCells()
{
    clean_mutex_.lock();
    mergeStagedCells();
    for(auto& index : cells_to_clean_)
    {
        CellPtr cell = cells_.find(std::get<0>(index), std::get<1>(index), std::get<2>(index));
        if(cell == nullptr)
        {
            continue;
        }
        cell->resetAlpha();
    }
    cells_to_clean_.clear();
    clean_mutex_.unlock();
}

void MapDistField::evictFarAlphas(const Vec3& position)
{
    if(!has_sweep_position_)
    {
        has_sweep_position_ = true;
        last_sweep_position_ = position;
    }
    else
    {
        travel_since_sweep_ += (position - last_sweep_position_).norm();
        last_sweep_position_ = position;
    }

    clean_mutex_.lock();
    mergeStagedCells();

    // The optional size cap is checked every scan, the range sweep only every
    // `kAlphaSweepTravelDistance`. They cover different cases: the range sweep bounds a trajectory
    // that travels, the cap bounds a map that fits within `kMaxAlphaRange` and so never trips it.
    const size_t max_alpha_cells = (opt_.max_num_alpha_cells < 0)
        ? std::numeric_limits<size_t>::max()
        : static_cast<size_t>(opt_.max_num_alpha_cells);
    const bool over_budget = cells_to_clean_.size() > max_alpha_cells;
    const bool sweep_range = travel_since_sweep_ >= kAlphaSweepTravelDistance;
    if(!over_budget && !sweep_range)
    {
        clean_mutex_.unlock();
        return;
    }
    if(sweep_range)
    {
        travel_since_sweep_ = 0.0;
    }

    // `cells_to_clean_` is the set of cells currently holding an alpha block, so it is also the set
    // to evict from. It is keyed on the grid index, which gives the cell centre arithmetically
    // through `getCenterPt`: the cells that are kept are never dereferenced, and an index whose cell
    // has been carved away in the meantime simply fails the lookup.
    double range_2 = sweep_range ? (kMaxAlphaRange*kMaxAlphaRange)
                                 : std::numeric_limits<double>::max();
    if(over_budget)
    {
        // Keep the `max_alpha_cells` closest blocks: `nth_element` puts the cutoff distance in place
        // without sorting the rest.
        std::vector<double> distances;
        distances.reserve(cells_to_clean_.size());
        for(const auto& index : cells_to_clean_)
        {
            distances.push_back((getCenterPt(index) - position).squaredNorm());
        }
        std::nth_element(distances.begin(), distances.begin() + max_alpha_cells, distances.end());
        range_2 = std::min(range_2, distances[max_alpha_cells]);
    }

    std::vector<GridIndex> to_evict;
    for(const auto& index : cells_to_clean_)
    {
        if((getCenterPt(index) - position).squaredNorm() >= range_2)
        {
            to_evict.push_back(index);
        }
    }
    for(const auto& index : to_evict)
    {
        CellPtr cell = cells_.find(std::get<0>(index), std::get<1>(index), std::get<2>(index));
        if(cell != nullptr)
        {
            cell->resetAlpha();
        }
        cells_to_clean_.erase(index);
    }
    clean_mutex_.unlock();
}


std::pair<ankerl::unordered_dense::set<GridIndex>, std::vector<bool> > MapDistField::getFreeSpaceCellsToRemove(const std::vector<Pointd>& scan, const std::vector<Vec3>& map_pts, const Mat4& pose_scan, const Mat4& pose_map)
{
    // Overall this function creates an image like structure of the scan points and then checks which map points are in the free space of the scan.
    // It returns the map points that are in the free space and a mask indicating which points in the map_pts vector should be removed.

    // Define the angular resolution for the image like structure
    const double ang_res = 0.02;
    const double ang_res_inv = 1.0/ang_res;

    // Get the min and max elevation and azimuth indices
    int min_el_idx = std::numeric_limits<int>::max();
    int max_el_idx = std::numeric_limits<int>::lowest();
    int min_az_idx = std::numeric_limits<int>::max();
    int max_az_idx = std::numeric_limits<int>::lowest();
    // Take the opportunity to store the indices and range, and if the points are valid
    std::vector<std::tuple<int, int, double> > raw_indices(scan.size());
    std::vector<bool> valid_pts(scan.size(), true);
    int valid_count = 0;
    for(size_t i = 0; i < scan.size(); i++)
    {
        if(!std::isfinite(scan[i].x) || !std::isfinite(scan[i].y) || !std::isfinite(scan[i].z))
        {
            valid_pts[i] = false;
            continue;
        }
        float range = scan[i].vec3f().norm();
        if( (range < opt_.min_range) || (range > opt_.max_range)) 
        {
            valid_pts[i] = false;
            continue;
        }
        Vec3 polar = toPolar(scan[i].vec3());
        int el_idx = std::floor(polar[1]*ang_res_inv);
        int az_idx = std::floor(polar[2]*ang_res_inv);
        min_el_idx = std::min(min_el_idx, el_idx);
        max_el_idx = std::max(max_el_idx, el_idx);
        min_az_idx = std::min(min_az_idx, az_idx);
        max_az_idx = std::max(max_az_idx, az_idx);
        raw_indices[i] = {el_idx, az_idx, polar[0]};
        valid_count++;
    }

    // Prepare the output variables
    ankerl::unordered_dense::set<GridIndex> map_pts_to_remove;
    std::vector<bool> mask_remove(map_pts.size(), false);

    // If there are valid points
    if (valid_count > 0)
    {
        
        // Create the image like structure and fill it with the minimum distance in each cell
        int nb_el = max_el_idx - min_el_idx + 1;
        int nb_az = max_az_idx - min_az_idx + 1;
        std::vector<std::vector<double> > dists(nb_el, std::vector<double>(nb_az, -1));
        for(size_t i = 0; i < scan.size(); i++)
        {
            if(!valid_pts[i]) continue;
            auto [el_idx, az_idx, r] = raw_indices[i];
            if((el_idx - min_el_idx < 1) || (el_idx - min_el_idx >= nb_el-1)) continue;
            double cell_dist = dists[el_idx-min_el_idx][az_idx-min_az_idx];
            if(cell_dist < 0)
            {
                dists[el_idx-min_el_idx][az_idx-min_az_idx] = r;
            }
            else
            {
                dists[el_idx-min_el_idx][az_idx-min_az_idx] = std::min(cell_dist, r);
            }
        }

        // Check the neighbor pixels and keep the minimum distance of every 3x3 neighborhood
        std::vector<std::vector<double> > dists_copy = dists;
        for(int el = 0; el < nb_el; el++)
        {
            for(int az = 0; az < nb_az; az++)
            {
                double min_dist = std::numeric_limits<double>::max();
                int count = 0;
                for(int i = std::max(0, el-1); i <= std::min(nb_el-1, el+1); i++)
                {
                    for(int j = std::max(0, az-1); j <= std::min(nb_az-1, az+1); j++)
                    {
                        min_dist = std::min(min_dist, dists_copy[i][j]);
                        count++;
                    }
                }
                if(count > 0)
                {
                    dists[el][az] = min_dist;
                }
                else
                {
                    dists[el][az] = -1;
                }
            }
        }

        
        // Transform the map points to the scan frame and get the indices in the image like structure
        Mat4 pose_inv = pose_scan.inverse() * pose_map;
        double dist_threshold = 1.0*cell_size_;
        double min_range_threshold = opt_.min_range + dist_threshold;
        for(size_t i = 0; i < map_pts.size(); i++)
        {
            const Vec3& pt = map_pts[i];
            Vec3 temp_pt = pose_inv.block<3,3>(0,0)*pt + pose_inv.block<3,1>(0,3);
            Vec3 polar = toPolar(temp_pt);
            int el_idx = std::floor(polar[1]*ang_res_inv) - min_el_idx;
            int az_idx = std::floor(polar[2]*ang_res_inv) - min_az_idx;
            if((el_idx < 0) || (el_idx >= nb_el)) continue;
            if((az_idx < 0) || (az_idx >= nb_az)) continue;

            if((dists[el_idx][az_idx] > 0) && (polar[0] > min_range_threshold) && (dists[el_idx][az_idx]-dist_threshold > polar[0]))
            {
                Vec3 world_pt = pose_map.block<3,3>(0,0)*pt + pose_map.block<3,1>(0,3);
                map_pts_to_remove.insert(getGridIndex(world_pt));
                mask_remove[i] = true;
            }
        }
    }
    return {map_pts_to_remove, mask_remove};
}


std::vector<Vec3> MapDistField::getNeighborPoints(const Vec3& pt, const double radius)
{
    // The free space carving collects every cell within its radius (tens of thousands of them at
    // 50 m) at every scan: the search writes into buffers kept across the calls rather than growing
    // new ones, and the output is sized once
    thread_local std::vector<CellPtr> cells;
    thread_local std::vector<double> dists;
    cells_.radius(pt.data(), radius, false, cells, dists);
    std::vector<Vec3> neighbors;
    neighbors.reserve(cells.size());
    for(const CellPtr cell : cells)
    {
        neighbors.push_back(cell->getPt());
    }

    return neighbors;
}


void MapDistField::addPts(const std::vector<Pointd>& pts, const Mat4& pose, const std::vector<double>& count)
{
    if(time_offset_ < 0.0)
    {
        time_offset_ = pts[0].t;
    }
    // Adding points moves the centroids the GP weight blocks were fitted to, so every block built
    // against the previous state of the map is now out of date. This is the only thing that
    // invalidates them, and a mapping run reaches it on every scan it processes, so the blocks are
    // only ever reused where this is not called at all, which is a localization run.
    cleanCells();
    if(intensity_field_)
    {
        intensity_field_->cleanCells();
    }

    if (pts.size() == 0)
    {
        return;
    }
    if(scan_counter_ < 0)
    {
        has_color_ = pts[0].has_color;
    }

    scan_counter_++;

    if(prev_scan_.size() > 0)
    {
        path_length_ += (prev_pose_.block<3,1>(0,3) - pose.block<3,1>(0,3)).norm();
    }


    std::vector<Pointd> pts_to_add;

    // Check if free space carving is enabled
    if(opt_.free_space_carving && count.size() == 0 && scan_counter_ > 0)
    {
        pts_to_add = freeSpaceCarving(pts, pose);

    }
    else
    {
        pts_to_add = pts;
    }

    prev_scan_ = pts;
    prev_pose_ = pose;


    // The intensity features kept by the checks below, in the frame of the scan, for the intensity
    // field (which applies the pose itself)
    std::vector<Pointd> intensity_pts;
    // The small edges of each side, in the map frame, for their point maps
    std::vector<Vec3> toward_pts, away_pts;

    // Project the points to the map frame
    double min_point_time = std::numeric_limits<double>::max();
    for (size_t i = 0; i < pts_to_add.size(); i++)
    {
        if(pts_to_add[i].type == kSkyPoint) continue;
        if(pts_to_add[i].type == kInvalidPoint) continue;
        
        min_point_time = std::min(min_point_time, (double)(pts_to_add[i].t));
        
        // Check if point is a number
        bool is_a_number = std::isfinite(pts_to_add[i].x) && std::isfinite(pts_to_add[i].y) && std::isfinite(pts_to_add[i].z);
        if(!is_a_number)
        {
            continue;
        }
        float range = pts_to_add[i].vec3f().norm();
        if( (range < opt_.min_range) || (range > opt_.max_range))
        {
            continue;
        }

        Vec3 temp_pt = pose.block<3,3>(0,0)*pts_to_add[i].vec3() + pose.block<3,1>(0,3);

        GridIndex index = getGridIndex(temp_pt);

        if(free_space_cells_.count(index) > 0)
        {
            continue;
        }

        if((intensity_ || intensity_field_) && (pts_to_add[i].type == kIntensityFeature))
        {
            intensity_pts.push_back(pts_to_add[i]);
            if(!intensity_in_surface_)
            {
                continue;
            }
        }
        if(smallEdgeMap(pts_to_add[i].type) != nullptr)
        {
            ((pts_to_add[i].type == kSmallEdgeToward) ? toward_pts : away_pts).push_back(temp_pt);
            if(!intensity_in_surface_)
            {
                continue;
            }
        }

        const int x = std::get<0>(index), y = std::get<1>(index), z = std::get<2>(index);
        CellPtr cell_ptr = cells_.find(x, y, z);
        if(cell_ptr == nullptr)
        {
            cell_ptr = new Cell(temp_pt, ((pts_to_add[i].t)-time_offset_)*1e-9, this, pts_to_add[i].i);
            if(count.size() > 0)
            {
                cell_ptr->setCount(count[i]);
            }
            cells_.insert(x, y, z, cell_ptr);
        }
        else
        {
            cell_ptr->addPt(temp_pt, pts_to_add[i].i);
        }

        // An edge cell is searched by its centre, like every cell (the edge octree this replaces held
        // the raw position of the edge point for the cells that already existed)
        if(opt_.edge_field && (pts_to_add[i].type == 2))
        {
            cells_.setEdge(x, y, z);
        }
    }

    // Into the intensity point map: a whole scan, through the buffer of pending points (see
    // IntensityPointMap::addScan); straight in when loading a map file (its points were kept already)
    if(intensity_)
    {
        const Mat3 R = pose.block<3,3>(0,0);
        const Vec3 t = pose.block<3,1>(0,3);
        if(!intensity_in_surface_)
        {
            for(const auto& p : intensity_pts)
            {
                intensity_->insert(R*p.vec3() + t);
            }
        }
        else
        {
            std::vector<Vec3> world;
            world.reserve(intensity_pts.size());
            for(const auto& p : intensity_pts)
            {
                world.push_back(R*p.vec3() + t);
            }
            intensity_->addScan(world, opt_.intensity_min_consecutive_scans);
        }
    }
    // Into the small edge point maps, as into the intensity one
    for(const auto& [m, side_pts] : {std::make_pair(small_edge_toward_.get(), &toward_pts), std::make_pair(small_edge_away_.get(), &away_pts)})
    {
        if(m == nullptr)
        {
            continue;
        }
        if(!intensity_in_surface_)
        {
            for(const Vec3& p : *side_pts)
            {
                m->insert(p);
            }
        }
        else
        {
            m->addScan(*side_pts, opt_.intensity_min_consecutive_scans);
        }
    }
    // addPts dereferences its first point before checking the size, so an empty set is not given
    if(intensity_field_ && !intensity_pts.empty())
    {
        intensity_field_->addPts(intensity_pts, pose);
    }
}


void MapDistField::eraseCell(const int x, const int y, const int z)
{
    if(cells_.find(x, y, z) != nullptr)
    {
        delete cells_.erase(x, y, z);
    }
}


std::vector<Pointd> MapDistField::freeSpaceCarving(const std::vector<Pointd>& pts, const Mat4& pose)
{

    // Get the map points that are in the carving radius
    std::vector<Vec3> map_points = getNeighborPoints(pose.block<3,1>(0,3), opt_.free_space_carving_radius);

    auto [map_pts_to_remove, mask_map_remove] = getFreeSpaceCellsToRemove(pts, map_points, pose, Mat4::Identity());

    std::vector<bool> temp_mask_remove;
    if((prev_scan_.size() > 0))
    {
        int nb_points_to_remove = map_pts_to_remove.size();
        std::vector<Vec3> current_map_points;
        current_map_points.reserve(pts.size());
        for(auto& pt : pts)
        {
            current_map_points.push_back(pt.vec3());
        }
        auto [current_pts_to_remove, mask_current_remove] = getFreeSpaceCellsToRemove(prev_scan_, current_map_points, prev_pose_, pose);
        // Ugly copy, can be revised
        temp_mask_remove = mask_current_remove;


        std::vector<Vec3> prev_map_points;
        prev_map_points.reserve(prev_scan_.size());
        for(auto& pt : prev_scan_)
        {
            prev_map_points.push_back(pt.vec3());
        }
        auto [prev_pts_to_remove, mask_prev_remove] = getFreeSpaceCellsToRemove(pts, prev_map_points, pose, prev_pose_);
        for(auto& pt : prev_pts_to_remove)
        {
            map_pts_to_remove.insert(pt);
        }
    }

    std::vector<Pointd> pts_to_add;
    pts_to_add.reserve(pts.size());
    if(temp_mask_remove.size() > 0)
    {
        for(size_t i = 0; i < temp_mask_remove.size(); i++)
        {
            if(!temp_mask_remove[i])
            {
                pts_to_add.push_back(pts[i]);
            }
        }
    }
    else
    {
        pts_to_add = pts;
    }


    // Remove the points from the map
    std::vector<CellPtr> nearest;
    std::vector<double> nearest_dists;
    std::vector<vdb::VoxelCoord> nearest_voxels;
    for(auto& map_index : map_pts_to_remove)
    {
        // The cell to remove is the one nearest to the centre of the voxel to free: that voxel's own
        // cell when it has one, the nearest other cell otherwise
        vdb::VoxelCoord victim{std::get<0>(map_index), std::get<1>(map_index), std::get<2>(map_index)};
        if(cells_.find(victim.x, victim.y, victim.z) == nullptr)
        {
            const Vec3 map_pt = getCenterPt(map_index);
            cells_.knn(map_pt.data(), 1, false, nearest, nearest_dists, &nearest_voxels);
            if(nearest_voxels.empty())
            {
                break;
            }
            victim = nearest_voxels[0];
        }
        CellPtr neighbor_cell = cells_.erase(victim.x, victim.y, victim.z);
        free_space_cells_.insert(GridIndex(victim.x, victim.y, victim.z));
        delete neighbor_cell;
        // The same voxels freed in the intensity point map: the one in free space, and the cell that
        // stood for it here
        for(IntensityPointMap* m : {intensity_.get(), small_edge_toward_.get(), small_edge_away_.get()})
        {
            if(m == nullptr)
            {
                continue;
            }
            for(const Vec3 v : {Vec3(std::get<0>(map_index), std::get<1>(map_index), std::get<2>(map_index)), Vec3(victim.x, victim.y, victim.z)})
            {
                m->eraseInBox(v*cell_size_, (v + Vec3::Ones())*cell_size_);
            }
        }
        if(intensity_field_)
        {
            intensity_field_->eraseCell(std::get<0>(map_index), std::get<1>(map_index), std::get<2>(map_index));
            intensity_field_->eraseCell(victim.x, victim.y, victim.z);
        }
    }
    return pts_to_add;
}



    
double MapDistField::getMinTime(const Vec3& pt)
{
    // The cell the point falls in, when occupied, is the one whose centre the nearest neighbour
    // search below would find (see cellContaining): the search, run for every point of every
    // registration when the temporal weights are on, is only needed when that cell is empty
    const CellPtr cell = cellContaining(pt, false);
    if(cell != nullptr)
    {
        return cell->getFirstTime();
    }

    thread_local std::vector<CellPtr> cells;
    thread_local std::vector<double> dists;
    cells_.knn(pt.data(), 1, false, cells, dists);
    if(cells.empty())
    {
        return std::numeric_limits<double>::max();
    }
    return cells[0]->getFirstTime();
}



std::vector<Pointd> MapDistField::getPts()
{
    std::vector<Pointd> pts;
    pts.reserve(cells_.size());
    cells_.forEach([&](const vdb::VoxelCoord&, CellPtr cell, bool is_edge) {
        Vec3 pt = cell->getPt();
        int count = cell->getCount();
        float intensity = cell->getIntensity();
        pts.push_back(Pointd(pt[0], pt[1], pt[2], count, intensity));
        pts.back().type = is_edge ? 2 : 1;
    });
    return pts;
}

std::vector<Pointd> MapDistField::getFeaturePts()
{
    std::vector<Pointd> pts;
    if(intensity_)
    {
        for(const Vec3& p : intensity_->points())
        {
            pts.push_back(Pointd(p[0], p[1], p[2], int64_t(0)));
            pts.back().type = kIntensityFeature;
        }
    }
    for(const int type : {kSmallEdgeToward, kSmallEdgeAway})
    {
        if(const IntensityPointMap* m = smallEdgeMap(type))
        {
            for(const Vec3& p : m->points())
            {
                pts.push_back(Pointd(p[0], p[1], p[2], int64_t(0)));
                pts.back().type = type;
            }
        }
    }
    if(intensity_field_)
    {
        std::vector<Pointd> intensity_pts = intensity_field_->getPts();
        for(auto& p : intensity_pts)
        {
            p.type = kIntensityFeature;
        }
        pts.insert(pts.end(), intensity_pts.begin(), intensity_pts.end());
    }
    return pts;
}

std::pair<std::vector<Pointd>, std::vector<Vec3> > MapDistField::getPtsAndNormals(bool clean_behind)
{
    std::vector<Pointd> pts;
    std::vector<Vec3> normals;

    // Get cell in vector form for parallel processing
    std::vector<CellPtr> cells;
    cells.reserve(cells_.size());
    cells_.forEach([&](const vdb::VoxelCoord&, CellPtr cell, bool) { cells.push_back(cell); });


    pts.resize(cells.size());
    normals.resize(cells.size());
    #pragma omp parallel for num_threads(num_threads_)
    for(size_t i = 0; i < cells.size(); i++)
    {
        Vec3 pt = cells[i]->getPt();
        int count = cells[i]->getCount();
        pts[i] = Pointd(pt[0], pt[1], pt[2], 0.0, 0.0, count);
        normals[i] = cells[i]->getNormals({pt}, clean_behind)[0];
    }
    return {pts, normals};
}




double MapDistField::queryDistField(const Vec3& pt, const bool field, const int type)
{
    if((type == kIntensityFeature) && hasIntensityField())
    {
        return kIntensityPointMap ? intensity_->nearest(pt).first : intensity_field_->queryDistField(pt, field);
    }
    if(hasPointMap(type))
    {
        return smallEdgeMap(type)->nearest(pt).first;
    }
    double dist = std::numeric_limits<double>::max();
    const bool use_edge = opt_.edge_field && (type == 2) && cells_.numEdges() > 0;
    if(cells_.size() == 0)
    {
        return dist;
    }

    // Same shortcut as in `queryDistFieldAndGrad`: one cell wanted, and the cell the query falls in
    // is the nearest one whenever it is occupied.
    if(num_neighbors_ == 1)
    {
        CellPtr cell = cellContaining(pt, use_edge);
        if(cell != nullptr)
        {
            return field ? cell->getDist(pt) : (pt - cell->getPt()).norm();
        }
    }

    thread_local std::vector<CellPtr> cells;
    nearestCells(pt, use_edge, cells);
    for(const CellPtr cell : cells)
    {
        if(field)
        {
            double temp_dist = cell->getDist(pt);
            dist = std::min(dist, temp_dist);
        }
        else
        {
            double temp_dist = (pt - cell->getPt()).norm();
            dist = std::min(dist, temp_dist);
        }
    }

    if(dist == std::numeric_limits<double>::max())
    {
        return 0.0; // No cell found, return 0 distance for not affecting optimization
    }
    return dist;
}

std::pair<double, double> MapDistField::queryDistFieldAndUncertaintyProxy(const Vec3& pt)
{
    double dist = std::numeric_limits<double>::max();
    double uncertainty_proxy = std::numeric_limits<double>::max();
    CellPtr best_cell = nullptr;
    std::vector<CellPtr> cells;
    std::vector<double> dists;
    cells_.knn(pt.data(), num_neighbors_, false, cells, dists);
    for(const CellPtr cell : cells)
    {
        double temp_dist = cell->getDist(pt);
        if(temp_dist < dist)
        {
            dist = temp_dist;
            best_cell = cell;
        }
    }
    if(best_cell)
    {
        uncertainty_proxy = best_cell->getUncertaintyProxy();
    }
    return {dist, uncertainty_proxy};
}


std::vector<double> MapDistField::queryDistField(const std::vector<Vec3>& pts, const bool field)
{
    std::vector<double> dists(pts.size());
    #pragma omp parallel for num_threads(num_threads_)
    for(size_t i = 0; i < pts.size(); i++)
    {
        dists[i] = queryDistField(pts[i], field);
    }
    return dists;
}



CellPtr MapDistField::cellContaining(const Vec3& pt, const bool edge)
{
    const GridIndex index = getGridIndex(pt);
    bool is_edge = false;
    CellPtr cell = cells_.findWithEdge(std::get<0>(index), std::get<1>(index), std::get<2>(index), is_edge);
    if(edge && !is_edge)
    {
        // The edge searches only consider the edge cells, so the containing cell is only their
        // answer when it is one of them
        return nullptr;
    }
    return cell;
}

std::pair<double, Vec3> MapDistField::queryDistFieldAndGrad(const Vec3& pt, const bool field, const int type)
{
    if((type == kIntensityFeature) && hasIntensityField())
    {
        return kIntensityPointMap ? intensity_->nearest(pt) : intensity_field_->queryDistFieldAndGrad(pt, field);
    }
    if(hasPointMap(type))
    {
        return smallEdgeMap(type)->nearest(pt);
    }
    double dist = std::numeric_limits<double>::max();
    Vec3 grad = Vec3::Zero();
    CellPtr best_cell = nullptr;
    const bool use_edge = opt_.edge_field && (type == 2) && cells_.numEdges() > 0;
    if(cells_.size() == 0)
    {
        return {dist, grad};
    }

    // Only one cell is wanted, and the query usually falls inside an occupied one: that cell is
    // then the nearest of the whole map (see `cellContaining`), so the search can be skipped
    // altogether. This is the case during the registration, which forces `num_neighbors_` to 1.
    if(num_neighbors_ == 1)
    {
        best_cell = cellContaining(pt, use_edge);
    }

    thread_local std::vector<CellPtr> cells;
    cells.clear();
    if(best_cell == nullptr)
    {
        nearestCells(pt, use_edge, cells);
    }
    if(best_cell != nullptr)
    {
        // Answered by the lookup above, nothing to select
    }
    else if(field && (cells.size() == 1))
    {
        // With a single candidate there is nothing to select: the getDist call below would only
        // serve to pick the cell that getDistAndGrad is called on anyway, and its result would be
        // overwritten. This is the case during the registration (registerPts sets num_neighbors_
        // to 1), where it saves one kernel evaluation per point per solver iteration.
        best_cell = cells[0];
    }
    else
    {
        for(const CellPtr cell : cells)
        {
            double temp_dist;
            if(field)
            {
                temp_dist = cell->getDist(pt);
            }
            else
            {
                temp_dist = (pt - cell->getPt()).norm();
            }
            if(temp_dist < dist)
            {
                dist = temp_dist;
                best_cell = cell;
            }
        }
    }
    if(best_cell)
    {
        if(field)
        {
            std::tie(dist, grad) = best_cell->getDistAndGrad(pt);
        }
        else
        {
            // Set here rather than only in the selection loop: when `cellContaining` answered, that
            // loop never ran and the distance would come back as the max() it was initialised to,
            // which makes every coarse registration (`approximate`, so `field` is false) fail.
            // For the loop's own answer this recomputes the value it already found.
            const Vec3 diff = pt - best_cell->getPt();
            dist = diff.norm();
            grad = diff.normalized();
        }
    }
    else
    {
        dist = 0.0; // No cell found, return 0 distance for not affecting optimization
    }
    return {dist, grad};
}





CellPtr MapDistField::getClosestCell(const Vec3& pt)
{
    CellPtr closest_cell = nullptr;
    double dist = std::numeric_limits<double>::max();
    std::vector<CellPtr> cells;
    std::vector<double> dists;
    cells_.knn(pt.data(), num_neighbors_, false, cells, dists);
    for(const CellPtr cell : cells)
    {
        double temp_dist = (pt - cell->getPt()).norm();
        if(temp_dist < dist)
        {
            dist = temp_dist;
            closest_cell = cell;
        }
    }
    return closest_cell;
}




GridIndex MapDistField::getGridIndex(const Vec3& pos)
{
    return std::make_tuple(std::floor(pos[0]*inv_cell_size_), std::floor(pos[1]*inv_cell_size_), std::floor(pos[2]*inv_cell_size_));
}



GridIndex MapDistField::getGridIndex(const Vec2& pos)
{
    return std::make_tuple(std::floor(pos[0]*inv_cell_size_), std::floor(pos[1]*inv_cell_size_), 0);
}

GridIndex MapDistField::getGridIndex(const PointSimple& pos)
{
    return std::make_tuple(std::floor(pos.x*inv_cell_size_), std::floor(pos.y*inv_cell_size_), std::floor(pos.z*inv_cell_size_));
}

// The centre the searches of the cell index use (same formula, same bits)
Vec3 MapDistField::getCenterPt(const GridIndex& index)
{
    return Vec3(vdb::cellCentre(std::get<0>(index), cell_size_f_, half_cell_size_f_), vdb::cellCentre(std::get<1>(index), cell_size_f_, half_cell_size_f_), vdb::cellCentre(std::get<2>(index), cell_size_f_, half_cell_size_f_));
}


void MapDistField::nearestCells(const Vec3& pt, const bool use_edge, std::vector<CellPtr>& cells)
{
    thread_local std::vector<double> dists;
    cells_.knn(pt.data(), num_neighbors_, use_edge, cells, dists);
}

void MapDistField::getNeighborCells(const Vec3& pt, NeighborScratch& scratch)
{
    const double radius = (opt_.neighborhood_size+0.5)*cell_size_;
    cells_.radius(pt.data(), radius, false, scratch.cells, scratch.dists);
}

std::vector<CellPtr> MapDistField::getNeighborCells(const Vec3& pt)
{
    std::vector<CellPtr> neighbors;
    std::vector<double> dists;
    const double radius = (opt_.neighborhood_size+0.5)*cell_size_;
    cells_.radius(pt.data(), radius, false, neighbors, dists);
    return neighbors;
}



void MapDistField::writeMap(const std::string& filename)
{
    std::cout << "Writing map to file: " << filename << std::endl;
    std::cout << "Querying points and normals ...." << std::endl;

    StopWatch sw;
    sw.start();

    // Query points and normals
    std::vector<Pointd> pts;
    std::vector<Vec3> normals;
    pts = getPts();
    // The points of the intensity point map (the confirmed ones), after this map's, told apart by their
    // type (see loadMap)
    if(intensity_)
    {
        for(const Vec3& p : intensity_->points(true))
        {
            pts.push_back(Pointd(p[0], p[1], p[2], int64_t(0)));
            pts.back().type = kIntensityFeature;
        }
    }
    for(const int type : {kSmallEdgeToward, kSmallEdgeAway})
    {
        if(const IntensityPointMap* m = smallEdgeMap(type))
        {
            for(const Vec3& p : m->points(true))
            {
                pts.push_back(Pointd(p[0], p[1], p[2], int64_t(0)));
                pts.back().type = type;
            }
        }
    }
    if(intensity_field_)
    {
        std::vector<Pointd> intensity_pts = intensity_field_->getPts();
        for(auto& pt : intensity_pts)
        {
            pt.type = kIntensityFeature;
        }
        pts.insert(pts.end(), intensity_pts.begin(), intensity_pts.end());
    }

    //// Convert the points to Eigen format
    // Variables for the full map
    std::vector<Vec3> pts_eigen;
    pts_eigen.reserve(pts.size());
    std::vector<double> pts_counter;
    std::vector<double> pts_intensity;
    std::vector<double> pts_types;
    pts_counter.reserve(pts.size());
    std::vector<Vec3> normals_eigen;
    std::vector<std::array<unsigned char, 3> > colors;
    std::vector<Eigen::Vector3i> faces;
    for(size_t i = 0; i < pts.size(); i++)
    {
        bool valid = false;
        if(normals.size() > 0)
        {
            if(std::isfinite(normals[i][0]) && std::isfinite(normals[i][1]) && std::isfinite(normals[i][2]))
            {
                normals_eigen.push_back(normals[i].normalized());
                valid = true;
            }
        }
        else
        {
            valid = true;
        }

        if(valid)
        {
            pts_eigen.push_back(pts[i].vec3());
            pts_counter.push_back(pts[i].channel);
            pts_intensity.push_back(pts[i].i);
            pts_types.push_back(pts[i].type);
            if(has_color_)
                colors.push_back({pts[i].r, pts[i].g, pts[i].b});
        }
    }



    // Write the map
    writePly(filename, pts_eigen, normals_eigen, colors, pts_counter, pts_intensity, pts_types, faces);

    // Write the resolution
    std::string static_filename = filename;
    if(static_filename.size() > 4 && static_filename.substr(static_filename.size()-4,4) == ".ply")
    {
        static_filename = static_filename.substr(0, static_filename.size()-4) + ".info";
    }
    else
    {
        static_filename = static_filename + ".info";
    }
    std::ofstream info_file;
    info_file.open(static_filename);
    info_file << "cell_size " << cell_size_ << std::endl;
    info_file.close();

    if(publisher_)
    {
        publisher_->publishSubmapInfo(filename, gravity_);
    }



    sw.stop();
    sw.print("Time to query and write maps to file");
}



void MapDistField::writePly(const std::string& filename, const std::vector<Vec3>& pts, const std::vector<Vec3>& normals, const std::vector<std::array<unsigned char, 3> >& colors, const std::vector<double>& count, const std::vector<double>& intensity, const std::vector<double>& types, const std::vector<Eigen::Vector3i>& faces) const
{
    happly::PLYData ply_out;
    ply_out.addVertexPositions<double>(pts);
    if(normals.size() > 0)
    {
        ply_out.addVertexNormals(normals);
    }
    if(colors.size() > 0)
    {
        ply_out.addVertexColors(colors);
    }
    if(count.size() > 0)
    {
        ply_out.addVertexScalar(count, "count");
    }
    if(intensity.size() > 0)
    {
        ply_out.addVertexScalar(intensity, "intensity");
    }
    if(types.size() > 0)
    {
        ply_out.addVertexScalar(types, "type");
    }
    if(faces.size() > 0)
    {
        ply_out.addFaceIndices(faces);
    }
    ply_out.write(filename, happly::DataFormat::Binary);
}



void MapDistField::loadMap(const std::string& filename)
{
    // Read the PLY file
    StopWatch sw;
    sw.start();
    
    clear();

    std::cout << "Loading map from file: " << filename << std::endl;
    happly::PLYData ply_in(filename);

    std::vector<std::array<double, 3> > pts = ply_in.getVertexPositions();
    sw.stop();
    sw.print("Time to read points from file");
    std::cout << "Number of points in the map: " << pts.size() << std::endl;

    std::vector<double> types;
    if(ply_in.getElement("vertex").hasProperty("type"))
    {
        types = ply_in.getElement("vertex").getProperty<double>("type");
    }

    sw.reset();
    sw.start();

    // A map of tens of millions of points is added in chunks: only one chunk of Pointd is held next to
    // what was read from the file, instead of a second copy of the whole map plus whatever addPts
    // allocates for it. A map smaller than one chunk goes in with a single call, exactly as before.
    //
    // Free space carving has to be off while doing so. addPts only carves from its second call on
    // (`scan_counter_ > 0`), so a single-call load never triggered it; chunking would, and with a pose
    // of identity it would carve the points of the previous chunks straight back out of the map.
    const bool free_space_carving_backup = opt_.free_space_carving;
    opt_.free_space_carving = false;
    // The points of the intensity point map are written apart from this map's cells (see writeMap):
    // they go to the intensity point map only
    intensity_in_surface_ = false;

    std::vector<Pointd> pts_to_add;
    pts_to_add.reserve(std::min(pts.size(), kMaxPointsPerLoadChunk));
    size_t nb_pts_added = 0;
    for(size_t i = 0; i < pts.size(); i++)
    {
        const auto& pt = pts[i];
        if(std::isfinite(pt[0]) && std::isfinite(pt[1]) && std::isfinite(pt[2]))
        {
            pts_to_add.push_back(Pointd(pt[0], pt[1], pt[2], int64_t(0)));
            // Round the type to the nearest integer
            if(types.size() > 0)
            {
                pts_to_add.back().type = std::lround(types[i]);
            }
            else
            {
                pts_to_add.back().type = 1;
            }
        }

        if(pts_to_add.size() >= kMaxPointsPerLoadChunk)
        {
            addPts(pts_to_add, Mat4::Identity());
            nb_pts_added += pts_to_add.size();
            std::cout << "  added " << nb_pts_added << " / " << pts.size() << " points of the map"
                      << std::endl;
            // The capacity is kept, so the next chunk reuses the same allocation
            pts_to_add.clear();
        }
    }

    // The last chunk, and the whole map when it is smaller than one chunk. addPts dereferences its
    // first point before checking the size, so an empty one is never handed to it.
    if(pts_to_add.size() > 0)
    {
        addPts(pts_to_add, Mat4::Identity());
        nb_pts_added += pts_to_add.size();
    }

    opt_.free_space_carving = free_space_carving_backup;
    intensity_in_surface_ = true;

    if(nb_pts_added != pts.size())
    {
        std::cout << "  " << (pts.size() - nb_pts_added)
                  << " point(s) of the file were left out as non-finite" << std::endl;
    }

    sw.stop();
    sw.print("Time to load map");

}







RegistrationCostFunction::RegistrationCostFunction(const std::vector<Pointd>& pts, const Mat4& prior, MapDistField* map, const std::vector<double>& weights, const double cauchy_loss_scale, const bool use_field, const bool use_loss, const int num_threads, const std::vector<double>* inv_std, const bool use_scale)
    : prior_(prior)
    , map_(map)
    , weights_(weights)
    , inv_std_(inv_std)
    , use_mahalanobis_((inv_std != nullptr) && (inv_std->size() == pts.size()))
    , use_scale_(use_scale)
    , use_field_(use_field)
    , num_threads_(num_threads)
{
    pts_.reserve(pts.size());
    type_.reserve(pts.size());
    for(auto& pt : pts)
    {
        pts_.push_back(pt.vec3());
        type_.push_back(pt.type);
    }

    if(use_loss)
    {
        loss_function_ = std::make_unique<ceres::CauchyLoss>(cauchy_loss_scale);
    }
    else
    {
        loss_function_ = std::make_unique<ceres::TrivialLoss>();
    }
    set_num_residuals(pts.size());
    std::vector<int>* parameter_block_sizes = mutable_parameter_block_sizes();
    parameter_block_sizes->push_back(6);
    if(use_scale_)
    {
        parameter_block_sizes->push_back(1);
    }
}

void RegistrationCostFunction::setUseField(const bool use_field)
{
    use_field_ = use_field;
}

bool RegistrationCostFunction::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
    Eigen::Map<const Vec3> pos(parameters[0]);
    Eigen::Map<const Vec3> rot(parameters[0]+3);

    Mat3 R_prior = prior_.block<3,3>(0,0);
    Vec3 pos_prior = prior_.block<3,1>(0,3);

    Mat3 R = expMap(rot);

    // Scale of the scan, the second parameter block when it is estimated. The points are scaled around
    // the origin of the sensor: p_world = R_prior*(exp(rot)*(s*p) + t) + t_prior
    const double scan_scale = use_scale_ ? parameters[1][0] : 1.0;

    Mat3 R_w = R_prior*R;
    Vec3 p_w = R_prior*pos + pos_prior;

    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> pts(pts_[0].data(), 3, pts_.size());

    if(jacobians != NULL)
    {
        if( jacobians[0] != NULL)
        {
            MatX pts_corr = (scan_scale*R)*pts;
            pts_corr.colwise() += pos;

            MatX pts_w = R_prior*pts_corr;
            pts_w.colwise() += pos_prior;

            Mat3 J_rot = jacobianLefthandSO3(rot);

            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> jacobian(jacobians[0], pts_.size(), 6);
            const bool with_scale_jacobian = use_scale_ && (jacobians[1] != NULL);

            #pragma omp parallel for num_threads(num_threads_)
            for(size_t i = 0; i < pts_.size(); i++)
            {
                Vec3 temp_pt = pts_w.col(i);
                auto [dist, grad] = map_->queryDistFieldAndGrad(temp_pt, use_field_, type_[i]);
                // The loss is applied to the mahalanobis distance when the point covariances are
                // used, and to the euclidean distance otherwise (the factor is then exactly 1.0)
                const double maha_scale = use_mahalanobis_ ? (*inv_std_)[i] : 1.0;
                // Apply the loss function
                std::array<double, 3> temp;
                loss_function_->Evaluate(dist*maha_scale, temp.data());
                residuals[i] = temp[0] * weights_[i];

                // The derivative of the loss is taken with respect to the distance, hence the chain
                // rule through the scaling
                const double d_loss_d_dist = temp[1]*maha_scale;
                // exp(rot)*(s*p), the lever arm of the rotation
                const Vec3 rotated_scaled_pt = pts_corr.col(i) - pos;
                Row3 d_dist_d_rot = -d_loss_d_dist*grad.transpose()*R_prior*(toSkewSymMat(rotated_scaled_pt))*J_rot;
                Row3 d_dist_d_pos = d_loss_d_dist*grad.transpose()*R_prior;

                jacobian.block<1,3>(i, 0) = weights_[i] * d_dist_d_pos;
                jacobian.block<1,3>(i, 3) = weights_[i] * d_dist_d_rot;
                if(with_scale_jacobian)
                {
                    // d p_world / d s = R_prior * exp(rot) * p. Recomputed rather than taken as
                    // rotated_scaled_pt/s, which would blow up if the scale ever collapsed
                    jacobians[1][i] = weights_[i] * d_loss_d_dist * grad.dot(R_prior*(R*pts.col(i)));
                }
            }
        }
    }
    else
    {
        MatX pts_w = (scan_scale*R_w)*pts;
        pts_w.colwise() += p_w;

        #pragma omp parallel for num_threads(num_threads_)
        for(size_t i = 0; i < pts_.size(); i++)
        {
            const double dist = map_->queryDistField(pts_w.col(i), use_field_, type_[i]);
            const double maha_scale = use_mahalanobis_ ? (*inv_std_)[i] : 1.0;
            // Apply the loss function
            std::array<double, 3> temp;
            loss_function_->Evaluate(dist*maha_scale, temp.data());
            residuals[i] = temp[0] * weights_[i];
        }

    }
    return true;
}



