//   ______  _______   _______   ______  __
//  /      ||       \ |   ____| /      ||  |
// |  ,----'|  .--.  ||  |__   |  ,----'|  |
// |  |     |  |  |  ||   __|  |  |     |  |
// |  `----.|  '--'  ||  |     |  `----.|  |
//  \______||_______/ |__|      \______||__|
//
// Coordinate Descent Full Configuration Interaction (CDFCI) package in C++17
// https://github.com/quan-tum/CDFCI
//
// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// All rights reserved.
//
// This source code is licensed under the BSD 3-Clause License found in the
// LICENSE file in the root directory of this source tree.

#ifndef CDFCI_COORDINATE_STRATEGY_H
#define CDFCI_COORDINATE_STRATEGY_H 1

#include "config.h"
#include "vecmath.h"
#include <algorithm>
#include <memory>
#include <cmath>
#include <limits>
#include <exception>
#include <string>
#include <stdexcept>
#include <cassert>
#include <vector>

/* Coordinate Pick functors*/
/* Mapping from WaveFunctionFragment to WaveFunctionFragment*/
template <typename W>
class CoordinatePick
{
    using wff_type = typename W::wff_type;

public:
    using key_type = typename W::key_type;
    using mapped_type = typename W::mapped_type;
    struct ScoredCandidate {
        key_type det;
        mapped_type value;
        NumericalType score;
    };

    static std::unique_ptr<CoordinatePick<W>>
    init(const std::string strategy);

    // Requires one row per candidate, containing its final x and z
    // after selected-row corrections. Selection neither deduplicates rows
    // nor refreshes their values from the wavefunction.
    virtual wff_type
    operator()(const W &vec_xz, const wff_type &det_list,
               size_t num_coordinates = 1, int threads = 1) const = 0;

    // Prepare the global gradient coefficient once, then score each candidate.
    // Distributed selection uses this strategy for scoring on every rank.
    virtual typename W::data_matrix_type gradient_weight(const W &vec_xz) const = 0;
    virtual NumericalType score(const typename W::mapped_type &value,
                                const typename W::data_matrix_type &weight,
                                int num_working_states) const = 0;

    static bool key_less(const key_type &lhs, const key_type &rhs)
    {
        for (int i = 0; i < key_type::size; ++i)
        {
            if (lhs.repr[i] < rhs.repr[i]) return true;
            if (rhs.repr[i] < lhs.repr[i]) return false;
        }
        return false;
    }

    std::vector<ScoredCandidate> select_top(
        const W &wf, const wff_type &rows, size_t k, int threads) const
    {
        if (k == 0 || rows.size() == 0) return {};
        const auto weight = gradient_weight(wf);
        const auto better = [](const ScoredCandidate &a, const ScoredCandidate &b) {
            return a.score != b.score ? a.score > b.score : key_less(b.det, a.det);
        };
        int workers = 1;
#ifdef _OPENMP
        workers = static_cast<int>(std::min<size_t>(std::max(1, threads), rows.size()));
#endif
        std::vector<std::vector<ScoredCandidate>> parts(workers);
        std::exception_ptr error;
#ifdef _OPENMP
#pragma omp parallel for num_threads(workers) schedule(static) if(workers > 1)
#endif
        for (int w = 0; w < workers; ++w) {
            try {
                auto &top = parts[w];
                const size_t begin = rows.size() * w / workers;
                const size_t end = rows.size() * (w + 1) / workers;
                top.reserve(std::min(k, end - begin));
                for (size_t i = begin; i < end; ++i) {
                    const auto &[det, value] = rows.begin()[i];
                    ScoredCandidate candidate{det, value, score(value, weight, wf.num_working_states)};
                    if (top.size() == k) {
                        if (!better(candidate, top.front())) continue;
                        std::pop_heap(top.begin(), top.end(), better);
                        top.pop_back();
                    }
                    top.push_back(candidate);
                    std::push_heap(top.begin(), top.end(), better);
                }
            } catch (...) {
#ifdef _OPENMP
#pragma omp critical(cdfci_pick_error)
#endif
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);

        // Merge outside OpenMP so allocation failures propagate normally.
        auto result = std::move(parts.front());
        for (int w = 1; w < workers; ++w)
            result.insert(result.end(), parts[w].begin(), parts[w].end());
        std::partial_sort(result.begin(), result.begin() + std::min(k, result.size()),
                          result.end(), better);
        if (result.size() > k) result.resize(k);
        return result;
    }

    wff_type select_fragment(const W &wf, const wff_type &rows,
                             size_t k, int threads) const
    {
        wff_type result;
        for (const auto &candidate : select_top(wf, rows, k, threads))
            result.push_back(candidate.det, candidate.value);
        return result;
    }

    virtual ~CoordinatePick() {}
};

template<typename W>
class CoordinatePickGcdGrad : public CoordinatePick<W>
{
    using wff_type   = typename W::wff_type;
    using key_type   = typename wff_type::key_type;
    using value_type = typename wff_type::value_type;
    using data_type  = typename W::data_type;
    using data_matrix_type  = typename W::data_matrix_type;
    using hasher     = typename W::hasher;
    using key_equal  = typename W::key_equal;

public:
    ~CoordinatePickGcdGrad(){};

    data_matrix_type gradient_weight(const W &vec_xz) const override
    {
        return vec_xz.get_xx_double();
    }

    NumericalType score(const typename W::mapped_type &value,
                        const data_matrix_type &xx, int num_working_states) const override
    {
        if constexpr (W::STATE_CAPACITY == 1)
            return std::abs(value[0] * xx + value[1]);
        else
        {
            double norm2 = 0;
            for (int i = 0; i < num_working_states; ++i)
            {
                double g = value[W::STATE_CAPACITY + i];
                for (int j = 0; j < num_working_states; ++j)
                    g += value[j] * xx[j + i * W::STATE_CAPACITY];
                norm2 += g * g;
            }
            return std::sqrt(norm2);
        }
    }

    /** Select the largest current gradient. */
    wff_type
    operator()(const W &vec_xz, const wff_type &det_list,
               size_t num_coordinates = 1, int threads = 1) const override
    {
        return this->select_fragment(vec_xz, det_list, 1, threads);
    }
};

template<typename W, typename = std::enable_if_t<W::STATE_CAPACITY == 1>>
class CoordinatePickBlockGcdGrad : public CoordinatePick<W>
{
    using wff_type   = typename W::wff_type;
    using data_matrix_type = typename W::data_matrix_type;
    using key_type   = typename wff_type::key_type;
    using value_type = typename wff_type::value_type;
    using hasher     = typename W::hasher;
    using key_equal  = typename W::key_equal;

public:
    ~CoordinatePickBlockGcdGrad(){};

    data_matrix_type gradient_weight(const W &vec_xz) const override
    {
        return vec_xz.get_xx() * vec_xz.get_scale() * vec_xz.get_scale();
    }

    NumericalType score(const typename W::mapped_type &value,
                        const data_matrix_type &weight, int = 1) const override
    {
        return fabs(value[0] * weight + value[1]);
    }

    /** Select the top block from current, unique coordinates. */
    wff_type
    operator()(const W &vec_xz, const wff_type &det_list,
               size_t num_coordinates = 1, int threads = 1) const override
    {
        return this->select_fragment(vec_xz, det_list, num_coordinates, threads);
    }


};

template <typename W>
std::unique_ptr<CoordinatePick<W>>
CoordinatePick<W>::init(const std::string strategy)
{
    if (strategy == "gcd_grad")
        return std::make_unique<CoordinatePickGcdGrad<W>>();

    if constexpr (W::STATE_CAPACITY == 1)
        if (strategy == "block_gcd_grad")
            return std::make_unique<CoordinatePickBlockGcdGrad<W>>();

    throw std::invalid_argument("coordinate_pick " + strategy +
                                " is invalid in the input file.");
}

/* Coordinate Update functors*/
/* Update WaveFunctionFragment in-place and return ScaleFactor*/
template <typename H, typename W>
class CoordinateUpdate
{
    using wff_type   = typename W::wff_type;
    using value_type = typename wff_type::value_type;
    using key_type = typename W::key_type;

public:
    static std::unique_ptr<CoordinateUpdate<H, W>>
    init(const std::string strategy);

    // Build H[I,I] once in row-major order. Serial block updates and MPI
    // scalar updates use the same entries and determinant ordering.
    static std::vector<double> build_hii(
        const H &h, const std::vector<key_type> &selected,
        const std::vector<double> *diagonals = nullptr)
    {
        const size_t n = selected.size();
        if (diagonals && diagonals->size() != n)
            throw std::invalid_argument("Selected diagonal count does not match block size.");
        std::vector<double> hii(n * n, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j <= i; ++j)
            {
                key_type det_i = selected[i];
                key_type det_j = selected[j];
                const double value = (i == j && diagonals)
                    ? (*diagonals)[i] : h.get_entry(det_i, det_j);
                hii[i * n + j] = value;
                hii[j * n + i] = value;
            }
        return hii;
    }

    // H_II is optional and row-major in det_picked order. MPI already builds
    // it for the scalar update, so the solver can reuse those matrix entries.
    virtual ScaleFactorType
    operator()(const H &h, const W &vec_xz,
               wff_type &det_picked,
               const std::vector<double> *precomputed_hii = nullptr) const = 0;

    virtual ~CoordinateUpdate(){};
};

/* Use Line Search at each coordinate to determine stepsize. */
template<typename H, typename W>
class CoordinateUpdateLS : public CoordinateUpdate<H,W>
{
    using wff_type   = typename W::wff_type;
    using value_type = typename wff_type::value_type;
    using data_type  = typename W::data_type;
    using data_matrix_type  = typename W::data_matrix_type;

public:
    ~CoordinateUpdateLS(){};

    /**
     * Solve the cubic equation: x^3 + b*x^2 + c*x + d = 0
     * with Newton's Iteration
     *
     * Returns one real root based on the following rule:
     *   1. If there is exactly one real root (and two complex),
     *      return that root.
     *   2. If there are two real roots (one simple, one double),
     *      return the simple root.
     *   3. If there are three distinct real roots, return the one that is
     *      furthest from the middle root (i.e., one of the two side roots).
     */
    double solve_cubic(double b, double c, double d,
                       const double depsilon,
                       const int max_iter) const {
        // Transform to depressed cubic form: y^3 + p*y + q = 0
        // using the substitution x = y - b / 3 to eliminate the
        // quadratic term
        double p = c - b * b / 3.0;
        double q = d + b * (2.0 / 27.0 * b * b - c / 3.0);
        double shift = - b / 3.0; // final x = y + shift

        // Compute discriminant to determine root types
        double p3 = p / 3.0;
        double q2 = q / 2.0;
        double delta = q2 * q2 + p3 * p3 * p3;
        double root = 0;
        const double pi = M_PI;

        if (delta >= 0) {
            // One real root (and possibly a double complex root)
            double sqrt_delta = sqrt(delta);
            root = cbrt(-q2 + sqrt_delta) + cbrt(-q2 - sqrt_delta);
        } else {
            // Three distinct real roots — select one further from the center
            double r = sqrt(-p3);
            double qrtd = sqrt(-delta);

            double theta;
            if (q2 >= 0) {
                // Adjust angle to pick side root instead of the middle one
                theta = (atan2(-qrtd, -q2) - 2.0 * pi) / 3.0;
            } else {
                theta = atan2(qrtd, -q2) / 3.0;
            }

            root = 2.0 * r * cos(theta);
        }

        double x = root + shift;

        // Use Newton iteration to improve accuracy since root formula
        // may be numerically unstable
        // auto f = [](double z){
        //     return z * (z * (z + b) + c) + d;
        // };
        // auto df = [](double z){
        //     return z * (3.0 * z + 2.0 * b) + c;
        // };
        auto newton_one_step = [b, c, d](double z){
            double f = z * (z * (z + b) + c) + d;
            double df = z * (3.0 * z + 2.0 * b) + c;
            return z - f / df;
        };

        int iter = 0;

        double xn = newton_one_step(x);
        while (fabs((xn - x)/x) > depsilon && iter < max_iter)
        {
            x = xn;
            xn = newton_one_step(x);
            ++iter;
        }
        return xn;
    }

    double solve_cubic(double a, double b, double c, double d,
                       const double depsilon,
                       const int max_iter) const
    {
        return solve_cubic(b / a, c / a, d / a, depsilon, max_iter);
    }

    ScaleFactorType
    operator()(const H &h, const W &vec_xz,
               wff_type &det_list,
               const std::vector<double> *precomputed_hii = nullptr) const override
    {
        const size_t n = det_list.size();
        if (precomputed_hii && precomputed_hii->size() != n * n)
            throw std::invalid_argument("CoordinateUpdate: H_II size does not match selected block.");
        data_matrix_type xx = vec_xz.get_xx_double();
        const double depsilon = 1e-10; // convergence criterion
        const int max_iter = 10; // maximum iterations for Newton's method

        size_t p = 0;
        for (auto &det_picked : det_list)
        {
            auto det = det_picked.first;
            auto x   = vecmath::slice_first_half(det_picked.second);
            auto z   = vecmath::slice_second_half(det_picked.second);
            auto g   = vec_xz.get_grad(x, z, xx);
            double dA;
            if (precomputed_hii) {
                dA = (*precomputed_hii)[p * n + p];
            } else if constexpr (W::cache_hii) {
                const double cached = det_picked.second[2];
                dA = cached;
                if (std::isnan(dA)) {
                    dA = vec_xz.local_get_value_or_zero(det)[2];
                    if (std::isnan(dA)) dA = h.get_diagonal(det);
                    det_picked.second[2] = dA;
                }
            } else {
                dA = h.get_diagonal(det);
            }
            ++p;

            data_type result;

            // Solve: x^3 + b*x^2 + c*x + d = 0
            // with the following b, c, d
            if constexpr (W::STATE_CAPACITY == 1) {
                auto b = 3 * x;
                auto c = dA + 2 * x * x + xx;
                auto d = g;

                result = solve_cubic(b, c, d, depsilon, max_iter);
            } else {
                double x2 = 0, g2 = 0, gTx = 0;
                for (int i = 0; i < vec_xz.num_working_states; ++i)
                {
                    x2 += x[i] * x[i];
                    g2 += g[i] * g[i];
                    gTx += x[i] * g[i];
                }

                // A one-dimensional sector can start exactly at the stationary point.
                if (g2 == 0.0)
                {
                    vecmath::assign_first_half(det_picked.second, g);
                    continue;
                }
                auto gTxxg = 0.0;
                for (int i = 0; i < vec_xz.num_working_states; i++)
                    for (int j = 0; j < vec_xz.num_working_states; j++)
                        gTxxg += g[i] * xx[i + j * W::STATE_CAPACITY] * g[j];

                auto a = g2;
                auto b = 3 * gTx;
                auto c = dA + gTx * gTx / g2 + x2 + gTxxg / g2;
                auto d = 1;

                auto tau = solve_cubic(a, b, c, d, depsilon, max_iter);
                result = vecmath::multiply(g, tau);
            }

            vecmath::assign_first_half(det_picked.second, result);
        }

        return 1.0;
    }
};

/* Solve a local eigenvalue problem to determine stepsize. */
template<typename H, typename W, typename = std::enable_if_t<W::STATE_CAPACITY == 1>>
class CoordinateUpdateEig : public CoordinateUpdate<H,W>
{
    using wff_type   = typename W::wff_type;
    using value_type = typename wff_type::value_type;

public:
    ~CoordinateUpdateEig(){};

    ScaleFactorType
    operator()(const H &h, const W &vec_xz,
               wff_type &det_list,
               const std::vector<double> *precomputed_hii = nullptr) const override
    {
        size_t          n = det_list.size(); // problem size
        if (precomputed_hii && precomputed_hii->size() != n * n)
            throw std::invalid_argument("CoordinateUpdate: H_II size does not match selected block.");
        Eigen::VectorXd x_vec(n);            // x[I]
        Eigen::VectorXd z_vec(n);            // z[I]
        Eigen::MatrixXd H_mat(n, n);         // H[I, I]
        std::vector<double> owned_hii;
        if (!precomputed_hii)
        {
            std::vector<typename W::key_type> selected;
            selected.reserve(n);
            std::vector<double> diagonals;
            for (auto &det : det_list) {
                selected.push_back(det.first);
                if constexpr (W::cache_hii) {
                    auto &diagonal = det.second[2];
                    if (std::isnan(diagonal)) {
                        diagonal = vec_xz.local_get_value_or_zero(det.first)[2];
                        if (std::isnan(diagonal)) diagonal = h.get_diagonal(det.first);
                    }
                    diagonals.push_back(diagonal);
                }
            }
            owned_hii = this->build_hii(h, selected, W::cache_hii ? &diagonals : nullptr);
            precomputed_hii = &owned_hii;
        }
        size_t i = 0;
        for (auto it = det_list.begin(); it != det_list.end(); ++it, ++i)
        {
            x_vec(i)    = it->second[0];
            z_vec(i)    = it->second[1];
            for (size_t j = 0; j <= i; ++j)
                H_mat(i, j) = (*precomputed_hii)[i * n + j];
        }
        Eigen::SelfAdjointView<Eigen::MatrixXd, Eigen::Lower> H_sym = H_mat.selfadjointView<Eigen::Lower>();

        // All the computations below don't involve scale, which is cancelled out.
        auto xx     = vec_xz.get_xx();     // x'*x
        auto xz     = vec_xz.get_xz();     // x'*z
        auto xTx    = x_vec.squaredNorm(); // x[I]'*x[I]
        auto xTz    = x_vec.dot(z_vec);    // x[I]'*z[I]
        auto Hx_vec = H_sym * x_vec;       // H[I, I]*x[I]
        auto xTHx   = x_vec.dot(Hx_vec);   // x[I]'*H[I, I]*x[I]

        auto yy = xx - xTx;
        auto y1 = sqrt(yy);

        QUAD_PRECISION lambda, gamma, scale;
        if (fabs(y1) > std::numeric_limits<double>::epsilon())
        {
            Eigen::MatrixXd A_mat(n + 1, n + 1);
            A_mat(0, 0)                                                 = (xz - 2 * xTz + xTHx) / yy;
            A_mat.block(1, 0, n, 1)                                     = (z_vec - Hx_vec) / y1;
            A_mat.block(1, 1, n, n)                                     = H_mat;
            Eigen::SelfAdjointView<Eigen::MatrixXd, Eigen::Lower> A_sym = A_mat.selfadjointView<Eigen::Lower>();
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>        solver(A_sym);

            if (solver.info() != Eigen::Success)
            {
                throw std::runtime_error("Eigen decomposition failed");
            }

            NumericalType   eval = solver.eigenvalues()[0];      // the minimum eigenvalue
            Eigen::VectorXd evec = solver.eigenvectors().col(0); // corresponding eigenvector

            lambda = -eval;
            gamma  = evec(0) / y1;
            scale  = gamma * sqrt(lambda);

            // dx = x_new - x_old = a / scale - x;
            i = 0;
            for (auto it = det_list.begin(); it != det_list.end(); ++it, ++i)
                it->second[0] = evec(i + 1) / gamma - x_vec(i);
        }
        else
        {
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(H_sym);

            if (solver.info() != Eigen::Success)
            {
                throw std::runtime_error("Eigen decomposition failed");
            }

            NumericalType   eval = solver.eigenvalues()[0];      // the minimum eigenvalue
            Eigen::VectorXd evec = solver.eigenvectors().col(0); // corresponding eigenvector

            scale = 1.0;
            // dx = x_new - x_old = a - x;
            i = 0;
            for (auto it = det_list.begin(); it != det_list.end(); ++it, ++i)
                it->second[0] = evec(i) * sqrt(-eval) - x_vec(i);
        }
        return scale;
    }
};

template <typename H, typename W>
std::unique_ptr<CoordinateUpdate<H, W>>
CoordinateUpdate<H, W>::init(const std::string strategy)
{
    if constexpr (W::STATE_CAPACITY == 1) {
        if (strategy == "ls")
        {
            return std::make_unique<CoordinateUpdateLS<H, W>>();
        }
        if (strategy == "eig")
        {
            return std::make_unique<CoordinateUpdateEig<H, W>>();
        }
        throw std::invalid_argument("coordinate_ls " + strategy +
                                    " is invalid in the input file.");
        return nullptr;
    } else {
        if (strategy == "ls")
        {
            return std::make_unique<CoordinateUpdateLS<H, W>>();
        }
        throw std::invalid_argument("coordinate_ls " + strategy +
                                    " is invalid in the input file.");
    }
}

#endif
