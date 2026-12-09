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
#include <optional>
#include <queue>
#include <unordered_set>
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

    virtual wff_type
    operator()(const W &vec_xz, wff_type &det_list,
               size_t num_coordinates = 1, int threads = 1) const = 0;

    // Prepare the global gradient coefficient once, then score each candidate.
    // Distributed selection uses this strategy for scoring on every rank.
    virtual typename W::data_matrix_type gradient_weight(const W &vec_xz) const = 0;
    virtual NumericalType score(const typename W::mapped_type &value,
                                const typename W::data_matrix_type &weight) const = 0;

    // Both serial and MPI selection use these stages: deduplicate keys, read
    // current values, select a top block per thread, then merge the blocks.
    // A null value means that the caller does not own that key.
    static std::vector<key_type> deduplicate_keys(const std::vector<key_type> &keys)
    {
        std::unordered_set<key_type, typename W::hasher,
                           typename W::key_equal> seen;
        seen.reserve(keys.size());
        std::vector<key_type> unique;
        unique.reserve(keys.size());
        for (const auto &key : keys)
            if (seen.insert(key).second)
                unique.push_back(key);
        return unique;
    }

    static bool key_less(const key_type &lhs, const key_type &rhs)
    {
        for (int i = 0; i < key_type::size; ++i)
        {
            if (lhs.repr[i] < rhs.repr[i]) return true;
            if (rhs.repr[i] < lhs.repr[i]) return false;
        }
        return false;
    }

    template <typename ValueAt>
    std::optional<ScoredCandidate> read_current_candidate(
        const key_type &key, const typename W::data_matrix_type &weight,
        ValueAt value_at) const
    {
        std::optional<mapped_type> value = value_at(key);
        if (!value)
            return std::nullopt;
        return ScoredCandidate{key, *value, score(*value, weight)};
    }

    template <typename ValueAt, typename Better>
    std::vector<ScoredCandidate> select_chunk_top(
        const std::vector<key_type> &keys, size_t begin, size_t end,
        size_t count, const typename W::data_matrix_type &weight,
        ValueAt value_at, Better better) const
    {
        using Heap = std::priority_queue<ScoredCandidate,
                                         std::vector<ScoredCandidate>, Better>;
        Heap heap(better);
        for (size_t i = begin; i < end; ++i)
        {
            auto candidate = read_current_candidate(keys[i], weight, value_at);
            if (!candidate)
                continue;
            if (heap.size() < count)
                heap.push(std::move(*candidate));
            else if (better(*candidate, heap.top()))
            {
                heap.pop();
                heap.push(std::move(*candidate));
            }
        }
        std::vector<ScoredCandidate> result;
        result.reserve(heap.size());
        while (!heap.empty())
        {
            result.push_back(heap.top());
            heap.pop();
        }
        return result;
    }

    template <typename Better>
    static std::vector<ScoredCandidate> merge_top(
        std::vector<std::vector<ScoredCandidate>> &parts,
        size_t count, Better better)
    {
        std::vector<ScoredCandidate> result;
        for (auto &part : parts)
            result.insert(result.end(), part.begin(), part.end());
        if (result.size() > count)
        {
            std::nth_element(result.begin(), result.begin() + count,
                             result.end(), better);
            result.resize(count);
        }
        std::sort(result.begin(), result.end(), better);
        return result;
    }

    template <typename ValueAt, typename KeyLess>
    std::vector<ScoredCandidate> select_top(
        const W &vec_xz, const std::vector<key_type> &keys, size_t count,
        ValueAt value_at, KeyLess key_less, int threads = 1) const
    {
        if (count == 0 || keys.empty())
            return {};

        const auto unique = deduplicate_keys(keys);
        const auto weight = gradient_weight(vec_xz);
        auto better = [&](const ScoredCandidate &lhs, const ScoredCandidate &rhs) {
            if (lhs.score != rhs.score)
                return lhs.score > rhs.score;
            return key_less(rhs.det, lhs.det);
        };
        std::vector<std::vector<ScoredCandidate>> parts;
#ifdef _OPENMP
        if (threads > 1)
        {
            parts.resize(static_cast<size_t>(threads));
            const long long n = static_cast<long long>(unique.size());
#pragma omp parallel num_threads(threads)
            {
                const int tid = omp_get_thread_num();
                const int workers = omp_get_num_threads();
                const size_t begin = static_cast<size_t>(n * tid / workers);
                const size_t end = static_cast<size_t>(n * (tid + 1) / workers);
                parts[static_cast<size_t>(tid)] = select_chunk_top(
                    unique, begin, end, count, weight, value_at, better);
            }
        }
        else
#endif
        {
            parts.push_back(select_chunk_top(
                unique, 0, unique.size(), count, weight, value_at, better));
        }
        return merge_top(parts, count, better);
    }

    wff_type select_fragment(const W &vec_xz, const wff_type &det_list,
                             size_t count, int threads) const
    {
        std::vector<key_type> keys;
        keys.reserve(det_list.size());
        for (const auto &det : det_list)
            keys.push_back(det.first);
        auto value_at = [&](const key_type &det) -> std::optional<mapped_type> {
            return vec_xz.local_get_value_or_zero(det);
        };
        auto selected = select_top(
            vec_xz, keys, count, value_at, key_less, threads);
        wff_type result;
        for (const auto &candidate : selected)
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
                        const data_matrix_type &xx) const override
    {
        data_type x = vecmath::slice_first_half(value);
        data_type z = vecmath::slice_second_half(value);
        data_type g = {};
        if constexpr (W::NSTATES_val == 1) {
            g = x * xx + z;
        } else {
            for (int i = 0; i < W::NSTATES_val; ++i) {
                g[i] = z[i];
                for (int k = 0; k < W::NSTATES_val; ++k)
                    g[i] += x[k] * xx[k + i * W::NSTATES_val];
            }
        }
        return vecmath::two_norm(g);
    }

    /** Select the largest current gradient. */
    wff_type
    operator()(const W &vec_xz, wff_type &det_list,
               size_t num_coordinates = 1, int threads = 1) const override
    {
        return this->select_fragment(vec_xz, det_list, 1, threads);
    }
};

template<typename W, typename = std::enable_if_t<W::NSTATES_val == 1>>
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
                        const data_matrix_type &weight) const override
    {
        return fabs(value[0] * weight + value[1]);
    }

    /** Select the top block from current, unique coordinates. */
    wff_type
    operator()(const W &vec_xz, wff_type &det_list,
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

    if constexpr (W::NSTATES_val == 1)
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
            auto g   = vec_xz.get_grad(x, z);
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
            if constexpr (W::NSTATES_val == 1) {
                auto b = 3 * x;
                auto c = dA + 2 * x * x + xx;
                auto d = g;

                result = solve_cubic(b, c, d, depsilon, max_iter);
            } else {
                auto x2 = vecmath::inner_product(x, x);
                auto g2 = vecmath::inner_product(g, g);
                auto gTx = vecmath::inner_product(x, g);

                auto gTxxg = 0.0;
                for (int i = 0; i < W::NSTATES_val; i++)
                    for (int j = 0; j < W::NSTATES_val; j++)
                        gTxxg += g[i] * xx[i + j * W::NSTATES_val] * g[j];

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
template<typename H, typename W, typename = std::enable_if_t<W::NSTATES_val == 1>>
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
    if constexpr (W::NSTATES_val == 1) {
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
