#ifndef CDFCI_SOLVER_ITERATION_H
#define CDFCI_SOLVER_ITERATION_H 1

#include "option.h"
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ostream>

namespace cdfci_solver
{

// Common to serial, OpenMP and distributed solves. A fixed iteration
// budget suppresses early exit, but the final residual still determines status.
struct RitzConvergence
{
    double residual_threshold = 1e-8;
    size_t residual_check_interval = 1000;
    double stopping_dx_damping_factor = 0;
    bool fixed_iterations = false;
    bool converged = false;
    std::vector<double> state_residuals;

    void configure_convergence(Option &opt, bool warn = true)
    {
        const auto &threshold = opt.emplace("residual_threshold", residual_threshold).first.value();
        if (!threshold.is_number() || !(threshold > 0.) || !std::isfinite(threshold.get<double>()))
            throw std::invalid_argument("residual_threshold must be positive and finite.");
        residual_threshold = threshold.get<double>();
        const auto &interval = opt.emplace("residual_check_interval", residual_check_interval).first.value();
        if (!interval.is_number_integer() || interval < 1)
            throw std::invalid_argument("residual_check_interval must be a positive integer.");
        residual_check_interval = interval.get<size_t>();
        stopping_dx_damping_factor = opt.at("stopping_dx_damping_factor").get<double>();
        if (!(stopping_dx_damping_factor >= 0 && stopping_dx_damping_factor <= 1))
            throw std::invalid_argument("stopping_dx_damping_factor must be between 0 and 1.");
        if (opt.contains("stopping_dx_threshold")) {
            const double legacy = opt.at("stopping_dx_threshold").get<double>();
            if (!std::isfinite(legacy) || legacy < 0)
                throw std::invalid_argument("stopping_dx_threshold must be finite and nonnegative.");
            fixed_iterations = legacy == 0;
            if (warn && !fixed_iterations)
                std::cerr << "Warning: stopping_dx_threshold is deprecated and ignored. "
                             "Set residual_threshold in Ha instead.\n";
        }
    }

    void update_dx(double squared_norm, double scale, double &dx) const
    {
        dx = stopping_dx_damping_factor * dx + std::sqrt(squared_norm) * std::abs(scale);
    }

    template<class Compute>
    bool check_residuals(size_t iteration, size_t limit, Compute compute)
    {
        if (iteration != limit && iteration % residual_check_interval != 0)
            return false;
        state_residuals = compute();
        for (double eta : state_residuals)
            if (!std::isfinite(eta)) throw std::runtime_error("Non-finite Ritz residual.");
        converged = !state_residuals.empty() &&
            *std::max_element(state_residuals.begin(), state_residuals.end()) <= residual_threshold;
        return converged && !fixed_iterations;
    }

    void write_residuals(std::ostream &out) const
    {
        for (size_t i = 0; i < state_residuals.size(); ++i)
            out << "Ritz residual " << i << ": " << std::scientific << std::setprecision(6)
                << state_residuals[i] << (state_residuals[i] <= residual_threshold ? " converged" : " unconverged") << '\n';
    }

    void store_convergence(Result &result) const
    {
        result.state_residuals = state_residuals;
        result.residual_threshold = residual_threshold;
        result.converged = converged;
    }
};

// Include Z-only entries. Compressed Z can underestimate the full-space norm.
// MPI sums these local squared norms before normalizing by global x^T x.
template<class W>
double local_residual_squared(const W &wf, double energy)
{
    return wf.sum([energy](const auto &entry) {
        const double r = entry.second[W::STATE_CAPACITY] - energy * entry.second[0];
        return r * r;
    });
}

inline double normalized_residual(double squared, double xx)
{
    if (!(xx > 0) || !std::isfinite(xx))
        throw std::runtime_error("Invalid norm for a single Ritz state.");
    return std::sqrt(squared / xx);
}

inline void write_iteration_header(std::ostream &out, const char *candidate_label,
                                   bool correction = false)
{
    out << std::setw(13) << std::left << "Iteration";
    out << std::setw(18) << std::right << "Energy";
    if (correction) {
        out << std::setw(20) << "PT2" << std::setw(20) << "Olsen" << std::setw(20) << "Ecorr";
    }
    out << std::setw(18) << "dx";
    out << std::setw(15) << "|x|_0";
    out << std::setw(15) << "|z|_0";
    out << std::setw(9) << candidate_label;
    out << std::setw(10) << "Time";
    out << std::endl;
}

inline void write_iteration_line(std::ostream &out, size_t iteration,
                                 double energy, double dx, size_t x_size,
                                 size_t z_size, size_t candidate_size,
                                 double time, const std::array<double, 3> *correction = nullptr)
{
    out << std::setw(13) << std::left << iteration;
    out << std::setw(18) << std::right << std::fixed
        << std::setprecision(10) << energy;
    if (correction) {
        out << std::setw(20) << std::scientific << std::setprecision(10) << (*correction)[0];
        out << std::setw(20) << (*correction)[1];
        out << std::setw(20) << std::fixed << (*correction)[2];
    }
    out << std::setw(18) << std::scientific
        << std::setprecision(4) << dx;
    out << std::setw(15) << x_size;
    out << std::setw(15) << z_size;
    out << std::setw(9) << candidate_size;
    out << std::setw(10) << std::fixed
        << std::setprecision(2) << time;
    out << std::endl;
}

inline void write_final(std::ostream &out, double energy, size_t iterations)
{
    out << "Final FCI Energy: " << std::setw(30)
        << std::right << std::fixed << std::setprecision(16)
        << energy << std::endl;
    out << "Iterations: " << iterations << std::endl;
}

} // namespace cdfci_solver

#endif
