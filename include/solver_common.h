#ifndef CDFCI_SOLVER_COMMON_H
#define CDFCI_SOLVER_COMMON_H 1

#include <array>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <ostream>

namespace cdfci_solver
{

template <typename Norm, typename Scale, typename Accum>
bool update_convergence(Norm squared_dx_norm, Scale scale,
                        Accum damping, Accum threshold, Accum &accumulated)
{
    const Accum dx_norm = std::sqrt(squared_dx_norm) * fabs(scale);
    accumulated = damping * accumulated + dx_norm;
    return accumulated < threshold;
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
