// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License. See LICENSE in the project root.
#ifndef CDFCI_ENERGY_SHIFT_H
#define CDFCI_ENERGY_SHIFT_H

namespace cdfci_solver
{
enum class EnergyShiftPolicy { positive_only, center_highest_ritz };

// Energies are measured in the current origin, including on a threshold retry.
// A Ritz upper bound at -1 Ha keeps the requested roots below zero.
inline double additional_shift(EnergyShiftPolicy policy, double lowest, double highest)
{
    if (policy == EnergyShiftPolicy::center_highest_ritz) return highest + 1.0;
    return lowest > 0 ? lowest + 1.0 : 0.0;
}

template<class H>
class RestoreShift
{
    H &h;
    double shift;
public:
    explicit RestoreShift(H &ham) : h(ham), shift(h.get_shift()) {}
    ~RestoreShift() { h.apply_shift(shift); }
};
} // namespace cdfci_solver
#endif
