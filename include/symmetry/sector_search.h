// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License. See LICENSE in the project root.
#ifndef CDFCI_SECTOR_SEARCH_H
#define CDFCI_SECTOR_SEARCH_H

#include "symmetry/sector_space.h"
#include <cmath>
#include <map>
#include <set>
#include <tuple>

namespace symmetry
{
inline int spin_multiplicity_number(double s2, int ms2)
{
    if (!std::isfinite(s2)) return 0;
    const int twice_s = int(std::round(std::sqrt(1 + 4 * std::max(0., s2)) - 1));
    if (twice_s < std::abs(ms2) || (twice_s - ms2) % 2 ||
        std::abs(s2 - 0.25 * twice_s * (twice_s + 2)) > 1e-5)
        return 0;
    return twice_s + 1;
}

// Group the computed spectrum before truncating to K: a tie can straddle K.
// Number states independently for each (irrep, multiplicity), never by tie order.
inline void identify_states(std::vector<StateResult> &states, int k, int ms2)
{
    constexpr double ev_per_ha = 27.211386246;
    constexpr double tie_ha = 1e-9;
    using Label = std::pair<int, int>;
    std::map<Label, int> ordinal;
    std::set<int> uncertain;
    int cluster = 0;
    for (int first = 0, end; first < k; first = end)
    {
        end = first + 1;
        while (end < int(states.size()) && states[end].energy - states[first].energy < tie_ha)
            ++end;
        if (end - first > 1) ++cluster;
        std::map<Label, int> counts;
        for (int i = first; i < end; ++i)
        {
            auto &s = states[i];
            s.excitation_ev = (s.energy - states.front().energy) * ev_per_ha;
            s.cluster_size = end - first;
            s.cluster_id = s.cluster_size > 1 ? cluster : 0;
            s.multiplicity = spin_multiplicity_number(s.spin_squared, ms2);
            // A missing spin or unconverged lower root makes later ordinals in
            // this irrep unreliable, even for a well-converged higher root.
            if (!s.converged || !s.multiplicity) uncertain.insert(s.sector);
            ++counts[{s.sector, s.multiplicity}];
        }
        for (int i = first; i < end; ++i)
        {
            auto &s = states[i];
            const Label label{s.sector, s.multiplicity};
            const int n = ++ordinal[label];
            if (!uncertain.count(s.sector) && counts.at(label) == 1)
                s.assignment = std::to_string(n) + "^" + std::to_string(s.multiplicity) + s.irrep;
        }
    }
}

inline void merge(Result &result, int k, int ms2 = 0)
{
    result.converged = true;
    const bool spin = !result.sectors.empty() && !result.sectors.front().spin_squared.empty();
    if (!result.sectors.empty()) result.residual_threshold = result.sectors.front().residual_threshold;
    for (const auto &block : result.sectors)
    {
        result.converged &= block.converged;
        if (block.residual_threshold != result.residual_threshold ||
            (block.residual_threshold > 0 && block.residuals.size() != block.energies.size()))
            throw std::runtime_error("Inconsistent sector residuals.");
        result.iterations += block.iterations;
        if (block.spin_squared.size() != (spin ? block.energies.size() : 0))
            throw std::runtime_error("Inconsistent sector spin expectations.");
        result.spin_seconds += block.spin_seconds;
        result.hamiltonian_columns += block.hamiltonian_columns;
        for (int i = 0; i < int(block.energies.size()); ++i)
        {
            if (!std::isfinite(block.energies[i])) throw std::runtime_error("Non-finite sector energy.");
            const bool checked = !block.residuals.empty();
            const double residual = checked ? block.residuals.at(i) : 0.;
            const bool ok = checked ? residual <= block.residual_threshold : block.converged;
            result.states.push_back({block.energies[i], block.sector, block.irrep, i, ok, residual});
            if (spin) result.states.back().spin_squared = block.spin_squared[i];
        }
    }
    std::sort(result.states.begin(), result.states.end(), [](const auto &a, const auto &b) {
        return std::tie(a.energy, a.sector, a.local_index) < std::tie(b.energy, b.sector, b.local_index);
    });
    if (k < 1 || int(result.states.size()) < k) throw std::runtime_error("Incomplete sector spectrum.");
    identify_states(result.states, k, ms2);
    result.states.resize(k);
    result.energy = result.states.front().energy;
    for (const auto &state : result.states)
    {
        result.state_energies.push_back(state.energy);
        if (spin) result.state_spin_squared.push_back(state.spin_squared);
        if (result.residual_threshold > 0) result.state_residuals.push_back(state.residual);
    }
}

// The callback may be a numerical solver or a table of precomputed spectra.
template<class SolveSector>
Result search_all_sectors(const SectorSpace &space, SolveSector solve)
{
    Result result;
    for (Irrep g = 0; g < space.size(); ++g)
    {
        const int num_working_states = space.num_working_states(g);
        if (!num_working_states) continue;
        SectorResult block = solve(g, num_working_states);
        if (int(block.energies.size()) != std::min(num_working_states, space.num_target_states))
            throw std::runtime_error("Wrong sector root count.");
        block.sector = g;
        block.irrep = space.sym.irrep_name(g);
        result.sectors.push_back(std::move(block));
    }
    merge(result, space.num_target_states, space.nalpha - space.nbeta);
    return result;
}
} // namespace symmetry
#endif
