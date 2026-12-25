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

#ifndef CDFCI_PTB_H
#define CDFCI_PTB_H 1

#include "config.h"
#include <array>
#include <cmath>

inline void set_energy_correction_status(EnergyCorrectionResult &result)
{
    result.external_valid = std::isfinite(result.variational_energy) &&
                            std::isfinite(result.external_correction);
    result.internal_valid = std::isfinite(result.internal_correction);
    result.valid = result.external_valid && result.internal_valid &&
                   std::isfinite(result.corrected_energy);
    result.status = result.valid ? "unchecked" : "non_finite";
}

// Accumulate BOTH internal Olsen and external PT2 terms from {c_i, b_i, H_ii}
// records, where b approximates Hc. "Internal" means c_i != 0; "external"
// means c_i == 0. The caller supplies E, the fixed HF pivot p, and its
// coefficients c_p and b_p. Define a_i = (b_p / c_p) * c_i - b_i.
//
// The returned array contains UNNORMALIZED sums:
//   [0] A = sum_internal,i!=p a_i^2 / (H_ii - E)
//   [1] B = sum_internal,i!=p a_i*c_i / (H_ii - E)
//   [2] C = sum_internal,i!=p c_i^2 / (H_ii - E)
//   [3] R = sum_internal (E*c_i - b_i)^2  (including the pivot)
//   [4] P = sum_external b_i^2 / (E - H_ii)
//
// With include_internal=false only external PT2 is accumulated.
template <typename W>
std::array<double, 5> energy_correction_sums(
    const W &wf, double energy, const typename W::key_type &pivot,
    double c_p, double b_p, bool include_internal)
{
    static_assert(W::cache_hii, "Energy correction requires cached H_ii");
    const double ratio = include_internal && c_p != 0 ? b_p / c_p : 0;
    return wf.sum([&](const auto &entry) {
        std::array<double, 5> terms{};
        const double c = entry.second[0], b = entry.second[1];
        if (c == 0) {
            // External PT2 numerator sum P, with the E - H_ii sign convention.
            if (b != 0) terms[4] = b * b / (energy - entry.second[2]);
        } else if (include_internal && c_p != 0) {
            const double residual = energy * c - b;
            terms[3] = residual * residual;
            if (!typename W::key_equal{}(entry.first, pivot)) {
                // Internal Olsen sums use the opposite gap H_ii - E.
                const double inverse_gap = 1.0 / (entry.second[2] - energy);
                const double a = ratio * c - b;
                terms[0] = a * a * inverse_gap;
                terms[1] = a * c * inverse_gap;
                terms[2] = c * c * inverse_gap;
            }
        }
        return terms;
    });
}

// Convert the five unnormalized sums into external PT2, optional internal
// Olsen, and their total energy using N = norm, E = energy and H_pp = hp.
inline EnergyCorrectionResult finish_energy_correction(
    double norm, double energy, double c_p, double hp,
    const std::array<double, 5> &sums, bool include_internal)
{
    EnergyCorrectionResult out;
    if (!(norm > 0) || !std::isfinite(norm)) {
        out.status = "invalid_norm";
        return out;
    }
    out.variational_energy = energy;
    out.external_correction = sums[4] / norm;
    out.external_valid = std::isfinite(energy) && std::isfinite(out.external_correction);
    if (include_internal && c_p == 0) {
        out.status = "zero_hf_coefficient";
        return out;
    }
    out.internal_correction = 0;
    if (include_internal) {
        const double mp = hp - energy;
        // Delta_Olsen = (-A + m_p*B^2 / (c_p^2 + m_p*C)) / N.
        out.internal_correction =
            (-sums[0] + mp * sums[1] * sums[1] / (c_p * c_p + mp * sums[2])) / norm;
        out.internal_residual_norm = std::sqrt(sums[3] / norm);
    }
    out.corrected_energy = energy + out.external_correction + out.internal_correction;
    set_energy_correction_status(out);
    return out;
}

template <typename W>
EnergyCorrectionResult compute_energy_correction(
    const W &wf, const typename W::key_type &hf, bool include_internal = true)
{
    static_assert(W::STATE_CAPACITY == 1 && W::cache_hii,
                  "Cached correction requires single-state {c,b,H_ii} records");
    const double norm = static_cast<double>(wf.get_xx());
    if (!(norm > 0) || !std::isfinite(norm))
        return finish_energy_correction(norm, 0, 0, 0, {}, include_internal);
    const double energy = static_cast<double>(wf.get_xz()) / norm;
    const auto value = wf.local_get_value_or_zero(hf);
    const auto sums = energy_correction_sums(wf, energy, hf, value[0], value[1], include_internal);
    return finish_energy_correction(norm, energy, value[0], value[2], sums, include_internal);
}

#endif
