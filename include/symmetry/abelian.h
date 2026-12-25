// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License; see LICENSE in the project root.

#ifndef CDFCI_SYMMETRY_H
#define CDFCI_SYMMETRY_H

#include "determinant.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string_view>

namespace symmetry
{
using Irrep = int;

// Indexed by the PySCF XOR code. Molpro labels are its permutation.
struct PointGroup
{
    std::string_view name;
    int order;
    std::array<std::string_view, 8> names;
    std::array<int, 8> molpro;
};

inline constexpr PointGroup groups[] = {
    {"C1",  1, {"A"}, {1}},
    {"Ci",  2, {"Ag", "Au"}, {1, 2}},
    {"Cs",  2, {"A'", "A\""}, {1, 2}},
    {"C2",  2, {"A", "B"}, {1, 2}},
    {"C2v", 4, {"A1", "A2", "B1", "B2"}, {1, 4, 2, 3}},
    {"C2h", 4, {"Ag", "Bg", "Au", "Bu"}, {1, 4, 2, 3}},
    {"D2",  4, {"A", "B1", "B2", "B3"}, {1, 4, 3, 2}},
    {"D2h", 8, {"Ag", "B1g", "B2g", "B3g", "Au", "B1u", "B2u", "B3u"},
               {1, 4, 6, 7, 8, 5, 3, 2}}
};

inline const PointGroup &point_group(std::string_view name)
{
    for (const auto &group : groups)
        if (group.name == name) return group;
    throw std::invalid_argument("Unsupported Abelian point_group: " + std::string(name));
}

inline constexpr Irrep product(Irrep a, Irrep b) { return a ^ b; }

class AbelianSymmetry
{
    const PointGroup *group_;
    std::vector<Irrep> orbitals_;

public:
    // FCIDUMP has already expanded RHF labels to interleaved spin orbitals.
    AbelianSymmetry(std::string_view name, std::string_view convention,
                    const std::vector<int> &labels, int spin_orbitals)
        : group_(&point_group(name))
    {
        if (convention != "pyscf" && convention != "molpro")
            throw std::invalid_argument("orbsym_convention must be pyscf or molpro.");
        if (labels.empty() || labels.size() != static_cast<std::size_t>(spin_orbitals))
            throw std::invalid_argument("Symmetry requires one ORBSYM label per spin orbital after expansion.");

        orbitals_.reserve(labels.size());
        for (int label : labels)
        {
            Irrep id = label;
            if (convention == "molpro")
            {
                const auto begin = group_->molpro.begin();
                id = std::find(begin, begin + group_->order, label) - begin;
            }
            if (id < 0 || id >= group_->order)
                throw std::invalid_argument("Invalid ORBSYM " + std::to_string(label) +
                                            " for " + std::string(name) + " (" + std::string(convention) + ").");
            orbitals_.push_back(id);
        }
    }

    int spin_orbitals() const { return static_cast<int>(orbitals_.size()); }
    const PointGroup &group() const { return *group_; }
    Irrep orbital_irrep(std::size_t p) const { return orbitals_.at(p); }

    std::string_view irrep_name(Irrep id) const
    {
        if (id < 0 || id >= group_->order) throw std::out_of_range("Invalid irrep index.");
        return group_->names[id];
    }

    template <int N>
    Irrep determinant_irrep(const Determinant<N> &det) const
    {
        Irrep id = 0;
        for (int i = 0; i < N; ++i)
            for (auto bits = det.repr[i]; bits; bits &= bits - 1)
                id = product(id, orbital_irrep(i * Determinant<N>::det_size + CTZ(bits)));
        return id;
    }
};
} // namespace symmetry

#endif
