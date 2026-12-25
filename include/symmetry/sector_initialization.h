// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License. See LICENSE in the project root.
#ifndef CDFCI_SECTOR_INITIALIZATION_H
#define CDFCI_SECTOR_INITIALIZATION_H

#include "symmetry/sector_space.h"
#include <optional>
#include <tuple>

namespace symmetry
{
template<int N, class Diagonal>
std::vector<std::vector<Determinant<N>>> select_sector_seeds(
    const SectorSpace &space, const Determinant<N> &ref, Diagonal diagonal,
    bool expand_shell = false, int initial_limit = 0, bool singles_only = false, int only_sector = -1)
{
    using Det = Determinant<N>;
    const int m = space.size();
    const auto occ = ref.get_occupied_orbitals();
    if ((!occ.empty() && occ.back() >= space.norb) ||
        ref.popcount() != space.nalpha + space.nbeta || std::count_if(occ.begin(), occ.end(),
        [](int p) { return p % 2 == 0; }) != space.nalpha)
        throw std::invalid_argument("ref_det_occ does not match NELEC and MS2.");

    // Stream the reference and all spin-preserving singles/doubles once.
    // No Hamiltonian coupling to the reference is required.
    using Candidate = std::pair<double, Det>;
    std::vector<std::vector<Candidate>> heaps(m);
    auto less = [](const Candidate &a, const Candidate &b) {
        return std::tie(a.first, a.second.repr) < std::tie(b.first, b.second.repr);
    };
    auto visit = [&](Det d) {
        const int g = space.sym.determinant_irrep(d);
        if (only_sector >= 0 && only_sector != g) return;
        auto &heap = heaps[g];
        Candidate item{diagonal(d), d};
        // Ground-state CI retains several rows but still needs only one root.
        // XCDFCI uses a bounded pool for ties at the last working state.
        const int limit = initial_limit ? initial_limit : (expand_shell ? 4 : 1) * space.num_working_states(g);
        if (int(heap.size()) == limit)
        {
            if (!less(item, heap.front())) return;
            std::pop_heap(heap.begin(), heap.end(), less);
            heap.pop_back();
        }
        heap.push_back(item);
        std::push_heap(heap.begin(), heap.end(), less);
    };
    visit(ref);
    auto virt = ref.get_unoccupied_orbitals(space.norb);
    for (int i : occ)
        for (int a : virt)
        {
            Det d = ref;
            d.clear_orbital(i);
            d.set_orbital(a);
            if (i % 2 == a % 2) visit(d);
            if (singles_only) continue;
            for (int j : occ) if (j > i)
                for (int b : virt) if (b > a && i % 2 + j % 2 == a % 2 + b % 2)
                {
                    Det e = d;
                    e.clear_orbital(j);
                    e.set_orbital(b);
                    visit(e);
                }
        }

    std::vector<std::vector<Det>> blocks(m);
    for (int g = 0; g < m; ++g)
    {
        if (only_sector >= 0 && only_sector != g) continue;
        const int num_working_states = space.num_working_states(g);
        auto &seeds = blocks[g];
        std::sort_heap(heaps[g].begin(), heaps[g].end(), less);
        for (const auto &item : heaps[g])
        {
            if (expand_shell && int(seeds.size()) >= num_working_states &&
                item.first - heaps[g][num_working_states - 1].first > 1e-12) break;
            seeds.push_back(item.second);
        }
        //  Use the actual candidates when the initial number is insufficient.
        for (int i = 0; int(seeds.size()) < num_working_states; ++i)
        {
            auto d = space.unrank<N>(g, i);
            if (std::none_of(seeds.begin(), seeds.end(), [&](const Det &other) {
                return other.repr == d.repr;
            })) seeds.push_back(d);
        }
    }
    return blocks;
}

// Without a sector search use the reference irrep, or one C1 block when
// ORBSYM is unavailable. Do not evaluate diagonals in the other sectors.
template<class H, int N>
std::vector<Determinant<N>> reference_sector_seeds(
    H &h, const Determinant<N> &ref, int limit, bool singles_only)
{
    std::optional<AbelianSymmetry> trivial;
    if (!h.spatial_symmetry)
        trivial.emplace("C1", "pyscf", std::vector<int>(h.norb, 0), h.norb);
    const auto &sym = h.spatial_symmetry ? *h.spatial_symmetry : *trivial;
    const int na = (h.nelec + h.ms2) / 2;
    const SectorSpace space(sym, na, h.nelec - na, 1);
    const int g = sym.determinant_irrep(ref);
    auto blocks = select_sector_seeds(space, ref, [&](auto &det) { return h.get_diagonal(det); },
                                      false, limit, singles_only, g);
    return std::move(blocks[g]);
}
} // namespace symmetry
#endif
