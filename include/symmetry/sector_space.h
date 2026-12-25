// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License. See LICENSE in the project root.
#ifndef CDFCI_SECTOR_SPACE_H
#define CDFCI_SECTOR_SPACE_H

#include "symmetry/abelian.h"

namespace symmetry
{
// Prefix counts for one spin string, capped at the working state count. Only lower ranks
// are ever requested, so saturation does not change unranking.
class SpinStrings
{
    const AbelianSymmetry &sym;
    int spin, orbitals, electrons;
    std::vector<std::array<int, 8>> counts;

    int count(int p, int n, int g) const
    {
        return counts[p * (electrons + 1) + n][g];
    }

public:
    SpinStrings(const AbelianSymmetry &s, int sigma, int norb, int ne, int k)
        : sym(s), spin(sigma), orbitals(norb), electrons(ne)
    {
        if (ne < 0 || ne > norb || k < 1 || s.spin_orbitals() % 2)
            throw std::invalid_argument("Invalid spin space or state count.");
        counts.resize((norb + 1) * (ne + 1));
        counts[0][0] = 1;
        for (int p = 1; p <= norb; ++p)
            for (int n = 0; n <= std::min(p, ne); ++n)
                for (int g = 0; g < sym.group().order; ++g)
                {
                    long long value = count(p - 1, n, g);
                    if (n) value += count(p - 1, n - 1, g ^ sym.orbital_irrep(2 * (p - 1) + spin));
                    counts[p * (ne + 1) + n][g] = std::min<long long>(k, value);
                }
    }

    int size(int g) const { return count(orbitals, electrons, g); }

    template<int N>
    void unrank(int g, int rank, Determinant<N> &det) const
    {
        int n = electrons;
        for (int p = orbitals - 1; p >= 0 && n; --p)
        {
            int empty = count(p, n, g);
            if (rank < empty) continue;
            rank -= empty;
            det.set_orbital(2 * p + spin);
            g ^= sym.orbital_irrep(2 * p + spin);
            --n;
        }
    }
};

// The orbital labels must outlive this space. Counts are capped at the
// working state count so the entire fixed-Ms dimension need never fit in an int.
class SectorSpace
{
    SpinStrings alpha, beta;
    std::vector<int> working_states_per_sector;

public:
    const AbelianSymmetry &sym;
    const int norb, nalpha, nbeta, num_target_states;

    SectorSpace(const AbelianSymmetry &labels, int na, int nb, int k, int requested_working_states = 0)
        : alpha(labels, 0, labels.spin_orbitals() / 2, na, std::max(k, requested_working_states)),
          beta(labels, 1, labels.spin_orbitals() / 2, nb, std::max(k, requested_working_states)),
          working_states_per_sector(labels.group().order), sym(labels), norb(labels.spin_orbitals()),
          nalpha(na), nbeta(nb), num_target_states(k)
    {
        if (k < 1) throw std::invalid_argument("Expected a positive state count.");
        long long total = 0;
        for (int g = 0; g < size(); ++g)
        {
            int &count = working_states_per_sector[g];
            for (int a = 0; a < size(); ++a)
                count = std::min<long long>(std::max(k, requested_working_states),
                                            count + 1LL * alpha.size(a) * beta.size(g ^ a));
            total += count;
        }
        if (total < k) throw std::invalid_argument("num_states exceeds the fixed-Ms space dimension.");
    }

    int size() const { return sym.group().order; }
    int num_working_states(Irrep g) const { return working_states_per_sector.at(g); }

    template<int N>
    Determinant<N> unrank(Irrep g, int rank) const
    {
        if (rank < 0 || rank >= num_working_states(g)) throw std::out_of_range("Sector rank outside capped space.");
        for (int a = 0; a < size(); ++a)
        {
            const int b = g ^ a;
            const auto pairs = 1LL * alpha.size(a) * beta.size(b);
            if (rank < pairs)
            {
                Determinant<N> det;
                alpha.unrank(a, rank / beta.size(b), det);
                beta.unrank(b, rank % beta.size(b), det);
                return det;
            }
            rank -= pairs;
        }
        throw std::logic_error("Inconsistent sector dimension.");
    }
};
} // namespace symmetry
#endif
