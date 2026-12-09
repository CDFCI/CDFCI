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

#ifndef CDFCI_FCIDUMP_H
#define CDFCI_FCIDUMP_H

#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <regex>
#include <exception>
#include <stdexcept>
#include <type_traits>
#include <algorithm>
#include <limits>
#include <charconv>
#include <string_view>
#include <locale>
#include <map>
#include <cctype>
#include "lib/json/json.hpp"
#include "determinant.h"

struct pair_hash
{
    template <class T>
    std::size_t operator()(const std::pair<T, T> &p) const
    {
        return std::hash<T>{}((p.first << 10) + p.second);
    }
};

template <typename Orbital, typename ValueType>
std::vector<std::pair<Orbital, ValueType>>
get_sorted_orbital_energy(const std::unordered_map<Orbital, ValueType> &orbital_energy_map, int norb)
{
    std::vector<std::pair<Orbital, ValueType>> sorted_energy;
    if (orbital_energy_map.empty())
    {
        for (auto i = 0; i < norb; ++i)
        {
            sorted_energy.emplace_back(i, i);
        }
        std::cout << "Warning: no orbital energy found. Assume orbitals are sorted."
                  << std::endl
                  << std::endl;
    }
    else
    {
        sorted_energy.assign(orbital_energy_map.begin(), orbital_energy_map.end());
        std::sort(sorted_energy.begin(), sorted_energy.end(),
                  [](const auto &a, const auto &b)
                  {
                      return a.second < b.second;
                  });
    }
    return sorted_energy;
}

namespace cdfci_fcidump_detail
{
    inline void validate_electron_sector(int norb, int nelec, int ms2)
    {
        // Wide arithmetic also handles INT_MIN/INT_MAX inputs without overflow.
        const long long alpha_twice = static_cast<long long>(nelec) + ms2;
        const long long beta_twice = static_cast<long long>(nelec) - ms2;
        if (norb <= 0 || nelec < 0 || nelec > norb ||
            alpha_twice < 0 || beta_twice < 0 || alpha_twice % 2 != 0 ||
            alpha_twice / 2 > (static_cast<long long>(norb) + 1) / 2 || beta_twice / 2 > norb / 2)
            throw std::invalid_argument("Incompatible NORB, NELEC and MS2 in FCIDUMP electron sector.");
    }

    template <typename T, typename = void>
    struct HasFromChars : std::false_type {};

    template <typename T>
    struct HasFromChars<T, std::void_t<decltype(std::from_chars(
        std::declval<const char *>(), std::declval<const char *>(), std::declval<T &>()))>>
        : std::true_type {};

    // Bounded buffering keeps numeric conversion independent of stream locale
    // machinery. Tokens may span buffers, lines, or the final unterminated line.
    class IntegralReader
    {
        std::ifstream &input;
        bool classic_locale;
        std::vector<char> buffer;
        size_t position = 0, end = 0;
        std::string split_token;
        std::string_view pending_token;
        size_t records_read = 0;

        static bool whitespace(char c)
        {
            return c == ' ' || (c >= '\t' && c <= '\r');
        }

        bool refill()
        {
            input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
            if (input.bad() || (input.fail() && !input.eof()))
                throw std::runtime_error("I/O failure while reading FCIDUMP integrals.");
            position = 0;
            end = static_cast<size_t>(input.gcount());
            return end != 0;
        }

        bool next_token(std::string_view &token)
        {
            if (!pending_token.empty())
            {
                token = pending_token;
                pending_token = {};
                return true;
            }
            do
            {
                if (position == end && !refill())
                    return false;
                while (position < end && whitespace(buffer[position]))
                    ++position;
            } while (position == end);

            size_t begin = position;
            while (position < end && !whitespace(buffer[position]))
                ++position;
            if (position < end || input.eof())
            {
                token = std::string_view(buffer.data() + begin, position - begin);
                return true;
            }

            split_token.assign(buffer.data() + begin, position - begin);
            while (refill())
            {
                while (position < end && !whitespace(buffer[position]))
                    ++position;
                split_token.append(buffer.data(), position);
                if (position < end || input.eof())
                    break;
            }
            token = split_token;
            return true;
        }

        template <typename T>
        bool number(T &value, std::string_view token)
        {
            const char *first = token.data();
            const char *last = first + token.size();
            if (first != last && *first == '+')
            {
                ++first; // from_chars deliberately does not accept a leading '+'.
                if (first != last && (*first == '+' || *first == '-'))
                    return false;
            }
            if (first == last)
                return false;
            if constexpr (std::is_floating_point<T>::value)
            {
                const char *digit = first + (*first == '-');
                if (digit == last || !((*digit >= '0' && *digit <= '9') || *digit == '.'))
                    return false; // Preserve formatted extraction's rejection of inf/nan.
            }
            const auto result = std::from_chars(first, last, value);
            if (result.ec == std::errc())
            {
                pending_token = std::string_view(result.ptr, last - result.ptr);
                return true;
            }
            if constexpr (std::is_floating_point<T>::value)
            {
                if (result.ec == std::errc::result_out_of_range)
                {
                    // Formatted extraction accepts values rounded down to zero,
                    // but rejects overflow. Retain its behavior at the range limits.
                    std::istringstream slow{std::string(token)};
                    slow.imbue(input.getloc());
                    if (!(slow >> value))
                        return false;
                    const size_t consumed = slow.eof() ? token.size() : static_cast<size_t>(slow.tellg());
                    pending_token = token.substr(consumed);
                    return true;
                }
            }
            return false;
        }

        template <typename T>
        bool number(T &value)
        {
            std::string_view token;
            return next_token(token) && number(value, token);
        }

    public:
        explicit IntegralReader(std::ifstream &stream, size_t buffer_size = 1 << 20)
            : input(stream), classic_locale(stream.getloc() == std::locale::classic())
        {
            if constexpr (HasFromChars<double>::value)
                if (classic_locale)
                    buffer.resize(std::max<size_t>(1, buffer_size));
        }

        template <typename Value>
        bool read(Value &value, Orbital &i, Orbital &a, Orbital &j, Orbital &b)
        {
            // Only a clean EOF before a record returns false. An invalid value
            // or EOF within a record must not silently truncate the Hamiltonian.
            auto finish_record = [&](bool parsed) {
                if (!parsed)
                    throw std::invalid_argument("Malformed or incomplete FCIDUMP integral record " +
                                                std::to_string(records_read + 1) + ".");
                ++records_read;
                return true;
            };
            if constexpr (HasFromChars<Value>::value)
                if (classic_locale)
                {
                    std::string_view token;
                    if (!next_token(token)) return false;
                    return finish_record(number(value, token) && number(i) && number(a) && number(j) && number(b));
                }
            input >> std::ws;
            if (input.eof() && !input.bad()) return false;
            return finish_record(static_cast<bool>(input >> value >> i >> a >> j >> b));
        }
    };
}

class Fcidump
{
public:
    using value_type = double;

    /* FCIDUMP header */

    int              norb;               // Number of spin-orbitals (not orbitals, consistent with UHF).
    int              nelec;              // Number of electrons.
    int              ms2;                // Spin
    std::vector<int> orbital_symmetries; // Optional Orbital symmetries.
    bool             uhf;                // Optional (Psi4/HANDE only). True if Unrestricted Hartree-Fock (UHF) is
                                         // used. False if RHF is used.

    // isym is not used.

    /* FCIDUMP body (integrals) */

    // Sparse storage for UHF and explicitly constructed spin-orbital tensors.
    // RHF files use packed spatial integrals instead (see private members below).
    std::unordered_map<OrbitalPair, std::unordered_map<OrbitalPair, value_type, pair_hash>, pair_hash> two_body_integral;

    // Store one-body integrals in a norb * norb dense matrix.
    std::vector<std::vector<value_type>> one_body_integral;

    // Store the orbital energy in the format of (i, energy).
    // Note this is optional, which is provided by Psi4/HANDE but not PySCF.
    // Currently, it is only used to find the Hartree-Fock state for initialization.
    std::unordered_map<Orbital, value_type> orbital_energy;

    // The core energy.
    value_type core_energy = 0.0;

    Fcidump() {}

    Fcidump(int norb_, int nelec_, int ms2_,
            const std::vector<int> &sym  = {},
            bool                    uhf_ = false)
        : norb(norb_), nelec(nelec_), ms2(ms2_),
          orbital_symmetries(sym), uhf(uhf_) {}

    Fcidump(const std::string file_path, int max_spin_orbitals = std::numeric_limits<int>::max())
    { from_file(file_path, max_spin_orbitals); }

    void from_file(const std::string file_path, int max_spin_orbitals = std::numeric_limits<int>::max())
    {
        try
        {
            std::ifstream f(file_path);
            if (f.fail())
            {
                throw std::invalid_argument("Failed to open the FCIDUMP file " +
                                            file_path);
            }

            // A reload must not keep the previous file's storage backend or entries.
            two_body_integral.clear();
            std::vector<value_type>().swap(rhf_integrals);
            std::vector<bool>().swap(rhf_integrals_present);
            one_body_integral.clear();
            orbital_energy.clear();
            core_energy = 0.0;

            auto header = read_header(f);
            // Typed Hamiltonians reject unsupported sizes before integral allocation.
            if (header.norb > max_spin_orbitals)
                throw std::invalid_argument("FCIDUMP orbital space exceeds determinant storage capacity.");
            norb = header.norb;
            nelec = header.nelec;
            ms2 = header.ms2;
            uhf = header.uhf;
            orbital_symmetries = std::move(header.orbital_symmetries);

            // Initialize one_body_integral
            one_body_integral.resize(norb);
            for (auto &v : one_body_integral)
                v.resize(norb, 0);

            // Read FCIDUMP body (integrals).
            if (uhf)
                read_integral_uhf(f);
            else
            {
                initialize_packed_rhf_integrals();
                read_integral_rhf(f);
            }
            return;
        }
        catch (const std::exception &e)
        {
            throw std::invalid_argument("Can not read the FCIDUMP file " + file_path +
                                        ". " + e.what());
        }
    }

    static int read_norb(const std::string file_path)
    {
        std::ifstream f(file_path);
        if (f.fail())
        {
            throw std::invalid_argument("FCIDUMP file fails to open: " + file_path);
        }

        return read_header(f).norb;
    }

    void read_integral_uhf(std::ifstream &f)
    {
        Orbital    i, j, a, b;
        value_type integral;
        cdfci_fcidump_detail::IntegralReader reader(f);
        while (reader.read(integral, i, a, j, b))
        {
            validate_integral_indices(i, a, j, b);
            // Two-body integrals
            if (i && a && j && b)
            {
                // [symmetry]
                // <ij|g|ab>
                insert_two_body_(i - 1, j - 1, a - 1, b - 1, integral);
                // <ib|g|aj>
                insert_two_body_(i - 1, b - 1, a - 1, j - 1, integral);
                // <aj|g|ib>
                insert_two_body_(a - 1, j - 1, i - 1, b - 1, integral);
                // <ab|g|ij>
                insert_two_body_(a - 1, b - 1, i - 1, j - 1, integral);
            }
            // One-body integrals <i|f|a>
            else if (a)
            {
                one_body_integral[i - 1][a - 1] = integral;
                one_body_integral[a - 1][i - 1] = integral;
            }
            // Orbital energy
            else if (i)
            {
                orbital_energy.insert({i - 1, integral});
            }
            // Core energy
            else
            {
                core_energy = integral;
            }
        }
        return;
    }

    Orbital alpha(const Orbital i) const { return 2 * i - 2; }
    Orbital beta(const Orbital i) const { return 2 * i - 1; }

    void read_integral_rhf(std::ifstream &f)
    {
        Orbital    i, j, a, b;
        value_type integral;
        cdfci_fcidump_detail::IntegralReader reader(f);
        while (reader.read(integral, i, a, j, b))
        {
            validate_integral_indices(i, a, j, b);
            // Two-body integrals
            if (i && a && j && b)
            {
                if (uses_packed_rhf_integrals())
                    insert_packed_rhf_integral(i - 1, a - 1, j - 1, b - 1, integral);
                else
                {
                    rhf_insert_two_body_(i, j, a, b, integral);
                    rhf_insert_two_body_(i, b, a, j, integral);
                    rhf_insert_two_body_(a, j, i, b, integral);
                    rhf_insert_two_body_(a, b, i, j, integral);
                }
            }
            // One-body integrals <i|f|a>
            else if (a)
            {
                one_body_integral[alpha(i)][alpha(a)] = integral;
                one_body_integral[beta(i)][beta(a)]   = integral;
                one_body_integral[alpha(a)][alpha(i)] = integral;
                one_body_integral[beta(a)][beta(i)]   = integral;
            }
            // Orbital energy
            else if (i)
            {
                orbital_energy.insert({alpha(i), integral});
                orbital_energy.insert({beta(i), integral});
            }
            // Core energy
            else
            {
                core_energy = integral;
            }
        }
        return;
    }

    // Helper function. Insert four combinations of spin-orbitals from orbitals.
    // [symmetry]
    void rhf_insert_two_body_(const Orbital i, const Orbital j, const Orbital a,
                              const Orbital b, const value_type integral)
    {
        if (uses_packed_rhf_integrals())
        {
            insert_packed_rhf_integral(i - 1, a - 1, j - 1, b - 1, integral);
            return;
        }
        // Insert four spin-orbitals combination.
        // alpha-alpha
        insert_two_body_(alpha(i), alpha(j), alpha(a), alpha(b), integral);
        // beta-beta
        insert_two_body_(beta(i), beta(j), beta(a), beta(b), integral);
        // alpha-beta
        insert_two_body_(alpha(i), beta(j), alpha(a), beta(b), integral);
        // beta-alpha
        insert_two_body_(beta(i), alpha(j), beta(a), alpha(b), integral);
        return;
    }

    // Helper function. Keep i <= j.
    // Note: when i = j, <ii|ab> and <ii|ba> are the same and both inserted. [symmetry]
    void insert_two_body_(const Orbital i, const Orbital j, const Orbital a,
                          const Orbital b, const value_type integral)
    {
        if (uses_packed_rhf_integrals())
        {
            if ((i % 2 == a % 2) && (j % 2 == b % 2))
                insert_packed_rhf_integral(i / 2, a / 2, j / 2, b / 2, integral);
            return;
        }
        if (i <= j)
            two_body_integral[{i, j}].insert({{a, b}, integral});
        // Exchange i, j (and a, b accordingly)
        if (i >= j)
            two_body_integral[{j, i}].insert({{b, a}, integral});
        return;
    }

    void to_file(const std::string file_path)
    {
        try
        {
            std::ifstream existing(file_path);
            if (existing.good())
            {
                std::cerr << "Warning: overwrite existing file: " << file_path << std::endl;
            }
            std::ofstream f;
            f.open(file_path, std::ofstream::out);

            // Write FCIDUMP header.
            f << "&FCI\n";

            // Write required parameters.
            if (uhf)
                f << "NORB=" << norb << ",\n";
            else
                f << "NORB=" << norb / 2 << ",\n";
            f << "NELEC=" << nelec << ",\n";
            if (uhf)
            {
                if (!orbital_symmetries.empty())
                {
                    f << "ORBSYM=";
                    for (auto i : orbital_symmetries)
                        f << i << ",";
                    f << "\n";
                }
            }
            else
            {
                if (!orbital_symmetries.empty())
                {
                    f << "ORBSYM=";
                    // Only write alpha spin orbital symmetrices
                    for (auto i = 0; i < orbital_symmetries.size(); i += 2)
                        f << orbital_symmetries[i] << ",";
                    f << "\n";
                }
            }
            f << "MS2=" << ms2 << ",\n";

            // Write optional parameters.
            if (uhf)
                f << "UHF=.TRUE.,\n";

            // Orbsym is not used and not stored
            // f << "ORBSYM=" << ??? << ",\n";

            f << "&END" << std::endl;

            // Write FCIDUMP body (integrals).
            if (uhf)
                write_integral_uhf(f);
            else
                write_integral_rhf(f);
            return;
        }
        catch (const std::exception &e)
        {
            throw std::invalid_argument("Can not read the FCIDUMP file " + file_path +
                                        ". " + e.what());
        }
    }

    void write_integral_uhf(std::ofstream &f)
    {
        // Write two-body integral values.
        for (const auto &ij_entry : two_body_integral)
        {
            auto ij = ij_entry.first;
            auto i  = ij.first;
            auto j  = ij.second;
            for (const auto &ab_entry : ij_entry.second) // key = (a, b), value = integral
            {
                auto ab            = ab_entry.first;
                auto a             = ab.first;
                auto b             = ab.second;
                auto integral_ijab = ab_entry.second;
                if (i > a || j > b)
                    continue; // Reduce symmetry integral values.
                f << std::scientific << std::setprecision(16) << std::setw(28)
                  << integral_ijab
                  << std::setw(4) << i + 1
                  << std::setw(4) << a + 1
                  << std::setw(4) << j + 1
                  << std::setw(4) << b + 1
                  << "\n";
            }
        }
        f.flush();

        // Write one-body integral values.
        for (auto i = 0; i < norb; ++i)
        {
            for (auto a = 0; a <= i; ++a)
            {
                f << std::scientific << std::setprecision(16) << std::setw(28)
                  << one_body_integral[i][a]
                  << std::setw(4) << i + 1
                  << std::setw(4) << a + 1
                  << std::setw(4) << 0
                  << std::setw(4) << 0
                  << "\n";
            }
        }
        f.flush();

        // Write orbital energy
        for (const auto &i_entry : orbital_energy)
        {
            auto i      = i_entry.first;
            auto energy = i_entry.second;
            f << std::scientific << std::setprecision(16) << std::setw(28)
              << energy
              << std::setw(4) << i + 1
              << std::setw(4) << 0
              << std::setw(4) << 0
              << std::setw(4) << 0
              << "\n";
        }

        // Write core energy
        f << std::scientific << std::setprecision(16) << std::setw(28)
          << core_energy
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::endl;
        return;
    }

    void write_integral_rhf(std::ofstream &f)
    {
        // Write the same spin-orbital entries from either storage backend.
        for_each_two_body_integral([&](Orbital i, Orbital j, Orbital a, Orbital b, value_type integral)
        {
            if (i % 2 == 1 || j % 2 == 1 || a % 2 == 1 || b % 2 == 1)
                return;
            if (i > a || j > b)
                return;
            f << std::scientific << std::setprecision(16) << std::setw(28)
              << integral
              << std::setw(4) << i / 2 + 1
              << std::setw(4) << a / 2 + 1
              << std::setw(4) << j / 2 + 1
              << std::setw(4) << b / 2 + 1
              << "\n";
        });
        f.flush();

        // Write one-body integral values.
        // Loop over Alpha spin only
        for (auto i = 0; i < norb; i += 2)
        {
            for (auto a = 0; a <= i; a += 2)
            {
                f << std::scientific << std::setprecision(16) << std::setw(28)
                  << one_body_integral[i][a]
                  << std::setw(4) << i / 2 + 1
                  << std::setw(4) << a / 2 + 1
                  << std::setw(4) << 0
                  << std::setw(4) << 0
                  << "\n";
            }
        }
        f.flush();

        // Write orbital energy
        for (const auto &i_entry : orbital_energy)
        {
            auto i      = i_entry.first;
            auto energy = i_entry.second;
            if (i % 2 == 1)
                continue; // Skip Beta spin.
            f << std::scientific << std::setprecision(16) << std::setw(28)
              << energy
              << std::setw(4) << i / 2 + 1
              << std::setw(4) << 0
              << std::setw(4) << 0
              << std::setw(4) << 0
              << "\n";
        }

        // Write core energy
        f << std::scientific << std::setprecision(16) << std::setw(28)
          << core_energy
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::setw(4) << 0
          << std::endl;
        return;
    }

    bool uses_packed_rhf_integrals() const { return !rhf_integrals.empty(); }

    // Spatial <ij|g|ab>, i <= j, in the same per-column order as alpha-spin
    // traversal. Each permutation is visited once, including explicit zeroes.
    template <typename Function>
    void for_each_rhf_spatial_integral(Function &&function) const
    {
        if (!uses_packed_rhf_integrals())
            throw std::logic_error("Spatial traversal requires packed RHF integrals.");
        const int n = norb / 2;
        size_t key = 0;
        for (int p = 0; p < n; ++p)
            for (int q = 0; q <= p; ++q)
                for (int r = 0; r <= p; ++r)
                    for (int s = 0; s <= (r == p ? q : r); ++s, ++key)
                    {
                        if (!rhf_integrals_present[key])
                            continue;
                        std::array<std::array<Orbital, 4>, 8> entries;
                        size_t count = 0;
                        auto append = [&](int i, int j, int a, int b)
                        {
                            if (i <= j)
                                entries[count++] = {i, j, a, b};
                            if (i >= j)
                                entries[count++] = {j, i, b, a};
                        };
                        append(p, r, q, s);
                        append(p, s, q, r);
                        append(q, r, p, s);
                        append(q, s, p, r);
                        std::sort(entries.begin(), entries.begin() + count);
                        const auto end = std::unique(entries.begin(), entries.begin() + count);
                        for (auto it = entries.begin(); it != end; ++it)
                            function((*it)[0], (*it)[1], (*it)[2], (*it)[3], rhf_integrals[key]);
                    }
    }

    // General function for traversing spin-orbital entries
    template <typename Function>
    void for_each_two_body_integral(Function &&function) const
    {
        if (!uses_packed_rhf_integrals())
        {
            for (const auto &ij : two_body_integral)
                for (const auto &ab : ij.second)
                    function(ij.first.first, ij.first.second,
                             ab.first.first, ab.first.second, ab.second);
            return;
        }

        const int spatial_norb = norb / 2;
        size_t key = 0;
        for (int p = 0; p < spatial_norb; ++p)
            for (int q = 0; q <= p; ++q)
                for (int r = 0; r <= p; ++r)
                    for (int s = 0; s <= (r == p ? q : r); ++s, ++key)
                    {
                        if (!rhf_integrals_present[key])
                            continue;
                        // The four spatial permutations used by the old reader,
                        // expanded into spin combinations and normalized to i <= j.
                        std::array<std::array<Orbital, 4>, 32> entries;
                        size_t count = 0;
                        auto append = [&](int i, int j, int a, int b)
                        {
                            if (i <= j)
                                entries[count++] = {i, j, a, b};
                            if (i >= j)
                                entries[count++] = {j, i, b, a};
                        };
                        auto expand = [&](int i, int j, int a, int b)
                        {
                            for (int spin_i = 0; spin_i < 2; ++spin_i)
                                for (int spin_j = 0; spin_j < 2; ++spin_j)
                                    append(2 * i + spin_i, 2 * j + spin_j,
                                           2 * a + spin_i, 2 * b + spin_j);
                        };
                        expand(p, r, q, s);
                        expand(p, s, q, r);
                        expand(q, r, p, s);
                        expand(q, s, p, r);
                        std::sort(entries.begin(), entries.begin() + count);
                        const auto end = std::unique(entries.begin(), entries.begin() + count);
                        for (auto it = entries.begin(); it != end; ++it)
                            function((*it)[0], (*it)[1], (*it)[2], (*it)[3], rhf_integrals[key]);
                    }
    }

    bool has_two_body_integral(Orbital i, Orbital j, Orbital a, Orbital b) const
    {
        if (uses_packed_rhf_integrals())
            return valid_packed_spin_indices(i, j, a, b) &&
                   rhf_integrals_present[spatial_integral_index(i / 2, a / 2,
                                                                j / 2, b / 2)];
        const auto column = two_body_integral.find({i, j});
        return column != two_body_integral.end() &&
            column->second.find({a, b}) != column->second.end();
    }

    // Missing and spin-forbidden integrals are zero, without throwing exceptions.
    value_type get_two_body_integral(Orbital i, Orbital j, Orbital a, Orbital b) const
    {
        if (uses_packed_rhf_integrals())
        {
            if (!valid_packed_spin_indices(i, j, a, b))
                return 0;
            return rhf_integrals[spatial_integral_index(i / 2, a / 2, j / 2, b / 2)];
        }
        const auto column = two_body_integral.find({i, j});
        if (column != two_body_integral.end())
        {
            const auto entry = column->second.find({a, b});
            if (entry != column->second.end())
                return entry->second;
        }
        return 0;
    }

    // Return the one_body_integral. Read-only.
    value_type get_one_body_integral(Orbital i, Orbital a) const
    {
        return one_body_integral[i][a];
    }

private:
    struct Header
    {
        int norb, nelec, ms2;
        bool uhf = false;
        std::vector<int> orbital_symmetries;
    };

    static std::string trim_header_value(std::string value)
    {
        const auto first = value.find_first_not_of(" \t\r\n\f\v");
        if (first == std::string::npos) return {};
        return value.substr(first, value.find_last_not_of(" \t\r\n\f\v") - first + 1);
    }

    static int header_integer(const std::string &value, const std::string &name)
    {
        const char *first = value.data(), *last = first + value.size();
        if (first != last && *first == '+') ++first;
        int number = 0;
        const auto parsed = std::from_chars(first, last, number);
        if (first == last || (first != value.data() && (*first == '-' || *first == '+')) ||
            parsed.ec != std::errc() || parsed.ptr != last)
            throw std::invalid_argument("Invalid or out-of-range FCIDUMP header parameter " + name + ".");
        return number;
    }

    static std::vector<int> header_symmetries(const std::string &value)
    {
        std::istringstream input(value);
        input.imbue(std::locale::classic());
        std::vector<int> result;
        for (;;)
        {
            int symmetry;
            if (!(input >> symmetry) || symmetry < 0)
                throw std::invalid_argument("Invalid FCIDUMP ORBSYM list.");
            result.push_back(symmetry);
            if (input.eof()) break;
            const auto next = input.peek();
            if (next != ',' && !std::isspace(static_cast<unsigned char>(next)))
                throw std::invalid_argument("Invalid FCIDUMP ORBSYM separator.");
            input >> std::ws;
            if (input.eof()) break;
            if (input.peek() == ',') input.get();
        }
        return result;
    }

    static size_t checked_triangular_size(size_t n)
    {
        if (n == std::numeric_limits<size_t>::max())
            throw std::length_error("FCIDUMP integral dimensions overflow.");
        size_t a = n, b = n + 1;
        if (a % 2 == 0) a /= 2;
        else b /= 2;
        if (a != 0 && b > std::numeric_limits<size_t>::max() / a)
            throw std::length_error("FCIDUMP integral dimensions overflow.");
        return a * b;
    }

    static size_t packed_rhf_size(int spin_orbitals)
    {
        const size_t pairs = checked_triangular_size(static_cast<size_t>(spin_orbitals) / 2);
        const size_t count = checked_triangular_size(pairs);
        if (count > std::vector<value_type>().max_size() || count > std::vector<bool>().max_size())
            throw std::length_error("RHF integral dimensions exceed container limits.");
        return count;
    }

    static void validate_integral_dimensions(int spin_orbitals, bool uhf)
    {
        const size_t n = static_cast<size_t>(spin_orbitals);
        // Check aggregate element counts before allocating any dense rows.
        if (n == 0 || n > std::vector<std::vector<value_type>>().max_size() ||
            n > std::vector<value_type>().max_size() / n)
            throw std::length_error("One-body integral dimensions exceed container limits.");
        if (!uhf) packed_rhf_size(spin_orbitals);
    }

    // Shared by the sizing probe and full loader, so they accept the same header.
    static Header read_header(std::ifstream &input)
    {
        std::string text, line;
        bool terminated = false;
        while (std::getline(input, line))
        {
            const auto comment = line.find('!');
            if (comment != std::string::npos) line.erase(comment);
            std::transform(line.begin(), line.end(), line.begin(),
                           [](unsigned char c) { return std::toupper(c); });
            const auto end = std::min(line.find("&END"), line.find('/'));
            if (end != std::string::npos)
            {
                const size_t delimiter_size = line[end] == '/' ? 1 : 4;
                if (!trim_header_value(line.substr(end + delimiter_size)).empty())
                    throw std::invalid_argument("Unexpected text after FCIDUMP header terminator.");
                text += " " + line.substr(0, end);
                terminated = true;
                break;
            }
            text += " " + line;
        }
        if (!terminated || input.bad())
            throw std::invalid_argument("FCIDUMP header is missing its terminator or cannot be read.");
        std::smatch opening;
        if (!std::regex_search(text, opening, std::regex(R"(^\s*&(?:FCIDUMP|FCI)\b)")))
            throw std::invalid_argument("FCIDUMP header must start with &FCI.");
        const auto body = text.substr(opening.length());
        const std::regex assignment(R"(([A-Z_][A-Z_0-9]*)\s*=)");
        std::map<std::string, std::string> fields;
        for (auto it = std::sregex_iterator(body.begin(), body.end(), assignment);
             it != std::sregex_iterator(); ++it)
        {
            const size_t start = it->position();
            if ((fields.empty() && body.substr(0, start).find_first_not_of(" ,\t\r\n\f\v") != std::string::npos) ||
                (start != 0 && body[start - 1] != ',' && !std::isspace(static_cast<unsigned char>(body[start - 1]))))
                throw std::invalid_argument("Invalid FCIDUMP header assignment.");
            auto next = it;
            ++next;
            const size_t value_start = start + it->length();
            const size_t value_end = next == std::sregex_iterator() ? body.size() : next->position();
            auto value = trim_header_value(body.substr(value_start, value_end - value_start));
            if (!value.empty() && value.back() == ',')
                value = trim_header_value(value.substr(0, value.size() - 1));
            const std::string name = (*it)[1];
            if (!fields.emplace(name, value).second)
                throw std::invalid_argument("Duplicate FCIDUMP header parameter " + name + ".");
        }
        auto required_integer = [&](const std::string &name) {
            const auto found = fields.find(name);
            if (found == fields.end()) throw std::invalid_argument(name + " is not found in FCIDUMP header.");
            return header_integer(found->second, name);
        };
        Header header;
        const int orbitals = required_integer("NORB");
        header.nelec = required_integer("NELEC");
        header.ms2 = required_integer("MS2");
        if (fields.count("UHF"))
        {
            const auto &value = fields.at("UHF");
            if (value != ".TRUE." && value != "TRUE" && value != ".FALSE." && value != "FALSE")
                throw std::invalid_argument("Invalid FCIDUMP UHF flag.");
            header.uhf = value == ".TRUE." || value == "TRUE";
        }
        if (orbitals <= 0 || (!header.uhf && orbitals > std::numeric_limits<int>::max() / 2))
            throw std::invalid_argument("FCIDUMP NORB must be positive and fit the spin-orbital index type.");
        header.norb = header.uhf ? orbitals : 2 * orbitals;
        cdfci_fcidump_detail::validate_electron_sector(header.norb, header.nelec, header.ms2);
        validate_integral_dimensions(header.norb, header.uhf);
        if (fields.count("ORBSYM"))
        {
            auto symmetries = header_symmetries(fields.at("ORBSYM"));
            if (symmetries.size() != static_cast<size_t>(orbitals))
                throw std::invalid_argument("FCIDUMP ORBSYM length must equal NORB.");
            for (int symmetry : symmetries)
            {
                header.orbital_symmetries.push_back(symmetry);
                if (!header.uhf) header.orbital_symmetries.push_back(symmetry);
            }
        }
        return header;
    }

    void validate_integral_indices(Orbital i, Orbital a,
                                   Orbital j, Orbital b) const
    {
        const Orbital limit = uhf ? norb : norb / 2;
        for (Orbital index : {i, a, j, b})
            if (index < 0 || index > limit)
                throw std::invalid_argument(
                    "FCIDUMP integral orbital index is out of range.");
        const bool two_body = i && a && j && b;
        const bool one_body = i && a && j == 0 && b == 0;
        const bool orbital_or_core_energy = a == 0 && j == 0 && b == 0;
        if (!two_body && !one_body && !orbital_or_core_energy)
            throw std::invalid_argument(
                "Invalid zero-index pattern in FCIDUMP integral record.");
    }

    // Eightfold spatial symmetry: pair(pair(p,q), pair(r,s)), with
    // pair(a,b) = max(a,b) * (max(a,b)+1) / 2 + min(a,b).
    // Allocate M*(M+1)/2 doubles once, where M = n*(n+1)/2 and n = norb/2.
    std::vector<value_type> rhf_integrals;

    // A presence bitmap, preserves unordered_map::insert
    // semantics for duplicate records.
    std::vector<bool> rhf_integrals_present;

    static size_t pair_index(size_t a, size_t b)
    {
        if (a < b)
            std::swap(a, b);
        return a * (a + 1) / 2 + b;
    }

    static size_t spatial_integral_index(size_t p, size_t q, size_t r, size_t s)
    {
        return pair_index(pair_index(p, q), pair_index(r, s));
    }

    void initialize_packed_rhf_integrals()
    {
        const size_t size = packed_rhf_size(norb);
        rhf_integrals.assign(size, 0.0);
        rhf_integrals_present.assign(size, false);
    }

    void insert_packed_rhf_integral(Orbital p, Orbital q, Orbital r, Orbital s, value_type value)
    {
        if (p < 0 || q < 0 || r < 0 || s < 0 ||
            p >= norb / 2 || q >= norb / 2 || r >= norb / 2 || s >= norb / 2)
            throw std::out_of_range("RHF integral orbital index is out of range.");
        const auto key = spatial_integral_index(p, q, r, s);
        if (!rhf_integrals_present[key])
        {
            rhf_integrals[key] = value;
            rhf_integrals_present[key] = true;
        }
    }

    bool valid_packed_spin_indices(Orbital i, Orbital j, Orbital a, Orbital b) const
    {
        return i >= 0 && i <= j && j < norb && a >= 0 && a < norb && b >= 0 && b < norb &&
               (i % 2 == a % 2) && (j % 2 == b % 2);
    }
};

#endif
