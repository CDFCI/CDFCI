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

#ifndef CDFCI_CONFIG_H
#define CDFCI_CONFIG_H

#include <chrono>
#include <climits>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <array>
#include <istream>
#include <ostream>
#include <type_traits>
#include <limits>
#include <vector>

/* version */
#define CDFCI_VERSION_MAJOR 1 // for incompatible API changes
#define CDFCI_VERSION_MINOR 3 // for adding functionality in a backwards-compatible manner
#define CDFCI_VERSION_PATCH 0 // for backwards-compatible bug fixes

/* macros */

// Select GCC/Clang bit builtins by the width of size_t, which is the
// determinant storage type. Architecture macros do not reliably imply it.
#if SIZE_MAX == UINT_MAX
#define CTZ __builtin_ctz
#define PARITY __builtin_parity
#define POPCOUNT __builtin_popcount
#elif SIZE_MAX == ULONG_MAX
#define CTZ __builtin_ctzl
#define PARITY __builtin_parityl
#define POPCOUNT __builtin_popcountl
#elif SIZE_MAX == ULLONG_MAX
#define CTZ __builtin_ctzll
#define PARITY __builtin_parityll
#define POPCOUNT __builtin_popcountll
#else
#error "CDFCI does not support this size_t width"
#endif

// OpenMP
#ifdef _OPENMP
#include <omp.h>
#else
#define CDFCI_SOLVER_SERIAL
#define CDFCI_RDM_SERIAL
#endif

/* Self defined timer */
class Timer {
public:
    void measure(const std::string& label, const std::function<void()>& func) {
        auto start = std::chrono::high_resolution_clock::now();
        func();
        auto end = std::chrono::high_resolution_clock::now();
        times[label] += std::chrono::duration<double>(end - start).count();
    }

    void print_results() const {
        for (const auto& [label, time] : times) {
            std::cout << std::setw(20) << std::fixed << std::setprecision(2) << label << ": " << time << " seconds" << std::endl;
        }
    }

private:
    std::unordered_map<std::string, double> times;
};

// Use __float128 only when both the type and libquadmath header are available.
// Apple Clang and other compilers without that combination use long double.
#if defined(__has_include)
#if !defined(__clang__) && defined(__SIZEOF_FLOAT128__) && __has_include(<quadmath.h>)
#define CDFCI_USE_FLOAT128
#endif
#endif

#ifdef CDFCI_USE_FLOAT128
#define QUAD_PRECISION __float128
#include <quadmath.h>

inline QUAD_PRECISION fabs(QUAD_PRECISION x) { return fabsq(x); }
inline QUAD_PRECISION sqrt(QUAD_PRECISION x) { return sqrtq(x); }
inline QUAD_PRECISION cbrt(QUAD_PRECISION x) { return cbrtq(x); }
inline QUAD_PRECISION cos(QUAD_PRECISION x) { return cosq(x); }
inline QUAD_PRECISION atan2(QUAD_PRECISION y, QUAD_PRECISION x) { return atan2q(y, x); }
#else
#define CDFCI_USE_LONG_DOUBLE
#define QUAD_PRECISION long double
#endif


/* Global type definition */
using Orbital         = int; // spin-orbitals
using OrbitalPair     = std::pair<Orbital, Orbital>;
using NumericalType   = double;
using ScaleFactorType = QUAD_PRECISION;

/* Eigen Type Aliases */
#include <Eigen/Dense>
#include <unsupported/Eigen/CXX11/Tensor>

using Matrix  = Eigen::Matrix<NumericalType, Eigen::Dynamic, Eigen::Dynamic>;
using Tensor4 = Eigen::Tensor<NumericalType, 4>;


// --------- Read/Write Tool ---------
// ------------------ detection utilities (SFINAE) --------------------
template <typename, typename = void>
struct has_member_dump : std::false_type {};
template <typename T>
struct has_member_dump<T, std::void_t<
    decltype(std::declval<const T&>().dump(std::declval<std::ostream&>()))
>> : std::true_type {};

template <typename, typename = void>
struct has_member_load : std::false_type {};
template <typename T>
struct has_member_load<T, std::void_t<
    decltype(std::declval<T&>().load(std::declval<std::istream&>()))
>> : std::true_type {};

template <typename T>
constexpr bool has_member_dump_v = has_member_dump<T>::value;
template <typename T>
constexpr bool has_member_load_v = has_member_load<T>::value;

// is_std_array<T> trait
template <typename T> struct is_std_array : std::false_type {};
template <typename U, std::size_t N>
struct is_std_array<std::array<U,N>> : std::true_type {};
template <typename T>
constexpr bool is_std_array_v = is_std_array<std::decay_t<T>>::value;

// -------------------- unified dump/load --------------------
template <typename T>
inline bool dump(std::ostream& os, const T& obj);

// load must be declared before used recursively
template <typename T>
inline bool load(std::istream& is, T& obj);

// dump: raw -> array -> member -> static_assert
template <typename T>
inline bool dump(std::ostream& os, const T& obj) {
    using U = std::decay_t<T>;

    if constexpr (std::is_trivially_copyable<U>::value && !is_std_array_v<U>) {
        // trivially copyable non-array: write raw bytes
        os.write(reinterpret_cast<const char*>(&obj), static_cast<std::streamsize>(sizeof(U)));
        return static_cast<bool>(os);
    } else if constexpr (is_std_array_v<U>) {
        // std::array path
        using Elem = typename U::value_type;
        if constexpr (std::is_trivially_copyable<Elem>::value) {
            const auto bytes = static_cast<std::streamsize>(sizeof(Elem) * obj.size());
            os.write(reinterpret_cast<const char*>(obj.data()), bytes);
            return static_cast<bool>(os);
        } else {
            for (const auto& e : obj)
                if (!dump(os, e)) return false; // recurse
            return true;
        }
    } else if constexpr (has_member_dump_v<U>) {
        // custom type defines member dump(std::ostream&)
        obj.dump(os);
        return static_cast<bool>(os);
    } else {
        static_assert(std::is_trivially_copyable<U>::value
                      || is_std_array_v<U>
                      || has_member_dump_v<U>,
                      "dump(os, obj): unsupported type. "
                      "Make it trivially copyable, or std::array thereof, "
                      "or provide obj.dump(std::ostream&).");
        return false;
    }
}

// load: raw -> array -> member -> static_assert
template <typename T>
inline bool load(std::istream& is, T& obj) {
    using U = std::decay_t<T>;

    if constexpr (std::is_trivially_copyable<U>::value && !is_std_array_v<U>) {
        is.read(reinterpret_cast<char*>(&obj), static_cast<std::streamsize>(sizeof(U)));
        return static_cast<bool>(is);
    } else if constexpr (is_std_array_v<U>) {
        using Elem = typename U::value_type;
        if constexpr (std::is_trivially_copyable<Elem>::value) {
            const auto bytes = static_cast<std::streamsize>(sizeof(Elem) * obj.size());
            is.read(reinterpret_cast<char*>(obj.data()), bytes);
            return static_cast<bool>(is);
        } else {
            for (auto& e : obj)
                if (!load(is, e)) return false; // recurse
            return true;
        }
    } else if constexpr (has_member_load_v<U>) {
        obj.load(is);
        return static_cast<bool>(is);
    } else {
        static_assert(std::is_trivially_copyable<U>::value
                      || is_std_array_v<U>
                      || has_member_load_v<U>,
                      "load(is, obj): unsupported type. "
                      "Make it trivially copyable, or std::array thereof, "
                      "or provide obj.load(std::istream&).");
        return false;
    }
}

// A scalar snapshot; history storage is explicitly opt-in.
struct EnergyCorrectionResult {
    std::string estimator = "stored_hc";
    size_t iteration = 0;
    NumericalType variational_energy = std::numeric_limits<NumericalType>::quiet_NaN();
    NumericalType internal_correction = std::numeric_limits<NumericalType>::quiet_NaN();
    NumericalType external_correction = std::numeric_limits<NumericalType>::quiet_NaN();
    NumericalType corrected_energy = std::numeric_limits<NumericalType>::quiet_NaN();
    // A missing diagnostic must not look like a zero (converged) residual.
    NumericalType internal_residual_norm = std::numeric_limits<NumericalType>::quiet_NaN();
    NumericalType stored_residual_norm = std::numeric_limits<NumericalType>::quiet_NaN();
    bool internal_valid = false;
    bool external_valid = false;
    bool valid = false;
    bool compressed_z = false;
    std::string status = "not_evaluated";
    size_t diagonal_evaluations = 0;
    double seconds = 0.0;
};

// --------- Result struct ---------
struct StateResult {
    double energy;
    int sector;
    std::string irrep;
    int local_index;
    bool converged;
    double residual = 0; // Stored Ritz residual in Ha.
    double spin_squared = std::numeric_limits<double>::quiet_NaN();
    double excitation_ev = 0;
    int multiplicity = 0; // 2S+1, or zero if unavailable or mixed.
    int cluster_id = 0;   // Positive only for observed energy ties.
    int cluster_size = 1;
    std::string assignment; // Empty if the ordinal or spin is ambiguous.
};

struct SectorResult {
    int sector = 0;
    std::string irrep;
    std::vector<double> energies;
    bool converged = false;
    size_t iterations = 0, hamiltonian_columns = 0, x_size = 0, z_size = 0;
    double initialization_seconds = 0, solve_seconds = 0;
    int working_states = 0;
    std::vector<double> residuals;
    double residual_threshold = 0;
    std::vector<double> spin_squared;
    double spin_seconds = 0;
};

struct Result {
    NumericalType energy = 0.0;
    std::vector<NumericalType> state_energies;
    std::vector<double> state_residuals;
    std::vector<double> state_spin_squared;
    double spin_seconds = 0;
    double residual_threshold = 0;
    std::vector<StateResult> states;
    std::vector<SectorResult> sectors;
    double sector_setup_seconds = 0;
    size_t iterations = 0;
    size_t report_interval = 0;
    std::vector<NumericalType> energy_history;
    size_t hamiltonian_columns = 0;
    std::vector<size_t> hamiltonian_columns_history;
    std::vector<size_t> x_size_history;
    std::vector<size_t> z_size_history;
    std::vector<double> time_history;
    EnergyCorrectionResult energy_correction;
    std::vector<EnergyCorrectionResult> energy_correction_history;
    double energy_correction_seconds = 0.0;
    size_t energy_correction_evaluations = 0;
    bool converged = false;
};

#endif
