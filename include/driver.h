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

#ifndef CDFCI_DRIVER_H
#define CDFCI_DRIVER_H

#include "program.h"
#include "config.h"

#define CDFCI_RUN_CASE(N)           \
    case N:                         \
    {                               \
        return with_cdfci_program<N>(opt, [](auto &cdfci) { \
            cdfci.print_header();   \
            return cdfci.run();     \
        });                         \
    }

#define OPTORBFCI_RUN_CASE(N)                   \
    case N:                                     \
    {                                           \
        OptOrbFCIProgram<N> optorbfci(opt);     \
        return optorbfci.run();                 \
    }

class CDFCIProgramDriver : public XCDFCICapacity
{
public:
    // Default option values. They will be updated by the input if provided.
    Option opt = {
        {"hamiltonian",
                 {{"type", "molecule"},
          {"molecule",
           {{"fcidump_path", "FCIDUMP"},
            {"symmetry", {{"enabled", false}, {"point_group", ""}, {"orbsym_convention", ""}}},
            {"verbose", 2}}},
          {"hubbard_k",
           {{"verbose", 2}}}}},
        {"solver",
                 {{"type", "cdfci"},
          {"symmetry_search", "off"},
          {"xcdfci", Option::object()},
          {"cdfci",
           {{"verbose", 2},
            {"max_load_factor", 0.79},
            {"max_wavefunction_size", 1000000}}},
          {"mpi_cdfci",
           {{"verbose", 2},
            {"max_load_factor", 0.79},
            {"max_wavefunction_size", 1000000}}}}},
        {"observables", {{"spin_squared", false}}},
        {"num_states", 1},
        {"verbose", 2},
        {"max_memory", 0.5},
        {"max_load_factor", 0.79}};
    // Keep the scalar mirrors of the default JSON options initialized even
    // when callers construct a driver and validate it before read_input().
    // Unit tests and library users commonly do this; leaving these members
    // indeterminate makes validation depend on stack contents.
    int           verbose = 2;
    NumericalType max_memory = 0.5;
    NumericalType max_load_factor = 0.79;

    const int bytes_per_size_t = sizeof(CDFCIProgram<1>::det_type);
    const int bits_per_size_t  = bytes_per_size_t * CHAR_BIT;
    int       bytes_per_value  = sizeof(CDFCIProgram<1, false>::mapped_type);
    int       norb;
    int       size_t_per_det; // The template argument N
    int       bytes_per_entry;

    size_t wavefunction_capacity;
    size_t max_wavefunction_size;

public:
    CDFCIProgramDriver() {}

    CDFCIProgramDriver(std::string input_file)
    {
        read_input(input_file);
    }

    CDFCIProgramDriver(Option option)
    {
        read_input(option);
    }

    ~CDFCIProgramDriver() {}

    void read_input(const std::string input_file)
    {
        Option option = option_from_file(input_file);
        read_input(option);
    }

    void read_input(Option option)
    {
        opt.merge_patch(option);

        verbose         = opt["verbose"];
        max_memory      = opt["max_memory"];
        max_load_factor = opt["max_load_factor"];

        validate_option();

        get_size_t_per_det();
        get_bytes_per_entry();
        get_max_wavefunction_size();
        update_option();
        configure_openmp_for_mpi_solver();

        return;
    }

    int working_states() const
    {
        const int num_target_states = opt.at("num_states").get<int>();
        return optutil::working_states(opt.at("solver").at("xcdfci"), num_target_states, xcdfci_capacities.back());
    }

    void validate_option()
    {
        if (opt.contains("symmetry"))
            throw std::invalid_argument("Use hamiltonian.molecule.symmetry for spatial symmetry options.");
        const auto &ham = opt.at("hamiltonian");
        if (ham.contains("molecule") && optutil::symmetry_enabled(ham.at("molecule")) &&
            ham.at("type") != "molecule")
            throw std::invalid_argument("Spatial symmetry requires a molecular Hamiltonian.");
        const auto &solver = opt.at("solver");
        optutil::spin_squared_enabled(opt);
        const bool all_sectors = optutil::search_all_sectors(solver);
        if (solver.at("type") == "cdfci")
        {
            optutil::initialization(solver.at("cdfci"), all_sectors);
            optutil::initial_determinants(solver.at("cdfci"));
        }
        if (all_sectors &&
            (ham.at("type") != "molecule" || !optutil::symmetry_enabled(ham.at("molecule"))))
            throw std::invalid_argument("solver.symmetry_search requires hamiltonian.molecule.symmetry.enabled.");
        if (opt.at("solver").at("type") == "xcdfci")
        {
            const auto &states = opt.at("num_states");
            if (!states.is_number_integer() || states < 1 || states > xcdfci_capacities.back())
                throw std::invalid_argument("num_states must be an integer between 1 and " +
                                            std::to_string(xcdfci_capacities.back()));
            working_states();
            optutil::rdm_states(opt, states.get<int>(), all_sectors);
        }
        if (verbose < 0)
        {
            throw std::invalid_argument("verbose (" + std::to_string(verbose) +
                                        ") should be nonnegative.");
        }
        if (max_memory <= 0)
        {
            throw std::invalid_argument("max_memory (" + std::to_string(max_memory) +
                                        ") should be positive.");
        }
        if (max_load_factor <= 0 || max_load_factor >= 1)
        {
            throw std::invalid_argument("max_load_factor (" +
                                        std::to_string(max_load_factor) +
                                        ") should be between 0 and 1.");
        }
        return;
    }

    void get_size_t_per_det()
    {
        norb           = Hamiltonian<1>::read_norb(opt["hamiltonian"]);
        size_t_per_det = 1 + (norb - 1) / bits_per_size_t;
    }

    void get_bytes_per_entry()
    {
        if (opt["solver"]["type"] == "xcdfci")
            bytes_per_value = xcdfci_value_bytes(working_states());
        else
            bytes_per_value = optutil::energy_correction_enabled(opt)
                ? sizeof(CDFCIProgram<1, true>::mapped_type)
                : sizeof(CDFCIProgram<1, false>::mapped_type);
        bytes_per_entry = bytes_per_size_t * size_t_per_det + bytes_per_value;
    }

    static int xcdfci_value_bytes(int states)
    {
        return with_xcdfci_capacity(states, [](auto capacity) {
            return sizeof(typename XCDFCIProgram<1, decltype(capacity)::value>::mapped_type);
        });
    }

    void get_max_wavefunction_size()
    {
        wavefunction_capacity = 8;
        while (wavefunction_capacity * bytes_per_entry <
               max_memory * 1024ull * 1024 * 1024)
        {
            wavefunction_capacity *= 2;
        }
        wavefunction_capacity /= 2;
        max_wavefunction_size =
            static_cast<size_t>(max_load_factor * wavefunction_capacity);
    }

    void update_option()
    {
        std::string solver = opt["solver"]["type"];
        optutil::normalize_checkpoint_options(opt["solver"][solver]);
        opt["solver"][solver]["max_load_factor"] = max_load_factor;
        opt["solver"][solver]["max_wavefunction_size"] = max_wavefunction_size;
        return;
    }

    void configure_openmp_for_mpi_solver() const
    {
#if defined(_OPENMP) && defined(CDFCI_ENABLE_MPI)
        if (opt["solver"]["type"] == "mpi_cdfci")
            cdfci_mpi::configure_openmp_for_rank();
#endif
    }

    static void print_header()
    {
        std::cout << R"(  ______  _______   _______   ______  __  )" << std::endl;
        std::cout << R"( /      ||       \ |   ____| /      ||  | )" << std::endl;
        std::cout << R"(|  ,----'|  .--.  ||  |__   |  ,----'|  | )" << std::endl;
        std::cout << R"(|  |     |  |  |  ||   __|  |  |     |  | )" << std::endl;
        std::cout << R"(|  `----.|  '--'  ||  |     |  `----.|  | )" << std::endl;
        std::cout << R"( \______||_______/ |__|      \______||__|  )"
                  << CDFCI_VERSION_MAJOR << '.' << CDFCI_VERSION_MINOR << '.'
                  << CDFCI_VERSION_PATCH << std::endl;
        std::cout << std::endl;
        std::cout << "Compiled on " << __DATE__ << " at " << __TIME__ << std::endl;
        std::cout << std::endl;
        std::cout << "Github:" << std::endl;
        std::cout << "    https://github.com/quan-tum/CDFCI/" << std::endl;
        std::cout << "======================================================="
                  << std::endl;
#ifdef _OPENMP
        std::cout << "OpenMP: enabled with " << omp_get_max_threads() << " threads"
                  << std::endl;
#ifdef CDFCI_SOLVER_SERIAL
        std::cout << "OpenMP in CDFCI solver: disabled" << std::endl;
#else
        std::cout << "OpenMP in CDFCI solver: enabled" << std::endl;
#endif
#ifdef CDFCI_RDM_SERIAL
        std::cout << "OpenMP in RDM: disabled" << std::endl;
#else
        std::cout << "OpenMP in RDM: enabled" << std::endl;
#endif
#else
        std::cout << "OpenMP: disabled" << std::endl;
#endif
        std::cout << std::endl;
        return;
    }

    void print_machine_header() const
    {
        std::cout << "Machine information" << std::endl;
        std::cout << "-------------------" << std::endl;
        std::cout << "sizeof(size_t): " << bytes_per_size_t << " bytes or ";
        std::cout << bits_per_size_t << " bits" << std::endl;
        std::cout << "Number of size_t to represent one Slater determinant: "
                  << size_t_per_det << std::endl;
#ifdef CDFCI_USE_LONG_DOUBLE
        std::cout << "__float128: disabled" << std::endl;
        std::cout << "Warning: __float128 may not be supported and long double is "
                     "used instead. Long time iteration (> 1e9) may accumulate "
                     "significant errors. Please use g++/icc or modify "
                     "src/config.h to use the right definition."
                  << std::endl
                  << std::endl;
#else
        std::cout << "__float128: enabled" << std::endl
                  << std::endl;
#endif
    }

    void print_input_option_header() const
    {
        std::cout << "Input option" << std::endl;
        std::cout << "------------" << std::endl;
        std::cout << opt.dump(4) << std::endl;
        std::cout << "Note:" << std::endl;
        std::cout << "In the wavefunction, each determinant needs " << bytes_per_entry
                  << " bytes." << std::endl;
        std::cout << "The size of the wavefunction is 2^"
                  << static_cast<int>(log2(wavefunction_capacity)) << " = "
                  << wavefunction_capacity << ", which can store "
                  << max_wavefunction_size << " determinants at most." << std::endl;
        std::cout << "The wavefunction uses about " << std::fixed << std::setprecision(3)
                  << static_cast<double>(wavefunction_capacity) * bytes_per_entry /
                         1073741824
                  << " GB memory." << std::endl
                  << std::endl;
        return;
    }

    Result run() const
    {
#ifdef CDFCI_ENABLE_MPI
        bool print_rank = cdfci_mpi::is_io_root();
#else
        bool print_rank = true;
#endif
        if (verbose > 1)
        {
#ifdef CDFCI_ENABLE_MPI
            if (print_rank)
                print_header();
            cdfci_mpi::print_rank_thread_info();
            if (print_rank)
                print_machine_header();
#else
            print_header();
            print_machine_header();
#endif
        }
        if (print_rank && verbose > 2)
        {
            print_input_option_header();
        }

        switch (size_t_per_det)
        {
            CDFCI_RUN_CASE(1)
            CDFCI_RUN_CASE(2)
            CDFCI_RUN_CASE(3)
            CDFCI_RUN_CASE(4)
        default:
            throw std::invalid_argument(
                "The CDFCI program only supports 1 - 4 size_t integers for a Slater determinant. \
         Please refer to the documentation, modify, recompile the code and run again.");
            break;
        }
        return Result();
    }
};

class XCDFCIProgramDriver : public CDFCIProgramDriver
{
public:
    XCDFCIProgramDriver() { opt["solver"]["type"] = "xcdfci"; }

    explicit XCDFCIProgramDriver(const std::string &input_file) : XCDFCIProgramDriver()
    {
        read_input(input_file);
    }

    void read_input(const std::string &input_file)
    {
        read_input(option_from_file(input_file));
    }

    void read_input(Option option)
    {
        CDFCIProgramDriver::read_input(std::move(option));
        if (opt["solver"]["type"] != "xcdfci")
            throw std::invalid_argument("XCDFCI requires solver.type = xcdfci.");
        if (opt["num_states"] == 1)
            std::cout << "Warning: Only the ground state will be computed. "
                         "Consider using cdfci for a single state." << std::endl;
    }

    template <int N>
    Result run_xcdfci() const
    {
        return with_xcdfci_capacity(working_states(), [&](auto capacity) {
            XCDFCIProgram<N, decltype(capacity)::value> program(opt);
            program.print_header();
            return program.run();
        });
    }

    Result run() const
    {
#ifdef CDFCI_ENABLE_MPI
        bool print_rank = cdfci_mpi::is_io_root();
#else
        bool print_rank = true;
#endif
        if (verbose > 1)
        {
#ifdef CDFCI_ENABLE_MPI
            if (print_rank)
                print_header();
            cdfci_mpi::print_rank_thread_info();
            if (print_rank)
                print_machine_header();
#else
            print_header();
            print_machine_header();
#endif
        }
        if (print_rank && verbose > 2)
        {
            print_input_option_header();
        }

        switch (size_t_per_det)
        {
        case 1: return run_xcdfci<1>();
        case 2: return run_xcdfci<2>();
        case 3: return run_xcdfci<3>();
        case 4: return run_xcdfci<4>();
        default:
            throw std::invalid_argument(
                "The XCDFCI program only supports 1 - 4 size_t integers for a Slater determinant. \
         Please refer to the documentation, modify, recompile the code and run again.");
            break;
        }
        return Result();
    }
};

class OptOrbFCIProgramDriver : public CDFCIProgramDriver
{
public:
    Option opt_optorb = {
        {"optimal_orbitals",
         {{"num_orbitals", 12},
          {"output_path", "./output"},
          {"init_iteration", 0},
          {"max_iteration", 3},
          {"tol", 1e-4},
          {"optimizer",
           {{"max_rand_iter", 1},
            {"max_iterations", 1000},
            {"report_freq", 10},
            {"tolerance", 1e-7},
            {"initial_stepsize", 1e-4}}}}}};

        OptOrbFCIProgramDriver()
        {
            opt.merge_patch(opt_optorb);
        }

    OptOrbFCIProgramDriver(std::string input_file)
    {
        opt.merge_patch(opt_optorb);
        read_input(input_file);

        get_size_t_per_det();
        get_max_wavefunction_size();
        update_option();
    }

    void get_size_t_per_det()
    {
        norb           = optutil::num_orbitals_compressed(opt) * 2;
        size_t_per_det = 1 + (norb - 1) / bits_per_size_t;

        get_bytes_per_entry();
    }

    NumericalType run() const
    {
#ifdef CDFCI_ENABLE_MPI
        bool print_rank = cdfci_mpi::is_io_root();
#else
        bool print_rank = true;
#endif
        if (verbose > 1)
        {
#ifdef CDFCI_ENABLE_MPI
            if (print_rank)
                print_header();
            cdfci_mpi::print_rank_thread_info();
            if (print_rank)
                print_machine_header();
#else
            print_header();
            print_machine_header();
#endif
        }
        if (print_rank && verbose > 2)
        {
            print_input_option_header();
        }

        switch (size_t_per_det)
        {
            OPTORBFCI_RUN_CASE(1)
            OPTORBFCI_RUN_CASE(2)
            OPTORBFCI_RUN_CASE(3)
            OPTORBFCI_RUN_CASE(4)
        default:
            throw std::invalid_argument(
                "The OptOrbFCI program only supports 1 - 4 size_t integers for a Slater determinant. \
         Please refer to the documentation, modify, recompile the code and run again.");
            break;
        }
        return 0.0;
    }
};

#endif
