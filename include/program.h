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

#ifndef PROGRAM_H
#define PROGRAM_H

#include <chrono>
#include <iostream>

#include "solver.h"
#include "rdm.h"
#include "perturbation.h"
#include "optimizer.h"
#ifdef CDFCI_ENABLE_MPI
#include "mpi_solver.h"
#endif

template <typename Func>
void time_block(const std::string& tag, Func&& f)
{
    auto t0 = std::chrono::high_resolution_clock::now();
    f();
    auto t1 = std::chrono::high_resolution_clock::now();
    auto dt = std::chrono::duration<double>(t1 - t0).count();
#ifdef CDFCI_ENABLE_MPI
    if (!cdfci_mpi::is_io_root())
        return;
#endif
    std::cout << "[Timer] " << tag << " took " << dt << " s\n";
}

template <int N, bool ENERGY_CORRECTION = false>
class CDFCIProgram
{
public:
    using ham_type    = Hamiltonian<N>;
    using det_type    = typename ham_type::det_type;
    using key_type    = det_type;
    using coefficient_type = std::array<NumericalType, 2>;
    using equal_type  = DeterminantEqual<N>;
#ifdef CDFCI_SOLVER_SERIAL
    using hash_type      = DeterminantHash<N>;
    using container_type = ContainerRobinhood<key_type, coefficient_type, hash_type, equal_type>;
#else
    using hash_type      = DeterminantHashRobinhood<N>;
    using container_type = ContainerCuckoo<key_type, coefficient_type, hash_type, equal_type>;
#endif
    using wf_type     = WaveFunction<container_type, 1, ENERGY_CORRECTION>;
    using mapped_type = typename wf_type::mapped_type;
    using solver_type = Solver<ham_type, wf_type>;
#ifdef CDFCI_ENABLE_MPI
    using mpi_solver_type = MPICDFCISolver<ham_type, wf_type>;
#endif

    Option opt;

    std::unique_ptr<ham_type> ham_ptr;

    std::unique_ptr<solver_type> solver_ptr;
#ifdef CDFCI_ENABLE_MPI
    std::unique_ptr<mpi_solver_type> mpi_solver_ptr;
#endif

    // wf_type vec_xz;

    std::unique_ptr<RDM<wf_type>> rdm_ptr;

    CDFCIProgram() { }

    CDFCIProgram(Option option)
    {
        opt = option;
        reject_legacy_perturbation();
        ham_ptr = Hamiltonian<N>::init(opt["hamiltonian"]);
        init_solver();
    }

    CDFCIProgram(Option option, Fcidump &fci)
    {
        opt = option;
        reject_legacy_perturbation();

        ham_ptr = std::make_unique<HamiltonianMolecule<N>>(fci);

        init_solver();
    }

    ~CDFCIProgram() {}

    Result run()
    {
        det_type::constuct_masks();
        wf_type vec_xz;
        time_block("Solver", [&]{
            if (is_mpi_solver() && opt.contains("rdm"))
                throw std::invalid_argument("RDM is not supported by mpi_cdfci.");
#ifdef CDFCI_ENABLE_MPI
            if (is_mpi_solver() && !single_rank_openmp)
                vec_xz = mpi_solver_ptr->solve(*ham_ptr);
            else
#endif
            {
                const int solve_status = solver_ptr->solve(*ham_ptr, vec_xz);
                if (solve_status != 0)
                    throw std::runtime_error("Solver failed with status " + std::to_string(solve_status));
            }
        });

        if (opt.contains("rdm"))
        {
            time_block("RDM computation", [&]{
                rdm_ptr = std::make_unique<RDM<wf_type>>(
                    opt["rdm"], static_cast<int>(ham_ptr->norb / 2), ham_ptr->nelec);
                rdm_ptr->computeRDM(vec_xz);
                rdm_ptr->dumpFile();
            });
        }

        if (is_mpi_solver())
        {
#ifdef CDFCI_ENABLE_MPI
            return single_rank_openmp ? solver_ptr->get_result() : mpi_solver_ptr->get_result();
#else
            throw std::invalid_argument("solver.type = mpi_cdfci requires building with CDFCI_ENABLE_MPI.");
#endif
        }
        return solver_ptr->get_result();
    }

    void print_header()
    {
#ifdef CDFCI_ENABLE_MPI
        if (!cdfci_mpi::is_io_root())
            return;
#endif
        ham_ptr->print_header();
        if (is_mpi_solver())
        {
#ifdef CDFCI_ENABLE_MPI
            if (single_rank_openmp)
            {
                std::cout << "MPI ranks: 1\nSolver path: single-rank OpenMP CDFCI\n"
                          << "Block size: " << mpi_solver_ptr->num_coordinates << '\n';
                solver_ptr->print_solver_header();
            }
            else
                mpi_solver_ptr->print_solver_header();
#endif
        }
        else
        {
            solver_ptr->print_solver_header();
        }
    }

private:
    void reject_legacy_perturbation() const
    {
        if (opt.contains("perturbation"))
            throw std::invalid_argument("Top-level perturbation (Hc reconstruction) has been removed; "
                                        "use solver.cdfci.energy_correction.external or "
                                        "solver.mpi_cdfci.energy_correction.external instead.");
    }

#ifdef CDFCI_ENABLE_MPI
    bool single_rank_openmp = false;
#endif
    bool is_mpi_solver() const
    {
        return opt["solver"]["type"] == "mpi_cdfci";
    }

    void init_solver()
    {
        if (is_mpi_solver())
        {
#ifdef CDFCI_ENABLE_MPI
            if (!opt["solver"].contains("mpi_cdfci") || !opt["solver"]["mpi_cdfci"].is_object())
                throw std::invalid_argument("Missing or invalid 'mpi_cdfci' configuration in solver option.");
            mpi_solver_ptr = std::make_unique<mpi_solver_type>(opt["solver"]["mpi_cdfci"]);
            if (cdfci_mpi::size() == 1)
            {
                // CDFCISolver selects ls for one coordinate and eig for a block.
                // Refuse configurations it would otherwise silently reinterpret.
                if (mpi_solver_ptr->num_coordinates == 1 && mpi_solver_ptr->coord_update_str != "ls")
                    throw std::invalid_argument("single-rank OpenMP CDFCI requires coordinate_update=ls or auto when num_coordinates=1.");
                Option fallback = {{"type", "cdfci"}, {"cdfci", mpi_solver_ptr->opt}};
                solver_ptr = Solver<ham_type, wf_type>::init(fallback);
                single_rank_openmp = true;
            }
#else
            throw std::invalid_argument("solver.type = mpi_cdfci requires building with CDFCI_ENABLE_MPI.");
#endif
        }
        else
        {
            solver_ptr = Solver<ham_type, wf_type>::init(opt["solver"]);
            if (solver_ptr->energy_correction_active() != ENERGY_CORRECTION)
                throw std::invalid_argument("CDFCI record type must match energy_correction.external; "
                                            "use with_cdfci_program for runtime dispatch");
        }
    }
};

// Keep storage selection consistent across JSON, Python and orbital optimization.
// The callback must consume the program while it is alive.
template <int N, typename Func, typename... Args>
auto with_cdfci_program(const Option &opt, Func &&f, Args &...args)
{
    if (optutil::energy_correction_enabled(opt)) {
        CDFCIProgram<N, true> program(opt, args...);
        return f(program);
    }
    CDFCIProgram<N, false> program(opt, args...);
    return f(program);
}

template <int N, int NSTATES>
class XCDFCIProgram
{
public:
    using ham_type    = Hamiltonian<N>;
    using det_type    = typename ham_type::det_type;
    using key_type    = det_type;
    using mapped_type = std::array<NumericalType, 2*NSTATES>;
    using equal_type  = DeterminantEqual<N>;
#ifdef CDFCI_SOLVER_SERIAL
    using hash_type      = DeterminantHash<N>;
    using container_type = ContainerRobinhood<key_type, mapped_type, hash_type, equal_type>;
#else
    using hash_type      = DeterminantHashRobinhood<N>;
    using container_type = ContainerCuckoo<key_type, mapped_type, hash_type, equal_type>;
#endif
    using wf_type = WaveFunction<container_type, NSTATES>;
    using solver_type = Solver<ham_type, wf_type>;

    Option opt;

    std::unique_ptr<ham_type> ham_ptr;

    std::unique_ptr<solver_type> solver_ptr;

    XCDFCIProgram(Option option, int num_states)
    {
        opt = option;
        if (opt.contains("perturbation"))
            throw std::invalid_argument("Top-level perturbation (Hc reconstruction) has been removed.");
        opt["solver"]["num_states"] = num_states;
        ham_ptr = Hamiltonian<N>::init(opt["hamiltonian"]);
        solver_ptr = Solver<ham_type, wf_type>::init(opt["solver"]);
    }

    ~XCDFCIProgram() {}

    Result run()
    {
        det_type::constuct_masks();
        const int solve_status =
            solver_ptr->solve(*ham_ptr, opt["solver"]["num_states"]);
        if (solve_status != 0) {
            throw std::runtime_error("Solver failed with status " +
                                     std::to_string(solve_status));
        }
        return solver_ptr->get_result();
    }

    void print_header()
    {
#ifdef CDFCI_ENABLE_MPI
        if (!cdfci_mpi::is_io_root())
            return;
#endif
        ham_ptr->print_header();
        solver_ptr->print_solver_header();
    }
};


template <int N>
class OptOrbFCIProgram
{
public:
    Option  opt;
    Fcidump fci;
    int     init_iter;
    int     max_iter;
    int     norb_orig; // norb. spatial orbitals.
    int     norb_comp;

    Eigen::VectorXd orb_energies;
    NumericalType   zero_int;
    Matrix          one_int; // One-electron integrals (norb × norb) index: (i, a)
    Tensor4         two_int; // Two-electron integrals (norb⁴)       index: (i, a, j, b)

    inline Orbital alpha(const int i) const { return 2 * i; }
    inline Orbital beta(const int i) const { return 2 * i + 1; }

public:
    OptOrbFCIProgram(Option option)
    {
        opt = option;
        // Orbital optimization consumes both spin-summed density matrices.
        if (!opt.contains("rdm") || !opt.at("rdm").is_object() ||
            !opt.at("rdm").value("compute_1RDM", false) ||
            !opt.at("rdm").value("compute_2RDM", false) ||
            opt.at("rdm").value("spin_seperate", false))
            throw std::invalid_argument(
                "OptOrbFCI requires rdm.compute_1RDM=true, rdm.compute_2RDM=true "
                "and rdm.spin_seperate=false.");
        try
        {
            std::string fcidump_path = optutil::fcidump_path(opt);
            fci                      = Fcidump(fcidump_path);
        }
        catch (const Option::out_of_range &e)
        {
            throw std::runtime_error("Error: Missing 'hamiltonian.molecule.fcidump_path' in input JSON.");
        }
        catch (const Option::type_error &e)
        {
            throw std::runtime_error("Error: 'fcidump_path' should be a string.");
        }

        init_iter = optutil::init_iteration(opt);
        max_iter  = optutil::max_iteration(opt);
        norb_orig = fci.norb / 2;                          // spatial orbitals before compression
        norb_comp = optutil::num_orbitals_compressed(opt); // after compression
        std::cout << "norb_orig = " << norb_orig << " norb_comp = " << norb_comp << std::endl;

        // transform orb_energies → Eigen::VectorXd
        orb_energies.resize(norb_orig);
        for (int i = 0; i < norb_orig; ++i)
            orb_energies(i) = fci.orbital_energy.count(alpha(i)) ? fci.orbital_energy.at(alpha(i)) : 0.0;

        std::cout << "orb_energies" << std::endl;

        zero_int = fci.core_energy;

        // transform one_body_integral → Matrix
        one_int.resize(norb_orig, norb_orig);
        for (int p = 0; p < norb_orig; ++p)
            for (int q = 0; q < norb_orig; ++q)
            {
                auto x        = fci.one_body_integral[alpha(p)][alpha(q)];
                one_int(p, q) = x;
                one_int(q, p) = x;
            }

        // transform two_body_integral → Eigen::Tensor<value_type, 4>
        two_int.resize(norb_orig, norb_orig, norb_orig, norb_orig);
        two_int.setZero();
        const auto store_spatial_integral = [&](Orbital i, Orbital j, Orbital a, Orbital b,
                                                 NumericalType value) {
            two_int(i, a, j, b) = value;
            two_int(j, b, i, a) = value;
        };
        if (fci.uses_packed_rhf_integrals())
            fci.for_each_rhf_spatial_integral(store_spatial_integral);
        else
            fci.for_each_two_body_integral([&](Orbital i, Orbital j, Orbital a, Orbital b,
                                              NumericalType value) {
                if ((i | j | a | b) % 2 == 0)
                    store_spatial_integral(i / 2, j / 2, a / 2, b / 2, value);
            });
    }

    ~OptOrbFCIProgram() {}

    NumericalType run()
    {
        if (init_iter != 0)
            throw std::invalid_argument(
                "OptOrbFCI resume via optimal_orbitals.init_iteration is not implemented; use 0.");
        Matrix        U(norb_orig, norb_comp);
        NumericalType zero_rdm;
        Matrix        one_rdm(norb_comp, norb_comp);
        Tensor4       two_rdm(norb_comp, norb_comp, norb_comp, norb_comp);

        U.setZero();

        std::vector<std::pair<Orbital, NumericalType>> Eidx =
            get_sorted_orbital_energy(fci.orbital_energy, norb_orig);

        for (int i = 0; i < norb_comp; i++)
            U(Eidx[alpha(i)].first / 2, i) = 1.0;

        fci = rotate_basis(fci, U);
        // run cdfci
        const auto solve_and_rdm = [&](auto &cdfci) {
            Result result = cdfci.run();
            cdfci.rdm_ptr->output_rdm(zero_rdm, one_rdm, two_rdm);
            return result;
        };
        Result result = with_cdfci_program<N>(opt, solve_and_rdm, fci);
        NumericalType energy = result.energy;

        init_iter = 1;

        Optimizer myOpt(opt["optimal_orbitals"]["optimizer"], zero_int, one_int, two_int);
        for (int iter = init_iter; iter < max_iter; iter++)
        {
            myOpt.update_rdm(zero_rdm, one_rdm, two_rdm);

            // try optimize U with random initial guess
            bool rand_iter_success_flag = false;
            for (int randiter = 0; randiter < myOpt.opt["max_rand_iter"]; randiter++)
            {
                Matrix V = myOpt.add_Gaussian_noise(U, 0.1);
                V        = myOpt.project_to_manifold(V);
                V        = myOpt.optimize_U(V);
                if (myOpt.final_value < energy)
                {
                    std::cout << "Rand initialization success!" << std::endl;
                    U                      = V;
                    rand_iter_success_flag = true;
                    break;
                }
            }
            if (!rand_iter_success_flag)
                U = myOpt.optimize_U(U);

            fci = rotate_basis(fci, U);
            // run cdfci
            Result result = with_cdfci_program<N>(opt, solve_and_rdm, fci);
            NumericalType   new_energy = result.energy;

            // check convergence for optorbfci
            if (fabs(new_energy - energy) < opt["optimal_orbitals"]["tol"])
                return new_energy;

            energy = new_energy;
        }

        return energy;
    }

    Fcidump rotate_basis(const Fcidump &orig_fci, const Matrix &U)
    {
        Fcidump new_fci(norb_comp * 2, orig_fci.nelec, orig_fci.ms2,
                        std::vector<int>(norb_comp * 2, 1), orig_fci.uhf);

        new_fci.core_energy = orig_fci.core_energy;

        // Rotate orbitals
        Eigen::VectorXd new_orb_energies = (U.transpose() * orb_energies.asDiagonal() * U).diagonal();
        Matrix          new_one_int      = contracter::rotate_one_int(one_int, U);
        Tensor4         new_two_int      = contracter::rotate_two_int(two_int, U);

        // Write to FCI
        new_fci.one_body_integral.resize(norb_comp * 2);
        for (auto &v : new_fci.one_body_integral)
            v.resize(norb_comp * 2, 0.0);

        for (int i = 0; i < norb_comp; ++i)
        {
            new_fci.orbital_energy.insert({alpha(i), new_orb_energies(i)});
            new_fci.orbital_energy.insert({beta(i), new_orb_energies(i)});

            for (int a = 0; a <= i; ++a)
            {
                auto integral                                 = new_one_int(i, a);
                new_fci.one_body_integral[alpha(i)][alpha(a)] = integral;
                new_fci.one_body_integral[beta(i)][beta(a)]   = integral;
                new_fci.one_body_integral[alpha(a)][alpha(i)] = integral;
                new_fci.one_body_integral[beta(a)][beta(i)]   = integral;

                for (int j = 0; j < norb_comp; ++j)
                    for (int b = 0; b <= j; ++b)
                    {
                        auto x = new_two_int(i, a, j, b);
                        new_fci.rhf_insert_two_body_(i + 1, j + 1, a + 1, b + 1, x);
                        new_fci.rhf_insert_two_body_(i + 1, b + 1, a + 1, j + 1, x);
                        new_fci.rhf_insert_two_body_(a + 1, j + 1, i + 1, b + 1, x);
                        new_fci.rhf_insert_two_body_(a + 1, b + 1, i + 1, j + 1, x);
                    }
            }
        }

        return new_fci;
    }
};

#endif
