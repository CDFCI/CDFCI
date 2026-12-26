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
#include <sstream>

#include "solver/solver.h"
#include "symmetry/sector_initialization.h"
#include "symmetry/sector_search.h"
#include "rdm.h"
#include "perturbation.h"
#include "optimizer.h"
#ifdef CDFCI_ENABLE_MPI
#include "mpi/cdfci.h"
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

inline std::string multiplicity_name(int m)
{
    static const char *names[] = {"Mixed", "Singlet", "Doublet", "Triplet", "Quartet", "Quintet", "Sextet", "Septet"};
    return m >= 0 && m <= 7 ? names[m] : std::to_string(m);
}

inline std::string spin_multiplicity(double s2, int ms2)
{
    return multiplicity_name(symmetry::spin_multiplicity_number(s2, ms2));
}

template<class H, class W>
Result collect_result(const Solver<H, W> &solver, W &wf, bool spin, int ms2,
                      Eigen::MatrixXd *ritz = nullptr)
{
    auto result = solver.get_result();
    if (!spin && !ritz) return result;

    const auto start = std::chrono::steady_clock::now();
    // Spin and RDM must use the same Ritz basis, including within degeneracies.
    Eigen::MatrixXd local;
    auto &u = ritz ? *ritz : local;
    wf.compute_variational_energy(&u);
    if (!spin) return result;
    const auto c = SpinSquared<W>().compute(wf);
    for (size_t i = 0; i < result.state_energies.size(); ++i)
    {
        const double s2 = u.col(i).dot(c * u.col(i));
        if (!std::isfinite(s2)) throw std::runtime_error("Non-finite spin expectation.");
        result.state_spin_squared.push_back(s2);
    }
    result.spin_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (solver.verbose > 0)
    {
        for (size_t i = 0; i < result.state_spin_squared.size(); ++i)
        {
            const double s2 = result.state_spin_squared[i];
            std::cout << "Ritz S^2 " << i << ": " << std::setprecision(16) << s2
                      << "  " << spin_multiplicity(s2, ms2) << '\n';
        }
        std::cout << "Spin seconds: " << result.spin_seconds << '\n';
    }
    return result;
}

namespace sector
{
inline void print_states(const Result &result, std::ostream &out)
{
    const bool spin = !result.state_spin_squared.empty();
    std::ostringstream table;
    table << "State            Energy (Ha)  Excitation (eV)  Irrep  Local  Converged  Residual (Ha)"
             "  Cluster  Size";
    if (spin) table << "               <S^2>  Multiplicity  Assignment";
    table << '\n';
    for (size_t i = 0; i < result.states.size(); ++i)
    {
        const auto &s = result.states[i];
        table << std::setw(5) << i << "  " << std::setw(21) << std::fixed << std::setprecision(15) << s.energy
              << "  " << std::setw(15) << std::setprecision(9) << s.excitation_ev
              << "  " << std::setw(5) << s.irrep << "  " << std::setw(5) << s.local_index
              << "  " << std::setw(9) << (s.converged ? "yes" : "no")
              << "  " << std::setw(13) << std::scientific << std::setprecision(6) << s.residual
              << "  " << std::setw(7) << s.cluster_id << "  " << std::setw(4) << s.cluster_size;
        if (spin)
            table << "  " << std::setw(18) << std::defaultfloat << std::setprecision(12) << s.spin_squared
                  << "  " << std::setw(12) << multiplicity_name(s.multiplicity)
                  << "  " << (s.assignment.empty() ? "-" : s.assignment);
        table << '\n';
    }
    out << table.str();
}

// Solve one symmetry sector using the same procedure for CDFCI and XCDFCI.
template<class W, int N>
Result solve_block(Hamiltonian<N> &h, Option solver, int num_target_states,
                   const std::vector<Determinant<N>> &seeds, SectorResult &block, W &wf, bool spin = false)
{
    if constexpr (W::STATE_CAPACITY > 1)
        solver["xcdfci"]["num_working_states"] = block.working_states;
    auto local = Solver<Hamiltonian<N>, W>::init(solver, std::min(num_target_states, block.working_states));
    local->shift_policy = cdfci_solver::EnergyShiftPolicy::center_highest_ritz;
    if (local->solve(h, wf, {seeds}) != 0)
        throw std::runtime_error("Solver failed in sector " + block.irrep);
    block.x_size = wf.size_x();
    block.z_size = wf.size_z();
    block.initialization_seconds = local->initialization_seconds;
    return collect_result(*local, wf, spin, h.ms2);
}

template<int N, class Run>
Result run_all(Hamiltonian<N> &h, const Option &solver, int num_target_states, Run run)
{
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    if (!h.spatial_symmetry)
        throw std::invalid_argument("all_sectors requires molecular ORBSYM labels.");
    const auto &options = solver.at(solver.at("type").get<std::string>());
    const int na = (h.nelec + h.ms2) / 2;
    const bool excited = solver.at("type") == "xcdfci";
    const int num_working_states = excited ? options.value("num_working_states", num_target_states) : num_target_states;
    symmetry::SectorSpace space(*h.spatial_symmetry, na, h.nelec - na, num_target_states, num_working_states);
    const auto occupation = options.value("ref_det_occ", std::vector<Orbital>{});
    Determinant<N> ref;
    if (occupation.empty()) ref = h.get_hartree_fock();
    for (int p : occupation)
    {
        if (p < 0 || p >= h.norb || ref.is_occupied(p))
            throw std::invalid_argument("Invalid or repeated orbital in ref_det_occ.");
        ref.set_orbital(p);
    }
    const auto mode = excited ? "" : optutil::initialization(options, true);
    const int limit = excited || mode == "HF" ? 0 : optutil::initial_determinants(options);
    auto seeds = symmetry::select_sector_seeds(space, ref,
        [&](auto &det) { return h.get_diagonal(det); }, excited, limit, mode == "CIS");
    // Only the reference sector can start from HF. Keep the single lowest
    // diagonal seed (or the unranked fallback) in every other sector.
    if (mode == "HF") seeds[space.sym.determinant_irrep(ref)] = {ref};
    const auto setup = std::chrono::duration<double>(Clock::now() - start).count();
    const bool verbose = options.value("verbose", 2) > 0;
    Result best;
    best.energy = std::numeric_limits<double>::infinity();
    double correction_seconds = 0;
    size_t evaluations = 0;
    auto result = symmetry::search_all_sectors(space, [&](int g, int block_working_states) {
        SectorResult block;
        block.irrep = space.sym.irrep_name(g);
        block.working_states = block_working_states;
        if (verbose) std::cout << "Sector " << block.irrep << ", states " << block_working_states << '\n';
        cdfci_solver::RestoreShift restore(h);
        const auto before = Clock::now();
        auto local = run(seeds[g], block);
        block.solve_seconds = std::chrono::duration<double>(Clock::now() - before).count();
        block.converged = local.converged;
        block.iterations = local.iterations;
        block.hamiltonian_columns = local.hamiltonian_columns;
        block.energies = std::move(local.state_energies);
        block.residuals = std::move(local.state_residuals);
        block.spin_squared = std::move(local.state_spin_squared);
        block.spin_seconds = local.spin_seconds;
        block.residual_threshold = local.residual_threshold;
        correction_seconds += local.energy_correction_seconds;
        evaluations += local.energy_correction_evaluations;
        if (local.energy < best.energy) best = std::move(local);
        return block;
    });
    result.sector_setup_seconds = setup;
    result.energy_correction = best.energy_correction;
    result.energy_correction_history = std::move(best.energy_correction_history);
    result.energy_correction_seconds = correction_seconds;
    result.energy_correction_evaluations = evaluations;
    if (verbose)
    {
        print_states(result, std::cout);
        if (!result.state_spin_squared.empty())
        {
            double seconds = 0;
            for (const auto &block : result.sectors) seconds += block.solve_seconds;
            std::cout << "Sector solve seconds (including spin): " << seconds << '\n';
        }
        std::cout << "All sectors converged: " << (result.converged ? "yes" : "no") << '\n';
    }
    return result;
}
} // namespace sector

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
        ham_ptr = Hamiltonian<N>::init(opt["hamiltonian"], optutil::search_all_sectors(opt.at("solver")));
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
        const bool spin = optutil::spin_squared_enabled(opt, ham_ptr->uhf);
        wf_type vec_xz;
        std::optional<Result> sectors;
        time_block("Solver", [&]{
            if (optutil::search_all_sectors(opt.at("solver")))
            {
                double lowest = std::numeric_limits<double>::infinity();
                sectors = sector::run_all(*ham_ptr, opt.at("solver"), 1, [&](const auto &seeds, auto &block) {
                    wf_type current;
                    auto local = sector::solve_block(*ham_ptr, opt.at("solver"), 1, seeds, block, current, spin);
                    if (opt.contains("rdm") && local.energy < lowest)
                    {
                        lowest = local.energy;
                        vec_xz = std::move(current);
                    }
                    return local;
                });
                return;
            }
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
                    opt["rdm"], static_cast<int>(ham_ptr->norb / 2), ham_ptr->nelec,
                    ham_ptr->spatial_symmetry ? &*ham_ptr->spatial_symmetry : nullptr);
                rdm_ptr->computeRDM(vec_xz);
                rdm_ptr->dumpFile();
            });
        }

        if (sectors) return std::move(*sectors);
        if (is_mpi_solver())
        {
#ifdef CDFCI_ENABLE_MPI
            return single_rank_openmp ? solver_ptr->get_result() : mpi_solver_ptr->get_result();
#else
            throw std::invalid_argument("solver.type = mpi_cdfci requires building with CDFCI_ENABLE_MPI.");
#endif
        }
        return collect_result(*solver_ptr, vec_xz, spin, ham_ptr->ms2);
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
                solver_ptr = Solver<ham_type, wf_type>::init(fallback, 1);
                single_rank_openmp = true;
            }
#else
            throw std::invalid_argument("solver.type = mpi_cdfci requires building with CDFCI_ENABLE_MPI.");
#endif
        }
        else
        {
            solver_ptr = Solver<ham_type, wf_type>::init(opt["solver"], 1);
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

struct XCDFCICapacity
{
    // One list drives both the memory budget and the compiled solver specializations.
    inline static constexpr std::array<int, 5> xcdfci_capacities{2, 4, 8, 16, 32};

    template <size_t I = 0, typename F>
    static auto with_xcdfci_capacity(int num_working_states, F callback)
    {
        constexpr int capacity = xcdfci_capacities[I];
        if (num_working_states > 0 && num_working_states <= capacity)
            return callback(std::integral_constant<int, capacity>{});
        if constexpr (I + 1 < xcdfci_capacities.size())
            return with_xcdfci_capacity<I + 1>(num_working_states, callback);
        throw std::invalid_argument("num_working_states must be between 1 and " +
                                    std::to_string(xcdfci_capacities.back()));
    }
};

template<int N>
Result run_xcdfci_sectors(Hamiltonian<N> &h, const Option &solver, int num_target_states, bool spin);

template <int N, int CAPACITY>
class XCDFCIProgram
{
public:
    using ham_type    = Hamiltonian<N>;
    using det_type    = typename ham_type::det_type;
    using key_type    = det_type;
    using mapped_type = std::array<NumericalType, 2*CAPACITY>;
    using equal_type  = DeterminantEqual<N>;
#ifdef CDFCI_SOLVER_SERIAL
    using hash_type      = DeterminantHash<N>;
    using container_type = ContainerRobinhood<key_type, mapped_type, hash_type, equal_type>;
#else
    using hash_type      = DeterminantHashRobinhood<N>;
    using container_type = ContainerCuckoo<key_type, mapped_type, hash_type, equal_type>;
#endif
    using wf_type = WaveFunction<container_type, CAPACITY>;
    using solver_type = Solver<ham_type, wf_type>;

    Option opt;

    std::unique_ptr<ham_type> ham_ptr;

    std::unique_ptr<solver_type> solver_ptr;

    const int num_target_states;

    explicit XCDFCIProgram(Option option)
        : opt(std::move(option)), num_target_states(opt.at("num_states").template get<int>())
    {
        if (opt.contains("perturbation"))
            throw std::invalid_argument("Top-level perturbation (Hc reconstruction) has been removed.");
        ham_ptr = Hamiltonian<N>::init(opt["hamiltonian"], optutil::search_all_sectors(opt.at("solver")));
        solver_ptr = Solver<ham_type, wf_type>::init(opt["solver"], num_target_states);
    }

    ~XCDFCIProgram() {}

private:
    void dump_rdms(const wf_type &wf, const Eigen::MatrixXd &u, const std::vector<int> &roots) const
    {
        // Only this thread builds the temporary state. The parallel square
        // algorithm works on its own coefficient array, not this hash table.
        using Single = WaveFunction<ContainerRobinhood<det_type, typename CDFCIProgram<N>::coefficient_type,
                                                       DeterminantHash<N>, equal_type>>;
        using Clock = std::chrono::steady_clock;
        Option cfg = opt.at("rdm");
        const std::filesystem::path dir = cfg.at("dump_path").get<std::string>();
        std::optional<typename RDM<Single>::TwoHoleIndex> holes;
        for (int i : roots)
        {
            // Project once per determinant, not once per RDM neighbor lookup.
            // U normalizes the stored X, so no additional scale factor is needed.
            const auto start = Clock::now();
            Single psi(wf.size_x());
            wf.loop([&](const auto &entry) {
                double c = 0;
                for (int j = 0; j < wf.num_working_states; ++j)
                    c += entry.second[j] * u(j, i);
                if (c == 0) return;
                auto det = entry.first;
                psi.update_x(det, c);
            });
            const auto projected = Clock::now();
            cfg["dump_path"] = (dir / ("state_" + std::to_string(i))).string();
            RDM<Single> rdm(cfg, ham_ptr->norb / 2, ham_ptr->nelec,
                            ham_ptr->spatial_symmetry ? &*ham_ptr->spatial_symmetry : nullptr);
            if (cfg.value("method_2RDM", "auto") == "two_hole" &&
                cfg.value("compute_2RDM", false) && ham_ptr->nelec > 1 && roots.size() > 1)
            {
                // A zero in one projected column does not exclude that row from other roots.
                if (!holes) holes.emplace(wf, ham_ptr->nelec);
                rdm.computeTwoHoleRDM(*holes, psi, psi);
            }
            else rdm.computeRDM(psi);
            const auto computed = Clock::now();
            rdm.dumpFile();
            const auto written = Clock::now();
            if (cfg.value("verbose", 1) > 0)
                std::cout << "RDM state " << i << " seconds: " << std::scientific << std::setprecision(6)
                          << "project " << std::chrono::duration<double>(projected - start).count()
                          << " compute " << std::chrono::duration<double>(computed - projected).count()
                          << " write " << std::chrono::duration<double>(written - computed).count() << '\n';
        }
    }

public:
    Result run()
    {
        det_type::constuct_masks();
        const bool spin = optutil::spin_squared_enabled(opt, ham_ptr->uhf);
        const bool all_sectors = optutil::search_all_sectors(opt.at("solver"));
        const auto roots = optutil::rdm_states(opt, num_target_states, all_sectors);
        if (all_sectors)
            return run_xcdfci_sectors(*ham_ptr, opt.at("solver"), num_target_states, spin);
        wf_type wf;
        const int solve_status = solver_ptr->solve(*ham_ptr, wf);
        if (solve_status != 0) {
            throw std::runtime_error("Solver failed with status " +
                                     std::to_string(solve_status));
        }
        Eigen::MatrixXd u;
        auto result = collect_result(*solver_ptr, wf, spin, ham_ptr->ms2, roots.empty() ? nullptr : &u);
        if (!roots.empty()) dump_rdms(wf, u, roots);
        return result;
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


template<int N>
Result run_xcdfci_sectors(Hamiltonian<N> &h, const Option &solver, int num_target_states, bool spin)
{
    return sector::run_all(h, solver, num_target_states, [&](const auto &seeds, auto &block) {
        return XCDFCICapacity::with_xcdfci_capacity(block.working_states, [&](auto capacity) {
            typename XCDFCIProgram<N, decltype(capacity)::value>::wf_type wf;
            return sector::solve_block(h, solver, num_target_states, seeds, block, wf, spin);
        });
    });
}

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
