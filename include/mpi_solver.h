#ifndef CDFCI_MPI_SOLVER_H
#define CDFCI_MPI_SOLVER_H

#ifndef CDFCI_ENABLE_MPI
#error "mpi_solver.h requires CDFCI_ENABLE_MPI"
#endif

#include "config.h"
#include "coordinate_strategy.h"
#include "hamiltonian.h"
#include "lib/robin_hood/robin_hood.h"
#include "mpi_utils.h"
#include "mpi_hash_batch.h"
#include "option.h"
#include "wavefunction.h"
#include "solver_common.h"
#include "perturbation.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// MPI timer labels accumulate wall-clock time over all iterations.  The final
// report uses MPI_MAX, so each printed value is the slowest rank for that stage.
enum class MPITimerLabel : size_t
{
    SelectLocal = 0,   // Score local candidates and keep the rank-local top block.
    SelectComm,        // Gather local top lists, select global top block, broadcast it.
    GetSelected,       // Read selected x/z values from owner ranks and allreduce them.
    BlockSolve,        // Build H_II on root, solve the coordinate update, broadcast dx.
    Enum,              // Enumerate connected determinants, evaluate H_ij, and pack records.
    SendComm,          // Send column contributions to determinant-owner ranks.
    PendingUpdate,     // Accumulate local pending dz updates and exact selected-z pieces.
    HashUpdate,        // Apply pending dz values to the local wavefunction hash table.
    ExactZAllreduce,   // Allreduce exact selected z values and overwrite selected entries.
    Candidate,         // Build the next local candidate set K.
    ScalarUpdate,      // Update/broadcast xx, xz, energy, and the global scale factor.
    Count
};

class MPITimer
{
public:
    MPITimer()
    {
        times_.fill(0.0);
    }

    template <typename Func>
    void measure(MPITimerLabel label, Func &&func)
    {
        auto start = std::chrono::high_resolution_clock::now();
        func();
        auto end = std::chrono::high_resolution_clock::now();
        times_[static_cast<size_t>(label)] +=
            std::chrono::duration<double>(end - start).count();
    }

    void print_results(MPI_Comm comm, int root = 0) const
    {
        constexpr size_t nlabels = static_cast<size_t>(MPITimerLabel::Count);
        static const std::array<const char *, nlabels> labels = {
            "T_select_local",
            "T_select_comm",
            "T_get_selected",
            "T_block_solve",
            "T_enum_hij_pack",
            "T_send_comm",
            "T_pending_update",
            "T_hash_update",
            "T_exact_z_allreduce",
            "T_candidate",
            "T_scalar_update"};

        const double local_total =
            std::accumulate(times_.begin(), times_.end(), 0.0);
        double max_total = 0.0;
        cdfci_mpi::check(MPI_Reduce(&local_total,
                                     &max_total,
                                     1,
                                     MPI_DOUBLE,
                                     MPI_MAX,
                                     root,
                                     comm),
                          "MPI_Reduce timer total");

        std::array<double, nlabels> min_times = {};
        std::array<double, nlabels> sum_times = {};
        std::array<double, nlabels> max_times = {};
        cdfci_mpi::check(MPI_Reduce(times_.data(),
                                     min_times.data(),
                                     static_cast<int>(nlabels),
                                     MPI_DOUBLE,
                                     MPI_MIN,
                                     root,
                                     comm),
                          "MPI_Reduce timer mins");
        cdfci_mpi::check(MPI_Reduce(times_.data(),
                                     sum_times.data(),
                                     static_cast<int>(nlabels),
                                     MPI_DOUBLE,
                                     MPI_SUM,
                                     root,
                                     comm),
                          "MPI_Reduce timer sums");
        cdfci_mpi::check(MPI_Reduce(times_.data(),
                                     max_times.data(),
                                     static_cast<int>(nlabels),
                                     MPI_DOUBLE,
                                     MPI_MAX,
                                     root,
                                     comm),
                          "MPI_Reduce timer maxes");

        if (cdfci_mpi::is_io_root(comm, root))
        {
            std::cout << "MPI timing summary (seconds over all iterations)"
                      << std::endl;
            std::cout << std::setw(24) << "Stage"
                      << std::setw(14) << "Min"
                      << std::setw(14) << "Avg"
                      << std::setw(14) << "Max"
                      << std::setw(10) << "Max %"
                      << std::endl;
        }

        for (size_t i = 0; i < labels.size(); ++i)
        {
            if (cdfci_mpi::is_io_root(comm, root))
            {
                double avg_time = sum_times[i] / cdfci_mpi::size(comm);
                double pct = (max_total > 0.0) ? 100.0 * max_times[i] / max_total : 0.0;
                std::cout << std::setw(24) << labels[i]
                          << std::setw(14) << std::fixed << std::setprecision(2)
                          << min_times[i]
                          << std::setw(14) << avg_time
                          << std::setw(14) << max_times[i]
                          << std::setw(9) << std::setprecision(1) << pct
                          << "%"
                          << std::endl;
            }
        }
    }

private:
    std::array<double, static_cast<size_t>(MPITimerLabel::Count)> times_;
};

enum class MPICounterLabel : size_t
{
    SendBytes = 0,
    RecvBytes,
    SendRecords,
    RecvRecords,
    PendingUniqueDets,
    LocalCandidateDets,
    Count
};

class MPICounters
{
public:
    MPICounters()
    {
        values_.fill(0);
    }

    void add(MPICounterLabel label, unsigned long long value)
    {
        values_[static_cast<size_t>(label)] += value;
    }

    void print_results(MPI_Comm comm, int root = 0) const
    {
        constexpr size_t nlabels = static_cast<size_t>(MPICounterLabel::Count);
        static const std::array<const char *, nlabels> labels = {
            "send_bytes",
            "recv_bytes",
            "send_records",
            "recv_records",
            "pending_unique_dets",
            "local_candidate_dets"};

        std::array<unsigned long long, nlabels> global_values = {};
        std::array<unsigned long long, nlabels> max_values = {};
        cdfci_mpi::check(MPI_Reduce(values_.data(),
                                     global_values.data(),
                                     static_cast<int>(nlabels),
                                     MPI_UNSIGNED_LONG_LONG,
                                     MPI_SUM,
                                     root,
                                     comm),
                          "MPI_Reduce counter sums");
        cdfci_mpi::check(MPI_Reduce(values_.data(),
                                     max_values.data(),
                                     static_cast<int>(nlabels),
                                     MPI_UNSIGNED_LONG_LONG,
                                     MPI_MAX,
                                     root,
                                     comm),
                          "MPI_Reduce counter maxes");

        if (cdfci_mpi::is_io_root(comm, root))
        {
            std::cout << "MPI data summary (cumulative over all iterations)"
                      << std::endl;
            std::cout << std::setw(24) << "Counter"
                      << std::setw(18) << "Global sum"
                      << std::setw(18) << "Avg/rank"
                      << std::setw(18) << "Max rank"
                      << std::endl;
        }

        for (size_t i = 0; i < labels.size(); ++i)
        {
            if (cdfci_mpi::is_io_root(comm, root))
            {
                double avg_rank = static_cast<double>(global_values[i]) / cdfci_mpi::size(comm);
                if (i == static_cast<size_t>(MPICounterLabel::SendBytes)
                    || i == static_cast<size_t>(MPICounterLabel::RecvBytes))
                {
                    const double mib = 1024.0 * 1024.0;
                    std::cout << std::setw(24) << labels[i]
                              << std::setw(18) << std::fixed << std::setprecision(2)
                              << static_cast<double>(global_values[i]) / mib
                              << std::setw(18) << avg_rank / mib
                              << std::setw(18) << static_cast<double>(max_values[i]) / mib
                              << " MiB"
                              << std::endl;
                }
                else
                {
                    std::cout << std::setw(24) << labels[i]
                              << std::setw(18) << global_values[i]
                              << std::setw(18) << std::fixed << std::setprecision(1)
                              << avg_rank
                              << std::setw(18) << max_values[i]
                              << std::endl;
                }
            }
        }
    }

private:
    std::array<unsigned long long, static_cast<size_t>(MPICounterLabel::Count)> values_;
};

template <typename H, typename W>
class MPICDFCISolver
{
    static_assert(W::NSTATES_val == 1,
                  "The first MPI implementation supports only ground-state CDFCI.");

public:
    using det_type = typename W::key_type;
    using mapped_type = typename W::mapped_type;
    using data_type = typename W::data_type;
    using hasher = typename W::hasher;
    using key_equal = typename W::key_equal;

    Option opt = {{"num_iterations", 10},
                  {"report_interval", 1},
                  {"num_coordinates", 1},
                  {"coordinate_pick", "auto"},
                  {"coordinate_pick_threads", 0},
                  {"coordinate_update", "auto"},
                  {"ref_det_occ", Option::array()},
                  {"z_threshold", 0.0},
                  {"z_threshold_search", false},
                  {"max_wavefunction_size", 1000000},
                  {"max_load_factor", 0.79},
                  {"stopping_dx_threshold", 1e-10},
                  {"stopping_dx_damping_factor", 0.0},
                  {"load_configuration", false},
                  {"load_configuration_location", "./wavefunction.in"},
                  {"recalculate_z_on_load", false},
                  {"save_configuration", false},
                  {"save_configuration_location", "./wavefunction.out"},
                  {"energy_correction", {{"external", false},
                                         {"internal", false},
                                         {"store_history", false}}},
                  {"verbose", 2}};

    size_t num_iter = 10;
    size_t report_interval = 1;
    size_t num_coordinates = 1;
    std::string coord_pick_str = "gcd_grad";
    int coord_pick_threads = 0;
    std::string coord_update_str = "ls";
    std::vector<Orbital> ref_det_occ;
    NumericalType z_threshold = 0.0;
    bool z_threshold_search = false;
    size_t max_wavefunction_size = 1000000;
    NumericalType max_load_factor = 0.79;
    NumericalType stopping_dx_damping_factor = 0.0;
    NumericalType stopping_dx_threshold = 1e-10;
    int verbose = 2;

    det_type energy_correction_hf;
    double energy_correction_hf_diagonal = 0;
    bool energy_correction_enabled = false;
    bool energy_correction_olsen = false;
    bool energy_correction_store_history = false;
    EnergyCorrectionResult last_energy_correction;
    std::vector<EnergyCorrectionResult> energy_correction_history;
    double energy_correction_seconds = 0;
    size_t energy_correction_evaluations = 0;
    bool converged = false;
    std::vector<double> energy_history;
    size_t hamiltonian_columns = 0; // Global selected columns, counted once per coordinate.
    std::vector<size_t> hamiltonian_columns_history;

    NumericalType ground_state_energy = 0.0;
    size_t iterations = 0;
    std::vector<size_t> x_size_history;
    std::vector<size_t> z_size_history;
    std::vector<double> time_history;

    MPI_Comm comm = MPI_COMM_WORLD;
    int mpi_rank = 0;
    int mpi_size = 1;
    int root = 0;
    int omp_threads = 1;
    int total_omp_workers = 1;
    std::vector<int> rank_omp_threads;
    std::vector<int> rank_thread_offsets;

    MPICDFCISolver() = default;

    MPICDFCISolver(Option option, MPI_Comm comm_ = MPI_COMM_WORLD)
        : comm(comm_)
    {
        if (option.contains("hash_updates"))
            throw std::invalid_argument(
                "mpi_cdfci.hash_updates has been removed; remove it from the input.");
        opt.merge_patch(option);
        init();
        validate_option();
    }

    void init()
    {
        mpi_rank = cdfci_mpi::rank(comm);
        mpi_size = cdfci_mpi::size(comm);

        num_iter = opt["num_iterations"];
        report_interval = opt["report_interval"];
        num_coordinates = opt["num_coordinates"];
        ref_det_occ = opt.at("ref_det_occ").get<std::vector<int>>();
        z_threshold = opt["z_threshold"];
        z_threshold_search = opt["z_threshold_search"];
        max_wavefunction_size = opt["max_wavefunction_size"];
        max_load_factor = opt["max_load_factor"];
        stopping_dx_damping_factor = opt["stopping_dx_damping_factor"];
        stopping_dx_threshold = opt["stopping_dx_threshold"];
        verbose = opt["verbose"];
        const auto &correction = opt.at("energy_correction");
        energy_correction_enabled = correction.at("external").get<bool>();
        energy_correction_olsen = correction.at("internal").get<bool>();
        energy_correction_store_history = correction.at("store_history").get<bool>();
        if (energy_correction_enabled != W::cache_hii)
            throw std::invalid_argument("MPI record type must match energy_correction.external");

        coord_pick_str = opt.value("coordinate_pick", std::string("auto"));
        coord_pick_threads = opt.value("coordinate_pick_threads", 0);
        if (coord_pick_str == "auto")
            coord_pick_str = (num_coordinates == 1) ? "gcd_grad" : "block_gcd_grad";
        coord_update_str = opt.value("coordinate_update", std::string("auto"));
        if (coord_update_str == "auto")
            coord_update_str = (num_coordinates == 1) ? "ls" : "eig";

        configure_openmp_runtime();
        refresh_parallel_layout();
    }

    void validate_option() const
    {
        if (report_interval < 1)
            throw std::invalid_argument("mpi_cdfci.report_interval should be at least 1.");
        if (num_iter < report_interval)
            throw std::invalid_argument("mpi_cdfci.num_iterations should be no smaller than report_interval.");
        if (num_coordinates < 1)
            throw std::invalid_argument("mpi_cdfci.num_coordinates should be at least 1.");
        if (z_threshold < 0)
            throw std::invalid_argument("mpi_cdfci.z_threshold should be nonnegative.");
        if (stopping_dx_threshold < 0)
            throw std::invalid_argument("mpi_cdfci.stopping_dx_threshold should be nonnegative.");
        if (stopping_dx_damping_factor < 0 || stopping_dx_damping_factor > 1)
            throw std::invalid_argument("mpi_cdfci.stopping_dx_damping_factor should be between 0 and 1.");
        if (max_load_factor <= 0 || max_load_factor >= 1)
            throw std::invalid_argument("mpi_cdfci.max_load_factor should be between 0 and 1.");
        if (coord_update_str == "ls" && num_coordinates != 1)
            throw std::invalid_argument("mpi_cdfci.coordinate_update = ls is only valid for num_coordinates = 1.");
        if (coord_update_str != "ls" && coord_update_str != "eig")
            throw std::invalid_argument("mpi_cdfci.coordinate_update must be auto, ls, or eig.");
        if (coord_pick_str != "gcd_grad" && coord_pick_str != "block_gcd_grad")
            throw std::invalid_argument("mpi_cdfci.coordinate_pick must be auto, gcd_grad, or block_gcd_grad.");
        if (coord_pick_str == "gcd_grad" && num_coordinates != 1)
            throw std::invalid_argument("mpi_cdfci.coordinate_pick = gcd_grad is only valid for num_coordinates = 1.");
        if (coord_pick_threads < 0)
            throw std::invalid_argument("mpi_cdfci.coordinate_pick_threads must be nonnegative (0 means auto).");
        if (z_threshold_search)
            throw std::invalid_argument("mpi_cdfci.z_threshold_search is not supported in the pure MPI baseline.");
        if (opt.value("load_configuration", false) || opt.value("save_configuration", false))
            throw std::invalid_argument("mpi_cdfci load/save wavefunction is not implemented in the first MPI baseline.");
    }

    void print_solver_header() const
    {
        if (verbose < 2 || !cdfci_mpi::is_io_root(comm, root))
            return;

        std::cout << "Solver information" << std::endl;
        std::cout << "-------------------" << std::endl;
        Option opt_ = {{"mpi_cdfci", ""}};
        opt_["mpi_cdfci"] = opt;
        opt_["mpi_cdfci"]["coordinate_pick"] = coord_pick_str;
        opt_["mpi_cdfci"]["coordinate_update"] = coord_update_str;
        std::cout << opt_.dump(4) << std::endl << std::endl;
    }

    W solve(H &h)
    {
        last_energy_correction = {};
        energy_correction_history.clear();
        energy_correction_seconds = 0;
        energy_correction_evaluations = 0;
        converged = false;
        iterations = 0;
        energy_history.clear();
        hamiltonian_columns = 0;
        hamiltonian_columns_history.clear();
        x_size_history.clear();
        z_size_history.clear();
        time_history.clear();
        W local_wf(max_wavefunction_size, max_load_factor);
        local_wf.num_states = 1;

        det_type hf = get_ref_det(h);
        double reference_diagonal = 0;
        if constexpr (W::cache_hii) {
            const int hf_owner = cdfci_mpi::owner(hf, mpi_size);
            if (mpi_rank == hf_owner) {
                local_wf.local_add_x(hf, 0.0);
                reference_diagonal = local_wf.get_diagonal(h, hf);
            }
            cdfci_mpi::check(MPI_Bcast(&reference_diagonal, 1, MPI_DOUBLE, hf_owner, comm),
                             "MPI_Bcast reference diagonal");
        }
        if (energy_correction_enabled) {
            energy_correction_hf = ref_det_occ.empty() ? hf : h.get_hartree_fock();
            energy_correction_hf_diagonal = key_equal{}(energy_correction_hf, hf)
                ? reference_diagonal : h.get_diagonal(energy_correction_hf);
        }
        std::vector<det_type> local_candidates;
        if (cdfci_mpi::owner(hf, mpi_size) == mpi_rank)
            local_candidates.push_back(hf);

        if (verbose > 0 && cdfci_mpi::is_io_root(comm, root))
        {
            std::cout << "MPI CDFCI calculation" << std::endl;
            std::cout << "---------------------" << std::endl;
            int slurm_nodes = cdfci_mpi::env_int("SLURM_NNODES");
            int slurm_cpus_per_task = cdfci_mpi::env_int("SLURM_CPUS_PER_TASK");
            std::cout << "MPI ranks: " << mpi_size << std::endl;
            std::cout << "Slurm nodes: ";
            if (slurm_nodes > 0)
                std::cout << slurm_nodes;
            else
                std::cout << "not provided";
            std::cout << std::endl;
            std::cout << "Slurm CPUs per MPI rank: ";
            if (slurm_cpus_per_task > 0)
                std::cout << slurm_cpus_per_task;
            else
                std::cout << "not provided";
            std::cout << std::endl;
            std::cout << "OpenMP threads on this rank: " << omp_threads << std::endl;
            std::cout << "Total MPI/OpenMP work units: " << total_omp_workers << std::endl;
            std::cout << "Thread budget: CPU affinity, local ranks, Slurm allocation, and OpenMP limits." << std::endl;
            if (!rank_omp_threads.empty())
            {
                std::cout << "Rank/thread layout:";
                for (int r = 0; r < mpi_size; ++r)
                    std::cout << " rank" << r << "="
                              << rank_omp_threads[static_cast<size_t>(r)];
                std::cout << std::endl;
            }
            int launcher_size = cdfci_mpi::launcher_size_hint();
            if (mpi_size == 1 && launcher_size > 1)
            {
                std::cout << "Warning: launcher requested " << launcher_size
                          << " tasks, but MPI_COMM_WORLD has size 1. "
                          << "Use mpirun -np N or the Slurm MPI mode matching "
                          << "the loaded MPI module." << std::endl;
            }
            std::cout << "Block size: " << num_coordinates << std::endl;
            std::cout << "Reference determinant occupied spin-orbitals:" << std::endl;
            for (auto &orb : hf.get_occupied_orbitals())
                std::cout << orb << "  ";
            std::cout << std::endl;
            std::cout << "Reference energy: " << std::fixed << std::setprecision(10)
                      << (W::cache_hii ? reference_diagonal : h.get_diagonal(hf)) << std::endl
                      << std::endl;
        }

        double xx = 0.0;
        double xz = 0.0;
        double energy = 0.0;
        double scale = 1.0;
        double dx_accumulated = 1.0;
        bool early_stop = false;

        MPITimer timer;
        MPICounters counters;
        auto time_start = std::chrono::high_resolution_clock::now();

        using CandidateSet =
            robin_hood::unordered_flat_set<det_type, hasher, key_equal>;
        // Targets to reconsider when choosing coordinates in the next iteration.
        CandidateSet next_candidate_set;
        std::vector<double> local_exact_z_I;
        std::vector<std::vector<unsigned char>> column_send_buffers;
        std::vector<unsigned char> column_recv_buffer;
        cdfci_mpi::HashUpdateBatch<W> hash_batch;
        cdfci_mpi::ColumnSendPacker<H, W> column_send_packer(
            mpi_rank, mpi_size, omp_threads, total_omp_workers, rank_thread_offsets);
        cdfci_mpi::HashByteExchange hash_exchange;
        std::vector<std::vector<std::vector<unsigned char>>> thread_send_buffers;
        auto coordinate_pick = CoordinatePick<W>::init(coord_pick_str);
        auto coordinate_update = CoordinateUpdate<H, W>::init(coord_update_str);
        typename W::wff_type det_picked;

        output_header();

        while (!early_stop && iterations < num_iter)
        {
            const size_t iterations_in_batch =
                std::min(report_interval, num_iter - iterations);
            for (size_t inner = 0; inner < iterations_in_batch; ++inner)
            {
                ++iterations;

                std::vector<cdfci_mpi::Candidate<det_type>> local_top;
                timer.measure(MPITimerLabel::SelectLocal, [&]() {
                    local_top = select_local_top(local_wf, local_candidates, *coordinate_pick);
                });

                std::vector<det_type> selected;
                timer.measure(MPITimerLabel::SelectComm, [&]() {
                    auto all_candidates =
                        cdfci_mpi::allgather_candidates(local_top, num_coordinates, comm);
                    if (mpi_rank == root)
                        selected = cdfci_mpi::select_global_top(all_candidates, num_coordinates);
                    cdfci_mpi::bcast_determinants(selected, root, comm);
                });

                if (selected.empty())
                {
                    early_stop = true;
                    break;
                }

                // selected is identical on every rank. Do not sum this count
                // across ranks or OpenMP workers that enumerate column pieces.
                hamiltonian_columns += selected.size();
                std::vector<double> x_I;
                std::vector<double> z_I;
                std::vector<double> diagonal_I;
                timer.measure(MPITimerLabel::GetSelected, [&]() {
                    get_selected_values(h, local_wf, selected, x_I, z_I, diagonal_I);
                });

                std::vector<double> delta_x_I(selected.size(), 0.0);
                std::vector<double> H_II;
                double new_scale = scale;
                timer.measure(MPITimerLabel::BlockSolve, [&]() {
                    if (mpi_rank == root)
                    {
                        H_II = CoordinateUpdate<H, W>::build_hii(h, selected, W::cache_hii ? &diagonal_I : nullptr);
                        // Reuse the serial coordinate-update strategy. local_wf
                        // holds the synchronized global xx and xz scalars.
                        det_picked.clear();
                        if (det_picked.capacity() < selected.size())
                            det_picked.reserve_capacity(selected.size());
                        for (size_t p = 0; p < selected.size(); ++p)
                        {
                            mapped_type value = {x_I[p], z_I[p]};
                            if constexpr (W::cache_hii) value[2] = diagonal_I[p];
                            det_picked.push_back(selected[p], value);
                        }
                        new_scale = static_cast<double>(
                            (*coordinate_update)(h, local_wf, det_picked, &H_II));
                        size_t p = 0;
                        for (const auto &det : det_picked)
                            delta_x_I[p++] = det.second[0];
                    }
                    cdfci_mpi::check(MPI_Bcast(&new_scale, 1, MPI_DOUBLE, root, comm),
                                      "MPI_Bcast new scale");
                    cdfci_mpi::check(MPI_Bcast(delta_x_I.data(),
                                               static_cast<int>(delta_x_I.size()),
                                               MPI_DOUBLE,
                                               root,
                                               comm),
                                      "MPI_Bcast delta_x_I");
                });

                std::vector<double> x_new_I;
                if (z_threshold != 0.0) x_new_I.resize(selected.size());
                for (size_t p = 0; p < selected.size(); ++p)
                {
                    if (z_threshold != 0.0) x_new_I[p] = x_I[p] + delta_x_I[p];
                    if (cdfci_mpi::owner(selected[p], mpi_size) == mpi_rank)
                    {
                        det_type det = selected[p];
                        local_wf.local_add_x(det, delta_x_I[p]);
                    }
                }

                next_candidate_set.clear();
                local_exact_z_I.assign(selected.size(), 0.0);

                // Send H[j,p] to j's owner for z[j] += H[j,p] * dx[p].
                timer.measure(MPITimerLabel::Enum, [&]() {
                    column_send_packer.pack(h, selected, column_send_buffers, thread_send_buffers, W::cache_hii ? &diagonal_I : nullptr);
                });
                unsigned long long local_send_bytes = 0;
                if (omp_threads > 1)
                {
                    for (const auto &thread_buffers : thread_send_buffers)
                        for (const auto &buffer : thread_buffers)
                            local_send_bytes += static_cast<unsigned long long>(buffer.size());
                }
                else
                {
                    for (const auto &buffer : column_send_buffers)
                        local_send_bytes += static_cast<unsigned long long>(buffer.size());
                }
                unsigned long long record_bytes =
                    static_cast<unsigned long long>(column_send_packer.record_bytes());
                counters.add(MPICounterLabel::SendBytes, local_send_bytes);
                counters.add(MPICounterLabel::SendRecords,
                             record_bytes == 0 ? 0 : local_send_bytes / record_bytes);

                timer.measure(MPITimerLabel::SendComm, [&]() {
#ifdef _OPENMP
                    if (omp_threads > 1)
                        hash_exchange.exchange_threaded(thread_send_buffers, column_recv_buffer, comm);
                    else
                        hash_exchange.exchange(column_send_buffers, column_recv_buffer, comm);
#else
                    hash_exchange.exchange(column_send_buffers, column_recv_buffer, comm);
#endif
                });
                unsigned long long local_recv_bytes =
                    static_cast<unsigned long long>(column_recv_buffer.size());
                counters.add(MPICounterLabel::RecvBytes, local_recv_bytes);
                counters.add(MPICounterLabel::RecvRecords,
                             record_bytes == 0 ? 0 : local_recv_bytes / record_bytes);

                size_t pending_unique_count = 0;
                timer.measure(MPITimerLabel::PendingUpdate, [&]() {
                    pending_unique_count = hash_batch.prepare(column_recv_buffer,
                        delta_x_I, x_new_I, new_scale, z_threshold,
                        local_wf, omp_threads, local_exact_z_I);
                });
                counters.add(MPICounterLabel::PendingUniqueDets,
                             static_cast<unsigned long long>(pending_unique_count));

                timer.measure(MPITimerLabel::HashUpdate, [&]() {
                    hash_batch.flush(local_wf, next_candidate_set);
                });

                // This is the "Recalculate z" part of serial update_z():
                // for each selected p, compute z[p] = sum_j H_pj * x[j]
                // using the received H_jp records (H is symmetric).
                // The record processing above has summed this rank's j;
                // Allreduce combines those partial sums across ranks.
                std::vector<double> exact_z_I;
                timer.measure(MPITimerLabel::ExactZAllreduce, [&]() {
                    cdfci_mpi::allreduce_sum(local_exact_z_I, exact_z_I, comm);
                    for (size_t p = 0; p < selected.size(); ++p)
                    {
                        if (cdfci_mpi::owner(selected[p], mpi_size) == mpi_rank)
                        {
                            det_type det = selected[p];
                            local_wf.local_set_z(det, exact_z_I[p]);
                            next_candidate_set.insert(det);
                        }
                    }
                });

                timer.measure(MPITimerLabel::ScalarUpdate, [&]() {
                    if (mpi_rank == root)
                    {
                        double x_dot_d = std::inner_product(
                            x_I.begin(), x_I.end(), delta_x_I.begin(), 0.0);
                        double d_dot_d = std::inner_product(
                            delta_x_I.begin(), delta_x_I.end(), delta_x_I.begin(), 0.0);
                        double d_dot_z = std::inner_product(
                            delta_x_I.begin(), delta_x_I.end(), exact_z_I.begin(), 0.0);
                        double d_h_d = quadratic_form(delta_x_I, H_II);
                        xx = xx + 2.0 * x_dot_d + d_dot_d;
                        xz = xz + 2.0 * d_dot_z - d_h_d;
                        scale = new_scale;
                        energy = xz / xx;
                    }
                    cdfci_mpi::bcast_scalars(xx, xz, energy, scale, root, comm);
                    local_wf.set_global_scalars(xx, xz, static_cast<ScaleFactorType>(scale));
                });

                timer.measure(MPITimerLabel::Candidate, [&]() {
                    local_candidates.clear();
                    local_candidates.reserve(next_candidate_set.size());
                    for (const auto &det : next_candidate_set)
                        local_candidates.push_back(det);
                });
                counters.add(MPICounterLabel::LocalCandidateDets,
                             static_cast<unsigned long long>(local_candidates.size()));

                if (check_convergence(delta_x_I, scale, dx_accumulated))
                {
                    converged = true;
                    early_stop = true;
                    break;
                }

                local_wf.check_overflow();
            }

            unsigned long long local_x_size =
                static_cast<unsigned long long>(local_wf.size_x());
            unsigned long long local_z_size =
                static_cast<unsigned long long>(local_wf.size_z());
            auto global_x_size = cdfci_mpi::allreduce_sum_ull(local_x_size, comm);
            auto global_z_size = cdfci_mpi::allreduce_sum_ull(local_z_size, comm);
            auto global_candidate_size = cdfci_mpi::allreduce_sum_ull(
                static_cast<unsigned long long>(local_candidates.size()), comm);

            if (energy_correction_enabled)
                record_energy_correction(h, local_wf, xx, xz);
            auto time_end = std::chrono::high_resolution_clock::now();
            std::chrono::duration<double> time_elapsed = time_end - time_start;

            output_line(iterations,
                        energy,
                        dx_accumulated,
                        static_cast<size_t>(global_x_size),
                        static_cast<size_t>(global_z_size),
                        static_cast<size_t>(global_candidate_size),
                        time_elapsed.count());

            if (early_stop)
                break;
        }

        output_final(energy, iterations);
        timer.print_results(comm, root);
        counters.print_results(comm, root);
        if (xx != 0.0)
            local_wf.set_global_scalars(xx, xz, static_cast<ScaleFactorType>(scale));
        return local_wf;
    }

    Result get_result() const
    {
        Result result;
        result.energy = ground_state_energy;
        result.iterations = iterations;
        result.x_size_history = x_size_history;
        result.z_size_history = z_size_history;
        result.time_history = time_history;
        result.report_interval = report_interval;
        result.energy_history = energy_history;
        result.hamiltonian_columns = hamiltonian_columns;
        result.hamiltonian_columns_history = hamiltonian_columns_history;
        result.energy_correction = last_energy_correction;
        result.energy_correction_history = energy_correction_history;
        result.energy_correction_seconds = energy_correction_seconds;
        result.energy_correction_evaluations = energy_correction_evaluations;
        result.converged = converged;
        return result;
    }

private:
    void record_energy_correction(const H &h, W &wf, double norm, double product)
    {
        if constexpr (W::cache_hii) {
            const auto start = std::chrono::steady_clock::now();
            // MPI updates create ordinary {c,b} entries with H_ii unset.
            // Fill only missing diagonals; existing rows retain their cache.
            wf.cache_diagonals(h, true);
            const auto &hf = energy_correction_hf;
            std::array<double, 2> hf_values{};
            if (energy_correction_olsen) {
                const int hf_rank = cdfci_mpi::owner(hf, mpi_size);
                if (mpi_rank == hf_rank) {
                    const auto value = wf.local_get_value_or_zero(hf);
                    hf_values = {value[0], value[1]};
                }
                cdfci_mpi::check(MPI_Bcast(hf_values.data(), 2, MPI_DOUBLE, hf_rank, comm),
                                 "MPI_Bcast HF coefficients");
            }
            const double energy = product / norm;
            const auto local = energy_correction_sums(
                wf, energy, hf, hf_values[0], hf_values[1], energy_correction_olsen);
            std::array<double, 5> global{};
            // PT2-only sends just its single sum. Olsen additionally needs A/B/C
            // and the internal residual norm. MPI runs outside OpenMP regions.
            const int offset = energy_correction_olsen ? 0 : 4;
            cdfci_mpi::check(MPI_Allreduce(local.data() + offset, global.data() + offset,
                                          5 - offset, MPI_DOUBLE, MPI_SUM, comm),
                             "MPI_Allreduce energy correction");
            const double hp = energy_correction_hf_diagonal;
            auto correction = finish_energy_correction(
                norm, energy, hf_values[0], hp, global, energy_correction_olsen);
            correction.iteration = iterations;
            correction.compressed_z = z_threshold > 0;
            correction.seconds = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - start).count();
            last_energy_correction = correction;
            energy_correction_seconds += correction.seconds;
            ++energy_correction_evaluations;
            if (energy_correction_store_history)
                energy_correction_history.push_back(correction);
        }
    }

    void configure_openmp_runtime()
    {
#ifdef _OPENMP
        omp_threads = cdfci_mpi::configure_openmp_for_rank(comm);
#else
        omp_threads = 1;
#endif
    }

    void refresh_parallel_layout()
    {
        rank_omp_threads.assign(static_cast<size_t>(mpi_size), 1);
        int local_threads = std::max(1, omp_threads);
        cdfci_mpi::check(MPI_Allgather(&local_threads,
                                       1,
                                       MPI_INT,
                                       rank_omp_threads.data(),
                                       1,
                                       MPI_INT,
                                       comm),
                          "MPI_Allgather OpenMP thread layout");

        rank_thread_offsets.assign(static_cast<size_t>(mpi_size), 0);
        total_omp_workers = 0;
        for (int r = 0; r < mpi_size; ++r)
        {
            rank_thread_offsets[static_cast<size_t>(r)] = total_omp_workers;
            total_omp_workers += std::max(1, rank_omp_threads[static_cast<size_t>(r)]);
        }
        if (total_omp_workers < 1)
            total_omp_workers = mpi_size;
    }

    det_type get_ref_det(H &h) const
    {
        det_type hf;
        if (ref_det_occ.empty())
            return h.get_hartree_fock();

        for (auto orb : ref_det_occ)
        {
            if ((orb >= 0) && (orb < h.norb))
                hf.set_orbital(orb);
        }
        if (hf.get_occupied_orbitals().size() != static_cast<size_t>(h.nelec))
        {
            throw std::invalid_argument(
                "Reference determinant is invalid. The number of valid orbitals does "
                "not match the number of electrons.");
        }
        return hf;
    }

    // CoordinatePick owns the rank-local selection algorithm. MPI only supplies
    // local values and converts its top block for the cross-rank allgather.
    std::vector<cdfci_mpi::Candidate<det_type>>
    select_local_top(const W &local_wf,
                     const std::vector<det_type> &local_candidates,
                     const CoordinatePick<W> &coordinate_pick) const
    {
        const int threads = coord_pick_threads == 0
                          ? omp_threads : std::min(coord_pick_threads, omp_threads);
        auto value_at = [&](const det_type &det) -> std::optional<mapped_type> {
            if (cdfci_mpi::owner(det, mpi_size) != mpi_rank)
                return std::nullopt;
            return local_wf.local_get_value_or_zero(det);
        };
        auto selected = coordinate_pick.select_top(
            local_wf, local_candidates, num_coordinates, value_at,
            CoordinatePick<W>::key_less, threads);
        std::vector<cdfci_mpi::Candidate<det_type>> result;
        result.reserve(selected.size());
        for (const auto &item : selected)
            result.push_back({item.det, item.score, true});
        return result;
    }

    void get_selected_values(const H &h, W &local_wf,
                             const std::vector<det_type> &selected,
                             std::vector<double> &x_I,
                             std::vector<double> &z_I,
                             std::vector<double> &diagonal_I) const
    {
        std::vector<double> local((W::cache_hii ? 3 : 2) * selected.size(), 0.0);
        for (size_t p = 0; p < selected.size(); ++p)
        {
            if (cdfci_mpi::owner(selected[p], mpi_size) == mpi_rank)
            {
                mapped_type value = local_wf.local_get_value_or_zero(selected[p]);
                local[p] = value[0];
                local[p + selected.size()] = value[1];
                if constexpr (W::cache_hii)
                    local[p + 2 * selected.size()] = local_wf.get_diagonal(h, selected[p]);
            }
        }
        std::vector<double> global;
        cdfci_mpi::allreduce_sum(local, global, comm);
        x_I.assign(selected.size(), 0.0);
        z_I.assign(selected.size(), 0.0);
        if constexpr (W::cache_hii) diagonal_I.resize(selected.size());
        for (size_t p = 0; p < selected.size(); ++p)
        {
            x_I[p] = global[p];
            z_I[p] = global[p + selected.size()];
            if constexpr (W::cache_hii) diagonal_I[p] = global[p + 2 * selected.size()];
        }
    }

    // The serial wavefunction updates xz incrementally, so it has no block
    // quadratic-form helper to reuse here.
    static double quadratic_form(const std::vector<double> &d,
                                 const std::vector<double> &matrix)
    {
        double result = 0.0;
        const size_t n = d.size();
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < n; ++j)
                result += d[i] * matrix[i * n + j] * d[j];
        return result;
    }

    bool check_convergence(const std::vector<double> &delta_x_I,
                           double scale,
                           double &dx_accumulated) const
    {
        const double squared_norm = std::inner_product(
            delta_x_I.begin(), delta_x_I.end(), delta_x_I.begin(), 0.0);
        return cdfci_solver::update_convergence(
            squared_norm, scale, stopping_dx_damping_factor,
            stopping_dx_threshold, dx_accumulated);
    }

    void output_header() const
    {
        if (verbose == 0 || !cdfci_mpi::is_io_root(comm, root))
            return;

        // |K| is the global number of candidate determinants kept for the next selection.
        cdfci_solver::write_iteration_header(std::cout, "|K|", energy_correction_enabled);
    }

    void output_line(size_t iteration,
                     double energy,
                     double dx,
                     size_t x_size,
                     size_t z_size,
                     size_t candidate_size,
                     double time)
    {
        energy_history.push_back(energy);
        hamiltonian_columns_history.push_back(hamiltonian_columns);
        x_size_history.push_back(x_size);
        z_size_history.push_back(z_size);
        time_history.push_back(time);

        if (verbose == 0 || !cdfci_mpi::is_io_root(comm, root))
            return;

        const std::array<double, 3> correction{
            last_energy_correction.external_correction,
            last_energy_correction.internal_correction,
            last_energy_correction.corrected_energy};
        cdfci_solver::write_iteration_line(
            std::cout, iteration, energy, dx, x_size, z_size,
            candidate_size, time, energy_correction_enabled ? &correction : nullptr);
    }

    void output_final(double energy, size_t iterations_)
    {
        ground_state_energy = energy;
        iterations = iterations_;
        if (verbose == 0 || !cdfci_mpi::is_io_root(comm, root))
            return;

        cdfci_solver::write_final(std::cout, ground_state_energy, iterations);
    }
};

#endif
