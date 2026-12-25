#include "../include/mpi/cdfci.h"
#include <iostream>
#include <cmath>

namespace {
using Det = Determinant<1>;
#ifdef _OPENMP
using Table = ContainerCuckoo<Det, std::array<double, 2>,
                             DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#else
using Table = ContainerRobinhood<Det, std::array<double, 2>,
                                DeterminantHash<1>, DeterminantEqual<1>>;
#endif

template <bool Cached>
int check_zero_row_threshold()
{
    using W = WaveFunction<Table, 1, Cached>;
    int failures = 0;
    const auto check = [&](bool condition, const char *message) {
        if (!condition) {
            std::cerr << "rank " << cdfci_mpi::rank() << ": " << message << '\n';
            ++failures;
        }
    };
    struct Case { double x_new, dz, scale, threshold; bool admitted; };
    for (int workers : {1, 2}) {
        for (size_t coordinates : {1u, 4u}) {
            for (const auto &test : {Case{1, 0.25, 1, 0.5, true},
                                     Case{0.25, 1, 1, 0.5, false},
                                     Case{0.5, 1, 1, 0.5, false},
                                     Case{-0.75, -0.25, 1, 0.5, true},
                                     Case{0.25, 0.25, 2, 0.5, false},
                                     Case{0.25, 0.25, 3, 0.5, true},
                                     Case{1, 0, 1, 0.5, true},
                                     Case{0, 1, 1, 0.5, false},
                                     Case{0, 0, 1, 0, false},
                                     Case{1, 0, 1, 0, false},
                                     Case{0, -1, 1, 0, true},
                                     Case{0.25, 0.25, 1, 0, true}}) {
                W wf(64);
                std::array<Det, 4> targets;
                for (size_t j = 0; j < targets.size(); ++j) targets[j].repr[0] = 1u << j;
                wf.local_add_x(targets[0], 0);
                wf.local_add_z(targets[1], 1);
                wf.local_add_x(targets[2], 1);
                std::vector<unsigned char> records;
                for (size_t p = 0; p < coordinates; ++p)
                    for (const auto &target : targets)
                        cdfci_mpi::ColumnRecord<Det>::append(records, target, static_cast<int>(p), 1);
                std::vector<double> dx(coordinates, test.dz / coordinates), exact_z;
                std::vector<double> x_new(coordinates, test.x_new);
                cdfci_mpi::HashUpdateBatch<W> batch;
                typename W::wff_type candidates;
                batch.prepare(records, dx, x_new, test.scale, test.threshold, wf, workers, exact_z);
                batch.flush(wf);
                batch.collect(candidates);
                for (const auto &[det, row] : candidates) {
                    const auto value = wf.local_get_value_or_zero(det);
                    check(row[0] == value[0] && row[1] == value[1], "MPI candidate row differs from the updated wavefunction");
                }
                check(wf.local_get_value_or_zero(targets[0])[1] == (test.admitted ? test.dz : 0),
                      "wrong threshold decision for a stored zero row");
                check(wf.local_get_value_or_zero(targets[3])[1] == (test.admitted ? test.dz : 0),
                      "wrong threshold decision for a missing row");
                check(wf.local_get_value_or_zero(targets[1])[1] == 1 + test.dz,
                      "nonzero external row must receive subthreshold increments");
                check(wf.local_get_value_or_zero(targets[2])[1] == test.dz,
                      "nonzero coefficient row must receive subthreshold increments");
                check(wf.size() == (test.admitted ? 4 : 3), "wrong stored row count");
                check(wf.size_z() == (1 + test.dz != 0) + (test.dz != 0 ? (test.admitted ? 3 : 1) : 0),
                      "wrong nonzero z count after threshold screening");
                check(candidates.size() == (test.admitted ? 4 : 2), "wrong threshold candidate set");
                for (double z : exact_z) check(z == 1, "threshold must not affect exact selected z");
            }
        }
    }
    struct MixedCase {
        std::vector<double> x_new, dx;
        double threshold, expected_dz;
        bool admitted;
    };
    for (const auto &test : {MixedCase{{2, 0.25}, {0.25, 1}, 1, 0.25, true},
                             MixedCase{{0.75, 0.75}, {1, 1}, 1, 0, false},
                             MixedCase{{2, -2}, {1, -1}, 1, 0, true},
                             MixedCase{{2, 2}, {0.25, 0.25}, 1, 0.5, true},
                             MixedCase{{0, 0}, {1, -1}, 0, 0, true}}) {
        for (int workers : {1, 2}) {
            for (int initial : {0, 1, 2}) {
                W wf(64);
                Det target;
                target.repr[0] = 1;
                if (initial == 1) wf.local_add_x(target, 0);
                if (initial == 2) wf.local_add_z(target, 1);
                std::vector<unsigned char> records;
                for (size_t p = 0; p < test.dx.size(); ++p)
                    cdfci_mpi::ColumnRecord<Det>::append(records, target, static_cast<int>(p), 1);
                cdfci_mpi::HashUpdateBatch<W> batch;
                std::vector<double> exact_z;
                typename W::wff_type candidates;
                batch.prepare(records, test.dx, test.x_new, 1, test.threshold, wf, workers, exact_z);
                batch.flush(wf);
                batch.collect(candidates);
                for (const auto &[det, row] : candidates) {
                    const auto value = wf.local_get_value_or_zero(det);
                    check(row[0] == value[0] && row[1] == value[1], "MPI candidate row differs from the updated wavefunction");
                }
                const bool admitted = initial == 2 || test.admitted;
                const double expected_z = initial == 2
                    ? 1 + test.dx[0] + test.dx[1] : test.expected_dz;
                check(wf.local_get_value_or_zero(target)[1] == expected_z,
                      "MPI must filter each source before accumulating increments");
                check(wf.size() == (initial != 0 || admitted ? 1 : 0), "wrong mixed-case row count");
                check(wf.size_z() == (expected_z != 0 ? 1 : 0), "wrong mixed-case nonzero count");
                check(candidates.size() == (admitted ? 1 : 0), "wrong mixed-case candidates");
                for (double z : exact_z) check(z == 0, "wrong exact selected z for external target");

                // Exact reinsertion replaces an existing candidate, or adds the
                // selected row if every received edge was screened out.
                batch.set_exact(wf, target, 7.0);
                batch.collect(candidates);
                check(candidates.size() == 1 && candidates.begin()->second[1] == 7.0,
                      "MPI selection must see exactly one corrected row");
                check(wf.get_z(target) == 7.0, "wrong exact MPI table value");
            }
        }
    }
    return failures;
}

// Repeated edges collapse in pending; no local or global picker deduplicates.
int check_owned_candidates()
{
    using W = WaveFunction<Table>;
    W wf(64);
    std::vector<unsigned char> records;
    for (size_t id = 1; id <= 8; ++id) {
        Det det({id});
        if (cdfci_mpi::owner(det, cdfci_mpi::size()) != cdfci_mpi::rank()) continue;
        for (int p = 0; p < 2; ++p)
            cdfci_mpi::ColumnRecord<Det>::append(records, det, p, 1.);
    }
    cdfci_mpi::HashUpdateBatch<W> batch;
    std::vector<double> exact;
    batch.prepare(records, {1., 1.}, {}, 1., 0., wf, 2, exact);
    batch.flush(wf);
    W::wff_type rows;
    batch.collect(rows);
    std::vector<cdfci_mpi::Candidate<Det>> local;
    for (const auto &item : CoordinatePickBlockGcdGrad<W>{}.select_top(wf, rows, 8, 2))
        local.push_back({item.det, item.score, true});
    const auto all = cdfci_mpi::allgather_candidates(local, 8);
    const auto top = cdfci_mpi::select_global_top(all, 5);
    if (all.size() != 8 || top.size() != 5) return 1;
    for (size_t i = 0; i < top.size(); ++i)
        if (top[i].repr[0] != 8 - i) return 1;
    return 0;
}

template <bool Cached>
int check_results(Hamiltonian<1> &ham)
{
    using W = WaveFunction<Table, 1, Cached>;
    int failures = 0;
    const auto check = [&](bool condition, const char *message) {
        if (!condition) {
            std::cerr << "rank " << cdfci_mpi::rank() << ": " << message << '\n';
            ++failures;
        }
    };
    for (size_t coordinates : {1u, 4u}) {
        Option opt = {{"num_iterations", 25}, {"report_interval", 10},
                      {"num_coordinates", coordinates}, {"max_wavefunction_size", 65536},
                      {"stopping_dx_threshold", 0.0}, {"verbose", 0},
                      {"energy_correction", {{"external", Cached}}}};
        MPICDFCISolver<Hamiltonian<1>, W> solver(opt);
        // The first selection has only the reference; later blocks have k entries.
        const auto columns = [coordinates](size_t iterations) {
            return 1 + (iterations - 1) * coordinates;
        };
        for (int run = 0; run < 2; ++run) {
            solver.solve(ham);
            const auto result = solver.get_result();
            if constexpr (Cached) {
                check(result.energy_correction.internal_correction == 0,
                      "omitted internal option must disable Olsen");
                check(std::isnan(result.energy_correction.internal_residual_norm),
                      "disabled Olsen must not compute an internal residual norm");
            }
            check(result.state_residuals.size() == 1 && result.residual_threshold == 1e-8 &&
                  result.converged == (result.state_residuals[0] <= result.residual_threshold),
                  "missing or inconsistent final residual");
            check(result.iterations == 25, "wrong final iteration");
            check(result.hamiltonian_columns == columns(25), "wrong global column count");
            check(result.hamiltonian_columns_history ==
                      std::vector<size_t>{columns(10), columns(20), columns(25)},
                  "wrong report column history or stale state on repeated solve");
            check(result.energy_history.size() == result.hamiltonian_columns_history.size(),
                  "energy and work histories do not align");
        }
        opt.erase("stopping_dx_threshold");
        opt["residual_threshold"] = 1e6;
        opt["residual_check_interval"] = 1;
        MPICDFCISolver<Hamiltonian<1>, W> early_solver(opt);
        auto wf = early_solver.solve(ham);
        const auto early = early_solver.get_result();
        // Compare against an independent reduction of the distributed rows.
        double local[2]{}, global[2]{};
        wf.loop([&](const auto &entry) {
            const double x = entry.second[0], r = entry.second[1] - early.energy * x;
            local[0] += r * r;
            local[1] += x * x;
        });
        MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
        check(early.state_residuals.size() == 1 &&
              std::abs(early.state_residuals[0] - std::sqrt(global[0] / global[1])) < 1e-12,
              "incorrect global Ritz residual");
        check(early.converged && early.iterations == 1, "expected first-step convergence");
        check(early.hamiltonian_columns == 1 &&
                  early.hamiltonian_columns_history == std::vector<size_t>{1},
              "early stop must report actual selected columns");
    }
    return failures;
}
} // namespace

int main(int argc, char **argv)
{
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (argc != 2 || provided < MPI_THREAD_FUNNELED) {
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    int local_failures = 0;
    try {
        Det::constuct_masks();
        Fcidump fci(argv[1]);
        HamiltonianMolecule<1> ham(fci);
        local_failures = check_owned_candidates();
        local_failures += check_zero_row_threshold<false>() + check_zero_row_threshold<true>()
                       + check_results<false>(ham) + check_results<true>(ham);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    int failures = 0;
    MPI_Allreduce(&local_failures, &failures, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Finalize();
    return failures == 0 ? 0 : 1;
}
