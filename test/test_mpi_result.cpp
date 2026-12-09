#include "../include/mpi_solver.h"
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
            check(result.iterations == 25, "wrong final iteration");
            check(result.hamiltonian_columns == columns(25), "wrong global column count");
            check(result.hamiltonian_columns_history ==
                      std::vector<size_t>{columns(10), columns(20), columns(25)},
                  "wrong report column history or stale state on repeated solve");
            check(result.energy_history.size() == result.hamiltonian_columns_history.size(),
                  "energy and work histories do not align");
        }
        solver.stopping_dx_threshold = 1e6;
        solver.solve(ham);
        const auto early = solver.get_result();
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
        local_failures = check_results<false>(ham) + check_results<true>(ham);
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
