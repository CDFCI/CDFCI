#include "test.h"
#include "../include/solver/solver.h"

namespace {
using Det = Determinant<1>;
using Ham = Hamiltonian<1>;
#ifdef CDFCI_SOLVER_SERIAL
using Table = ContainerRobinhood<Det, std::array<double, 2>,
                                DeterminantHash<1>, DeterminantEqual<1>>;
#else
using Table = ContainerCuckoo<Det, std::array<double, 2>,
                            DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif

} // namespace

TEST_CASE("cached line search keeps the plain trajectory after automatic energy shifting")
{
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    for (bool seeded : {false, true}) {
        Det::constuct_masks();
        Fcidump fci("regression_tests/energy_correction/convergence/h2o_sto3g/FCIDUMP");
        fci.core_energy += 100;
        HamiltonianMolecule<1> plain_ham(fci), cached_ham(fci);
        using Plain = WaveFunction<Table>;
        using Cached = WaveFunction<Table, 1, true>;
        Option opt = {{"num_iterations", 20}, {"report_interval", 1},
                      {"num_coordinates", 1}, {"z_threshold", 0.0},
                      {"stopping_dx_threshold", 0.0},
                      {"max_wavefunction_size", 1 << 12}, {"verbose", 0}};
        Plain plain(1 << 12);
        Cached cached(1 << 12);
        if (seeded) {
            auto hf = plain_ham.get_hartree_fock();
            Plain::wff_type coefficients, scratch;
            coefficients.push_back(hf, {1.0, 0.0});
            plain.update_coordinate(coefficients, static_cast<Ham &>(plain_ham), scratch);
            plain.compute_variational_energy();
            Cached::wff_type cached_coefficients, cached_scratch;
            cached_coefficients.push_back(hf, {1.0, 0.0, std::numeric_limits<double>::quiet_NaN()});
            cached.update_coordinate(cached_coefficients, static_cast<Ham &>(cached_ham), cached_scratch);
            cached.compute_variational_energy();
        }
        CDFCISolver<Ham, Plain> plain_solver(opt);
        REQUIRE(plain_solver.solve(plain_ham, plain) == 0);
        opt["energy_correction"] = {{"external", true}, {"internal", false}};
        CDFCISolver<Ham, Cached> cached_solver(opt);
        REQUIRE(cached_solver.solve(cached_ham, cached) == 0);
        REQUIRE(plain_solver.shifted);
        REQUIRE(cached_solver.shifted);
        const auto baseline = plain_solver.get_result(), actual = cached_solver.get_result();
        REQUIRE(actual.energy_history.size() == baseline.energy_history.size());
        for (size_t i = 0; i < baseline.energy_history.size(); ++i)
            CHECK(actual.energy_history[i] == doctest::Approx(baseline.energy_history[i]).epsilon(1e-11));
        std::vector<std::pair<Det, Cached::mapped_type>> entries;
        cached.loop([&](const auto &entry) { entries.push_back({entry.first, entry.second}); });
        QUAD_PRECISION exact_product = 0;
        for (auto &entry : entries) {
            if (entry.second[0] == 0) continue;
            double hc = 0;
            for (const auto &connection : cached_ham.get_column(entry.first))
                hc += connection.second * cached.get_x(connection.first);
            CHECK(entry.second[1] == doctest::Approx(hc).epsilon(1e-11));
            exact_product += static_cast<QUAD_PRECISION>(entry.second[0]) * hc;
        }
        CHECK(static_cast<double>(cached.get_xz()) == doctest::Approx(static_cast<double>(exact_product)).epsilon(1e-11));
    }
}
