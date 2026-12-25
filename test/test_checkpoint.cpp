#include "test.h"
#include "../include/solver/solver.h"
#include <filesystem>
#include <random>

namespace {
using Det = Determinant<1>;
using Ham = Hamiltonian<1>;
#ifdef CDFCI_SOLVER_SERIAL
template <size_t Slots>
using Table = ContainerRobinhood<Det, std::array<double, Slots>,
                                DeterminantHash<1>, DeterminantEqual<1>>;
#else
template <size_t Slots>
using Table = ContainerCuckoo<Det, std::array<double, Slots>,
                             DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif
template <size_t Slots>
using Wf = WaveFunction<Table<Slots>, 1, Slots == 3>;

struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        std::random_device random;
        do {
            path = std::filesystem::temp_directory_path() /
                ("cdfci-checkpoint-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path));
    }
    ~TemporaryDirectory() { std::filesystem::remove_all(path); }
};

Option options(bool correction) {
    return {{"num_iterations", 100}, {"report_interval", 100},
            {"num_coordinates", 1}, {"z_threshold", 0.0},
            {"stopping_dx_threshold", 0.0},
            {"max_wavefunction_size", 1 << 16}, {"verbose", 0},
            {"energy_correction", {{"external", correction},
                                   {"internal", true}}}};
}

template <typename Expected, typename Actual>
void compare_wavefunctions(const Expected &expected, const Actual &actual) {
    REQUIRE(actual.size() == expected.size());
    CHECK(actual.size_x() == expected.size_x());
    CHECK(actual.size_z() == expected.size_z());
    CHECK(static_cast<double>(actual.get_scale()) ==
          doctest::Approx(static_cast<double>(expected.get_scale())).epsilon(1e-13));
    CHECK(actual.get_variational_energy() ==
          doctest::Approx(expected.get_variational_energy()).epsilon(1e-13));
    expected.loop([&](const auto &entry) {
        // Cuckoo traversal holds the source table lock; read its entry
        // directly instead of looking it up again under that lock.
        CHECK(actual.get_x(entry.first) == entry.second[0]);
        CHECK(actual.get_z(entry.first) == entry.second[1]);
    });
}

template <typename Original, typename Restored>
void check_load_and_converge(Ham &ham, const Original &original,
                             const std::string &checkpoint, bool correction) {
    Restored restored;
    REQUIRE(restored.load_wavefunction(checkpoint) == 0);
    compare_wavefunctions(original, restored);
    auto opt = options(correction);
    opt["num_iterations"] = 10000;
    opt.erase("stopping_dx_threshold");
    opt["load_configuration"] = true;
    opt["load_configuration_location"] = checkpoint;
    // Start with fresh state so the solver exercises its public load entry.
    Restored resumed;
    CDFCISolver<Ham, Restored> solver(opt);
    REQUIRE(solver.solve(ham, resumed) == 0);
    const auto result = solver.get_result();
    CHECK(result.converged);
    CHECK(std::abs(result.energy - (-75.01264711899282)) < 1e-10);
    if (correction) {
        REQUIRE(result.energy_correction.valid);
        CHECK(std::abs(result.energy_correction.external_correction) < 1e-10);
        CHECK(std::abs(result.energy_correction.internal_correction) < 1e-10);
    }
}
} // namespace

TEST_CASE("removed checkpoint option accepts only the old default") {
    using SolverType = CDFCISolver<Ham, Wf<2>>;
    auto opt = options(false);
    opt["recalculate_z_on_load"] = false;
    SolverType solver(opt);
    CHECK_FALSE(solver.opt.contains("recalculate_z_on_load"));
    opt["recalculate_z_on_load"] = true;
    CHECK_THROWS_AS(SolverType{opt}, std::invalid_argument);
}

TEST_CASE("existing wavefunction files interoperate with correction on and off") {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    Det::constuct_masks();
    Option hopt = {{"type", "molecule"}, {"molecule", {
        {"fcidump_path", "regression_tests/energy_correction/convergence/h2o_sto3g/FCIDUMP"},
        {"verbose", 0}}}};
    auto ham = Ham::init(hopt);
    TemporaryDirectory temp;
    const auto plain_file = (temp.path / "plain.bin").string();
    Wf<2> plain;
    auto plain_opt = options(false);
    plain_opt["save_configuration"] = true;
    plain_opt["save_configuration_location"] = plain_file;
    CDFCISolver<Ham, Wf<2>> plain_solver(plain_opt);
    REQUIRE(plain_solver.solve(*ham, plain) == 0);
    check_load_and_converge<Wf<2>, Wf<2>>(*ham, plain, plain_file, false);
    check_load_and_converge<Wf<2>, Wf<3>>(*ham, plain, plain_file, true);

    const auto corrected_file = (temp.path / "corrected.bin").string();
    Wf<3> corrected;
    auto corrected_opt = options(true);
    corrected_opt["save_configuration"] = true;
    corrected_opt["save_configuration_location"] = corrected_file;
    CDFCISolver<Ham, Wf<3>> corrected_solver(corrected_opt);
    REQUIRE(corrected_solver.solve(*ham, corrected) == 0);
    size_t external_rows = 0;
    corrected.loop([&](const auto &entry) {
        if (entry.second[0] == 0 && entry.second[1] != 0) ++external_rows;
    });
    REQUIRE(external_rows > 0);
    // External rows retain c=0 before saving and after loading into either layout.
    check_load_and_converge<Wf<3>, Wf<2>>(*ham, corrected, corrected_file, false);
    check_load_and_converge<Wf<3>, Wf<3>>(*ham, corrected, corrected_file, true);
    CHECK(std::filesystem::file_size(plain_file) ==
          std::filesystem::file_size(corrected_file));
}

TEST_CASE("wavefunction I/O reports incomplete files and save failures") {
    TemporaryDirectory temp;
    const auto file = temp.path / "state.bin";
    Wf<3> wf;
    REQUIRE(wf.dump_wavefunction(file.string()) == 0);
    std::filesystem::resize_file(file, std::filesystem::file_size(file) - 1);
    CHECK(wf.load_wavefunction(file.string()) != 0);
    CHECK(wf.load_wavefunction((temp.path / "missing.bin").string()) != 0);
    CHECK(wf.dump_wavefunction(temp.path.string()) != 0);
}

namespace {
template <size_t Slots>
void check_shifted_checkpoint()
{
    Fcidump fci("regression_tests/energy_correction/convergence/h2o_sto3g/FCIDUMP");
    fci.core_energy += 100;
    HamiltonianMolecule<1> ham(fci);
    TemporaryDirectory temp;
    const auto checkpoint = (temp.path / "positive-energy.bin").string();
    auto opt = options(Slots == 3);
    opt["save_configuration"] = true;
    opt["save_configuration_location"] = checkpoint;
    Wf<Slots> original;
    CDFCISolver<Ham, Wf<Slots>> solver(opt);
    REQUIRE(solver.solve(ham, original) == 0);
    REQUIRE(solver.shifted);

    // The legacy file layout has no Hamiltonian shift field. Its b and c^T b
    // must therefore be written in the physical, unshifted energy origin.
    Wf<2> saved;
    REQUIRE(saved.load_wavefunction(checkpoint) == 0);
    size_t nonzero_b = 0;
    original.loop([&](const auto &entry) {
        const double physical_b = entry.second[1] + ham.get_shift() * entry.second[0];
        CHECK(saved.get_x(entry.first) == entry.second[0]);
        CHECK(saved.get_z(entry.first) == doctest::Approx(physical_b).epsilon(1e-12));
        nonzero_b += physical_b != 0;
    });
    CHECK(saved.size_z() == nonzero_b);
    CHECK(static_cast<double>(saved.get_xz()) == doctest::Approx(
        static_cast<double>(original.get_xz() + ham.get_shift() * original.get_xx())).epsilon(1e-12));
    CHECK(saved.get_variational_energy() == doctest::Approx(solver.get_result().energy).epsilon(1e-12));
    // Saving must leave the running wavefunction in the shifted origin.
    CHECK(original.get_variational_energy() + ham.get_shift() ==
          doctest::Approx(solver.get_result().energy).epsilon(1e-12));

    auto resume = [&](auto &restored, double initial_shift) {
        using Restored = std::decay_t<decltype(restored)>;
        // A new process constructs an unshifted Hamiltonian from the input.
        HamiltonianMolecule<1> fresh_ham(fci);
        fresh_ham.apply_shift(initial_shift);
        auto resume_opt = options(Restored::cache_hii);
        resume_opt["num_iterations"] = 10000;
        resume_opt.erase("stopping_dx_threshold");
        resume_opt["load_configuration"] = true;
        resume_opt["load_configuration_location"] = checkpoint;
        CDFCISolver<Ham, Restored> resumed_solver(resume_opt);
        REQUIRE(resumed_solver.solve(fresh_ham, restored) == 0);
        CHECK(resumed_solver.get_result().converged);
        CHECK(resumed_solver.get_result().energy == doctest::Approx(24.98735288100718).epsilon(1e-11));
    };
    for (double initial_shift : {0.0, 7.0}) {
        Wf<2> plain;
        resume(plain, initial_shift);
        Wf<3> cached;
        resume(cached, initial_shift);
    }
}

template <size_t Slots>
void check_serialized_zero_transitions()
{
    TemporaryDirectory temp;
    const auto checkpoint = (temp.path / "zero-transition.bin").string();
    Det det;
    det.set_orbital(0);
    for (double b : {-3.0, 0.0}) {
        Wf<Slots> original(16);
        original.update_x(det, 1.0);
        original.reinsert_new_z(det, b);
        original.compute_variational_energy();
        REQUIRE(original.dump_wavefunction(checkpoint, 3.0) == 0);
        Wf<2> saved;
        REQUIRE(saved.load_wavefunction(checkpoint) == 0);
        CHECK(saved.get_x(det) == 1.0);
        CHECK(saved.get_z(det) == b + 3.0);
        CHECK(saved.size_z() == static_cast<size_t>(b + 3.0 != 0));
        CHECK(static_cast<double>(saved.get_xz()) == b + 3.0);
        CHECK(original.get_z(det) == b);
        CHECK(original.size_z() == static_cast<size_t>(b != 0));
        CHECK(static_cast<double>(original.get_xz()) == b);
    }
}
} // namespace

TEST_CASE("automatically shifted checkpoints resume with a fresh Hamiltonian") {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    Det::constuct_masks();
    check_shifted_checkpoint<2>();
    check_shifted_checkpoint<3>();
    check_serialized_zero_transitions<2>();
    check_serialized_zero_transitions<3>();
}

TEST_CASE("solver reuse takes its energy origin from the current Hamiltonian") {
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    Det::constuct_masks();
    Fcidump fci("regression_tests/energy_correction/convergence/h2o_sto3g/FCIDUMP");
    fci.core_energy += 100;
    HamiltonianMolecule<1> positive(fci);
    auto opt = options(true);
    CDFCISolver<Ham, Wf<3>> reused(opt);
    Wf<3> positive_wf;
    REQUIRE(reused.solve(positive, positive_wf) == 0);
    REQUIRE(reused.shifted);

    // A second solve with the same Hamiltonian must retain its physical origin,
    // even if a new solver owns the resumed in-memory wavefunction.
    CDFCISolver<Ham, Wf<3>> new_solver(opt);
    REQUIRE(new_solver.solve(positive, positive_wf) == 0);
    CHECK(new_solver.get_result().energy == doctest::Approx(
        positive_wf.get_variational_energy() + positive.get_shift()).epsilon(1e-12));

    // Conversely, the old solver must forget a shift from a different H.
    fci.core_energy -= 100;
    HamiltonianMolecule<1> negative(fci);
    Wf<3> negative_wf;
    REQUIRE(reused.solve(negative, negative_wf) == 0);
    CHECK_FALSE(reused.shifted);
    CHECK(reused.shift_value == 0);
    CHECK(reused.get_result().energy == doctest::Approx(
        negative_wf.get_variational_energy()).epsilon(1e-12));
    CHECK(reused.get_result().energy == doctest::Approx(
        reused.get_result().energy_correction.variational_energy).epsilon(1e-12));
}

TEST_CASE("multistate checkpoint shifts transform all b columns and dot products") {
    Det::constuct_masks();
    TemporaryDirectory temp;
    const auto checkpoint = (temp.path / "multistate.bin").string();
    using Multi = WaveFunction<Table<4>, 2>;
    Multi original(16), saved;
    original.num_working_states = saved.num_working_states = 2;
    Det first, second;
    first.set_orbital(0);
    second.set_orbital(1);
    original.update_x(first, {1.0, 0.0});
    original.update_x(second, {0.0, 1.0});
    original.reinsert_new_z(first, {-3.0, 0.0});
    original.reinsert_new_z(second, {0.0, -6.0});
    REQUIRE(original.dump_wavefunction(checkpoint, 3.0) == 0);
    REQUIRE(saved.load_wavefunction(checkpoint) == 0);
    CHECK((saved.get_z(first) == std::array<double, 2>{0.0, 0.0}));
    CHECK((saved.get_z(second) == std::array<double, 2>{0.0, -3.0}));
    CHECK((saved.get_xz_double() == std::array<double, 4>{0.0, 0.0, 0.0, -3.0}));
    CHECK(saved.size_z() == 1);
    CHECK((original.get_xz_double() == std::array<double, 4>{-3.0, 0.0, 0.0, -6.0}));
    CHECK(original.size_z() == 2);
}

TEST_CASE("legacy double-scale checkpoints remain readable") {
    TemporaryDirectory temp;
    Det::constuct_masks();
    Det det;
    det.set_orbital(0);
    const auto file = (temp.path / "legacy.bin").string();
    {
        // Original develop two-slot record and double-precision footer.
        std::ofstream stream(file, std::ios::binary);
        dump(stream, uint64_t{1});
        dump(stream, det);
        dump(stream, std::array<double, 2>{{0.5, -1.0}});
        dump(stream, size_t{1});
        dump(stream, size_t{1});
        dump(stream, 0.25);
        dump(stream, -0.5);
        dump(stream, 0.75);
        REQUIRE(stream.good());
    }
    WaveFunction<Table<2>> restored;
    REQUIRE(restored.load_wavefunction(file) == 0);
    CHECK(restored.size_x() == 1);
    CHECK(restored.size_z() == 1);
    CHECK(restored.get_x(det) == 0.5);
    CHECK(restored.get_z(det) == -1.0);
    CHECK(static_cast<double>(restored.get_scale()) == 0.75);
    CHECK(restored.get_variational_energy() == -2.0);
    // Every incomplete legacy metadata prefix must fail, rather than silently
    // accepting an incomplete count, inner product, or scale.
    const auto complete_size = std::filesystem::file_size(file);
    for (size_t removed = 1; removed <= 2 * sizeof(size_t) + 3 * sizeof(double); ++removed) {
        std::filesystem::resize_file(file, complete_size - removed);
        CHECK(restored.load_wavefunction(file) != 0);
    }
}
