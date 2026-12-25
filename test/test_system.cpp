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

#include "test.h"
#include "../include/driver.h"
#include <cstdlib>
#include <filesystem>

TEST_CASE("storage_capacity")
{
    Option opt = {{"hamiltonian", {{"molecule", {
        {"fcidump_path", "../data/h2o_sto3g_psi4.FCIDUMP"}}}}}, {"verbose", 0}};
    CDFCIProgramDriver ordinary(opt);
    CHECK(ordinary.bytes_per_entry == 24);
    CHECK(ordinary.max_wavefunction_size == 13254000);
    CHECK(with_cdfci_program<1>(ordinary.opt, [](const auto &program) {
        return sizeof(typename std::decay_t<decltype(program)>::mapped_type);
    }) == 16);

    opt["solver"]["cdfci"]["energy_correction"]["external"] = true;
    CDFCIProgramDriver corrected(opt);
    CHECK(corrected.bytes_per_entry == 32);
    CHECK(corrected.max_wavefunction_size == 6627000);
    CHECK(with_cdfci_program<1>(corrected.opt, [](const auto &program) {
        return sizeof(typename std::decay_t<decltype(program)>::mapped_type);
    }) == 24);

    for (const int requested : {1, 2, 3, 4, 5, 8, 9, 16, 17, 20, 24, 32}) {
        XCDFCIProgramDriver excited;
        opt["solver"]["type"] = "xcdfci";
        opt["num_states"] = requested;
        excited.read_input(opt);
        CHECK(excited.max_wavefunction_size == CDFCIProgramDriver(opt).max_wavefunction_size);
        excited.size_t_per_det = 2;
        excited.get_bytes_per_entry();
        const int allocated = requested <= 2 ? 2 : requested <= 4 ? 4 : requested <= 8 ? 8 : requested <= 16 ? 16 : 32;
        const int expected = 2 * sizeof(size_t) + 2 * allocated * sizeof(NumericalType);
        CHECK(excited.bytes_per_entry == expected);
        CDFCIProgramDriver base(opt);
        CHECK(base.bytes_per_entry == expected - sizeof(size_t));
    }
    for (const auto &invalid : Option::array({-1, 0, 33, 2.5}))
    {
        opt["num_states"] = invalid;
        CHECK_THROWS_AS(XCDFCIProgramDriver().read_input(opt), std::invalid_argument);
    }
}

bool test_system(std::string sys_name, std::string path)
{
    // Read input
    std::string input_file = path + "/" + sys_name + "/input.json";
    CDFCIProgramDriver cdfci_driver(input_file);
    // Run CDFCI
    Result result = cdfci_driver.run();
    double energy = result.energy;
    // Read reference
    std::ifstream f(path + "/" + sys_name + "/" + "result.txt");
    double ref_energy, ref_error;
    f >> ref_energy >> ref_error;
    // Compare
    bool passed = (fabs(ref_energy - energy) < ref_error);

    return passed;
}

#define CDFCI_REGRESSION_TEST(name, system)                \
    TEST_CASE(name)                                        \
    {                                                      \
        CHECK(test_system(system, "../regression_tests")); \
    }

CDFCI_REGRESSION_TEST("c2_ccpvdz_psi4", "c2/ccpvdz_psi4")
CDFCI_REGRESSION_TEST("cr2_ahlrichs_psi4", "cr2/ahlrichs_psi4")
CDFCI_REGRESSION_TEST("h2o_ccpvdz_psi4", "h2o/ccpvdz_psi4")
CDFCI_REGRESSION_TEST("h2o_ccpvdz_pyscf", "h2o/ccpvdz_pyscf")
CDFCI_REGRESSION_TEST("h2o_sto3g_psi4", "h2o/sto3g_psi4")
CDFCI_REGRESSION_TEST("hubbard", "hubbard")
CDFCI_REGRESSION_TEST("n2_ccpvdz_psi4", "n2/ccpvdz_psi4")
CDFCI_REGRESSION_TEST("n2_ccpvdz_psi4_eps1e-2", "n2/ccpvdz_psi4_eps1e-2")
CDFCI_REGRESSION_TEST("n2_ccpvdz_psi4_triplet", "n2/ccpvdz_psi4_triplet")

#undef CDFCI_REGRESSION_TEST

// Fixed report snapshots catch changes to each correction term, even when
// Result.energy and the final corrected sum happen to remain unchanged.
void test_correction_regression(const std::string &name)
{
#ifdef _OPENMP
    // Also keep direct doctest/Makefile invocations deterministic, and restore
    // the caller's team size before running any other molecular test.
    struct SingleThreadTrajectory {
        int previous = omp_get_max_threads();
        SingleThreadTrajectory() { omp_set_num_threads(1); }
        ~SingleThreadTrajectory() { omp_set_num_threads(previous); }
    } single_thread;
#endif
    const auto path = "../regression_tests/energy_correction/" + name + "/";
    std::ifstream input(path + "input.json"), reference(path + "reference.json");
    REQUIRE(input.is_open());
    REQUIRE(reference.is_open());
    Option options, expected;
    input >> options;
    reference >> expected;
    const auto result = CDFCIProgramDriver(options).run();
    const auto &reports = expected.at("reports");
    const double tolerance = expected.at("absolute_tolerance");
    REQUIRE(result.energy_correction_history.size() == reports.size());
    REQUIRE(result.energy_history.size() == reports.size());
    CHECK(result.energy_correction_evaluations == reports.size());
    CHECK(result.iterations == options["solver"]["cdfci"]["num_iterations"].get<size_t>());
    CHECK_FALSE(result.converged);

    auto check_snapshot = [&](const EnergyCorrectionResult &actual, const Option &ref) {
        CHECK(actual.iteration == ref.at("iteration").get<size_t>());
        CHECK(actual.valid);
        CHECK(actual.internal_valid);
        CHECK(actual.external_valid);
        CHECK(actual.status == "unchecked");
        CHECK(actual.compressed_z ==
              (options["solver"]["cdfci"]["z_threshold"].get<double>() > 0));
        CHECK(std::isnan(actual.stored_residual_norm));
        const auto check_number = [&](const char *field, double value) {
            INFO("field: " << std::string(field) << ", iteration: " << actual.iteration);
            if (ref.at(field).is_null()) CHECK(std::isnan(value));
            else CHECK(std::abs(value - ref.at(field).get<double>()) < tolerance);
        };
        check_number("variational_energy", actual.variational_energy);
        check_number("external_correction", actual.external_correction);
        check_number("internal_correction", actual.internal_correction);
        check_number("corrected_energy", actual.corrected_energy);
        check_number("internal_residual_norm", actual.internal_residual_norm);
    };
    for (size_t i = 0; i < reports.size(); ++i) {
        check_snapshot(result.energy_correction_history[i], reports[i]);
        CHECK(std::abs(result.energy_history[i] -
                       reports[i].at("variational_energy").get<double>()) < tolerance);
    }
    // The off-interval final report must reach both history and Result.
    check_snapshot(result.energy_correction, reports.back());
    CHECK(std::abs(result.energy - reports.back().at("variational_energy").get<double>()) < tolerance);

    options["solver"]["cdfci"]["energy_correction"]["external"] = false;
    const auto baseline = CDFCIProgramDriver(options).run();
    REQUIRE(baseline.energy_history.size() == result.energy_history.size());
    for (size_t i = 0; i < result.energy_history.size(); ++i)
        CHECK(std::abs(baseline.energy_history[i] - result.energy_history[i]) < tolerance);
    CHECK(baseline.energy_correction_history.empty());
    CHECK(baseline.energy_correction_evaluations == 0);
    CHECK_FALSE(baseline.energy_correction.valid);
}

TEST_CASE("correction_pt2_scalar") { test_correction_regression("pt2_scalar"); }
TEST_CASE("correction_olsen_scalar") { test_correction_regression("olsen_scalar"); }
TEST_CASE("correction_olsen_block_compressed") { test_correction_regression("olsen_block_compressed"); }

void test_convergence_regression(const std::string &name)
{
#ifdef _OPENMP
    struct SingleThreadTrajectory {
        int previous = omp_get_max_threads();
        SingleThreadTrajectory() { omp_set_num_threads(1); }
        ~SingleThreadTrajectory() { omp_set_num_threads(previous); }
    } single_thread;
#endif
    const auto path = "../regression_tests/energy_correction/convergence/" + name + "/";
    std::ifstream input(path + "input.json"), reference(path + "reference.json"),
                  system(path + "system.json");
    REQUIRE(input.is_open());
    REQUIRE(reference.is_open());
    REQUIRE(system.is_open());
    Option options, expected, molecule;
    input >> options;
    reference >> expected;
    system >> molecule;
    const double fci = molecule.at("fci_energy");
    const double trajectory_tolerance = expected.at("trajectory_tolerance");
    const double final_tolerance = expected.at("final_energy_tolerance");
    std::array<Result, 3> results;
    for (size_t mode = 0; mode < results.size(); ++mode) {
        INFO("system: " << name << ", mode: " << mode);
        options["solver"]["cdfci"]["energy_correction"] = {
            {"external", mode != 0}, {"internal", mode == 2}, {"store_history", true}};
        auto &result = results[mode];
        result = CDFCIProgramDriver(options).run();
        CHECK(result.converged);
        CHECK(result.iterations < options["solver"]["cdfci"]["num_iterations"].get<size_t>());
        REQUIRE(result.energy_history.size() == result.iterations);
        CHECK(std::abs(result.energy - fci) < final_tolerance);

        if (mode != 0) {
            REQUIRE(result.energy_correction_history.size() == result.iterations);
            CHECK(result.energy_correction_evaluations == result.iterations);
            for (size_t i = 0; i < result.iterations; ++i) {
                const auto &row = result.energy_correction_history[i];
                CHECK(row.iteration == i + 1);
                CHECK(row.valid);
                CHECK(row.internal_valid);
                CHECK(row.external_valid);
                CHECK(row.status == "unchecked");
                CHECK_FALSE(row.compressed_z);
                CHECK(std::isnan(row.stored_residual_norm));
                CHECK(std::isfinite(row.corrected_energy));
                CHECK(std::abs(row.variational_energy - result.energy_history[i]) < trajectory_tolerance);
                if (mode == 1) {
                    CHECK(row.internal_correction == 0);
                    CHECK(std::isnan(row.internal_residual_norm));
                } else {
                    CHECK(std::isfinite(row.internal_residual_norm));
                }
            }
            const auto &last = result.energy_correction;
            CHECK(last.iteration == result.iterations);
            CHECK(std::abs(last.corrected_energy - fci) < final_tolerance);
            CHECK(std::abs(last.external_correction) < final_tolerance);
            CHECK(std::abs(last.internal_correction) < final_tolerance);
            if (mode == 2)
                CHECK(last.internal_residual_norm < expected.at("final_residual_tolerance").get<double>());
        } else {
            CHECK(result.energy_correction_history.empty());
            CHECK(result.energy_correction_evaluations == 0);
        }

        // Early/middle golden points detect correction regressions that a
        // fully converged energy (where both terms vanish) cannot detect.
        for (const auto &row : expected.at("reports")) {
            const size_t iteration = row.at("iteration");
            INFO("checkpoint iteration: " << iteration);
            REQUIRE(iteration > 0);
            REQUIRE(iteration <= result.iterations);
            CHECK(std::abs(result.energy_history[iteration - 1] -
                           row.at("variational_energy").get<double>()) < trajectory_tolerance);
            if (mode == 0) continue;
            const auto &actual = result.energy_correction_history[iteration - 1];
            CHECK(std::abs(actual.external_correction -
                           row.at("external_correction").get<double>()) < trajectory_tolerance);
            const double internal = mode == 2 ? row.at("internal_correction").get<double>() : 0;
            CHECK(std::abs(actual.internal_correction - internal) < trajectory_tolerance);
            CHECK(std::abs(actual.corrected_energy -
                           (row.at("variational_energy").get<double>() +
                            row.at("external_correction").get<double>() + internal)) < trajectory_tolerance);
            if (mode == 2)
                CHECK(std::abs(actual.internal_residual_norm -
                               row.at("internal_residual_norm").get<double>()) < trajectory_tolerance);
        }
    }
    for (size_t mode = 1; mode < results.size(); ++mode)
        for (size_t i = 0; i < std::min(results[0].iterations, results[mode].iterations); ++i)
            CHECK(std::abs(results[mode].energy_history[i] - results[0].energy_history[i]) < trajectory_tolerance);
    for (size_t i = 0; i < std::min(results[1].iterations, results[2].iterations); ++i)
        CHECK(std::abs(results[1].energy_correction_history[i].external_correction -
                       results[2].energy_correction_history[i].external_correction) < trajectory_tolerance);

    // Opt-in export of the just-tested run, for the plotting script. Normal
    // CTest runs create no files, and expected references are never rewritten.
    if (const char *destination = std::getenv("CDFCI_CONVERGENCE_OUTPUT_DIR")) {
        const auto directory = std::filesystem::path(destination);
        std::filesystem::create_directories(directory);
        std::ofstream csv(directory / (name + ".csv"));
        REQUIRE(csv.is_open());
        csv << "iteration,E_var,E_var_PT2,E_var_PT2_Olsen,delta_PT2,delta_Olsen,internal_residual_norm\n";
        csv << std::setprecision(17);
        for (const auto &row : results[2].energy_correction_history)
            csv << row.iteration << ',' << row.variational_energy << ','
                << row.variational_energy + row.external_correction << ','
                << row.corrected_energy << ',' << row.external_correction << ','
                << row.internal_correction << ',' << row.internal_residual_norm << '\n';
        csv.close();
        REQUIRE(csv.good());
        Option summary = {{"system", name}, {"fci_energy", fci}, {"runs", Option::array()}};
        for (size_t mode = 0; mode < results.size(); ++mode) {
            const auto &result = results[mode];
            summary["runs"].push_back({{"mode", mode == 0 ? "raw" : mode == 1 ? "pt2" : "pt2_olsen"},
                {"iterations", result.iterations}, {"converged", result.converged},
                {"variational_energy", result.energy},
                {"corrected_energy", mode == 0 ? result.energy : result.energy_correction.corrected_energy}});
        }
        std::ofstream output(directory / (name + ".json"));
        REQUIRE(output.is_open());
        output << summary.dump(2) << '\n';
        output.close();
        REQUIRE(output.good());
    }
}

TEST_CASE("correction_h2o_sto3g_convergence") { test_convergence_regression("h2o_sto3g"); }
TEST_CASE("correction_lih_sto3g_convergence") { test_convergence_regression("lih_sto3g"); }
