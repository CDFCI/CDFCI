// Reproducible benchmark for the streaming energy correction. FCIDUMP loading
// is excluded from timings; solver allocation is included. Compute timings
// exclude benchmark report handling (including JSON serialization and flush). Determinants up to
// two 64-bit words are supported so larger orbital spaces are not accidentally
// restricted to <= 32 spatial orbitals.
#include "../include/solver/solver.h"
#include <cstdlib>
#include <fstream>
#include <sstream>

// Keep the existing absolute-error fields compatible with analysis scripts.
// Signed errors use E - E_ref: negative values identify reference undershoot.
void add_energy_errors(Option &row, double reference)
{
    const double raw = row.at("variational_energy").get<double>() - reference;
    const double external = row.at("variational_energy").get<double>() +
                            row.at("external_correction").get<double>() - reference;
    const double corrected = row.at("corrected_energy").get<double>() - reference;
    row["raw_signed_error"] = raw;
    row["external_only_signed_error"] = external;
    row["corrected_signed_error"] = corrected;
    row["raw_error"] = std::abs(raw);
    row["external_only_error"] = std::abs(external);
    row["corrected_error"] = std::abs(corrected);
}

class ScopedCoutRedirect {
    std::streambuf *original_;
public:
    explicit ScopedCoutRedirect(std::streambuf *destination)
        : original_(std::cout.rdbuf(destination)) {}
    void restore() { std::cout.rdbuf(original_); }
    ~ScopedCoutRedirect() { restore(); }
};

// Observe completed solver reports without changing coordinate updates or the
// correction formula. This also works at verbose=0 and for raw reference runs.
template<class H, class W>
class BenchmarkSolver : public CDFCISolver<H, W> {
public:
    using CDFCISolver<H, W>::CDFCISolver;
    std::function<void(size_t, double)> on_report;
    double reporting_seconds = 0;
    std::chrono::steady_clock::time_point solve_started_at;

    void output_line(size_t iteration, typename W::data_type energy,
                     typename W::data_type dx, size_t x_size, size_t z_size,
                     size_t column_size, double /*seconds*/) override
    {
        const auto start = std::chrono::steady_clock::now();
        // Use the same origin as the run summary, including allocation/loading.
        const double seconds =
            std::chrono::duration<double>(start - solve_started_at).count();
        CDFCISolver<H, W>::output_line(iteration, energy, dx, x_size, z_size,
                                     column_size, seconds - reporting_seconds);
        if (on_report) on_report(iteration, seconds);
        reporting_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

struct BenchmarkRun {
    Result result;
    Option summary;
    Option reports;
};

template <int N>
int run_benchmark(int argc, char **argv)
{
    using Det = Determinant<N>;
#ifdef CDFCI_SOLVER_SERIAL
    using Container = ContainerRobinhood<Det, std::array<double, 2>,
                                         DeterminantHash<N>, DeterminantEqual<N>>;
#else
    using Container = ContainerCuckoo<Det, std::array<double, 2>,
                                      DeterminantHashRobinhood<N>, DeterminantEqual<N>>;
#endif
    using Ham = Hamiltonian<N>;

    const size_t iterations = std::stoull(argv[2]);
    const size_t interval = std::stoull(argv[3]);
    if (iterations == 0 || interval == 0) {
        std::cerr << "iterations and interval must both be positive\n";
        return 1;
    }
    const std::string reference_argument = argv[4];
    const std::string mode = argc >= 7 ? argv[6] : "timed";
    const bool trajectory_only = mode == "trajectory-only";
    const bool raw_only = mode == "raw-only";
    const bool ip_only = mode == "ip-only";
    const bool olsen_only = mode == "olsen-only";
    const char *verbose_env = std::getenv("CDFCI_BENCHMARK_VERBOSE");
    const bool live_reports = verbose_env && std::string(verbose_env) == "1";
    if (mode != "timed" && !trajectory_only && !ip_only && !olsen_only && !raw_only) {
        std::cerr << "The optional mode must be timed, trajectory-only, raw-only, ip-only, or olsen-only\n";
        return 1;
    }
    const double z_threshold = argc >= 8 ? std::stod(argv[7]) : 1e-3;
    const size_t max_wavefunction_size = argc >= 9 ? std::stoull(argv[8]) : 524288;
    const size_t num_coordinates = argc >= 10 ? std::stoull(argv[9]) : 1;
    const size_t timing_repeats = argc >= 11 ? std::stoull(argv[10]) : 1;
    const size_t reference_iterations = argc >= 12 ? std::stoull(argv[11]) : 5 * iterations;
    const double reference_z_threshold = argc >= 13 ? std::stod(argv[12]) : z_threshold;
    const double residual_threshold = argc >= 14 ? std::stod(argv[13]) : 0.0;
    if (!std::isfinite(residual_threshold) || residual_threshold < 0) {
        std::cerr << "residual_threshold must be finite and nonnegative\n";
        return 1;
    }
    // Zero requests a fixed iteration count, not a zero residual tolerance.
    const Option stopping = residual_threshold == 0
        ? Option{{"stopping_dx_threshold", 0.0}}
        : Option{{"residual_threshold", residual_threshold}, {"residual_check_interval", 1}};
    if (max_wavefunction_size == 0 || num_coordinates == 0 ||
        (!trajectory_only && timing_repeats == 0)) {
        std::cerr << "max_wavefunction_size, num_coordinates, and timing_repeats "
                     "(in timed mode) must be positive\n";
        return 1;
    }
    const bool automatic_reference = reference_argument == "auto";
    const bool no_reference = reference_argument == "none";
    if (no_reference && !raw_only && !ip_only && !olsen_only)
        throw std::invalid_argument("Reference 'none' requires a single-run mode");
    if ((raw_only || ip_only || olsen_only) && automatic_reference) {
        std::cerr << "ip-only and olsen-only modes require a supplied reference energy\n";
        return 1;
    }
    if (automatic_reference && reference_iterations <= iterations) {
        std::cerr << "automatic reference_iterations must exceed trajectory iterations\n";
        return 1;
    }

    double reference = (automatic_reference || no_reference) ? 0.0 : std::stod(reference_argument);
    if (!std::isfinite(reference)) {
        std::cerr << "reference energy must be finite\n";
        return 1;
    }
    bool reference_available = !automatic_reference && !no_reference;
    // A separate, flushed JSONL journal survives interrupted solves. The
    // schema records computation time separately from report I/O and wall time.
    const std::string journal_path = std::string(argv[5]) + ".jsonl";
    std::ofstream journal(journal_path);
    auto write_event = [&](const Option &event) {
        journal << event.dump() << '\n';
        journal.flush();
        if (!journal)
            throw std::runtime_error("Cannot write benchmark journal: " + journal_path);
    };
    Option metadata = {{"record_type", "metadata"}, {"schema_version", 2},
                       {"benchmark_mode", mode}, {"fcidump", argv[1]},
                       {"reference_energy", reference_available ? Option(reference) : Option(nullptr)}};
    metadata.update(stopping);
    write_event(metadata);

    Option hopt = {{"type", "molecule"},
                   {"molecule", {{"fcidump_path", argv[1]},
                                  {"threshold", 0.0}, {"verbose", 0}}}};
    auto ham = Ham::init(hopt);
    Det::constuct_masks();
    Option opt = {{"num_iterations", iterations}, {"report_interval", interval},
                  {"num_coordinates", num_coordinates}, {"z_threshold", z_threshold},
                  {"max_wavefunction_size", max_wavefunction_size},
                  {"verbose", live_reports ? 1 : 0}};
    opt.update(stopping);

    std::ostringstream muted;
    ScopedCoutRedirect redirect(live_reports ? std::cout.rdbuf() : muted.rdbuf());
    size_t run_id = 0;
    auto run_with_storage = [&](auto cache_tag, bool history, size_t steps,
                                double run_z_threshold, const std::string &phase) {
        constexpr bool enabled = decltype(cache_tag)::value;
        using Wf = WaveFunction<Container, 1, enabled>;
        opt["num_iterations"] = steps;
        opt["report_interval"] = std::min(interval, steps);
        opt["z_threshold"] = run_z_threshold;
        opt["energy_correction"] = {{"external", enabled},
                                    {"internal", !ip_only},
                                    {"store_history", history}};
        if (live_reports)
            std::cout << "[Benchmark] "
                      << (enabled ? (ip_only ? "IP/PT2" : "IP/PT2+Olsen") : "raw CDFCI")
                      << " iterations=" << steps << std::endl;
        const size_t current_run = ++run_id;
        write_event({{"record_type", "run_start"}, {"run_id", current_run},
                     {"phase", phase}, {"options", opt},
                     {"reference_energy", reference_available ? Option(reference) : Option(nullptr)}});
        BenchmarkSolver<Ham, Wf> solver(opt);
        Wf wf;
        Option reports = Option::array();
        solver.on_report = [&](size_t iteration, double seconds) {
            Option row = {{"record_type", "report"}, {"run_id", current_run},
                          {"phase", phase}, {"iteration", iteration},
                          {"wall_seconds", seconds},
                          {"compute_seconds", solver.time_history.back()},
                          {"variational_energy", solver.energy_history.back()},
                          {"nonzero_coefficients", wf.size_x()},
                          {"nonzero_hc_entries", wf.size_z()},
                          {"stored_entries", wf.size()},
                          {"hamiltonian_columns", solver.hamiltonian_columns_history.back()}};
            if (enabled) {
                const auto &pe = solver.last_energy_correction;
                if (pe.iteration != iteration)
                    throw std::runtime_error("Correction and solver report are not aligned");
                row["variational_energy"] = pe.variational_energy;
                row["external_correction"] = pe.external_correction;
                row["internal_correction"] = pe.internal_correction;
                row["corrected_energy"] = pe.corrected_energy;
                row["internal_residual_norm"] = pe.internal_residual_norm;
                row["correction_seconds"] = pe.seconds;
                row["status"] = pe.status;
                row["diagonal_evaluations"] = pe.diagonal_evaluations;
                if (reference_available) add_energy_errors(row, reference);
            } else if (reference_available) {
                const double error = solver.energy_history.back() - reference;
                row["raw_signed_error"] = error;
                row["raw_error"] = std::abs(error);
            }
            write_event(row);
            reports.push_back(std::move(row));
        };
        const auto start = std::chrono::steady_clock::now();
        solver.solve_started_at = start;
        const int status = solver.solve(*ham, wf);
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (status != 0)
            throw std::runtime_error("CDFCI benchmark solve failed with status " +
                                     std::to_string(status));
        auto result = solver.get_result();
        Option summary = {{"wall_seconds", seconds},
                          {"compute_seconds", seconds - solver.reporting_seconds},
                          {"reporting_seconds", solver.reporting_seconds},
                          {"energy", result.energy},
                          {"converged", result.converged},
                          {"iterations", result.iterations},
                          {"nonzero_coefficients", wf.size_x()},
                          {"nonzero_hc_entries", wf.size_z()},
                          {"stored_entries", wf.size()},
                          {"coefficient_bytes_per_entry", sizeof(typename Wf::mapped_type)},
                          {"correction_seconds", result.energy_correction_seconds},
                          {"correction_evaluations", result.energy_correction_evaluations}};
        write_event({{"record_type", "run_end"}, {"run_id", current_run},
                     {"phase", phase}, {"summary", summary}});
        return BenchmarkRun{std::move(result), std::move(summary), std::move(reports)};
    };
    auto run = [&](bool enabled, bool history, size_t steps, double run_z_threshold,
                   const std::string &phase) {
        if (enabled)
            return run_with_storage(std::true_type{}, history, steps, run_z_threshold, phase);
        return run_with_storage(std::false_type{}, history, steps, run_z_threshold, phase);
    };

    Option reference_run = nullptr;
    if (automatic_reference) {
        auto computed = run(false, false, reference_iterations, reference_z_threshold, "reference");
        reference = computed.result.energy;
        reference_available = true;
        write_event({{"record_type", "reference"}, {"reference_energy", reference}});
        reference_run = computed.summary;
        reference_run["requested_iterations"] = reference_iterations;
        reference_run["z_threshold"] = reference_z_threshold;
        if (computed.result.energy_history.size() >= 2) {
            const size_t last = computed.result.energy_history.size() - 1;
            reference_run["previous_report_energy"] = computed.result.energy_history[last - 1];
            reference_run["tail_energy_change"] =
                std::abs(computed.result.energy_history[last] -
                         computed.result.energy_history[last - 1]);
        }
    }

    if (mode == "timed")
        run(false, false, std::min<size_t>(iterations, 200), z_threshold, "warmup");

    if (raw_only) {
        auto trajectory = run(false, false, iterations, z_threshold, "raw");
        redirect.restore();
        const auto &records = trajectory.reports;
        Option output = {{"schema_version", 2}, {"benchmark_mode", mode}, {"fcidump", argv[1]},
                         {"reference_energy", reference_available ? Option(reference) : Option(nullptr)}, {"options", opt},
                         {"trajectory_run", trajectory.summary}, {"trajectory", records}};
        std::ofstream file(argv[5]);
        file << output.dump(2) << '\n';
        if (!file) return 2;
        return 0;
    }

    // Single-mode runs do not repeat the raw or other correction trajectories.
    if (ip_only || olsen_only) {
        auto trajectory = run(true, true, iterations, z_threshold,
                              ip_only ? "ip" : "ip+olsen");
        redirect.restore();
        const auto &records = trajectory.reports;
        Option output = {{"schema_version", 2}, {"benchmark_mode", mode}, {"fcidump", argv[1]},
                         {"spin_orbitals", ham->norb}, {"electrons", ham->nelec},
                         {"ms2", ham->ms2}, {"determinant_words", N},
                         {"reference_energy", reference_available ? Option(reference) : Option(nullptr)}, {"options", opt},
                         {"trajectory_run", trajectory.summary}, {"trajectory", records}};
        std::ofstream file(argv[5]);
        file << output.dump(2) << '\n';
        if (!file) return 2;
        std::cout << (ip_only ? "IP/PT2" : "IP/PT2+Olsen") << ": "
                  << std::fixed << std::setprecision(6)
                  << trajectory.summary["compute_seconds"].template get<double>() << " compute seconds\n";
        std::cout << "Saved " << mode << ": " << argv[5] << '\n';
        return 0;
    }

    // These runs provide both trajectories and the first wall-time pair. This
    // avoids two redundant production-scale solves from the old benchmark.
    auto baseline_trajectory = run(false, false, iterations, z_threshold, "raw");
    auto trajectory = run(true, true, iterations, z_threshold, "ip+olsen");
    if (baseline_trajectory.result.iterations != trajectory.result.iterations ||
        baseline_trajectory.result.energy_history.size() !=
            trajectory.result.energy_history.size())
        throw std::runtime_error("Paired runs stopped at different iterations; "
                                 "use residual_threshold=0 for aligned trajectories");
    const Option trajectory_options = opt;
    Option runs = Option::array();
    if (!trajectory_only) {
        runs.push_back({{"baseline", baseline_trajectory.summary},
                        {"enabled", trajectory.summary}});
        for (size_t repeat = 1; repeat < timing_repeats; ++repeat) {
            BenchmarkRun plain, pe;
            if (repeat % 2 == 0) {
                plain = run(false, false, iterations, z_threshold, "raw");
                pe = run(true, true, iterations, z_threshold, "ip+olsen");
            } else {
                pe = run(true, true, iterations, z_threshold, "ip+olsen");
                plain = run(false, false, iterations, z_threshold, "raw");
            }
            runs.push_back({{"baseline", plain.summary}, {"enabled", pe.summary}});
        }
    }
    redirect.restore();

    Option records = Option::array();
    double previous_compute_seconds = 0.0;
    double cumulative_correction_seconds = 0.0;
    for (size_t i = 0; i < trajectory.reports.size(); ++i) {
        auto row = trajectory.reports.at(i);
        const auto &baseline = baseline_trajectory.reports.at(i);
        if (row.at("iteration") != baseline.at("iteration"))
            throw std::runtime_error("CDFCI benchmark reports are not aligned");
        const double compute_seconds = row.at("compute_seconds");
        const double interval_seconds = compute_seconds - previous_compute_seconds;
        const double correction_seconds = row.at("correction_seconds");
        cumulative_correction_seconds += correction_seconds;
        row["baseline_variational_energy"] = baseline.at("variational_energy");
        row["raw_wall_seconds"] = baseline.at("wall_seconds");
        row["corrected_wall_seconds"] = row.at("wall_seconds");
        row["raw_compute_seconds"] = baseline.at("compute_seconds");
        row["corrected_compute_seconds"] = compute_seconds;
        row["interval_compute_seconds"] = interval_seconds;
        row["interval_correction_fraction"] =
            interval_seconds > 0 ? correction_seconds / interval_seconds : 0.0;
        row["cumulative_correction_fraction"] =
            compute_seconds > 0 ? cumulative_correction_seconds / compute_seconds : 0.0;
        records.push_back(std::move(row));
        previous_compute_seconds = compute_seconds;
    }
    Option output = {{"schema_version", 2}, {"fcidump", argv[1]}, {"spin_orbitals", ham->norb},
                     {"electrons", ham->nelec}, {"ms2", ham->ms2},
                     {"determinant_words", N}, {"reference_energy", reference},
                     {"reference_kind", automatic_reference ? "computed" : "supplied"},
                     {"reference_run", reference_run}, {"options", trajectory_options},
                     {"baseline_trajectory_run", baseline_trajectory.summary},
                     {"trajectory_run", trajectory.summary}, {"timings", runs},
                     {"trajectory", records}};
    std::ofstream file(argv[5]);
    file << output.dump(2) << '\n';
    if (!file)
        return 2;
    std::cout << "Saved benchmark: " << argv[5] << '\n';
    return 0;
}

int main(int argc, char **argv)
{
    if (argc < 6 || argc > 14) {
        std::cerr
            << "Usage: benchmark_energy_correction FCIDUMP iterations interval "
               "reference_energy|auto|none output.json [timed|trajectory-only|ip-only|olsen-only "
               "[z_threshold [max_wavefunction_size [num_coordinates "
               "[timing_repeats [reference_iterations [reference_z_threshold "
               "[residual_threshold]]]]]]]]]\n"
               "residual_threshold: positive values in Ha are checked every iteration; "
               "0 (default) runs the requested number of iterations.\n";
        return 1;
    }
    try {
        Option hopt = {{"type", "molecule"},
                       {"molecule", {{"fcidump_path", argv[1]}, {"verbose", 0}}}};
        const int spin_orbitals = Hamiltonian<1>::read_norb(hopt);
        const int determinant_words = 1 + (spin_orbitals - 1) / Determinant<1>::det_size;
        switch (determinant_words) {
        case 1: return run_benchmark<1>(argc, argv);
        case 2: return run_benchmark<2>(argc, argv);
        default:
            std::cerr << "Benchmark supports at most 128 spin orbitals; input has "
                      << spin_orbitals << '\n';
            return 1;
        }
    } catch (const std::exception &error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
