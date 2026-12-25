#include "test.h"
#include "../include/solver/solver.h"
#include <Eigen/Dense>
#include <atomic>
#include <filesystem>
#include <random>

namespace {
struct TemporaryDirectory {
    std::filesystem::path path;
    TemporaryDirectory() {
        std::random_device random;
        do {
            path = std::filesystem::temp_directory_path() /
                ("cdfci-correction-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(path));
    }
    ~TemporaryDirectory() { std::filesystem::remove_all(path); }
};

struct SparseIterate {
    static constexpr int STATE_CAPACITY = 1;
    static constexpr bool cache_hii = true;
    using key_type = int;
    using key_equal = std::equal_to<int>;
    std::vector<std::pair<int, std::array<double, 3>>> entries;
    QUAD_PRECISION norm = 0, product = 0;
    SparseIterate(const Eigen::MatrixXd &h, const Eigen::VectorXd &x) {
        Eigen::VectorXd z = h * x;
        for (int i = 0; i < x.size(); ++i) {
            if (x(i) != 0 || z(i) != 0) entries.push_back({i, {x(i), z(i), h(i, i)}});
            norm += static_cast<QUAD_PRECISION>(x(i)) * x(i);
            product += static_cast<QUAD_PRECISION>(x(i)) * z(i);
        }
    }
    std::array<double, 3> local_get_value_or_zero(int key) const {
        for (const auto &entry : entries) if (entry.first == key) return entry.second;
        return {0, 0, std::numeric_limits<double>::quiet_NaN()};
    }
    QUAD_PRECISION get_xx() const { return norm; }
    QUAD_PRECISION get_xz() const { return product; }
    template <typename F> void loop(F &&f) const { for (const auto &entry : entries) f(entry); }
    template <typename F> auto sum(F &&f) const {
        using Sum = std::decay_t<decltype(f(entries.front()))>;
        Sum result{};
        for (const auto &entry : entries) vecmath::add_assign(result, f(entry));
        return result;
    }
};

double direct_correction(const Eigen::MatrixXd &h, const Eigen::VectorXd &x) {
    Eigen::VectorXd v = x.normalized();
    double e = v.dot(h * v);
    Eigen::VectorXd r = e * v - h * v;
    Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(x.size() + 1, x.size() + 1);
    kkt.topLeftCorner(x.size(), x.size()).diagonal() = h.diagonal().array() - e;
    kkt.topRightCorner(x.size(), 1) = v;
    kkt.bottomLeftCorner(1, x.size()) = v.transpose();
    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(x.size() + 1);
    rhs.head(x.size()) = r;
    Eigen::VectorXd solution = kkt.fullPivLu().solve(rhs);
    CHECK((kkt * solution - rhs).norm() < 1e-12);
    Eigen::VectorXd t = solution.head(x.size());
    CHECK(std::abs(v.dot(t)) < 1e-12);
    return -r.dot(t);
}

#ifdef CDFCI_SOLVER_SERIAL
using CachedTable = ContainerRobinhood<int, std::array<double, 2>>;
#else
using CachedTable = ContainerCuckoo<int, std::array<double, 2>>;
#endif
struct CachedTestWf : WaveFunction<CachedTable, 1, true> {
    void insert(int key, const mapped_type &value) {
        upsert(this->data_, key, [](auto &) { return false; }, value);
    }
    struct Diagonal {
        double get_diagonal(int &i) const { return -1.0 + 0.0001 * i; }
    };
    void initialize(size_t rows, size_t rank = 0, size_t ranks = 1) {
        this->reserve_capacity(16384);
        QUAD_PRECISION norm = 0, product = 0;
        for (size_t i = 0; i < rows; ++i) {
            const double c = i < 6000 ? 1.0 / (1 + i % 7) : 0.0;
            const double b = -3.0 * c + 0.01 * std::sin(static_cast<double>(i));
            mapped_type value{{c, b, -1.0 + 0.0001 * i}};
            if (i % ranks == rank)
                upsert(this->data_, static_cast<int>(i), [](auto &) { return false; }, value);
            norm += static_cast<QUAD_PRECISION>(c) * c;
            product += static_cast<QUAD_PRECISION>(c) * b;
        }
        this->set_xx(norm);
        this->set_xz(product);
    }
    void change_first_b(double delta) {
        update_fn(this->data_, 0, [&](auto &value) {
            this->update_xz(value[0] * delta);
            value[1] += delta;
            return false;
        });
    }
};
}

TEST_CASE("optional Hii cache keeps ordinary coefficients and uses the current PT2 energy") {
    static_assert(sizeof(WaveFunction<CachedTable>::mapped_type) == 2 * sizeof(double));
    static_assert(sizeof(CachedTestWf::mapped_type) == 3 * sizeof(double));
    CachedTestWf wf;
    wf.initialize(8192);
    double previous_external = 0;
    for (double delta : {0.0, 0.5}) {
        wf.change_first_b(delta);
        const auto norm = wf.get_xx(), product = wf.get_xz();
        const auto serial_baseline = compute_energy_correction(wf, 0);
        REQUIRE(serial_baseline.valid);
        std::vector<std::pair<int, std::array<double, 3>>> snapshot;
        wf.loop([&](const auto &entry) { snapshot.push_back({entry.first, entry.second}); });
        for (int threads : {1, 4}) {
#if defined(_OPENMP) && !defined(CDFCI_SOLVER_SERIAL)
            omp_set_num_threads(threads);
#endif
            for (bool olsen : {false, true}) {
                const auto actual = compute_energy_correction(wf, 0, olsen);
                REQUIRE(actual.valid);
                CHECK(actual.external_correction == doctest::Approx(serial_baseline.external_correction).epsilon(1e-11));
                CHECK(actual.internal_correction == doctest::Approx(olsen ? serial_baseline.internal_correction : 0.0).epsilon(1e-11));
                if (olsen)
                    CHECK(actual.internal_residual_norm == doctest::Approx(serial_baseline.internal_residual_norm).epsilon(1e-11));
                else CHECK(std::isnan(actual.internal_residual_norm));
                CHECK(wf.get_xx() == norm);
                CHECK(wf.get_xz() == product);
            }
        }
        for (const auto &entry : snapshot) {
            const auto value = wf.local_get_value_or_zero(entry.first);
            CHECK(value == entry.second);
            if (entry.first >= 6000) CHECK(value[0] == 0.0);
        }
        if (delta != 0) CHECK(serial_baseline.external_correction != previous_external);
        previous_external = serial_baseline.external_correction;
    }
}

TEST_CASE("fixed HF correction sums reduce over disjoint rank partitions") {
    CachedTestWf full;
    full.initialize(8192);
    const auto expected = compute_energy_correction(full, 1);
    const auto hf = full.local_get_value_or_zero(1);
    const double norm = static_cast<double>(full.get_xx());
    const double energy = static_cast<double>(full.get_xz()) / norm;
    for (int ranks : {2, 4, 7}) {
        for (bool olsen : {false, true}) {
            std::array<double, 5> global{};
            for (int rank = 0; rank < ranks; ++rank) {
                CachedTestWf local;
                local.initialize(8192, rank, ranks);
                const auto sums = energy_correction_sums(local, energy, 1, hf[0], hf[1], olsen);
                vecmath::add_assign(global, sums);
            }
            const auto actual = finish_energy_correction(norm, energy, hf[0], hf[2], global, olsen);
            REQUIRE(actual.valid);
            CHECK(actual.external_correction == doctest::Approx(expected.external_correction).epsilon(1e-11));
            CHECK(actual.internal_correction == doctest::Approx(olsen ? expected.internal_correction : 0).epsilon(1e-11));
        }
    }
    CachedTestWf empty;
    empty.initialize(0);
    CHECK((energy_correction_sums(empty, energy, 1, hf[0], hf[1], true) == std::array<double, 5>{}));
}

TEST_CASE("line search reuses cached diagonals and falls back when missing") {
    struct CountingDiagonal {
        mutable size_t calls = 0;
        double get_diagonal(int &i) const {
            ++calls;
            return CachedTestWf::Diagonal{}.get_diagonal(i);
        }
    };
    CachedTestWf wf;
    wf.initialize(8192);
    CachedTestWf::wff_type picked;
    auto value = wf.local_get_value_or_zero(0);
    picked.push_back(0, value);
    auto uncached = picked;
    uncached.begin()->second[2] = std::numeric_limits<double>::quiet_NaN();
    CoordinateUpdateLS<CountingDiagonal, CachedTestWf> update;
    CountingDiagonal ham;
    update(ham, wf, picked);
    CHECK(ham.calls == 0);
    update(ham, wf, uncached);
    CHECK(ham.calls == 0); // The main table still has the cached diagonal.
    auto missing = wf.local_get_value_or_zero(9000);
    picked.clear();
    picked.push_back(9000, missing);
    update(ham, wf, picked);
    CHECK(ham.calls == 1);
    update(ham, wf, picked);
    CHECK(ham.calls == 1); // The fallback was saved in the candidate record.
    picked.clear();
    picked.push_back(0, value);
    update(ham, wf, picked);
    CHECK(picked.begin()->second[0] == doctest::Approx(uncached.begin()->second[0]).epsilon(1e-13));
}

TEST_CASE("singular corrections remain unregularized and are reported invalid") {
    std::array<double, 5> sums{};
    CHECK(finish_energy_correction(0, 0, 1, 0, sums, false).status == "invalid_norm");
    sums[4] = -std::numeric_limits<double>::infinity();
    auto external = finish_energy_correction(1, -1, 1, 0, sums, false);
    CHECK_FALSE(external.valid);
    CHECK_FALSE(external.external_valid);
    CHECK(external.status == "non_finite");
    CHECK(std::isinf(external.external_correction));
    sums = {1, 1, 1, 0, 0};
    auto singular = finish_energy_correction(1, 0, 1, -1, sums, true);
    CHECK_FALSE(singular.valid);
    CHECK(singular.external_valid);
    CHECK_FALSE(singular.internal_valid);
    CHECK(singular.status == "non_finite");
    CHECK(std::isinf(singular.internal_correction));
    auto nearby = finish_energy_correction(1, 0, 1, -1 + 1e-9, sums, true);
    CHECK(nearby.valid);
    CHECK(nearby.status == "unchecked");
    CHECK(std::abs(nearby.internal_correction) > 1e8);
    auto no_hf = finish_energy_correction(1, 0, 0, 1, sums, true);
    CHECK_FALSE(no_hf.valid);
    CHECK(no_hf.external_valid);
    CHECK(no_hf.status == "zero_hf_coefficient");
    Eigen::Matrix2d h;
    h << 0, 1, 1, 0;
    Eigen::Vector2d x;
    x << 1, 0;
    auto reference = compute_energy_correction(SparseIterate(h, x), 0, false);
    CHECK_FALSE(reference.valid);
    CHECK(reference.status == "non_finite");
}

TEST_CASE("zero updates and cancellation retain exact counts and capacity checks") {
    struct Diagonal {
        double get_connected_diagonal(const int &, int &, double) const { return 1; }
    } ham;
    CachedTestWf wf;
    wf.reserve_capacity(64);
    int det = 0;
    const auto missing = wf.local_get_value_or_zero(det);
    CHECK(missing[0] == 0);
    CHECK(missing[1] == 0);
    CHECK(std::isnan(missing[2]));
    wf.update_x(det, 0);
    CHECK(wf.size_x() == 0);
    wf.update_x(det, 1);
    CHECK(wf.size_x() == 1);
    wf.update_x(det, -1);
    CHECK(wf.size_x() == 0);
    CachedTestWf::wff_type fragment;
    std::vector<std::pair<int, double>> column{{det, 1}};
    for (double threshold : {0.0, 2.0}) {
        for (double dx : {1.0, -1.0}) {
            fragment.clear();
            wf.update_z(column, dx, dx, ham, det, 1, fragment, threshold);
            const int expected_delta = threshold < 1.0 ? (dx > 0 ? 1 : -1) : 0;
            CHECK(fragment.z_count_delta() == expected_delta);
            wf.apply_z_count_delta(fragment.z_count_delta());
            CHECK(wf.size_z() == (threshold < 1.0 && dx > 0 ? 1 : 0));
            CHECK(fragment.size() == (threshold < 1.0 ? 1 : 0));
        }
    }
    wf.reinsert_new_z(det, 1);
    CHECK(wf.size_z() == 1);
    wf.reinsert_new_z(det, 0);
    CHECK(wf.size_z() == 0);
    // Zero-valued retained rows still occupy storage and count toward capacity.
    CachedTestWf full;
    full.reserve_capacity(8, 0.5);
    for (int key = 0; key < 5; ++key) full.update_x(key, 0);
    CHECK(full.size_x() == 0);
    CHECK(full.size_z() == 0);
    CHECK_THROWS_AS(full.check_overflow(), std::overflow_error);
}

TEST_CASE("stored zero rows require the same threshold as missing rows") {
    struct Diagonal {
        double get_connected_diagonal(const int &, int &, double) const { return 1; }
    } ham;
    const auto run = [&](auto cached) {
        using W = WaveFunction<CachedTable, 1, decltype(cached)::value>;
        struct Case { double x_new, dx, scale, threshold; bool admitted; };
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
            int zero = 0, external = 1, internal = 2, missing = 3;
            wf.update_x(zero, 0);
            wf.local_add_z(external, 1);
            wf.update_x(internal, 1);
            wf.set_scale(test.scale);
            typename W::wff_type fragment;
            std::vector<std::pair<int, double>> column{
                {zero, 1}, {external, 1}, {internal, 1}, {missing, 1}};
            const auto exact_z = wf.update_z(column, test.dx, test.x_new, ham, internal, 1,
                                             fragment, test.threshold);
            wf.apply_z_count_delta(fragment.z_count_delta());
            wf.update_xz(fragment.get_xz());
            CHECK(wf.local_get_value_or_zero(zero)[1] == (test.admitted ? test.dx : 0));
            CHECK(wf.local_get_value_or_zero(missing)[1] == (test.admitted ? test.dx : 0));
            CHECK(wf.local_get_value_or_zero(external)[1] == 1 + test.dx);
            CHECK(wf.local_get_value_or_zero(internal)[1] == test.dx);
            CHECK(wf.size() == (test.admitted ? 4 : 3));
            CHECK(wf.size_x() == 1);
            CHECK(wf.size_z() == (1 + test.dx != 0) + (test.dx != 0 ? (test.admitted ? 3 : 1) : 0));
            CHECK(fragment.size() == (test.admitted ? 4 : 2));
            CHECK(wf.get_xz() == test.dx);
            CHECK(exact_z == 1);
        }
    };
    run(std::false_type{});
    run(std::true_type{});
}

TEST_CASE("zero threshold preserves Hx after cancellation and removal of a source") {
    struct Hamiltonian {
        using Column = std::vector<std::pair<int, double>>;
        int nelec = 2;
        Column get_column(const int &det, const double * = nullptr) const {
            return {{det, 0}, {2, 1}};
        }
        Column get_column_serial_part(const int &det, const double * = nullptr) const {
            return get_column(det);
        }
        Column get_column_parallel_part(const int &, int, int) const { return {}; }
    } ham;
    using W = WaveFunction<CachedTable, 1, false>;
    W wf(64);
    W::wff_type updates, fragment;
    updates.push_back(0, {1, 0});
    updates.push_back(1, {-1, 0});
    wf.update_coordinate(updates, ham, fragment, 0);
    CHECK(wf.local_get_value_or_zero(2)[1] == 0);
    updates.clear();
    updates.push_back(0, {-1, 0});
    wf.update_coordinate(updates, ham, fragment, 0);
    CHECK(wf.local_get_value_or_zero(2)[1] == -1);
    CHECK(wf.size_z() == 1);
}

TEST_CASE("coordinate batches screen stored zero rows in every state") {
    struct Hamiltonian {
        using Column = std::vector<std::pair<int, double>>;
        int nelec = 2;
        double get_diagonal(const int &) const { return 0; }
        double get_connected_diagonal(const int &, const int &, double) const { return 0; }
        Column get_column(const int &det, const double * = nullptr) const {
            return {{det, 0}, {2, 0.25}, {3, 0.25}};
        }
        Column get_column_serial_part(const int &det, const double * = nullptr) const {
            return get_column(det);
        }
        Column get_column_parallel_part(const int &, int, int) const { return {}; }
    } ham;
    const auto run = [&](auto states) {
        using W = WaveFunction<CachedTable, decltype(states)::value>;
        for (int coordinates : {1, 2}) {
            for (double old_coefficient : {0.0, 3.0}) {
                W wf(64);
                int zero = 2, external = 3;
                typename W::data_type coefficient{};
                if constexpr (W::STATE_CAPACITY == 1) coefficient = 1;
                else coefficient[1] = 1;
                wf.update_x(zero, {});
                wf.local_add_z(external, coefficient);
                typename W::wff_type updates, fragment;
                for (int source = 0; source < coordinates; ++source) {
                    wf.update_x(source, vecmath::multiply(coefficient, old_coefficient));
                    typename W::mapped_type value{};
                    vecmath::assign_first_half(value, coefficient);
                    updates.push_back(source, value);
                }
                wf.update_coordinate(updates, ham, fragment, 0.5);
                CHECK(vecmath::max_norm(vecmath::slice_second_half(wf.local_get_value_or_zero(zero))) ==
                      (old_coefficient == 0 ? 0 : 0.25 * coordinates));
                CHECK(vecmath::max_norm(vecmath::slice_second_half(wf.local_get_value_or_zero(external))) ==
                      1 + 0.25 * coordinates);
                CHECK(wf.size_x() == coordinates);
                CHECK(wf.size_z() == (old_coefficient == 0 ? 1 : 2));
                CHECK(wf.size() == coordinates + 2);
                bool zero_candidate = false;
                for (const auto &candidate : fragment) zero_candidate |= candidate.first == zero;
                CHECK(zero_candidate == (old_coefficient != 0));
            }
        }
    };
    run(std::integral_constant<int, 1>{});
    run(std::integral_constant<int, 2>{});
}

TEST_CASE("parallel coordinate batches commit signed nonzero count changes") {
    struct Hamiltonian {
        using Column = std::vector<std::pair<int, double>>;
        int nelec = 2;
        Column get_column(const int &det, const double *diagonal = nullptr) const {
            return {{det, diagonal ? *diagonal : get_diagonal(det)}, {1 - det, -1.0}};
        }
        Column get_column_serial_part(const int &det, const double *diagonal = nullptr) const {
            return get_column(det, diagonal);
        }
        Column get_column_parallel_part(const int &, int, int) const { return {}; }
        mutable std::atomic<int> diagonal_calls{0};
        double get_diagonal(const int &) const { ++diagonal_calls; return 1.0; }
        double get_connected_diagonal(const int &, const int &, double) const { return 1.0; }
    } ham;
#ifdef _OPENMP
    const int previous_threads = omp_get_max_threads();
#endif
    for (int threads : {1, 2}) {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#endif
        CachedTestWf wf;
        wf.reserve_capacity(64);
        CachedTestWf::wff_type updates, fragment;
        auto check_counts = [&] {
            size_t nonzero_x = 0, nonzero_z = 0;
            wf.loop([&](const auto &entry) {
                nonzero_x += entry.second[0] != 0;
                nonzero_z += entry.second[1] != 0;
            });
            CHECK(wf.size_x() == nonzero_x);
            CHECK(wf.size_z() == nonzero_z);
        };
        // H * (1,1) = 0: competing worker contributions cancel exactly.
        updates.push_back(0, {1.0, 0.0, 1.0});
        updates.push_back(1, {1.0, 0.0, 1.0});
        wf.update_coordinate(updates, ham, fragment);
        check_counts();
        CHECK(wf.size_x() == 2);
        CHECK(wf.size_z() == 0);
        updates.clear();
        updates.push_back(1, {-1.0, 0.0, 1.0});
        wf.update_coordinate(updates, ham, fragment);
        check_counts();
        CHECK(wf.size_x() == 1);
        CHECK(wf.size_z() == 2);
        CHECK(fragment.z_count_delta() == 2);
        updates.clear();
        updates.push_back(0, {-1.0, 0.0, 1.0});
        wf.update_coordinate(updates, ham, fragment);
        check_counts();
        CHECK(wf.size_x() == 0);
        CHECK(wf.size_z() == 0);
        CHECK(fragment.z_count_delta() == -2);
        fragment.clear();
        CHECK(fragment.z_count_delta() == 0);
        wf.clear();
        CHECK(wf.size_x() == 0);
        CHECK(wf.size_z() == 0);
    }
    CHECK(ham.diagonal_calls == 0);
    // The shared count handling also applies to ordinary multi-state records.
    using Multi = WaveFunction<CachedTable, 2>;
    Multi multi(64);
    Multi::wff_type multi_updates, multi_fragment;
    multi_updates.push_back(0, {1.0, 2.0, 0.0, 0.0});
    multi.update_coordinate(multi_updates, ham, multi_fragment);
    CHECK(multi.size_x() == 1);
    CHECK(multi.size_z() == 2);
    multi_updates.clear();
    multi_updates.push_back(0, {-1.0, -2.0, 0.0, 0.0});
    multi.update_coordinate(multi_updates, ham, multi_fragment);
    CHECK(multi.size_x() == 0);
    CHECK(multi.size_z() == 0);
    CHECK(multi_fragment.z_count_delta() == -2);
#ifdef _OPENMP
    omp_set_num_threads(previous_threads);
#endif
}

TEST_CASE("diagonal lookup fills missing caches once and follows energy shifts") {
    struct CountingDiagonal {
        mutable int calls = 0;
        double get_diagonal(int &) const { ++calls; return 3.0; }
    } ham;
    CachedTestWf wf;
    wf.reserve_capacity(64);
    int det = 0;
    wf.local_add_x(det, 1.0);
    CHECK(wf.get_diagonal(ham, det) == 3.0);
    CHECK(wf.get_diagonal(ham, det) == 3.0);
    wf.cache_diagonals(ham);
    CHECK(ham.calls == 1);
    wf.apply_energy_shift(2.0);
    CHECK(wf.get_diagonal(ham, det) == 1.0);
    CHECK(ham.calls == 1);
    CHECK(wf.get_diagonal(ham, 1) == 3.0);
    CHECK(wf.size() == 1); // A lookup must not insert a coefficient row.
    CHECK(ham.calls == 2);
}

TEST_CASE("selected block matrix reuses supplied diagonals") {
    struct CountingEntries {
        mutable int calls = 0;
        double get_entry(int &i, int &j) const {
            ++calls;
            return i == j ? 10.0 + i : -0.5;
        }
    } ham;
    const std::vector<int> selected{0, 1};
    const std::vector<double> diagonals{10.0, 11.0};
    const auto cached = CoordinateUpdate<CountingEntries, CachedTestWf>::build_hii(ham, selected, &diagonals);
    CHECK(ham.calls == 1);
    const auto direct = CoordinateUpdate<CountingEntries, CachedTestWf>::build_hii(ham, selected);
    CHECK(ham.calls == 4);
    CHECK(cached == direct);
}

TEST_CASE("report cache fills new MPI rows without recomputing existing diagonals") {
    CachedTestWf wf;
    wf.initialize(8192);
    int determinant = 9000;
    wf.local_add_z(determinant, 0.25);
    REQUIRE(std::isnan(wf.local_get_value_or_zero(determinant)[2]));
    struct CountingDiagonal {
        mutable int calls = 0;
        double get_diagonal(int &i) const {
            ++calls;
            return CachedTestWf::Diagonal{}.get_diagonal(i);
        }
    } ham;
    wf.cache_diagonals(ham, true);
    CHECK(ham.calls == 1);
    const auto value = wf.local_get_value_or_zero(determinant);
    CHECK(value[0] == 0);
    CHECK(value[1] == 0.25);
    CHECK(value[2] == doctest::Approx(-0.1));
    wf.cache_diagonals(ham, true);
    CHECK(ham.calls == 1);
}

TEST_CASE("shared correction core matches an independent projected matrix solve") {
    Eigen::Matrix4d h;
    h << -4, -.2, .1, -.15, -.2, -2, .1, .03, .1, .1, -1, -.07, -.15, .03, -.07, 1;
    Eigen::Vector4d x(1, .08, -.03, 0);
    SparseIterate wf(h, x);
    auto before = wf.entries;
    auto pe = compute_energy_correction(wf, 0);
    REQUIRE(pe.valid);
    CHECK(pe.internal_correction + pe.external_correction == doctest::Approx(direct_correction(h, x)).epsilon(1e-11));
    const double internal = direct_correction(h.topLeftCorner(3, 3), x.head(3));
    CHECK(pe.internal_correction == doctest::Approx(internal).epsilon(1e-11));
    CHECK(pe.diagonal_evaluations == 0);
    CHECK(wf.entries == before);
    for (double scale : {3.7, -2.3, 1e-10, 1e10}) {
        auto res = compute_energy_correction(SparseIterate(h, scale * x), 0);
        CHECK(res.corrected_energy == doctest::Approx(pe.corrected_energy).epsilon(1e-13));
    }
    Eigen::Matrix4d shifted = h - 10 * Eigen::Matrix4d::Identity();
    auto res = compute_energy_correction(SparseIterate(shifted, x), 0);
    CHECK(res.corrected_energy + 10 == doctest::Approx(pe.corrected_energy).epsilon(1e-13));
}

TEST_CASE("pivot elimination handles the single-determinant HF case") {
    Eigen::Matrix3d h;
    h << -3, -.1, .2, -.1, -1, .1, .2, .1, 2;
    Eigen::Vector3d x(1, 0, 0);
    auto pe = compute_energy_correction(SparseIterate(h, x), 0);
    REQUIRE(pe.valid);
    CHECK(pe.internal_correction == 0);
    CHECK(pe.external_correction == doctest::Approx(-.01 / 2 - .04 / 5));
}

TEST_CASE("cached corrections match the matrix solve for different pivots") {
    Eigen::Matrix4d h;
    h << -4, -.2, .1, -.15, -.2, -2, .1, .03, .1, .1, -1, -.07, -.15, .03, -.07, 1;
    const Eigen::Vector4d initial(1, .08, -.03, 0);
    for (double scale : {1.0, -2.3, 1e-10, 1e10}) {
        const Eigen::Vector4d c = scale * initial;
        const Eigen::Vector4d b = h * c;
        CachedTestWf cached;
        cached.reserve_capacity(16);
        for (int i = 0; i < 4; ++i) {
            const CachedTestWf::mapped_type value{c(i), b(i), h(i, i)};
            cached.insert(i, value);
        }
        SparseIterate plain(h, c);
        cached.set_xx(plain.get_xx());
        cached.set_xz(plain.get_xz());
        const double internal = direct_correction(h.topLeftCorner(3, 3), c.head(3));
        const double total = direct_correction(h, c);
        // The independent oracle solves a bordered diagonal matrix system;
        // it never calls the production A/B/C sums or combination formula.
        for (int pivot : {0, 1, 2}) {
            for (bool olsen : {false, true}) {
                // The sole entry point has no Hamiltonian argument.
                const auto result = compute_energy_correction(cached, pivot, olsen);
                REQUIRE(result.valid);
                CHECK(result.internal_correction == doctest::Approx(olsen ? internal : 0).epsilon(1e-11));
                CHECK(result.external_correction == doctest::Approx(total - internal).epsilon(1e-11));
                CHECK(result.corrected_energy == doctest::Approx(
                    c.dot(b) / c.squaredNorm() + (olsen ? total : total - internal)).epsilon(1e-12));
            }
        }
        const auto missing = compute_energy_correction(cached, 3);
        CHECK_FALSE(missing.valid);
        CHECK(missing.status == "zero_hf_coefficient");
        CHECK(missing.external_valid);
    }
}

TEST_CASE("near diagonal energy errors have orders two three and four") {
    Eigen::Matrix3d d = Eigen::Matrix3d::Zero(), b;
    d.diagonal() << -3, -1, 1;
    b << 0, .4, -.3, .4, 0, .2, -.3, .2, 0;
    Eigen::Vector3d x(1, 0, 0);
    std::array<double, 3> previous{};
    for (double eps : {.08, .04}) {
        Eigen::Matrix3d h = d + eps * b;
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(h);
        auto pe = compute_energy_correction(SparseIterate(h, x), 0);
        REQUIRE(pe.valid);
        Eigen::Vector3d t(0, -eps * b(1, 0) / 2, -eps * b(2, 0) / 4);
        Eigen::Vector3d corrected = x + t;
        double ev = corrected.dot(h * corrected) / corrected.squaredNorm();
        std::array<double, 3> errors{{std::abs(-3 - eig.eigenvalues()(0)),
                                     std::abs(pe.corrected_energy - eig.eigenvalues()(0)),
                                     std::abs(ev - eig.eigenvalues()(0))}};
        if (previous[0] > 0) {
            for (int i = 0; i < 3; ++i) {
                double order = std::log2(previous[i] / errors[i]);
                INFO("order " << i + 2 << " measured " << order);
                CHECK(order > i + 1.8);
                CHECK(order < i + 2.2);
            }
        }
        previous = errors;
    }
}

TEST_CASE("cached PT2 and Olsen preserve the CDFCI iterate") {
    TemporaryDirectory temp;
#ifdef _OPENMP
    omp_set_num_threads(1);
#endif
    using Det = Determinant<1>;
#ifdef CDFCI_SOLVER_SERIAL
    using Container = ContainerRobinhood<Det, std::array<double, 3>, DeterminantHash<1>, DeterminantEqual<1>>;
#else
    using Container = ContainerCuckoo<Det, std::array<double, 3>, DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif
    using Wf = WaveFunction<Container, 1, true>;
    using Ham = Hamiltonian<1>;
    Det::constuct_masks();
    Option hopt = {{"type", "molecule"}, {"molecule", {{"fcidump_path", "data/h2o_sto3g_psi4.FCIDUMP"}, {"verbose", 0}}}};
    auto ham = Ham::init(hopt);
    Option opts = {{"num_iterations", 100}, {"report_interval", 20}, {"z_threshold", 0.0},
                   {"stopping_dx_threshold", 0.0}, {"max_wavefunction_size", 65536}, {"verbose", 0}};
    for (int coordinates : {1, 4}) {
        opts["num_coordinates"] = coordinates;
        opts["energy_correction"] = {{"external", false}};
        CDFCISolver<Ham, Wf> baseline(opts);
        Wf plain;
        REQUIRE(baseline.solve(*ham, plain) == 0);

        opts["energy_correction"] = {{"external", true}, {"internal", true}};
        CDFCISolver<Ham, Wf> corrected(opts);
        Wf with_correction;
        REQUIRE(corrected.solve(*ham, with_correction) == 0);
        CHECK(compute_energy_correction(with_correction, ham->get_hartree_fock()).diagonal_evaluations == 0);
        size_t inspected_diagonals = 0;
        with_correction.loop([&](const auto &entry) {
            if (inspected_diagonals++ % 997 != 0) return;
            auto det = entry.first;
            CHECK(std::isfinite(entry.second[2]));
            CHECK(entry.second[2] ==
                  doctest::Approx(ham->get_diagonal(det)).epsilon(1e-12));
        });

        const auto cached_olsen = compute_energy_correction(with_correction, ham->get_hartree_fock());
        REQUIRE(cached_olsen.valid);

        const auto checkpoint = temp.path /
            ("cdfci_cached_hii_" + std::to_string(coordinates) + ".dat");
        REQUIRE(with_correction.dump_wavefunction(checkpoint.string()) == 0);
        Wf reloaded;
        REQUIRE(reloaded.load_wavefunction(checkpoint.string()) == 0);
        reloaded.cache_diagonals(*ham);
        CHECK(reloaded.size_x() == with_correction.size_x());
        CHECK(reloaded.size_z() == with_correction.size_z());
        CHECK(compute_energy_correction(reloaded, ham->get_hartree_fock()).internal_correction ==
              doctest::Approx(cached_olsen.internal_correction).epsilon(1e-11).scale(1.0));
        std::filesystem::remove(checkpoint);

        const auto a = baseline.get_result();
        const auto b = corrected.get_result();
        CHECK(std::isfinite(b.energy_correction.internal_residual_norm));
        CHECK(std::isnan(b.energy_correction.stored_residual_norm));
        REQUIRE(a.energy_history.size() == b.energy_history.size());
        for (size_t i = 0; i < a.energy_history.size(); ++i)
            CHECK(b.energy_history[i] == doctest::Approx(a.energy_history[i]).epsilon(1e-13));
        CHECK(b.energy == doctest::Approx(a.energy).epsilon(1e-13));
        CHECK(with_correction.size() == plain.size());
        std::vector<std::pair<Det, std::array<double, 3>>> plain_snapshot;
        plain.loop([&](const auto &entry) {
            plain_snapshot.push_back({entry.first, entry.second});
        });
        for (const auto &entry : plain_snapshot) {
            CHECK(with_correction.get_x(entry.first) ==
                  doctest::Approx(plain.get_x(entry.first)).epsilon(1e-12).scale(1.0));
            CHECK(with_correction.get_z(entry.first) ==
                  doctest::Approx(plain.get_z(entry.first)).epsilon(1e-12).scale(1.0));
        }

        // Omitting internal must default to external PT2 alone.
        opts["energy_correction"] = {{"external", true}};
        CDFCISolver<Ham, Wf> pt_only(opts);
        Wf without_olsen;
        REQUIRE(pt_only.solve(*ham, without_olsen) == 0);
        CHECK(pt_only.get_result().energy_correction.internal_correction == 0);
        CHECK(std::isnan(pt_only.get_result().energy_correction.internal_residual_norm));
        CHECK(std::isnan(pt_only.get_result().energy_correction.stored_residual_norm));
        CHECK(compute_energy_correction(without_olsen, ham->get_hartree_fock(), false).diagonal_evaluations == 0);
        CHECK(pt_only.get_result().energy == doctest::Approx(a.energy).epsilon(1e-13));

    }
#ifdef _OPENMP
    omp_set_num_threads(2);
    opts["num_coordinates"] = 4;
    opts["energy_correction"] = {{"external", true}, {"internal", true}};
    CDFCISolver<Ham, Wf> parallel(opts);
    Wf parallel_wf;
    REQUIRE(parallel.solve(*ham, parallel_wf) == 0);
    REQUIRE(compute_energy_correction(parallel_wf, ham->get_hartree_fock()).valid);
#endif
}

TEST_CASE("H2O correction preserves the CDFCI trajectory and uses exact internal z under compression") {
#ifdef _OPENMP
    // Compare trajectories under deterministic scheduling. A separate two-
    // thread snapshot test below checks the parallel update and read-only path.
    omp_set_num_threads(1);
#endif
    using Det = Determinant<1>;
#ifdef CDFCI_SOLVER_SERIAL
    using Container = ContainerRobinhood<Det, std::array<double, 2>, DeterminantHash<1>, DeterminantEqual<1>>;
#else
    using Container = ContainerCuckoo<Det, std::array<double, 2>, DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif
    using Wf = WaveFunction<Container, 1, true>;
    using Ham = Hamiltonian<1>;
    Det::constuct_masks();
    Option hopt = {{"type", "molecule"}, {"molecule", {{"fcidump_path", "data/h2o_sto3g_psi4.FCIDUMP"}, {"verbose", 0}}}};
    auto ham = Ham::init(hopt);
    Option opts = {{"num_iterations", 1001}, {"report_interval", 100}, {"z_threshold", 1e-3},
                   {"stopping_dx_threshold", 0}, {"max_wavefunction_size", 131072}, {"verbose", 0}};
    for (int coordinates : {1, 4}) {
        opts["num_coordinates"] = coordinates;
        opts["energy_correction"] = {{"external", false}};
        CDFCISolver<Ham, Wf> baseline(opts);
        Wf plain;
        REQUIRE(baseline.solve(*ham, plain) == 0);
        opts["energy_correction"] = {{"external", true}, {"store_history", true}};
        CDFCISolver<Ham, Wf> corrected(opts);
        Wf wf;
        REQUIRE(corrected.solve(*ham, wf) == 0);
        auto result = corrected.get_result();
        CHECK(result.energy == doctest::Approx(baseline.get_result().energy).epsilon(1e-13));
#ifdef CDFCI_SOLVER_SERIAL
        CHECK(result.energy == baseline.get_result().energy);
        CHECK(wf.size() == plain.size());
#endif
        std::vector<std::pair<Det, std::array<double, 3>>> snapshot;
        wf.loop([&](const auto &entry) { snapshot.push_back({entry.first, entry.second}); });
        // A direct snapshot evaluation must never mutate any stored entry,
        // including compressed external z in the parallel container.
        compute_energy_correction(wf, ham->get_hartree_fock());
        for (const auto &entry : snapshot) {
            CHECK(entry.second[0] == wf.get_x(entry.first));
            CHECK(entry.second[1] == wf.get_z(entry.first));
            CHECK(entry.second[0] == doctest::Approx(plain.get_x(entry.first)).epsilon(1e-11).scale(1.0));
#ifdef CDFCI_SOLVER_SERIAL
            CHECK(entry.second[1] == doctest::Approx(plain.get_z(entry.first)).epsilon(1e-11).scale(1.0));
#endif
            // Separate OpenMP runs can retain different small external z
            // contributions depending on the order of first insertions.
            if (entry.second[0] == 0) continue;
            CHECK(entry.second[1] == doctest::Approx(plain.get_z(entry.first)).epsilon(1e-11).scale(1.0));
            auto det = entry.first;
            double exact_z = 0;
            for (const auto &h : ham->get_column(det)) exact_z += h.second * wf.get_x(h.first);
            CHECK(entry.second[1] == doctest::Approx(exact_z).epsilon(1e-11).scale(1.0));
        }
        CHECK(result.energy_correction_history.size() == 11);
        CHECK(result.energy_correction_evaluations == 11);
        CHECK(result.iterations == 1001);
        CHECK(result.report_interval == 100);
        CHECK(result.energy_history.size() == 11);
        CHECK(result.hamiltonian_columns_history.size() == 11);
        CHECK(result.hamiltonian_columns > 0);
        CHECK(result.hamiltonian_columns_history.back() == result.hamiltonian_columns);
        CHECK(result.x_size_history.size() == 11);
        CHECK(result.z_size_history.size() == 11);
        CHECK(result.time_history.size() == 11);
        CHECK(result.energy_correction.iteration == 1001);
        CHECK(result.energy_correction.valid);
        CHECK(result.energy_correction.compressed_z);
        for (size_t i = 0; i + 1 < result.energy_correction_history.size(); ++i)
            CHECK(result.energy_correction_history[i].iteration == (i + 1) * 100);
        CHECK(result.energy_correction_history.front().valid);
    }
    opts["num_coordinates"] = 1;
    opts.erase("stopping_dx_threshold");
    opts["residual_check_interval"] = 1;
    opts["residual_threshold"] = 100.0;
    opts["energy_correction"] = {{"external", true}, {"store_history", false}};
    CDFCISolver<Ham, Wf> early(opts);
    Wf early_wf;
    REQUIRE(early.solve(*ham, early_wf) == 0);
    auto stopped = early.get_result();
    CHECK(stopped.iterations == 1);
    CHECK(stopped.energy_correction.iteration == 1);
    CHECK(stopped.energy_correction_evaluations == 1);
    CHECK(stopped.energy_correction_history.empty());
#ifdef _OPENMP
    // Parallel compression and tie breaking can alter trajectories between
    // independent runs. Test the actual requirement on a single two-thread
    // trajectory: evaluation preserves all entries and internal z is exact.
    omp_set_num_threads(2);
    opts["num_coordinates"] = 4;
    opts.erase("residual_check_interval");
    opts.erase("residual_threshold");
    opts["stopping_dx_threshold"] = 0.0;
    CDFCISolver<Ham, Wf> parallel(opts);
    Wf parallel_wf;
    REQUIRE(parallel.solve(*ham, parallel_wf) == 0);
    std::vector<std::pair<Det, std::array<double, 3>>> snapshot;
    parallel_wf.loop([&](const auto &entry) { snapshot.push_back({entry.first, entry.second}); });
    REQUIRE(compute_energy_correction(parallel_wf, ham->get_hartree_fock()).valid);
    for (const auto &entry : snapshot) {
        CHECK(entry.second[0] == parallel_wf.get_x(entry.first));
        CHECK(entry.second[1] == parallel_wf.get_z(entry.first));
        if (entry.second[0] == 0) continue;
        auto det = entry.first;
        double exact_z = 0;
        for (const auto &h : ham->get_column(det)) exact_z += h.second * parallel_wf.get_x(h.first);
        CHECK(entry.second[1] == doctest::Approx(exact_z).epsilon(1e-11).scale(1.0));
    }
#endif
}

TEST_CASE("connected molecular diagonals agree with direct occupied-pair sums") {
    Determinant<1>::constuct_masks();
    Option options = {{"type", "molecule"}, {"molecule", {
        {"fcidump_path", "data/h2o_sto3g_psi4.FCIDUMP"}, {"verbose", 0}}}};
    auto ham = Hamiltonian<1>::init(options);
    auto parent = ham->get_hartree_fock();
    for (double shift : {0.0, 13.5}) {
        ham->apply_shift(shift);
        auto column = ham->get_column(parent);
        const auto diagonal = ham->get_diagonal(parent);
        REQUIRE(column.size() > 100);
        for (auto &entry : column)
            CHECK(ham->get_connected_diagonal(parent, entry.first, diagonal) ==
                doctest::Approx(ham->get_diagonal(entry.first)).epsilon(1e-13));
        // Unrelated determinants with three replacements use the direct fallback.
        auto target = parent;
        auto occupied = parent.get_occupied_orbitals();
        auto vacant = parent.get_unoccupied_orbitals(ham->norb);
        for (size_t i = 0; i < 3; ++i) {
            target.clear_orbital(occupied[i]);
            target.set_orbital(vacant[i]);
        }
        CHECK(ham->get_connected_diagonal(parent, target, diagonal) == ham->get_diagonal(target));
    }
}

TEST_CASE("correction rejects uncached records and invalid norms before evaluation") {
    using Det = Determinant<1>;
#ifdef CDFCI_SOLVER_SERIAL
    using Table = ContainerRobinhood<Det, std::array<double, 2>, DeterminantHash<1>, DeterminantEqual<1>>;
#else
    using Table = ContainerCuckoo<Det, std::array<double, 2>, DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif
    using Plain = WaveFunction<Table>;
    Option options = {{"energy_correction", {{"external", true}}}};
    CHECK_THROWS_AS((CDFCISolver<Hamiltonian<1>, Plain>(options)), std::invalid_argument);
    SparseIterate empty(Eigen::Matrix2d::Identity(), Eigen::Vector2d::Zero());
    for (double norm : {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
        empty.norm = norm;
        CHECK(compute_energy_correction(empty, 0).status == "invalid_norm");
    }
}
