#include "test.h"
#include "solver/solver.h"

namespace {
using Record = std::array<double, 2>;
using Key = Determinant<2>;
template <int N>
#ifdef CDFCI_SOLVER_SERIAL
using Table = ContainerRobinhood<Determinant<N>, Record, DeterminantHash<N>, DeterminantEqual<N>>;
#else
using Table = ContainerCuckoo<Determinant<N>, Record, DeterminantHashRobinhood<N>, DeterminantEqual<N>>;
#endif
using W = WaveFunction<Table<2>>;

Key key(size_t high) { return Key({0, high}); }

struct Columns
{
    static constexpr size_t nelec = 2;
    using Column = std::vector<std::pair<Key, double>>;
    Column get_column(const Key &source) const
    {
        if (source.repr[1] == 1)
            return {{key(1), 2}, {key(2), 1}, {key(3), .25}, {key(5), 1}, {key(6), 2}};
        return {{key(1), 1}, {key(2), -3}, {key(3), 2}, {key(4), -2},
                {key(5), -1}, {key(6), .125}};
    }
#ifndef CDFCI_SOLVER_SERIAL
    Column get_column_serial_part(const Key &source, const double *) const { return get_column(source); }
    Column get_column_parallel_part(const Key &, int, int) const { return {}; }
#endif
};
} // namespace

TEST_CASE("selection propagates worker exceptions to the caller")
{
    struct ThrowPick : CoordinatePickGcdGrad<W> {
        double score(const W::mapped_type &row, const W::data_matrix_type &, int) const override {
            if (row[1] == 2.) throw std::runtime_error("score failed");
            return row[1];
        }
    };
    W wf(16);
    W::wff_type rows;
    rows.push_back(key(1), {0., 1.});
    rows.push_back(key(2), {0., 2.});
    ThrowPick pick;
    for (int threads : {1, 2})
        CHECK_THROWS_WITH_AS(pick(wf, std::as_const(rows), 1, threads),
                             "score failed", std::runtime_error);
}

TEST_CASE("five sources share a destination across three two-worker batches")
{
    struct SharedTarget {
        using Column = Columns::Column;
        Column get_column(const Key &source) const {
            return {{source, -1.}, {key(6), double(source.repr[1])}};
        }
#ifndef CDFCI_SOLVER_SERIAL
        Column get_column_serial_part(const Key &source, const double *) const { return get_column(source); }
        Column get_column_parallel_part(const Key &, int, int) const { return {}; }
#endif
    } h;
    W wf(32);
    W::wff_type selected, rows;
    auto first = key(1);
    wf.reinsert_new_z(first, 42.);
    for (size_t j = 1; j <= 5; ++j) selected.push_back(key(j), {1., 0.});
    CHECK(wf.update_coordinate(selected, h, rows) == 10);
    REQUIRE(rows.size() == 6);
    std::array<bool, 7> seen{};
    for (const auto &[det, value] : rows) {
        const size_t id = det.repr[1];
        REQUIRE(id >= 1);
        REQUIRE(id <= 6);
        CHECK_FALSE(seen[id]);
        seen[id] = true;
        const Record expected = id == 6 ? Record{0., 15.} : Record{1., -1.};
        CHECK(value == expected);
        CHECK(wf.local_get_value_or_zero(key(id)) == expected);
    }
    for (const auto &row : selected) CHECK(row.second[1] == -1.);
}

TEST_CASE("selection sees the last corrected value and keeps the per-edge gate")
{
    W wf(100);
    Columns h;
    W::wff_type rows;
    auto a = key(1);
    wf.update_x(a, 1.);
    wf.reinsert_new_z(a, 100.); // stale value which must not survive selection
    wf.set_scale(.5);
    W::wff_type selected;
    selected.push_back(a, {1., 0.});
    selected.push_back(key(2), {1., 0.});
    CHECK(wf.update_coordinate(selected, h, rows, .25) == 10);
    REQUIRE(rows.size() == 6);
    CHECK(wf.size_x() == 2);
    CHECK(wf.size_z() == 5);
    CHECK(wf.get_xx_double() == 5.);
    CHECK(wf.get_xz_double() == 9.);
    CHECK(wf.get_z(a) == 5.);
    CHECK(wf.get_z(key(2)) == -1.);
    CHECK(wf.get_z(key(3)) == 2.); // first edge is exactly at the threshold
    CHECK(wf.get_z(key(5)) == 0.); // cancellation
    CHECK(wf.get_z(key(6)) == 2.125); // a live row accepts a small increment
    CoordinatePickBlockGcdGrad<W> pick;
    for (int threads : {1, 2})
    {
        auto result = pick(wf, rows, 12, threads);
        REQUIRE(result.size() == 6);
        size_t i = 0;
        for (auto id : {1, 6, 4, 3, 2, 5})
        {
            auto &item = result.begin()[i++];
            CHECK(item.first.repr == key(id).repr);
            CHECK(item.second == wf.local_get_value_or_zero(key(id)));
        }
    }
    size_t stored = 0;
    for (const auto &entry : std::as_const(wf))
    {
        CHECK(entry.second == wf.local_get_value_or_zero(entry.first));
        ++stored;
    }
    CHECK(stored == 6);
    selected.clear();
    CHECK(wf.update_coordinate(selected, h, rows, 0.) == 0);
    CHECK(pick(wf, rows, 3, 2).size() == 0);
}

TEST_CASE("multi-state updates include the exact selected z in every state")
{
    using Multi = WaveFunction<Table<2>, 2>;
    Multi wf(100);
    Columns h;
    Multi::wff_type rows, selected;
    auto first = key(1);
    wf.reinsert_new_z(first, {100., 200.});
    selected.push_back(first, {1., 2., 0., 0.});
    selected.push_back(key(2), {1., -1., 0., 0.});
    wf.update_coordinate(selected, h, rows);
    REQUIRE(rows.size() == 6);
    for (const auto &[det, value] : rows)
        CHECK(value == wf.local_get_value_or_zero(det));
    CHECK((wf.get_z(first) == Multi::data_type{3., 3.}));
    CoordinatePickGcdGrad<Multi> pick;
    auto best = pick(wf, rows, 1, 2);
    REQUIRE(best.size() == 1);
    CHECK(best.begin()->second == wf.local_get_value_or_zero(best.begin()->first));
}

TEST_CASE("water updates agree with a full sort of current table values")
{
    using Det = Determinant<1>;
    using H = Hamiltonian<1>;
    using Water = WaveFunction<Table<1>, 1, true>;
    Det::constuct_masks();
    auto h = H::init({{"type", "molecule"}, {"molecule", {
        {"fcidump_path", "data/h2o_sto3g_psi4.FCIDUMP"}, {"threshold", 0.}, {"verbose", 0}}}});
    for (double threshold : {0., 1.e-4}) {
        Water wf(4096);
        Water::wff_type rows;
        auto hf = h->get_hartree_fock();
        rows.push_back(hf, {0., 0., h->get_diagonal(hf)});
        CoordinatePickBlockGcdGrad<Water> pick;
        CoordinateUpdateEig<H, Water> eig;
        for (int i = 0; i < 12; ++i) {
            auto block = pick(wf, rows, 3, 2);
            if (i > 0) {
                std::vector<std::pair<double, size_t>> scores;
                for (const auto &[det, value] : rows) {
                    const auto current = wf.local_get_value_or_zero(det);
                    REQUIRE(value == current);
                    scores.emplace_back(pick.score(current, pick.gradient_weight(wf)), det.repr[0]);
                }
                std::sort(scores.rbegin(), scores.rend());
                CHECK(std::adjacent_find(scores.begin(), scores.end()) == scores.end());
                REQUIRE(block.size() == std::min<size_t>(3, scores.size()));
                for (size_t j = 0; j < block.size(); ++j)
                    CHECK(block.begin()[j].first.repr[0] == scores[j].second);
            }
            wf.set_scale(eig(*h, wf, block));
            wf.update_coordinate(block, *h, rows, threshold);
            wf.compute_variational_energy();
        }
    }
}

TEST_CASE("coordinate_pick_threads controls selection without changing the CDFCI trajectory")
{
    using H = Hamiltonian<1>;
    using Water = WaveFunction<Table<1>>;
    Determinant<1>::constuct_masks();
    auto h = H::init({{"type", "molecule"}, {"molecule", {
        {"fcidump_path", "regression_tests/quest/h2o/FCIDUMP"}, {"verbose", 0}}}});
    Option cfg = {{"num_iterations", 12}, {"report_interval", 1}, {"verbose", 0},
                  {"stopping_dx_threshold", 0.}, {"coordinate_pick_threads", -1}};
    CHECK_THROWS_AS((CDFCISolver<H, Water>(cfg)), std::invalid_argument);

    auto check = [&](auto strategy, int coordinates) {
        struct RecordPick : decltype(strategy) {
            mutable std::vector<size_t> selected;
            mutable int scoring_threads = 1;
#ifdef _OPENMP
            double score(const Water::mapped_type &row, const double &weight, int num_working_states) const override
            {
                // Only the primary thread records the team size.
                if (omp_get_thread_num() == 0)
                    scoring_threads = std::max(scoring_threads, omp_get_num_threads());
                return decltype(strategy)::score(row, weight, num_working_states);
            }
#endif
            Water::wff_type operator()(const Water &wf, const Water::wff_type &rows,
                                       size_t count, int threads) const override
            {
                auto picked = decltype(strategy)::operator()(wf, rows, count, threads);
                for (const auto &row : picked) selected.push_back(row.first.repr[0]);
                return picked;
            }
        };
        cfg["num_coordinates"] = coordinates;
        std::vector<size_t> order;
        std::vector<double> energies;
        for (int threads : {1, 2, 0}) {
            CAPTURE(coordinates);
            CAPTURE(threads);
            cfg["coordinate_pick_threads"] = threads;
            CDFCISolver<H, Water> solver(cfg);
            RecordPick pick;
            auto update = CoordinateUpdate<H, Water>::init(solver.coord_update_str);
            Water wf(4096);
            REQUIRE(solver.solve(*h, pick, *update, wf) == 0);
#ifdef _OPENMP
            const int expected = threads == 0 ? omp_get_max_threads() : threads;
#else
            const int expected = 1;
#endif
            CHECK(pick.scoring_threads == expected);
            REQUIRE(solver.energy_history.size() == 12);
            if (threads == 1) {
                order = pick.selected;
                energies = solver.energy_history;
                CHECK(order.size() == 1 + 11 * coordinates);
            } else {
                CHECK(pick.selected == order);
                for (size_t i = 0; i < energies.size(); ++i)
                    CHECK(std::abs(solver.energy_history[i] - energies[i]) < 1e-12);
            }
        }
    };
    check(CoordinatePickGcdGrad<Water>{}, 1);
    check(CoordinatePickBlockGcdGrad<Water>{}, 3);
}

TEST_CASE("selection scores working states only, using the allocated stride for Z")
{
    using Multi = WaveFunction<Table<2>, 4>;
    Multi wf(16);
    wf.num_working_states = 3;
    Multi::wff_type rows;
    rows.push_back(key(1), {0., 0., 0., 0., 1., 0., 0., 100.});
    rows.push_back(key(2), {0., 0., 0., 0., 0., 0., 2., 0.});
    CoordinatePickGcdGrad<Multi> pick;
    for (int threads : {1, 2}) {
        const auto best = pick(wf, rows, 1, threads);
        REQUIRE(best.size() == 1);
        CHECK(best.begin()->first.repr == key(2).repr);
    }
}
