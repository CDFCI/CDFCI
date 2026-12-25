// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License. See LICENSE in the project root.

#include "test.h"
#include "driver.h"
#include <set>

TEST_CASE("XCDFCI RDM selection is limited to target Ritz states")
{
    XCDFCIProgramDriver d;
    d.opt["num_states"] = 3;
    d.opt["solver"]["xcdfci"]["num_working_states"] = 5;
    auto &rdm = d.opt["rdm"];
    rdm = {{"compute_1RDM", true}, {"dump_path", "rdm"}};
    CHECK(optutil::rdm_states(d.opt, 3, false) == std::vector<int>{0});
    rdm["states"] = "all";
    CHECK(optutil::rdm_states(d.opt, 3, false) == std::vector<int>{0, 1, 2});
    rdm["states"] = {2, 0};
    CHECK(optutil::rdm_states(d.opt, 3, false) == std::vector<int>{2, 0});
    for (auto invalid : {Option::array(), Option{0, 0}, Option{-1}, Option{3}, Option{0.5},
                         Option{true}, Option(1), Option("first")})
    {
        rdm["states"] = invalid;
        CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    }
    rdm["states"] = {0};
    d.validate_option();
    d.opt["solver"]["symmetry_search"] = "all_sectors";
    d.opt["hamiltonian"]["molecule"]["symmetry"] =
        {{"enabled", true}, {"point_group", "C2v"}, {"orbsym_convention", "pyscf"}};
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
}

TEST_CASE("Direct and contracted spin densities agree for one and three electrons")
{
    using W = CDFCIProgram<1>::wf_type;
    W::key_type::constuct_masks();
    for (int ne : {1, 3})
    {
        W wf;
        W::key_type a, b;
        if (ne == 3)
            for (int p : {0, 2}) { a.set_orbital(p); b.set_orbital(p); }
        a.set_orbital(1);
        b.set_orbital(5);
        wf.update_x(a, .6);
        wf.update_x(b, .8);
        Option cfg = {{"compute_1RDM", true}, {"spin_seperate", true}, {"verbose", 0}};
        RDM<W> direct(cfg, 3, ne);
        direct.computeRDM(wf);
        CHECK(direct.bget1RDM(0, 0) == doctest::Approx(.36));
        CHECK(direct.bget1RDM(2, 2) == doctest::Approx(.64));
        CHECK(std::abs(direct.bget1RDM(0, 2)) == doctest::Approx(.48));
        for (auto method : {"linear", "square", "two_hole"})
        {
            cfg["compute_2RDM"] = true;
            cfg["method_2RDM"] = method;
            RDM<W> contracted(cfg, 3, ne);
            contracted.computeRDM(wf);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                {
                    CHECK(contracted.aget1RDM(i, j) == doctest::Approx(direct.aget1RDM(i, j)));
                    CHECK(contracted.bget1RDM(i, j) == doctest::Approx(direct.bget1RDM(i, j)));
                }
            if (ne == 1) CHECK(contracted.abget2RDM(0, 0, 0, 0) == 0.);
        }
    }
}

TEST_CASE("A common two-hole index preserves transition phases, support and bra/ket order")
{
    using W = CDFCIProgram<1>::wf_type;
    using Index = RDM<W>::TwoHoleIndex;
    W::key_type::constuct_masks();
    W::key_type a, b, z;
    for (int p : {0, 1}) a.set_orbital(p);
    for (int p : {1, 2}) b.set_orbital(p);
    for (int p : {2, 3}) z.set_orbital(p);
    XCDFCIProgram<1, 4>::wf_type basis;
    basis.num_working_states = 2;
    basis.local_add_x(a, {1., 0.});
    basis.local_add_x(b, {0., 1.});
    basis.local_add_z(z, {1., 1.});
    Index index(basis, 2);
    W bra, ket;
    bra.update_x(b, 1.);
    ket.update_x(a, 1.);
    Option cfg = {{"compute_1RDM", true}, {"compute_2RDM", true},
                  {"spin_seperate", true}, {"method_2RDM", "linear"}, {"verbose", 0}};
    RDM<W> transition(cfg, 2, 2);
    transition.computeTwoHoleRDM(index, bra, ket);
    CHECK(transition.abget2RDM(1, 0, 0, 0) == -1.);
    CHECK(transition.aget1RDM(1, 0) == -1.);
    CHECK(transition.aget1RDM(0, 1) == 0.);
    transition.computeTwoHoleRDM(index, ket, bra);
    CHECK(transition.aget1RDM(0, 1) == -1.);
    CHECK(transition.aget1RDM(1, 0) == 0.);
    CHECK_THROWS_AS(transition.computeTwoHoleRDM(Index(ket, 2), bra, ket), std::invalid_argument);
    CHECK_THROWS_AS(Index(basis, 3), std::invalid_argument);
    RDM<W> small(cfg, 1, 2);
    CHECK_THROWS_AS(small.computeTwoHoleRDM(index, bra, ket), std::invalid_argument);

    cfg["spin_seperate"] = false;
    RDM<W> summed(cfg, 2, 2);
    summed.computeTwoHoleRDM(index, bra, ket);
    double overlap;
    Matrix one;
    Tensor4 two;
    summed.output_rdm(overlap, one, two);
    CHECK(overlap == 0.);
    CHECK(one(1, 0) == -1.);
    CHECK(two(1, 0, 0, 0) == -1.);
    CHECK(two(0, 1, 0, 0) == 0.);

    // Linear may not drop cross terms if a checkpoint spans multiple irreps.
    symmetry::AbelianSymmetry sym("C2v", "pyscf", {0, 0, 1, 1}, 4);
    RDM<W> mixed(cfg, 2, 2, &sym);
    bra.update_x(a, 1.);
    mixed.computeRDM(bra);
    CHECK(mixed.get1RDM(1, 0) == -1.);
    CHECK(mixed.get1RDM(0, 1) == -1.);
    bra.update_x(z, 1.);
    CHECK_THROWS_AS(transition.computeTwoHoleRDM(index, bra, ket), std::invalid_argument);
    W::key_type aa;
    aa.set_orbital(0);
    aa.set_orbital(2);
    bra.update_x(aa, 1.);
    CHECK_THROWS_AS(Index(bra, 2), std::invalid_argument);
}

TEST_CASE("All 2-RDM algorithms agree for 784 determinants, including parallel linear")
{
    using W = CDFCIProgram<1>::wf_type;
    W::key_type::constuct_masks();
    W wf;
    constexpr int n = 8;
    for (int a = 0; a < n; ++a)
        for (int b = a + 1; b < n; ++b)
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                {
                    W::key_type det;
                    for (int p : {2*a, 2*b, 2*i+1, 2*j+1}) det.set_orbital(p);
                    wf.update_x(det, std::sin(1. + wf.size_x()) / 20.);
                }
    REQUIRE(wf.size_x() == 784);
    Option cfg = {{"compute_2RDM", true}, {"spin_seperate", true},
                  {"method_2RDM", "square"}, {"verbose", 0}};
    RDM<W> ref(cfg, n, 4);
    ref.computeRDM(wf);
    for (auto method : {"linear", "auto", "two_hole"})
    {
        cfg["method_2RDM"] = method;
        RDM<W> rdm(cfg, n, 4);
        rdm.computeRDM(wf);
        double error = 0.;
        for (int i = 0; i < n; ++i)
            for (int a = 0; a < n; ++a)
                for (int j = 0; j < n; ++j)
                    for (int b = 0; b < n; ++b)
                        error = std::max({error,
                            std::abs(ref.aget2RDM(i,a,j,b) - rdm.aget2RDM(i,a,j,b)),
                            std::abs(ref.bget2RDM(i,a,j,b) - rdm.bget2RDM(i,a,j,b)),
                            std::abs(ref.abget2RDM(i,a,j,b) - rdm.abget2RDM(i,a,j,b))});
        CHECK(error < 1e-12);
    }
}

TEST_CASE("Spin expectations require common spatial orbitals and a local solver")
{
    CDFCIProgramDriver d;
    CHECK_FALSE(optutil::spin_squared_enabled(d.opt));
    d.opt["observables"] = true;
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    d.opt["observables"] = {{"spin_squared", 1}};
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    d.opt["observables"]["spin_squared"] = true;
    CHECK_THROWS_AS(optutil::spin_squared_enabled(d.opt, true), std::invalid_argument);
    d.opt["solver"]["type"] = "mpi_cdfci";
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    CHECK(spin_multiplicity(1., 0) == "Mixed");
    CHECK(spin_multiplicity(.75, 0) == "Mixed");
    CHECK(spin_multiplicity(.75, -1) == "Doublet");
}

TEST_CASE("Wavefunction traversal reuses the read lock for coefficient lookups")
{
    using W = XCDFCIProgram<1, 4>::wf_type;
    W wf;
    wf.num_working_states = 2;
    W::key_type a, b, missing;
    a.set_orbital(0);
    b.set_orbital(2);
    missing.set_orbital(4);
    wf.local_add_x(a, {1., -3.});
    wf.local_add_z(a, {7., 5.});
    wf.local_add_z(b, {9., 2.});
    const auto expected = wf.get_x(a);
    int visits = 0;
    auto check = [&](const auto &entry, const auto &get_x) {
        ++visits;
        CHECK(get_x(a) == expected);
        CHECK(get_x(b) == W::data_type{});
        CHECK(get_x(missing) == W::data_type{});
        CHECK(get_x(entry.first)[0] == entry.second[0]);
    };
    wf.loop(check);
    std::as_const(wf).loop(check);
    CHECK(visits == 4);
    CHECK(wf.size() == 2);

    // An exception must release the traversal lock before the next lookup.
    CHECK_THROWS_AS(wf.loop([](const auto &, const auto &) {
        throw std::runtime_error("stop traversal");
    }), std::runtime_error);
    CHECK(wf.get_x(a) == expected);
    wf.loop([](auto &entry) { entry.second[W::STATE_CAPACITY] = 0.; });
    CHECK(wf.get_z(a)[0] == 0.);
}

TEST_CASE("Single-vector spin exchange includes the fermionic phase and normalization")
{
    using W = CDFCIProgram<2, true>::wf_type;
    using Det = W::key_type;
    auto check = [](std::initializer_list<int> occ, double expected, double exchange = 0.) {
        W wf;
        Det det;
        for (int p : occ) det.set_orbital(p);
        wf.update_x(det, 3.);
        if (exchange != 0.)
        {
            // Exchange spin across the word boundary, with a doubly occupied spectator.
            Det other;
            for (int p : {1, 2, 3, Det::det_size}) other.set_orbital(p);
            wf.update_x(other, 3. * exchange);
        }
        wf.set_scale(7.);
        Eigen::MatrixXd u;
        wf.compute_variational_energy(&u);
        const double s2 = (u.transpose() * SpinSquared<W>().compute(wf) * u)(0, 0);
        CHECK(std::abs(s2 - expected) < 1e-12);
    };
    check({1}, .75);
    check({0, 1}, 0.);
    check({0, 3}, 1.); // other spin ordering absent
    check({0, 2, 3, Det::det_size + 1}, 0., -1.);
    check({0, 2, 3, Det::det_size + 1}, 2., 1.);
    check({0, 2}, 2.);
    check({0, 2, 4, 6}, 6.);
}

TEST_CASE("Spin follows Ritz states, not columns of X or unused template capacity")
{
    using W = XCDFCIProgram<1, 4>::wf_type;
    W wf;
    wf.num_working_states = 2;
    W::key_type a, b, z;
    for (int p : {0, 3}) a.set_orbital(p);
    for (int p : {1, 2}) b.set_orbital(p);
    for (int p : {0, 1}) z.set_orbital(p);
    wf.update_x(a, {1., 2.});
    wf.update_x(b, {3., -1.});
    wf.local_add_z(z, {10., 20.});
    // H = S^2 = [[1,1],[1,1]] in this two-determinant basis.
    W::data_matrix_type xz{};
    xz[0] = 16.; xz[1] = xz[4] = 4.; xz[5] = 1.;
    wf.set_xz(xz);
    Eigen::MatrixXd u;
    wf.compute_variational_energy(&u);
    const Eigen::MatrixXd s = u.transpose() * SpinSquared<W>().compute(wf) * u;
    REQUIRE(s.rows() == 2);
    CHECK(std::abs(s(0, 0)) < 1e-12);
    CHECK(std::abs(s(1, 1) - 2.) < 1e-12);
    CHECK(std::abs(s(0, 1)) < 1e-12);
}

TEST_CASE("Sector merge counts multiplicity and checks even discarded blocks")
{
    Result r;
    r.sectors = {{0, "A1", {-6, -5, -4}, true}, {1, "A2", {-4, -2}, true},
                 {2, "B1", {0}, false}};
    symmetry::merge(r, 4);
    REQUIRE(r.states.size() == 4);
    CHECK_FALSE(r.converged);
    CHECK(r.states[2].sector == 0);
    CHECK(r.states[2].local_index == 2);
    CHECK(r.states[3].sector == 1);
    CHECK(r.states[3].local_index == 0);
    CHECK(r.states[3].energy == r.states[2].energy);
    CHECK(r.states[3].converged);
    CHECK(r.states[2].cluster_id == 1);
    CHECK(r.states[3].cluster_size == 2);
    CHECK(r.states[3].assignment.empty());
    CHECK(r.states[3].multiplicity == 0);
    std::ostringstream out;
    sector::print_states(r, out);
    CHECK(out.str().find("Excitation (eV)") != std::string::npos);
    CHECK(out.str().find("Assignment") == std::string::npos);
}

TEST_CASE("Assignments count spin and irrep separately and do not order identical labels in a tie")
{
    Result r;
    r.sectors = {{0, "A1", {-6, -5, -4, -4, -3, -2}, true},
                 {1, "B1", {-5, -3, -3}, true}};
    r.sectors[0].spin_squared = {0, 2, 0, 0, 0, 2};
    r.sectors[1].spin_squared = {2, 0, 2};
    symmetry::merge(r, 9);
    const auto &s = r.states;
    REQUIRE(s.size() == 9);
    CHECK(s[0].assignment == "1^1A1");
    CHECK(s[0].excitation_ev == 0.);
    CHECK(s[1].excitation_ev == doctest::Approx(27.211386246));
    CHECK(s[1].assignment == "1^3A1");
    CHECK(s[2].assignment == "1^3B1");
    CHECK(s[1].cluster_id == s[2].cluster_id);
    CHECK(s[3].cluster_id == 2);
    CHECK(s[3].assignment.empty());
    CHECK(s[4].assignment.empty());
    CHECK(s[5].assignment == "4^1A1");
    CHECK(s[5].cluster_size == 3);
    CHECK(s[6].assignment == "1^1B1");
    CHECK(s[7].assignment == "2^3B1");
    CHECK(s[8].assignment == "2^3A1");
    CHECK(s[8].cluster_id == 0);
}

TEST_CASE("Ties are measured from the first energy and include known roots beyond K")
{
    Result r;
    r.sectors = {{0, "Ag", {0, 0.8e-9, 1.6e-9}, true}};
    r.sectors[0].spin_squared = {.75, .75, .75};
    symmetry::merge(r, 1, -1);
    REQUIRE(r.states.size() == 1);
    CHECK(r.states[0].multiplicity == 2);
    CHECK(r.states[0].cluster_size == 2);
    CHECK(r.states[0].assignment.empty());
}

TEST_CASE("Mixed and unconverged roots make later ordinals uncertain only in their own irrep")
{
    Result r;
    r.sectors = {{0, "A1", {0, 3}, true}, {1, "A2", {1, 4}, false}, {2, "B1", {2}, true}};
    r.sectors[0].spin_squared = {1., 0.};
    r.sectors[1].spin_squared = {0., 2.};
    r.sectors[2].spin_squared = {0.};
    r.sectors[0].residuals = {0., 0.};
    r.sectors[1].residuals = {1.e-4, 0.};
    r.sectors[2].residuals = {0.};
    for (auto &block : r.sectors) block.residual_threshold = 1.e-8;
    symmetry::merge(r, 5);
    REQUIRE(r.states.size() == 5);
    CHECK(r.states[0].multiplicity == 0);
    CHECK_FALSE(r.states[1].converged);
    CHECK(r.states[2].assignment == "1^1B1");
    CHECK(r.states[4].converged);
    for (int i : {0, 1, 3, 4}) CHECK(r.states[i].assignment.empty());
}

TEST_CASE("Sector allocation validates mode, symmetry and restart options")
{
    CDFCIProgramDriver d(Option{{"hamiltonian", {{"molecule", {{"fcidump_path", "regression_tests/quest/be/FCIDUMP"}}}}}});
    auto &opts = d.opt["solver"]["cdfci"];
    opts["sector_allocation"] = "baseline";
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    opts.erase("sector_allocation");
    d.opt["solver"]["symmetry_search"] = "all_sectors";
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    d.opt["hamiltonian"]["molecule"]["symmetry"] =
        {{"enabled", true}, {"point_group", "Ci"}, {"orbsym_convention", "pyscf"}};
    CHECK_NOTHROW(d.validate_option());
    opts["load_configuration"] = true;
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
    opts.erase("load_configuration");
    d.opt["solver"]["symmetry_search"] = "adaptive";
    CHECK_THROWS_AS(d.validate_option(), std::invalid_argument);
}

TEST_CASE("Search consumes only the requested roots of nonempty sectors")
{
    symmetry::AbelianSymmetry labels("C2v", "pyscf", {0,0,1,1,1,1,2,2}, 8);
    symmetry::SectorSpace space(labels, 1, 0, 2);
    std::vector<int> calls;
    auto r = symmetry::search_all_sectors(space, [&](int g, int num_working_states) {
        calls.push_back(g);
        CHECK(num_working_states == (g == 1 ? 2 : 1));
        SectorResult local;
        local.converged = g != 2;
        local.energies = g == 1 ? std::vector<double>{1, 2} : std::vector<double>{5.0 + g};
        return local;
    });
    CHECK(calls == std::vector<int>{0,1,2});
    CHECK_FALSE(r.converged);
    CHECK(r.state_energies == std::vector<double>{1,2});
    CHECK(r.states.front().irrep == "A2");
    CHECK_THROWS_AS(symmetry::SectorSpace(labels, 1, 0, 5), std::invalid_argument);
    CHECK_THROWS_AS(space.unrank<1>(1, 2), std::out_of_range);
}

TEST_CASE("Spin string unranking supplies sectors beyond doubles")
{
    std::vector<int> labels(14, 0);
    labels[6] = 1;
    labels[8] = 2;
    labels[10] = 4;
    symmetry::AbelianSymmetry sym("D2h", "pyscf", labels, labels.size());
    symmetry::SectorSpace space(sym, 3, 0, 32);
    Determinant<1> ref;
    for (int p : {0, 2, 4}) ref.set_orbital(p);
    auto diagonal = [](const auto &d) { return double(d.repr[0]); };
    const auto blocks = symmetry::select_sector_seeds(space, ref, diagonal);
    REQUIRE(blocks[7].size() == 1);
    CHECK(blocks[7].front().repr[0] == ((1u << 6) | (1u << 8) | (1u << 10)));
    std::set<size_t> unique;
    for (int g = 0; g < 8; ++g)
        for (const auto &d : blocks[g])
        {
            CHECK(sym.determinant_irrep(d) == g);
            CHECK(unique.insert(d.repr[0]).second);
        }
    CHECK(unique.size() == 35);
    ref.set_orbital(1);
    CHECK_THROWS_AS(symmetry::select_sector_seeds(space, ref, diagonal), std::invalid_argument);
}

TEST_CASE("Single-vector initialization validates the mode and determinant cap")
{
    CDFCIProgramDriver driver;
    auto &cfg = driver.opt["solver"]["cdfci"];
    for (Option bad : {Option("CISDT"), Option(1), Option(false)})
    {
        cfg["initialization"] = bad;
        CHECK_THROWS_AS(driver.validate_option(), std::invalid_argument);
    }
    cfg["initialization"] = "CISD";
    for (Option bad : {Option(0), Option(-1), Option(3.5), Option("32"), Option(true), Option(1LL << 32)})
    {
        cfg["num_initial_determinants"] = bad;
        CHECK_THROWS_AS(driver.validate_option(), std::invalid_argument);
    }
}

TEST_CASE("HF, CIS and CISD differ only in the initial determinant pool")
{
    using Program = CDFCIProgram<1>;
    using W = Program::wf_type;
    Determinant<1>::constuct_masks();
    Fcidump fci("regression_tests/quest/be/FCIDUMP");
    HamiltonianMolecule<1> h(fci);
    const auto hf = h.get_hartree_fock();
    // Be has one alpha and one beta electron in nine active orbitals.
    for (auto [mode, cap, expected, rank] : std::vector<std::tuple<std::string, int, int, int>>{
            {"", 0, 1, 0}, {"HF", 8, 1, 0}, {"CIS", 32, 17, 1},
            // Be's first five diagonals include only HF and singles, even
            // when doubles are eligible. The larger pool includes doubles.
            {"CISD", 0, 32, 2}, {"CISD", 5, 5, 1}, {"CISD", 100, 81, 2}})
    {
        CAPTURE(mode);
        CAPTURE(cap);
        Option cfg = {{"verbose", 0}};
        if (!mode.empty()) cfg["initialization"] = mode;
        if (cap) cfg["num_initial_determinants"] = cap;
        CDFCISolver<Program::ham_type, W> solver(cfg);
        W wf;
        W::wff_type pool;
        solver.initialize(h, wf, pool);
        REQUIRE(pool.size() == expected);
        double previous = -std::numeric_limits<double>::infinity();
        int max_rank = 0;
        std::set<size_t> unique;
        for (auto &row : pool)
        {
            const double energy = h.get_diagonal(row.first);
            CHECK(energy >= previous);
            previous = energy;
            max_rank = std::max(max_rank, int((row.first ^ hf).popcount() / 2));
            CHECK(unique.insert(row.first.repr[0]).second);
        }
        CHECK(max_rank == rank);
    }
}

TEST_CASE("N2 B1g CISD starts below the second root and finds the sector ground state")
{
    using Program = CDFCIProgram<1>;
    using W = Program::wf_type;
    Determinant<1>::constuct_masks();
    const std::string dir = "regression_tests/quest/n2/";
    const auto ref = option_from_file(dir + "reference.json");
    HamiltonianMolecule<1> h(Option{{"fcidump_path", dir + "FCIDUMP"}, {"verbose", 0},
                                    {"symmetry", ref.at("symmetry")}}, true);
    const symmetry::SectorSpace space(*h.spatial_symmetry, 5, 5, 1);
    auto diagonal = [&](auto &det) { return h.get_diagonal(det); };
    const auto hf = h.get_hartree_fock();
    const auto singles = symmetry::select_sector_seeds(space, hf, diagonal, false, 32, true);
    REQUIRE(singles[1].size() == 1); // No B1g single: one unranked fallback.
    CHECK(space.sym.determinant_irrep(singles[1][0]) == 1);
    const auto pools = symmetry::select_sector_seeds(space, hf, diagonal, false, 32);
    const auto &pool = pools[1];
    REQUIRE(pool.size() == 32);
    const auto entries = CoordinateUpdate<Program::ham_type, W>::build_hii(h, pool);
    Eigen::Map<const Eigen::MatrixXd> projected(entries.data(), 32, 32);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> exact(projected, Eigen::EigenvaluesOnly);
    REQUIRE(exact.info() == Eigen::Success);
    const auto theta = exact.eigenvalues()[0];
    CHECK(std::abs(theta + 108.081227029840) < 1e-9);
    CHECK(theta < -108.079812223118); // Second QP2 root, not the third-root saddle.

    Option cfg = {{"type", "cdfci"}, {"symmetry_search", "all_sectors"},
        {"cdfci", {{"num_iterations", 20000}, {"report_interval", 1000},
                   {"z_threshold", 0.}, {"max_wavefunction_size", 4096}, {"verbose", 0}}}};
    auto result = sector::run_all<1>(h, cfg, 1, [&](const auto &seeds, auto &block) {
        W wf;
        auto local = sector::solve_block(h, cfg, 1, seeds, block, wf);
        if (block.irrep == "B1g")
        {
            REQUIRE(seeds.size() == 32);
            CHECK(local.hamiltonian_columns == local.iterations + seeds.size());
            REQUIRE_FALSE(local.energy_history.empty());
            CHECK(local.energy_history.front() <= theta + 1e-10);
        }
        return local;
    });
    REQUIRE(result.sectors.size() == 8);
    const auto &block = result.sectors.at(1);
    REQUIRE(block.irrep == "B1g");
    CHECK(block.working_states == 1);
    REQUIRE(block.converged);
    CHECK(std::abs(block.energies.at(0) + 108.096143908800) < 1e-9);
    CHECK(h.get_shift() == 0.);
}

TEST_CASE("Symmetry is checked during RHF and UHF excitation construction")
{
    const std::string dir = "regression_tests/quest/h2o/";
    Option opt = {{"fcidump_path", dir + "FCIDUMP"}, {"verbose", 0},
                  {"symmetry", option_from_file(dir + "reference.json").at("symmetry")}};
    HamiltonianMolecule<1> checked(opt, true), legacy(opt);
    CHECK(checked.discarded_symmetry_entries == 0);
    Fcidump rhf(dir + "FCIDUMP");
    REQUIRE(rhf.uses_packed_rhf_integrals());
    rhf.one_body_integral[0][2] = 5e-13;
    checked.init_HamiltonianMolecule(rhf, 1e-14);
    CHECK(checked.discarded_symmetry_entries == 1);
    checked.init_HamiltonianMolecule(rhf, 1e-12);
    CHECK(checked.discarded_symmetry_entries == 0);
    rhf.one_body_integral[0][2] = 1e-4;
    CHECK_THROWS_AS(checked.init_HamiltonianMolecule(rhf), std::invalid_argument);
    CHECK_NOTHROW(legacy.init_HamiltonianMolecule(rhf));

    Fcidump uhf(6, 2, 0, {0,0,0,1,2,1}, true);
    uhf.one_body_integral.resize(6);
    for (auto &row : uhf.one_body_integral) row.resize(6, 0.0);
    uhf.insert_two_body_(0, 1, 2, 3, 5e-13);
    checked.init_HamiltonianMolecule(uhf);
    CHECK(checked.discarded_symmetry_entries == 1);
    Determinant<1> d;
    d.set_orbital(0);
    d.set_orbital(1);
    CHECK(checked.get_column(d).size() == 1);
    CHECK(checked.get_column_parallel_part(d, 0, 1).empty());
    uhf.insert_two_body_(0, 1, 4, 5, 1e-4);
    CHECK_THROWS_AS(checked.init_HamiltonianMolecule(uhf), std::invalid_argument);
}

TEST_CASE("Shift policy is independent of initial determinant selection")
{
    using cdfci_solver::additional_shift;
    using Policy = cdfci_solver::EnergyShiftPolicy;
    CHECK(additional_shift(Policy::positive_only, -5, -3) == 0);
    CHECK(additional_shift(Policy::center_highest_ritz, -5, -3) == -2);
    CHECK(additional_shift(Policy::center_highest_ritz, -5, 2) == 3);
}

TEST_CASE("QUEST Ritz states reproduce unshifted sector energies and FCI eigenspaces")
{
    using Det = Determinant<1>;
    Det::constuct_masks();
    // One representative block per molecule. Be Ag contains two low-lying
    // degenerate pairs. The other blocks are outside the reference sector.
    for (const auto &[name, g, k] : std::vector<std::tuple<std::string, int, int>>{
             {"be", 0, 17}, {"bh", 2, 6}, {"h2o", 2, 5}, {"n2", 5, 8}})
    {
        CAPTURE(name);
        const auto dir = "regression_tests/quest/" + name + "/";
        const auto ref = option_from_file(dir + "reference.json");
        HamiltonianMolecule<1> h(Option{{"fcidump_path", dir + "FCIDUMP"}, {"verbose", 0},
                                        {"symmetry", ref.at("symmetry")}}, true);
        const auto &sym = *h.spatial_symmetry;
        SectorResult block;
        block.irrep = sym.irrep_name(g);
        const int dim = ref.at("dimensions").at(block.irrep).get<int>();
        const int pairs = ref.at("nelec").get<int>() / 2; // Ms = 0 fixtures
        const symmetry::SectorSpace space(sym, pairs, pairs, k);
        const auto seeds = symmetry::select_sector_seeds(space, h.get_hartree_fock(),
            [&](auto &d) { return h.get_diagonal(d); });
        const int num_working_states = space.num_working_states(g);
        block.working_states = num_working_states;

        // Build the full block before the solver shifts H, independent of Z.
        const symmetry::SectorSpace full(sym, pairs, pairs, dim);
        std::unordered_map<size_t, int> row;
        std::vector<Det> dets;
        for (int i = 0; i < dim; ++i)
        {
            dets.push_back(full.unrank<1>(g, i));
            row.emplace(dets.back().repr[0], i);
        }
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(dim, dim);
        for (int j = 0; j < dim; ++j)
            for (const auto &[d, v] : h.get_column(dets[j]))
                if (v != 0.) H(row.at(d.repr[0]), j) += v;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> exact(H);
        REQUIRE(exact.info() == Eigen::Success);

        Option solver = {{"type", "xcdfci"}, {"xcdfci", {{"num_iterations", 150000},
            {"report_interval", 10000}, {"residual_threshold", 1e-8}, {"z_threshold", 0.},
            {"max_wavefunction_size", 4096}, {"verbose", 0}}}};
        XCDFCIProgram<1, 32>::wf_type wf;
        const auto result = sector::solve_block(h, solver, k, seeds[g], block, wf);
        REQUIRE(result.converged);
        REQUIRE(result.state_energies.size() == num_working_states);
        REQUIRE(result.state_residuals.size() == num_working_states);
        REQUIRE(h.get_shift() != 0.);
        Eigen::MatrixXd U;
        wf.compute_variational_energy(&U);
        Eigen::MatrixXd psi = Eigen::MatrixXd::Zero(dim, num_working_states);
        wf.loop([&](const auto &entry) {
            const Eigen::Map<const Eigen::RowVectorXd> x(entry.second.data(), num_working_states);
            if (x.isZero(0.)) return;
            REQUIRE(sym.determinant_irrep(entry.first) == g);
            psi.row(row.at(entry.first.repr[0])) = x * U;
        });
        CHECK((psi.transpose() * psi).isIdentity(1e-10));
        const Eigen::MatrixXd projected = psi.transpose() * H * psi;
        for (int i = 0; i < num_working_states; ++i)
        {
            CHECK(std::abs(projected(i, i) - result.state_energies[i]) < 1e-9);
            const double eta = (H * psi.col(i) - result.state_energies[i] * psi.col(i)).norm();
            CHECK(std::abs(eta - result.state_residuals[i]) < 1e-10);
            CHECK(eta <= result.residual_threshold + 1e-12);
            CHECK(std::abs(projected(i, i) - wf.get_variational_energy()[i] - h.get_shift()) < 1e-9);
        }

        // Compare complete clusters among the requested global roots. The
        // overlap must be orthogonal, regardless of signs or internal rotations.
        int roots = 0;
        for (int i = 0; i < k; ++i)
            if (ref.at("states").at(i).at("irrep") == block.irrep) ++roots;
        REQUIRE(roots > 0);
        REQUIRE(roots <= num_working_states);
        for (int i = 0; i < roots; )
        {
            int end = i + 1;
            while (end < dim && exact.eigenvalues()[end] - exact.eigenvalues()[i] < 1e-9) ++end;
            REQUIRE(end <= roots);
            const Eigen::MatrixXd overlap = exact.eigenvectors().middleCols(i, end - i).transpose()
                                            * psi.middleCols(i, end - i);
            CHECK((overlap.transpose() * overlap).isIdentity(1e-7));
            i = end;
        }
    }
}

TEST_CASE("Be Ag retains the degenerate pair with three targets and no extra work roots")
{
    const std::string dir = "regression_tests/quest/be/";
    const auto ref = option_from_file(dir + "reference.json");
    Option cfg = {{"num_states", 3}, {"max_memory", .004}, {"verbose", 0}};
    cfg["hamiltonian"]["molecule"] = {{"fcidump_path", dir + "FCIDUMP"}, {"symmetry", ref.at("symmetry")}};
    cfg["solver"] = {{"type", "xcdfci"}, {"symmetry_search", "all_sectors"},
        {"xcdfci", {{"num_iterations", 150000}, {"report_interval", 10000}, {"verbose", 0}}}};
    XCDFCIProgramDriver d;
    d.read_input(cfg);
    auto r = d.run_xcdfci<1>();
    REQUIRE(r.sectors.size() == 8);
    const auto &ag = r.sectors.front();
    REQUIRE(ag.working_states == 3);
    REQUIRE(ag.energies.size() == 3);
    REQUIRE(ag.converged);
    CHECK(r.state_spin_squared.empty());
    CHECK(ag.spin_squared.empty());
    CHECK(std::isnan(r.states.front().spin_squared));
    CHECK(r.spin_seconds == 0.);
    for (int i : {1, 2}) CHECK(std::abs(ag.energies[i] + 14.252495691136) < 1e-9);

    auto &num_working_states = cfg["solver"]["xcdfci"]["num_working_states"];
    for (Option bad : {Option(2), Option(33), Option(4.5)})
    {
        num_working_states = bad;
        CHECK_THROWS_AS(d.read_input(cfg), std::invalid_argument);
    }
    num_working_states = 9;
    cfg["observables"]["spin_squared"] = true;
    d.read_input(cfg);
    CHECK(d.bytes_per_value == 2 * 16 * sizeof(double));
    r = d.run_xcdfci<1>();
    REQUIRE(r.state_energies.size() == 3);
    REQUIRE(r.state_residuals.size() == 3);
    REQUIRE(r.state_spin_squared.size() == 3);
    REQUIRE(r.states.size() == 3);
    CHECK(r.states[0].assignment == "1^1Ag");
    // Only two components of the computed triplet P term enter the top three.
    CHECK(r.states[1].cluster_size == 3);
    CHECK(r.states[2].cluster_size == 3);
    for (const auto &block : r.sectors)
    {
        CHECK(block.working_states == std::min(9, ref["dimensions"][block.irrep].get<int>()));
        CHECK(block.energies.size() == 3);
        CHECK(block.residuals.size() == 3);
        CHECK(block.spin_squared.size() == 3);
    }
    for (int i = 0; i < 3; ++i)
    {
        CHECK(std::abs(r.states[i].energy - ref["states"][i]["energy_ha"].get<double>()) < 1e-9);
        CHECK(r.states[i].converged);
        CHECK(r.states[i].residual == r.state_residuals[i]);
        CHECK(std::abs(r.state_spin_squared[i] - (i == 0 ? 0. : 2.)) < 1e-7);
    }
}

TEST_CASE("XCDFCI checks stored Ritz residuals only at the interval and final iteration")
{
    using Program = XCDFCIProgram<1, 4>;
    using W = Program::wf_type;
    using Det = Program::det_type;
    Det::constuct_masks();
    // In the two-row trial space the Ritz values are -3 and -2. The
    // omitted third row gives residual norms 0.01 and 0.5 respectively.
    Fcidump integrals(6, 1, 1);
    auto &one = integrals.one_body_integral;
    one.assign(6, std::vector<double>(6));
    one[0][0] = -3.; one[2][2] = -2.;
    one[0][4] = one[4][0] = .01;
    one[2][4] = one[4][2] = .5;
    HamiltonianMolecule<1> molecule(integrals);
    Program::ham_type &h = molecule;
    h.apply_shift(-1.);
    W wf(128);
    wf.num_working_states = 2;
    W::wff_type initial, fragment;
    Det a, b;
    a.set_orbital(0);
    b.set_orbital(2);
    W::mapped_type x{};
    x[0] = 1.;
    initial.push_back(a, x);
    x[0] = .25; x[1] = 2.;
    initial.push_back(b, x);
    wf.update_coordinate(initial, h, fragment);
    REQUIRE(wf.size() == 3);
    Option cfg = {{"num_working_states", 2}, {"num_iterations", 5},
                  {"residual_check_interval", 3}, {"residual_threshold", .1}};
    XCDFCISolver<Program::ham_type, W> s(cfg, 2);
    double dx = 0.;
    CHECK_FALSE(s.check_convergence(wf, dx, W::wff_type{}, 1));
    CHECK(s.state_residuals.empty());
    CHECK_FALSE(s.check_convergence(wf, dx, W::wff_type{}, 3));
    REQUIRE(s.state_residuals.size() == 2);
    CHECK(std::abs(s.state_residuals[0] - .01) < 1e-12);
    CHECK(std::abs(s.state_residuals[1] - .5) < 1e-12);

    // A large update and an unconverged extra root do not block the target.
    XCDFCISolver<Program::ham_type, W> target(cfg, 1);
    CHECK(target.check_convergence(wf, dx, initial, 3));
    CHECK(target.state_residuals.size() == 1);
    CHECK(dx > 0.);

    // K = W = 1 on the same shifted trial state, with nonunit x and
    // a Z-only row. The physical residual is independent of stored scale.
    using Single = CDFCIProgram<1>::wf_type;
    Single single(128);
    Single::wff_type start, part;
    start.push_back(a, Single::mapped_type{2., 0.});
    single.update_coordinate(start, h, part);
    single.compute_variational_energy();
    single.set_scale(7.);
    W narrow(128);
    narrow.num_working_states = 1;
    W::wff_type one_column;
    one_column.push_back(a, W::mapped_type{2.});
    narrow.update_coordinate(one_column, h, fragment);
    Option settings = {{"num_iterations", 5}, {"residual_check_interval", 3},
                       {"residual_threshold", .001}, {"stopping_dx_threshold", 100.}};
    CDFCISolver<Program::ham_type, Single> ground(settings);
    settings.erase("stopping_dx_threshold");
    XCDFCISolver<Program::ham_type, W> excited(settings, 1);
    CHECK_FALSE(ground.check_convergence(single, dx, part, 1));
    CHECK(ground.state_residuals.empty());
    CHECK_FALSE(ground.check_convergence(single, dx, Single::wff_type{}, 3));
    CHECK_FALSE(excited.check_convergence(narrow, dx, W::wff_type{}, 3));
    REQUIRE(ground.state_residuals.size() == 1);
    REQUIRE(excited.state_residuals.size() == 1);
    CHECK(std::abs(ground.state_residuals[0] - .01) < 1e-12);
    CHECK(std::abs(ground.state_residuals[0] - excited.state_residuals[0]) < 1e-12);
    ground.residual_threshold = ground.state_residuals[0];
    CHECK(ground.check_convergence(single, dx, start, 5));
    settings["residual_threshold"] = .1;
    settings["stopping_dx_threshold"] = 0.;
    CDFCISolver<Program::ham_type, Single> fixed(settings);
    CHECK_FALSE(fixed.check_convergence(single, dx, start, 3));
    CHECK_FALSE(fixed.check_convergence(single, dx, start, 5));
    CHECK(fixed.converged);
    settings["residual_threshold"] = 0.;
    CHECK_THROWS_AS((CDFCISolver<Program::ham_type, Single>(settings)), std::invalid_argument);

    // Compression omits the third row, so the stored residuals vanish.
    // The last iteration checks even when the interval exceeds the budget.
    W compressed(128);
    compressed.num_working_states = 2;
    compressed.update_coordinate(initial, h, fragment, 100.);
    REQUIRE(compressed.size() == 2);
    cfg["z_threshold"] = 100.;
    cfg["residual_check_interval"] = 10;
    XCDFCISolver<Program::ham_type, W> truncated(cfg, 2);
    CHECK_FALSE(truncated.check_convergence(compressed, dx, W::wff_type{}, 1));
    CHECK(truncated.state_residuals.empty());
    CHECK(truncated.check_convergence(compressed, dx, initial, 5));
    REQUIRE(truncated.state_residuals.size() == 2);
    for (double eta : truncated.state_residuals) CHECK(eta < 1e-12);
    cfg["residual_check_interval"] = 0;
    CHECK_THROWS_AS((XCDFCISolver<Program::ham_type, W>(cfg, 1)), std::invalid_argument);
    cfg["residual_check_interval"] = 1;
    cfg["residual_threshold"] = -1.;
    CHECK_THROWS_AS((XCDFCISolver<Program::ham_type, W>(cfg, 1)), std::invalid_argument);
}

TEST_CASE("Ground and excited state solvers share the baseline on Be")
{
    const std::string path = "regression_tests/quest/be/";
    const auto ref = option_from_file(path + "reference.json");
    Option opt;
    opt["hamiltonian"]["molecule"] = {{"fcidump_path", path + "FCIDUMP"}, {"symmetry", ref.at("symmetry")}};
    opt["max_memory"] = 0.004;
    opt["verbose"] = 0;
    opt["observables"]["spin_squared"] = true;
    for (std::string type : {"cdfci", "xcdfci"})
    {
        const int k = type == "cdfci" ? 1 : 17;
        opt["num_states"] = k;
        opt["solver"] = {{"type", type}, {"symmetry_search", "all_sectors"},
            {type, {{"num_iterations", 150000}, {"report_interval", 10000}, {"residual_threshold", 1e-8}, {"verbose", 0}}}};
        Result r;
        if (k == 1)
        {
            CDFCIProgramDriver driver(opt);
            CDFCIProgram<1> program(driver.opt);
            r = program.run();
            CHECK(program.ham_ptr->get_shift() == 0);
        }
        else
        {
            XCDFCIProgramDriver driver;
            driver.read_input(opt);
            r = driver.run_xcdfci<1>();
        }
        REQUIRE(r.sectors.size() == 8);
        REQUIRE(r.states.size() == k);
        CHECK(r.converged);
        REQUIRE(r.state_residuals.size() == k);
        REQUIRE(r.state_spin_squared.size() == k);
        for (const auto &b : r.sectors) {
            CHECK(b.energies.size() == std::min(k, ref["dimensions"][b.irrep].get<int>()));
            REQUIRE(b.residuals.size() == b.energies.size());
            REQUIRE(b.spin_squared.size() == b.energies.size());
            for (double eta : b.residuals) CHECK(eta <= r.residual_threshold);
        }
        for (int i = 0; i < k; ++i)
        {
            CHECK(std::abs(r.states[i].energy - ref["states"][i]["energy_ha"].get<double>()) < 1e-7);
            const auto &state = r.states[i];
            CHECK(state.spin_squared == r.state_spin_squared[i]);
            CHECK(state.spin_squared == r.sectors.at(state.sector).spin_squared.at(state.local_index));
            CHECK(std::abs(state.spin_squared - ref["states"][i]["s2"].get<double>()) < 1e-7);
        }
    }
}

TEST_CASE("QUEST water keeps the same target states across selection thread counts")
{
    const std::string dir = "regression_tests/quest/h2o/";
    const auto ref = option_from_file(dir + "reference.json");
    Option cfg = {{"num_states", 2}, {"max_memory", .004}, {"verbose", 0}};
    cfg["hamiltonian"]["molecule"] = {{"fcidump_path", dir + "FCIDUMP"}, {"symmetry", ref.at("symmetry")}};
    cfg["observables"]["spin_squared"] = true;
    cfg["solver"] = {{"type", "xcdfci"}, {"symmetry_search", "all_sectors"},
        {"xcdfci", {{"num_working_states", 5}, {"num_iterations", 50000},
                    {"report_interval", 10000}, {"residual_threshold", 1e-7}, {"verbose", 0}}}};
    auto run = [&](int threads) {
        cfg["solver"]["xcdfci"]["coordinate_pick_threads"] = threads;
        XCDFCIProgramDriver driver;
        driver.read_input(cfg);
        CHECK(driver.bytes_per_value == 2 * 8 * sizeof(double));
        return driver.run_xcdfci<1>();
    };
    CHECK_THROWS_AS(run(-1), std::invalid_argument);
    const auto baseline = run(1);
    REQUIRE(baseline.converged);
    REQUIRE(baseline.sectors.size() == 4);
    REQUIRE(baseline.states.size() == 2);
    for (int i = 0; i < 2; ++i) {
        const auto &state = baseline.states[i];
        CHECK(state.irrep == ref["states"][i]["irrep"].get<std::string>());
        CHECK(std::abs(state.energy - ref["states"][i]["energy_ha"].get<double>()) < 1e-9);
        CHECK(std::abs(state.spin_squared - ref["states"][i]["s2"].get<double>()) < 1e-7);
    }
    for (int threads : {2, 0}) {
        CAPTURE(threads);
        const auto result = run(threads);
        REQUIRE(result.converged);
        REQUIRE(result.sectors.size() == baseline.sectors.size());
        for (size_t g = 0; g < result.sectors.size(); ++g) {
            const auto &block = result.sectors[g], &expected = baseline.sectors[g];
            CHECK(block.irrep == expected.irrep);
            CHECK(block.iterations == expected.iterations);
            CHECK(block.working_states == 5);
            REQUIRE(block.energies.size() == 2);
            REQUIRE(block.residuals.size() == 2);
            REQUIRE(block.spin_squared.size() == 2);
            for (int i = 0; i < 2; ++i) {
                CHECK(std::abs(block.energies[i] - expected.energies.at(i)) < 1e-11);
                CHECK(std::abs(block.residuals[i] - expected.residuals.at(i)) < 1e-11);
                CHECK(std::abs(block.spin_squared[i] - expected.spin_squared.at(i)) < 1e-11);
            }
        }
    }
}
