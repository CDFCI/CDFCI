// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License; see LICENSE in the project root.

#include "test.h"
#include "driver.h"
#include <map>

using symmetry::AbelianSymmetry;

TEST_CASE("Abelian orbital conventions and direct products")
{
    const std::map<std::string, std::vector<int>> molpro_to_pyscf = {
        {"C1", {0}}, {"Ci", {0, 1}}, {"Cs", {0, 1}}, {"C2", {0, 1}},
        {"C2v", {0, 2, 3, 1}}, {"C2h", {0, 2, 3, 1}}, {"D2", {0, 3, 2, 1}},
        {"D2h", {0, 7, 6, 1, 5, 2, 3, 4}}
    };
    for (const auto &[group, ids] : molpro_to_pyscf)
    {
        CAPTURE(group);
        const int order = ids.size();
        std::vector<int> labels;
        for (int i = 1; i <= order; ++i) labels.push_back(i);
        AbelianSymmetry molpro(group, "molpro", labels, order);
        AbelianSymmetry pyscf(group, "pyscf", ids, order);
        REQUIRE(molpro.group().order == order);
        for (int i = 0; i < order; ++i)
        {
            CHECK(molpro.orbital_irrep(i) == ids[i]);
            CHECK(pyscf.orbital_irrep(i) == ids[i]);
            CHECK_FALSE(molpro.irrep_name(i).empty());
            CHECK(symmetry::product(i, i) == 0);
            CHECK(symmetry::product(i, 0) == i);
        }
    }
}

TEST_CASE("Determinants use occupied spin orbitals across word boundaries")
{
    constexpr int width = Determinant<2>::det_size;
    std::vector<int> labels(width + 2, 0);
    labels[0] = labels[1] = 1;
    labels[width - 1] = 2;
    labels[width] = 3;
    AbelianSymmetry sym("C2v", "pyscf", labels, labels.size());
    Determinant<2> det;
    CHECK(sym.determinant_irrep(det) == 0);
    det.set_orbital(0);
    det.set_orbital(1);
    CHECK(sym.determinant_irrep(det) == 0);
    det.set_orbital(width - 1);
    CHECK(sym.irrep_name(sym.determinant_irrep(det)) == "B1");
    det.set_orbital(width);
    CHECK(sym.irrep_name(sym.determinant_irrep(det)) == "A2");
    det.set_orbital(width + 2);
    CHECK_THROWS_AS(sym.determinant_irrep(det), std::out_of_range);
}

TEST_CASE("Symmetry is opt-in and rejects ambiguous inputs")
{
    CHECK_THROWS_AS(AbelianSymmetry("C3v", "pyscf", {0}, 1), std::invalid_argument);
    CHECK_THROWS_AS(AbelianSymmetry("Ci", "auto", {1}, 1), std::invalid_argument);
    CHECK_THROWS_AS(AbelianSymmetry("Ci", "pyscf", {}, 2), std::invalid_argument);
    CHECK_THROWS_AS(AbelianSymmetry("Ci", "pyscf", {0}, 2), std::invalid_argument);
    CHECK_THROWS_AS(AbelianSymmetry("Ci", "pyscf", {2}, 1), std::invalid_argument);
    CHECK_THROWS_AS(AbelianSymmetry("Ci", "molpro", {0}, 1), std::invalid_argument);

    Option input = {{"hamiltonian", {{"molecule", {{"fcidump_path", "regression_tests/quest/bh/FCIDUMP"}}}}}};
    CDFCIProgramDriver driver(input);
    CHECK_FALSE(Hamiltonian<1>::init(driver.opt["hamiltonian"])->spatial_symmetry.has_value());
    input["hamiltonian"]["molecule"]["symmetry"] = {{"enabled", false}};
    driver.read_input(input);
    CHECK_FALSE(Hamiltonian<1>::init(driver.opt["hamiltonian"])->spatial_symmetry.has_value());
    input["hamiltonian"]["molecule"]["symmetry"]["enabled"] = true;
    CHECK_THROWS_AS(driver.read_input(input), std::invalid_argument);
    input["hamiltonian"]["molecule"]["symmetry"]["point_group"] = "C2v";
    CHECK_THROWS_AS(driver.read_input(input), std::invalid_argument);
    input["hamiltonian"]["molecule"]["symmetry"]["orbsym_convention"] = "pyscf";
    driver.read_input(input);
    REQUIRE(Hamiltonian<1>::init(driver.opt["hamiltonian"])->spatial_symmetry.has_value());
    input["hamiltonian"]["molecule"]["symmetry"]["enabled"] = false;
    driver.read_input(input);
    CHECK_FALSE(Hamiltonian<1>::init(driver.opt["hamiltonian"])->spatial_symmetry.has_value());
    input["hamiltonian"]["molecule"]["symmetry"]["enabled"] = true;
    input["hamiltonian"]["type"] = "hubbard_k";
    CHECK_THROWS_AS(driver.read_input(input), std::invalid_argument);
}

TEST_CASE("QUEST active spaces reproduce PySCF sectors and block spectra")
{
    using Det = Determinant<1>;
    Det::constuct_masks();
    for (std::string molecule : {"h2o", "bh", "be", "n2"})
    {
        CAPTURE(molecule);
        const auto dir = "regression_tests/quest/" + molecule + "/";
        const auto ref = option_from_file(dir + "reference.json");
        Option input;
        input["hamiltonian"]["molecule"] = {{"fcidump_path", dir + "FCIDUMP"},
                                             {"symmetry", ref.at("symmetry")}};
        CDFCIProgramDriver driver(input);
        auto h = Hamiltonian<1>::init(driver.opt.at("hamiltonian"));
        REQUIRE(h->spatial_symmetry.has_value());
        const auto &sym = *h->spatial_symmetry;
        REQUIRE(h->nelec == ref.at("nelec").get<int>());
        REQUIRE(h->norb == 2 * ref.at("norb").get<int>());
        REQUIRE(h->ms2 == 0);
        for (int p = 0; p < h->norb; ++p)
            CHECK(sym.orbital_irrep(p) == ref.at("orbsym").at(p / 2).get<int>());

        // Enumerate the full Ms=0 space independently of H connectivity.
        std::map<std::string, std::vector<Det>> blocks;
        REQUIRE(h->norb <= 18);
        for (size_t bits = 0; bits < (size_t{1} << h->norb); ++bits)
        {
            constexpr size_t alpha_mask = ~size_t{0} / 3; // even bits in the interleaved basis
            if (POPCOUNT(bits) != h->nelec || POPCOUNT(bits & alpha_mask) != h->nelec / 2) continue;
            Det det;
            det.repr[0] = bits;
            blocks[std::string(sym.irrep_name(sym.determinant_irrep(det)))].push_back(det);
        }
        REQUIRE(blocks.size() == ref.at("dimensions").size());
        std::vector<double> spectrum;
        double max_error = 0;
        size_t matched = 0;
        for (auto &[name, dets] : blocks)
        {
            CAPTURE(name);
            REQUIRE(dets.size() == ref.at("dimensions").at(name).get<size_t>());
            std::unordered_map<size_t, int> row;
            for (size_t i = 0; i < dets.size(); ++i) row.emplace(dets[i].repr[0], i);
            Eigen::MatrixXd block = Eigen::MatrixXd::Zero(dets.size(), dets.size());
            for (size_t j = 0; j < dets.size(); ++j)
                for (const auto &[target, value] : h->get_column(dets[j]))
                {
                    if (std::abs(value) < 1e-12) continue;
                    // A missing row indicates a forbidden inter-block coupling.
                    block(row.at(target.repr[0]), j) += value;
                }
            REQUIRE(block.isApprox(block.transpose(), 1e-12));
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(block, Eigen::EigenvaluesOnly);
            REQUIRE(solver.info() == Eigen::Success);
            for (double energy : solver.eigenvalues()) spectrum.push_back(energy);
            int root = 0;
            for (const auto &state : ref.at("states"))
                if (state.at("irrep") == name)
                {
                    REQUIRE(root < solver.eigenvalues().size());
                    const double error = solver.eigenvalues()[root++] - state.at("energy_ha").get<double>();
                    max_error = std::max(max_error, std::abs(error));
                    ++matched;
                }
        }
        // Also check global ordering without assuming a unique order inside a multiplet.
        const auto &states = ref.at("states");
        REQUIRE(matched == states.size());
        REQUIRE(matched >= 16);
        std::sort(spectrum.begin(), spectrum.end());
        for (size_t i = 0; i < matched; ++i)
            CHECK(std::abs(spectrum.at(i) - states.at(i).at("energy_ha").get<double>()) < 1e-9);
        CHECK(spectrum.at(matched) - spectrum.at(matched - 1) > 1e-9);
        std::cout << molecule << " max |E - PySCF| = " << max_error << " Ha\n";
        CHECK(max_error < 1e-9);
    }
}

TEST_CASE("Ritz vectors normalize the stored columns, independent of scale and capacity")
{
    Eigen::MatrixXd U;
    CDFCIProgram<1>::wf_type single;
    CHECK_THROWS_AS(single.compute_variational_energy(&U), std::runtime_error);
    single.set_global_scalars(4., -12., 5.);
    single.compute_variational_energy(&U);
    REQUIRE(U.rows() == 1);
    REQUIRE(U.cols() == 1);
    CHECK(U(0, 0) == 0.5);
    CHECK(single.get_variational_energy() == -3.);

    using W = XCDFCIProgram<1, 32>::wf_type;
    W wf;
    for (int k : {1, 2, 17, 32})
    {
        CAPTURE(k);
        wf.num_working_states = k;
        // Nonorthogonal columns with a known positive spectrum. Inactive
        // entries must never participate in either generalized eigensolve.
        Eigen::MatrixXd X = 2. * Eigen::MatrixXd::Identity(k, k);
        if (k > 1) X.diagonal(1).setConstant(0.5);
        const Eigen::VectorXd energies = Eigen::VectorXd::LinSpaced(k, 1., double(k));
        const Eigen::MatrixXd A = X.transpose() * energies.asDiagonal() * X;
        const Eigen::MatrixXd B = X.transpose() * X;
        W::data_matrix_type xx, xz;
        xx.fill(std::numeric_limits<double>::quiet_NaN());
        xz.fill(std::numeric_limits<double>::quiet_NaN());
        for (int j = 0; j < k; ++j)
            for (int i = 0; i < k; ++i)
            {
                xx[i + W::STATE_CAPACITY * j] = B(i, j);
                xz[i + W::STATE_CAPACITY * j] = A(i, j);
            }
        wf.set_global_scalars(xx, xz, 3.);
        const auto values_only = wf.get_variational_energy();
        wf.compute_variational_energy(&U);
        REQUIRE(U.rows() == k);
        REQUIRE(U.cols() == k);
        const auto values = wf.get_variational_energy();
        for (int i = 0; i < k; ++i)
        {
            CHECK(std::abs(values_only[i] - values[i]) < 1e-12);
            CHECK(std::abs(values[i] - energies[i]) < 1e-12);
        }
        CHECK((A * U - B * U * energies.asDiagonal()).norm() < 1e-10 * (A * U).norm());
        CHECK((U.transpose() * B * U).isIdentity(1e-10));
        const Eigen::MatrixXd psi = X * U;
        CHECK((psi.transpose() * psi).isIdentity(1e-10));
        const Eigen::MatrixXd projected = psi.transpose() * energies.asDiagonal() * psi;
        CHECK(projected.isApprox(energies.asDiagonal().toDenseMatrix(), 1e-10));

        // Shift every root below zero. The nondegenerate states may change sign.
        const double shift = energies[k - 1] + 1.;
        wf.apply_energy_shift(shift);
        wf.compute_variational_energy(&U);
        const Eigen::MatrixXd overlap = psi.transpose() * (X * U);
        CHECK(overlap.cwiseAbs().isIdentity(1e-10));
        for (int i = 0; i < k; ++i)
            CHECK(std::abs(wf.get_variational_energy()[i] + shift - energies[i]) < 1e-10);
    }
}

TEST_CASE("Ritz extraction rejects dependent columns and non-finite input")
{
    using W = XCDFCIProgram<1, 2>::wf_type;
    W wf;
    Eigen::MatrixXd U;
    wf.set_xx(W::data_matrix_type{1., 1., 1., 1.});
    CHECK_THROWS_AS(wf.compute_variational_energy(&U), std::runtime_error);
    wf.set_xx(W::data_matrix_type{1., 0., 0., 1.});
    wf.set_xz(W::data_matrix_type{1., 0., 0., std::numeric_limits<double>::infinity()});
    CHECK_THROWS_AS(wf.compute_variational_energy(&U), std::runtime_error);
}

TEST_CASE("XCDFCI active columns, compressed updates and initial reference bounds")
{
    using Program = XCDFCIProgram<1, 32>;
    using W = Program::wf_type;
    using Det = Program::det_type;
    Det::constuct_masks();
    Option config = {{"verbose", 0}};
    HamiltonianMolecule<1> be(Option{{"fcidump_path", "regression_tests/quest/be/FCIDUMP"}});
    XCDFCISolver<Program::ham_type, W> solver(config, 17);
    CHECK_THROWS_AS(solver.get_ref_det_vec(be, 17), std::invalid_argument);
    CHECK_THROWS_AS(solver.get_ref_det_vec(be, 33), std::invalid_argument);

    HamiltonianMolecule<1> molecule(Option{{"fcidump_path", "regression_tests/quest/h2o/FCIDUMP"}});
    Program::ham_type &h = molecule;
    const auto refs = solver.get_ref_det_vec(h, 32);
    REQUIRE(refs.size() == 32);
    for (int states : {17, 32})
    for (double threshold : {0.0, 0.05})
    {
        CAPTURE(states);
        CAPTURE(threshold);
        W wf(4096);
        wf.num_working_states = states;
        W::wff_type picked, fragment;
        for (int step = 0; step < 3; ++step)
        {
            picked.clear();
            for (int row = 0; row < 3; ++row)
            {
                W::mapped_type change{};
                for (int i = 0; i < states; ++i)
                    change[i] = ((i + 1) * (row + 1) % 13 - step) * (step == 2 ? -0.013 : 0.01);
                picked.push_back(refs[row + step], change);
            }
            wf.update_coordinate(picked, h, fragment, threshold);
            W::data_matrix_type xx{}, xz{};
            wf.loop([&](const auto &entry) {
                const auto &v = entry.second;
                for (int j = 0; j < states; ++j)
                    for (int i = 0; i < states; ++i)
                    {
                        xx[i + 32 * j] += v[i] * v[j];
                        xz[i + 32 * j] += v[i] * v[32 + j];
                    }
            });
            const auto actual_xx = wf.get_xx(), actual_xz = wf.get_xz();
            for (size_t i = 0; i < xx.size(); ++i)
            {
                REQUIRE(std::abs(static_cast<double>(actual_xx[i]) - xx[i]) < 1e-11);
                REQUIRE(std::abs(static_cast<double>(actual_xz[i]) - xz[i]) < 1e-11);
            }
        }
    }
}
