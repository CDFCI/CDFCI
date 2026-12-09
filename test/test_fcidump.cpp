// Copyright (c) 2019-2026, CDFCI Developers and Contributors
// Licensed under the BSD 3-Clause License; see LICENSE in the project root.

#include "test.h"
#include "hamiltonian.h"
#include "program.h"
#include "tools.h"
#include <filesystem>
#include <map>
#include <set>
#include <cstring>

namespace
{
    using Entry   = std::array<Orbital, 4>;
    using Entries = std::map<Entry, double>;

    struct Record
    {
        double value;
        int    p, q, r, s; // One-based chemists' indices, as in FCIDUMP.
    };

    // A distinct locale with classic numeric rules forces the fallback reader.
    struct ClassicNumericPunctuation : std::numpunct<char> {};
    struct ScopedInputLocale
    {
        std::locale previous = std::locale();
        explicit ScopedInputLocale(bool fallback)
        {
            std::locale::global(fallback
                ? std::locale(std::locale::classic(), new ClassicNumericPunctuation)
                : std::locale::classic());
        }
        ~ScopedInputLocale() { std::locale::global(previous); }
    };

    struct Fixture
    {
        std::filesystem::path directory = std::filesystem::temp_directory_path() /
                                          ("cdfci-integrals-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

        Fixture() { std::filesystem::create_directory(directory); }
        ~Fixture() { std::filesystem::remove_all(directory); }

        std::string write_header(const std::string &header,
                                 const std::string &body = "\n0.25 0 0 0 0\n")
        {
            const auto path = directory / "header.FCIDUMP";
            std::ofstream output(path);
            output << header << body;
            return path.string();
        }

        std::string write(const std::vector<Record> &records, bool uhf = false)
        {
            const auto    path = directory / (uhf ? "uhf.FCIDUMP" : "rhf.FCIDUMP");
            std::ofstream f(path);
            f << "&FCI NORB=" << (uhf ? 6 : 3) << ", NELEC=2, MS2=0,\n"
              << "ORBSYM=" << (uhf ? "1,1,1,1,1,1" : "1,1,1")
              << "\nUHF=" << (uhf ? ".TRUE." : ".FALSE.") << ",\n&END\n";
            f << std::setprecision(17);
            for (const auto &record : records)
                f << record.value << " " << record.p << " " << record.q << " "
                  << record.r << " " << record.s << "\n";
            return path.string();
        }
    };

    Fcidump reference_rhf(const std::vector<Record> &records)
    {
        Fcidump fci(6, 2, 0, std::vector<int>(6, 1));
        fci.core_energy = 0;
        fci.one_body_integral.resize(6, std::vector<double>(6, 0));
        // Retain the old reader's explicit expansion as a comparison backend.
        for (const auto &x : records)
        {
            if (x.p && x.q && x.r && x.s)
            {
                fci.rhf_insert_two_body_(x.p, x.r, x.q, x.s, x.value);
                fci.rhf_insert_two_body_(x.p, x.s, x.q, x.r, x.value);
                fci.rhf_insert_two_body_(x.q, x.r, x.p, x.s, x.value);
                fci.rhf_insert_two_body_(x.q, x.s, x.p, x.r, x.value);
            }
            else if (x.q)
            {
                for (int spin = 0; spin < 2; ++spin)
                {
                    fci.one_body_integral[2 * x.p - 2 + spin][2 * x.q - 2 + spin] = x.value;
                    fci.one_body_integral[2 * x.q - 2 + spin][2 * x.p - 2 + spin] = x.value;
                }
            }
            else if (x.p)
            {
                fci.orbital_energy.insert({2 * x.p - 2, x.value});
                fci.orbital_energy.insert({2 * x.p - 1, x.value});
            }
            else
                fci.core_energy = x.value;
        }
        return fci;
    }

    Entries entries(const Fcidump &fci)
    {
        Entries result;
        size_t  visits = 0;
        fci.for_each_two_body_integral([&](int i, int j, int a, int b, double value)
                                       {
        ++visits;
        result.emplace(Entry{i, j, a, b}, value); });
        CHECK(visits == result.size()); // Repeated orbital indices must not emit duplicates.
        return result;
    }

    void compare_integrals(const Fcidump &actual, const Fcidump &expected)
    {
        CHECK(actual.norb == expected.norb);
        CHECK(actual.nelec == expected.nelec);
        CHECK(actual.ms2 == expected.ms2);
        CHECK(actual.uhf == expected.uhf);
        CHECK(actual.core_energy == expected.core_energy);
        CHECK(actual.one_body_integral == expected.one_body_integral);
        CHECK(actual.orbital_energy == expected.orbital_energy);
        CHECK(entries(actual) == entries(expected));
        for (int i = 0; i < actual.norb; ++i)
            for (int j = 0; j < actual.norb; ++j)
                for (int a = 0; a < actual.norb; ++a)
                    for (int b = 0; b < actual.norb; ++b)
                    {
                        CHECK(actual.get_two_body_integral(i, j, a, b) == expected.get_two_body_integral(i, j, a, b));
                        CHECK(actual.has_two_body_integral(i, j, a, b) == expected.has_two_body_integral(i, j, a, b));
                    }
    }

    std::vector<Record> sparse_records()
    {
        return {{0.0, 3, 2, 2, 1}, {0.9, 2, 3, 1, 2}, // A first zero must win.
                {0.75, 3, 3, 1, 1},
                {1.25, 1, 1, 3, 3}, // First duplicate wins.
                {-0.5, 3, 1, 2, 1},
                {1e-16, 2, 2, 2, 1},
                {0.25, 1, 1, 1, 1},
                {0.125, 3, 3, 3, 3},
                {-1.0, 1, 1, 0, 0},
                {0.01, 2, 1, 0, 0},
                {0.5, 1, 0, 0, 0},
                {1.5, 0, 0, 0, 0}};
    }
}

TEST_CASE("connected UHF diagonals handle excitations across determinant words")
{
    // Spin-dependent one- and two-body terms catch indexing errors at bit 64.
    constexpr int orbitals = 68;
    Fcidump fci(orbitals, 4, 0, std::vector<int>(orbitals, 1), true);
    fci.core_energy = 1.25;
    fci.one_body_integral.assign(orbitals, std::vector<double>(orbitals, 0));
    for (int i = 0; i < orbitals; ++i) {
        fci.one_body_integral[i][i] = -0.03 * (i + 1);
        for (int j = i + 1; j < orbitals; ++j) {
            fci.insert_two_body_(i, j, i, j, 0.001 * (i + 2 * j + 1));
            if (i % 2 == j % 2)
                fci.insert_two_body_(i, j, j, i, 0.0002 * (2 * i + j + 1));
        }
    }
    Determinant<2>::constuct_masks();
    HamiltonianMolecule<2> ham(fci);
    Determinant<2> parent;
    for (int i : {0, 3, 62, 65}) parent.set_orbital(i);
    for (double shift : {0.0, 7.25}) {
        ham.apply_shift(shift);
        const auto parent_diagonal = ham.get_diagonal(parent);
        for (const auto &excitations : std::vector<std::vector<std::pair<int, int>>>{
                {}, {{0, 66}}, {{65, 1}}, {{62, 64}, {65, 67}},
                {{0, 66}, {65, 1}}, {{0, 2}, {3, 5}, {65, 67}}}) {
            auto target = parent;
            for (const auto &move : excitations) {
                target.clear_orbital(move.first);
                target.set_orbital(move.second);
            }
            CHECK(ham.get_connected_diagonal(parent, target, parent_diagonal) ==
                  doctest::Approx(ham.get_diagonal(target)).epsilon(1e-13));
        }
        // Different particle counts also use the direct fallback.
        auto target = parent;
        target.clear_orbital(0);
        CHECK(ham.get_connected_diagonal(parent, target, parent_diagonal) == ham.get_diagonal(target));
    }
}

TEST_CASE("packed RHF preserves sparse entries, zeroes, duplicates and tiny integrals")
{
    Fixture    fixture;
    const auto records = sparse_records();
    Fcidump    packed(fixture.write(records));
    const auto reference = reference_rhf(records);
    CHECK(packed.uses_packed_rhf_integrals());
    CHECK(packed.two_body_integral.empty());
    CHECK(packed.orbital_symmetries == reference.orbital_symmetries);
    compare_integrals(packed, reference);
    CHECK(packed.get_two_body_integral(0, 2, 0, 2) == 0.0); // Missing.
    CHECK(packed.get_two_body_integral(0, 1, 1, 0) == 0.0); // Spin forbidden.
    auto copy = packed;
    compare_integrals(copy, reference);
}

TEST_CASE("packed RHF covers every spatial quartet and repeated-index symmetry")
{
    Fixture             fixture;
    std::vector<Record> records;
    for (int p = 1; p <= 3; ++p)
        for (int q = 1; q <= 3; ++q)
            for (int r = 1; r <= 3; ++r)
                for (int s = 1; s <= 3; ++s)
                    records.push_back({double(1000 * p + 100 * q + 10 * r + s), p, q, r, s});
    records.push_back({0, 0, 0, 0, 0});
    Fcidump packed(fixture.write(records));
    compare_integrals(packed, reference_rhf(records));
}

TEST_CASE("spatial RHF traversal matches expanded alpha-spin entries in order")
{
    Fixture fixture;
    const auto records = sparse_records();
    Fcidump fci(fixture.write(records));
    using SpatialEntry = std::pair<Entry, double>;
    std::vector<SpatialEntry> actual, expected;
    fci.for_each_rhf_spatial_integral([&](int i, int j, int a, int b, double value)
    {
        actual.push_back({{i, j, a, b}, value});
    });
    fci.for_each_two_body_integral([&](int i, int j, int a, int b, double value)
    {
        if ((i | j | a | b) % 2 == 0)
            expected.push_back({{i / 2, j / 2, a / 2, b / 2}, value});
    });
    CHECK(actual == expected);
}

TEST_CASE("header sizing and full loading share exact parameter parsing")
{
    Fixture fixture;
    struct Example { std::string header; int norb, nelec, ms2; bool uhf; };
    for (bool fallback : {false, true})
    {
        ScopedInputLocale locale(fallback);
        for (const auto &example : std::vector<Example>{
            {"&FCI NORB=3, NELEC=2, MS2=0, ORBSYM=1,2,3, /", 6, 2, 0, false},
            {"&fci\tNoRb=+3, NeLeC=+2, mS2=-2, uhf=.false., &end", 6, 2, -2, false},
            {"&FCIDUMP NORB=3 NELEC=2 MS2=2 ISYM=0 /", 6, 2, 2, false},
            {"! ignored NORB=999\n&FCI\r\nNORB=3, ! NELEC=999\nNELEC=2,\nMS2=0,\nORBSYM=1 2\n3,\n&END", 6, 2, 0, false},
            {"&FCI NORB=6, NELEC=2, MS2=0, UHF=TRUE, ORBSYM=1,1,2,2,3,3 /", 6, 2, 0, true},
            {"&FCI NORB=3, NELEC=3, MS2=1, UHF=.TRUE. /", 3, 3, 1, true},
            {"&FCI NORB=2, NELEC=0, MS2=0 /", 4, 0, 0, false}})
        {
            INFO("header=" << example.header << " fallback=" << fallback);
            const auto path = fixture.write_header(example.header);
            const Fcidump fci(path);
            CHECK(Fcidump::read_norb(path) == example.norb);
            CHECK(fci.norb == example.norb);
            CHECK(fci.nelec == example.nelec);
            CHECK(fci.ms2 == example.ms2);
            CHECK(fci.uhf == example.uhf);
            CHECK(fci.core_energy == 0.25);
            if (example.header.find("ORBSYM") != std::string::npos)
                CHECK(fci.orbital_symmetries == std::vector<int>{1, 1, 2, 2, 3, 3});
            else CHECK(fci.orbital_symmetries.empty());
        }
        // A terminator at physical EOF needs no final newline or body record.
        const auto path = fixture.write_header("&FCI NORB=2, NELEC=2, MS2=0 &END", "");
        CHECK(Fcidump::read_norb(path) == 4);
        CHECK(Fcidump{path}.core_energy == 0.0);
    }
}

TEST_CASE("malformed header fields and impossible dimensions fail before integral allocation")
{
    Fixture fixture;
    for (const std::string parameters : {
        "XNORB=3, NELEC=2, MS2=0", "NORB=3junk, NELEC=2, MS2=0",
        "NORB=3, NELEC=2junk, MS2=0", "NORB=3, NELEC=2, MS2=0junk",
        "NORB=3, NORB=4, NELEC=2, MS2=0", "NORB=3, NELEC=2, MS2=0, UHF=.MAYBE.",
        "NORB=3, NELEC=2, MS2=0, UHF=", "NORB=3, NELEC=2, MS2=0, ORBSYM=",
        "NORB=3, NELEC=2, MS2=0, ORBSYM=1,2", "NORB=3, NELEC=2, MS2=0, ORBSYM=1,2,3,4",
        "NORB=3, NELEC=2, MS2=0, ORBSYM=1,2X,3", "NORB=3, NELEC=2, MS2=0, ORBSYM=1,,3",
        "NORB=3, NELEC=2, MS2=0, ORBSYM=1,2147483648,3", "NORB=3, NELEC=2, MS2=0, ORBSYM=-1,2,3",
        "NORB=0, NELEC=0, MS2=0", "NORB=-1, NELEC=2, MS2=0",
        "NORB=3, NELEC=-1, MS2=1", "NORB=3, NELEC=7, MS2=1",
        "NORB=3, NELEC=3, MS2=0", "NORB=3, NELEC=2, MS2=4",
        "NORB=3, NELEC=6, MS2=2", "NORB=3, NELEC=2, MS2=-2, UHF=TRUE",
        "NORB=2147483648, NELEC=2, MS2=0, UHF=TRUE",
        "NORB=3, NELEC=2147483648, MS2=0", "NORB=3, NELEC=2, MS2=2147483648",
        "NORB=3, NELEC=2, MS2=-2147483648", "NORB=3, NELEC=2147483647, MS2=2147483647",
        "NORB=1073741824, NELEC=2, MS2=0", "NORB=1000000000, NELEC=2, MS2=0",
        "NORB=2147483647, NELEC=2, MS2=0, UHF=TRUE",
        "NORB=1000000, NELEC=2, MS2=0", "NORB=100000, NELEC=2, MS2=0"})
    {
        INFO("parameters=" << parameters);
        const auto path = fixture.write_header("&FCI\n" + parameters + "\n&END");
        // Stop before full loading if the sizing probe ever accepts an invalid
        // size; this keeps huge-dimension regressions from attempting allocation.
        REQUIRE_THROWS(Fcidump::read_norb(path));
        CHECK_THROWS_AS(Fcidump{path}, std::invalid_argument);
    }
    for (const std::string header : {
        "&WRONG NORB=3 NELEC=2 MS2=0 /", "&FCI NORB=3 NELEC=2 MS2=0",
        "&FCI NORB=3 NELEC=2 MS2=0 / discarded text", "&FCI NORB=3NELEC=2 MS2=0 /"})
    {
        INFO("header=" << header);
        const auto path = fixture.write_header(header, "");
        // Stop before full loading if the sizing probe ever accepts an invalid
        // size; this keeps huge-dimension regressions from attempting allocation.
        REQUIRE_THROWS(Fcidump::read_norb(path));
        CHECK_THROWS_AS(Fcidump{path}, std::invalid_argument);
    }
}

TEST_CASE("molecular dimensions fit determinant storage and HF fills the requested spin sector")
{
    Fixture fixture;
    for (int ms2 : {-2, 0, 2})
    {
        const auto path = fixture.write_header("&FCI NORB=3, NELEC=2, MS2=" + std::to_string(ms2) + " /");
        Fcidump fci(path);
        HamiltonianMolecule<1> ham(fci);
        const auto occupied = ham.get_hartree_fock().get_occupied_orbitals();
        CHECK(occupied.size() == 2);
        CHECK(std::count_if(occupied.begin(), occupied.end(), [](int orb) { return orb % 2 == 0; }) == (2 + ms2) / 2);
        CHECK(std::count_if(occupied.begin(), occupied.end(), [](int orb) { return orb % 2 != 0; }) == (2 - ms2) / 2);
    }
    Fcidump small(fixture.write_header("&FCI NORB=3 NELEC=2 MS2=0 /"));
    HamiltonianMolecule<1> one_word(small);
    auto &one_base = static_cast<Hamiltonian<1> &>(one_word);
    one_base.norb = 64;
    one_base.nelec = 2;
    one_base.ms2 = 0;
    CHECK_NOTHROW(one_word.validate_option());
    one_base.norb = 65;
    CHECK_THROWS_AS(one_word.validate_option(), std::invalid_argument);
    Fcidump too_wide(65, 2, 0);
    CHECK_THROWS_AS(HamiltonianMolecule<1>{too_wide}, std::invalid_argument);
    HamiltonianMolecule<2> two_words(small);
    auto &two_base = static_cast<Hamiltonian<2> &>(two_words);
    two_base.norb = 128;
    two_base.nelec = 128;
    two_base.ms2 = 0;
    CHECK_NOTHROW(two_words.validate_option());
    two_base.norb = 129;
    CHECK_THROWS_AS(two_words.validate_option(), std::invalid_argument);
    two_base.norb = 128;
    two_base.ms2 = 2;
    CHECK_THROWS_AS(two_words.validate_option(), std::invalid_argument);

    // A malformed body makes the early capacity check observable.
    const auto oversized_path = fixture.write_header("&FCI NORB=33 NELEC=2 MS2=0 /", "\nBROKEN_RECORD\n");
    try {
        HamiltonianMolecule<1> oversized(Option{{"fcidump_path", oversized_path}, {"verbose", 0}});
        FAIL("oversized typed Hamiltonian was accepted");
    } catch (const std::invalid_argument &error) {
        CHECK(std::string(error.what()).find("determinant storage capacity") != std::string::npos);
    }
    CHECK_THROWS_AS(Fcidump(oversized_path, 64), std::invalid_argument);

    const auto path = fixture.write_header("&FCI NORB=6 NELEC=2 MS2=0 UHF=TRUE /", "\n-0.1 1 0 0 0\n");
    Fcidump incomplete(path);
    HamiltonianMolecule<1> ham(incomplete);
    CHECK_THROWS_AS(ham.get_hartree_fock(), std::invalid_argument);
}

TEST_CASE("numeric readers preserve valid values and reject malformed records across token boundaries")
{
    Fixture fixture;
    const auto path = fixture.directory / "numeric-input";
    const std::vector<std::string> values = {
        "+1.2345678901234567E-12", "-0", "+0", ".5", "-.5", "+1.",
        "2.2250738585072014e-308", "4.9406564584124654e-324", "1e-400", "-1e-400",
        "1.7976931348623157e308", "9007199254740993", "1.00000000000000011102230246251565404236316680908203125"};
    auto bits = [](double value)
    {
        uint64_t result;
        std::memcpy(&result, &value, sizeof(result));
        return result;
    };
    std::string valid;
    for (const auto &value : values)
        valid += " \t" + value + "\n+01\r\n002\v3\f+1 ";
    for (bool fallback : {false, true})
    {
        ScopedInputLocale locale(fallback);
        for (const auto &suffix : {std::string(), std::string("+0.25+1 +2 +3 +1"),
                                   std::string("1e-400+1 2 3 1"), std::string("1.25 1 2 3"),
                                   std::string("1e400 1 2 3 1"), std::string("nan 1 2 3 1"),
                                   std::string("inf 1 2 3 1"), std::string("+-1 1 2 3 1"),
                                   std::string("1.0 99999999999999 2 3 1"), std::string("1e+ 1 2 3 1"),
                                   std::string("1.25 1 2 3 1garbage")})
        {
            { std::ofstream output(path); output << valid << suffix; }
            for (size_t buffer_size : {size_t(1), size_t(2), size_t(7), size_t(31), size_t(1 << 20)})
            {
                INFO("fallback=" << fallback << " suffix=" << suffix << " buffer_size=" << buffer_size);
                std::ifstream input(path), reference(path);
                cdfci_fcidump_detail::IntegralReader reader(input, buffer_size);
                for (;;)
                {
                    reference >> std::ws;
                    const bool clean_eof = reference.eof();
                    double actual_value = 0, expected_value = 0;
                    Entry actual{}, expected{};
                    const bool expected_ok = static_cast<bool>(reference >> expected_value >> expected[0] >> expected[1] >> expected[2] >> expected[3]);
                    if (!expected_ok && !clean_eof)
                    {
                        CHECK_THROWS_AS(reader.read(actual_value, actual[0], actual[1], actual[2], actual[3]), std::invalid_argument);
                        break;
                    }
                    const bool actual_ok = reader.read(actual_value, actual[0], actual[1], actual[2], actual[3]);
                    CHECK(actual_ok == expected_ok);
                    if (!expected_ok || !actual_ok) break;
                    CHECK(bits(actual_value) == bits(expected_value));
                    CHECK(actual == expected);
                }
            }
        }
        std::ifstream bad_input(path);
        bad_input.setstate(std::ios::badbit);
        cdfci_fcidump_detail::IntegralReader bad_reader(bad_input);
        double value;
        Entry indices{};
        CHECK_THROWS(bad_reader.read(value, indices[0], indices[1], indices[2], indices[3]));
    }
}

TEST_CASE("complete RHF and UHF loads reject damaged integral bodies instead of truncating them")
{
    Fixture fixture;
    for (bool fallback : {false, true})
    {
        ScopedInputLocale locale(fallback);
        for (bool uhf : {false, true})
        {
            const std::string prefix = "0.25 0 0 0 0\n-1.0 1 1 0 0\n";
            const auto path = fixture.write({}, uhf);
            for (const std::string ending : {"", " \t\n"})
            {
                fixture.write({}, uhf);
                { std::ofstream output(path, std::ios::app);
                  output << prefix << "0.1 1 0 0 0\n0.2 1 1 2 2\n-0.5 2 2 0 0" << ending; }
                Fcidump loaded(path);
                const int second = uhf ? 1 : 2;
                CHECK(loaded.core_energy == 0.25);
                CHECK(loaded.one_body_integral[0][0] == -1.0);
                CHECK(loaded.one_body_integral[second][second] == -0.5);
                CHECK(loaded.orbital_energy.at(0) == 0.1);
                CHECK(loaded.get_two_body_integral(0, second, 0, second) == 0.2);
            }
            for (const std::string suffix : {
                "BROKEN_RECORD\n-0.5 2 2 0 0\n", "-0.5 2 2 0", "-0.5 2 2 0 0garbage",
                "1e400 2 2 0 0", "0.1 99999999999999 1 0 0"})
            {
                INFO("fallback=" << fallback << " uhf=" << uhf << " suffix=" << suffix);
                fixture.write({}, uhf);
                { std::ofstream output(path, std::ios::app); output << prefix << suffix; }
                CHECK_THROWS_AS(Fcidump{path}, std::invalid_argument);
                try { Fcidump loaded(path); }
                catch (const std::invalid_argument &error)
                {
                    // Formatted extraction accepts the final numeric prefix;
                    // its trailing garbage is the start of the next record.
                    const auto record = suffix.find("garbage") == std::string::npos ? "3" : "4";
                    CHECK(std::string(error.what()).find(std::string("integral record ") + record) != std::string::npos);
                }
            }
        }
    }
}

TEST_CASE("missing core energy is zero for new and reloaded integral tensors")
{
    Fixture fixture;
    CHECK(Fcidump{}.core_energy == 0.0);
    CHECK(Fcidump(6, 2, 0).core_energy == 0.0);
    for (bool fallback : {false, true})
    {
        ScopedInputLocale locale(fallback);
        for (bool uhf : {false, true})
        {
            Fcidump reused(fixture.write({{0.25, 0, 0, 0, 0}, {-1.0, 1, 1, 0, 0}}, uhf));
            REQUIRE(reused.core_energy == 0.25);
            const auto path = fixture.write({{-0.5, 2, 2, 0, 0}}, uhf);
            reused.from_file(path);
            CHECK(reused.core_energy == 0.0);
            CHECK(Fcidump{path}.core_energy == 0.0);
            CHECK(reused.one_body_integral[0][0] == 0.0);
            const int second = uhf ? 1 : 2;
            CHECK(reused.one_body_integral[second][second] == -0.5);
        }
    }
}

TEST_CASE("RHF and UHF loads validate integral index bounds and zero patterns before storage")
{
    Fixture fixture;
    for (bool fallback : {false, true})
    {
        ScopedInputLocale locale(fallback);
        for (bool uhf : {false, true})
        {
            const int limit = uhf ? 6 : 3;
            for (const auto &record : std::vector<Record>{
                {0.5, 0, 1, 0, 0}, {0.5, 1, 0, 1, 0}, {0.5, 0, 0, 1, 1},
                {0.5, 1, 1, 1, 0}, {0.5, -1, 1, 0, 0},
                {0.5, limit + 1, 1, 0, 0}, {0.5, 1, limit + 1, 0, 0},
                {0.5, 1, 1, limit + 1, 1}, {0.5, 1, 1, 1, limit + 1},
                {0.5, limit + 1, 0, 0, 0}})
            {
                INFO("fallback=" << fallback << " uhf=" << uhf << " indices="
                     << record.p << "," << record.q << "," << record.r << "," << record.s);
                const auto path = fixture.write({{0.25, 0, 0, 0, 0}, record}, uhf);
                CHECK_THROWS_AS(Fcidump{path}, std::invalid_argument);
            }
        }
    }
}

TEST_CASE("packed RHF excitation tables agree with sparse Hamiltonian at multiple thresholds")
{
    Fixture    fixture;
    const auto records = sparse_records();
    Fcidump    packed(fixture.write(records));
    auto       reference = reference_rhf(records);
    Determinant<1>::constuct_masks();
    for (double threshold : {-1.0, 0.0, 1e-14, 0.25})
    {
        HamiltonianMolecule<1>      actual(packed, threshold);
        HamiltonianMolecule<1>      expected(reference, threshold);
        std::vector<Determinant<1>> determinants;
        for (size_t mask = 0; mask < 64; ++mask)
            if (__builtin_popcountll(mask) == 2)
                determinants.emplace_back(std::array<size_t, 1>{mask});
        for (auto &left : determinants)
        {
            CHECK(actual.get_diagonal(left) == expected.get_diagonal(left));
            for (auto &right : determinants) {
                CHECK(actual.get_entry(left, right) == expected.get_entry(left, right));
                CHECK(actual.get_connected_diagonal(left, right, actual.get_diagonal(left)) ==
                    doctest::Approx(expected.get_diagonal(right)).epsilon(1e-13));
            }
            auto column = [](auto &ham, auto &det)
            {
                std::map<size_t, double> result;
                for (const auto &entry : ham.get_column(det))
                    result[entry.first.repr[0]] += entry.second;
                return result;
            };
            CHECK(column(actual, left) == column(expected, left));
            auto split_column = [](auto &ham, auto &det)
            {
                auto entries = ham.get_column_det(det);
                ham.get_column_val(det, entries.begin(), entries.end());
                std::map<size_t, double> result;
                for (const auto &entry : entries)
                    result[entry.first.repr[0]] += entry.second;
                return result;
            };
            CHECK(split_column(actual, left) == split_column(expected, left));
        }
    }
}

TEST_CASE("packed RHF export, frozen orbitals and connectivity preserve values")
{
    Fixture    fixture;
    const auto records = sparse_records();
    Fcidump    packed(fixture.write(records));
    const auto reference = reference_rhf(records);
    const auto output    = (fixture.directory / "roundtrip.FCIDUMP").string();
    packed.to_file(output);
    Fcidump roundtrip(output);
    compare_integrals(roundtrip, reference);
    auto frozen           = fcidump_frozen_core(packed, std::vector<Orbital>{0, 1});
    auto frozen_reference = fcidump_frozen_core(reference, std::vector<Orbital>{0, 1});
    compare_integrals(frozen, frozen_reference);
    for (const auto &symmetries : {std::vector<Orbital>{}, std::vector<Orbital>{1}})
    {
        std::ostringstream actual_graph, expected_graph;
        connection_from_two_body_integral(packed, 0, symmetries, actual_graph);
        connection_from_two_body_integral(reference, 0, symmetries, expected_graph);
        // Graph edge order can differ with the storage backend.
        auto lines = [](const std::string &graph)
        {
            std::istringstream         input(graph);
            std::multiset<std::string> result;
            std::string                line;
            while (std::getline(input, line))
                result.insert(line);
            return result;
        };
        CHECK(lines(actual_graph.str()) == lines(expected_graph.str()));
    }
}

#ifdef _OPENMP
TEST_CASE("parallel sorting preserves serial excitation column order and values")
{
    struct ThreadCountGuard
    {
        int previous = omp_get_max_threads();
        ~ThreadCountGuard() { omp_set_num_threads(previous); }
    } thread_count;

    Fixture fixture;
    std::vector<Record> records;
    for (int p = 1; p <= 3; ++p)
        for (int q = 1; q <= 3; ++q)
            for (int r = 1; r <= 3; ++r)
                for (int s = 1; s <= 3; ++s)
                    records.push_back({0.125 * ((p * q + r * s) % 5 - 2), p, q, r, s});
    records.push_back({0, 0, 0, 0, 0});
    Fcidump packed(fixture.write(records));
    auto sparse = reference_rhf(records);
    Determinant<1>::constuct_masks();
    for (auto *fci : {&packed, &sparse})
        for (double threshold : {0.0, 1e-14, 0.125})
        {
            omp_set_num_threads(1);
            HamiltonianMolecule<1> serial(*fci, threshold);
            omp_set_num_threads(thread_count.previous);
            HamiltonianMolecule<1> parallel(*fci, threshold);
            for (size_t mask = 0; mask < 64; ++mask)
                if (__builtin_popcountll(mask) == 2)
                {
                    Determinant<1> det(std::array<size_t, 1>{mask});
                    auto column = [&](auto &ham)
                    {
                        std::vector<std::pair<std::array<size_t, 1>, double>> result;
                        for (const auto &entry : ham.get_column(det))
                            result.push_back({entry.first.repr, entry.second});
                        return result;
                    };
                    // Compare the emitted sequence, including equal-magnitude ties.
                    CHECK(column(parallel) == column(serial));
                }
        }
}
#endif

TEST_CASE("UHF and manually constructed tensors retain sparse storage and reload safely")
{
    Fixture    fixture;
    const auto path = fixture.write({{0.4, 1, 2, 3, 4}, {0.9, 1, 2, 3, 4}, {0, 2, 2, 4, 4}, {1.2, 2, 2, 4, 4}, {-1, 1, 1, 0, 0}, {2, 0, 0, 0, 0}}, true);
    Fcidump    uhf(path);
    CHECK_FALSE(uhf.uses_packed_rhf_integrals());
    CHECK(uhf.get_two_body_integral(0, 2, 1, 3) == 0.4);
    CHECK(uhf.get_two_body_integral(1, 3, 1, 3) == 0);
    const auto original_entries = entries(uhf);
    Fcidump    fci(fixture.write(sparse_records()));
    fci.from_file(path);
    compare_integrals(fci, uhf);
    const auto output = (fixture.directory / "uhf-roundtrip.FCIDUMP").string();
    fci.to_file(output);
    CHECK(entries(Fcidump(output)) == original_entries);
    fci.from_file(fixture.write(sparse_records()));
    CHECK(fci.uses_packed_rhf_integrals());
    CHECK(fci.two_body_integral.empty());
    compare_integrals(fci, reference_rhf(sparse_records()));
}

TEST_CASE("manually constructed spin tensors retain partial insertion semantics")
{
    Fcidump fci(6, 2, 0);
    fci.insert_two_body_(0, 2, 4, 0, 0.75);
    CHECK_FALSE(fci.uses_packed_rhf_integrals());
    CHECK(fci.get_two_body_integral(0, 2, 4, 0) == 0.75);
    CHECK_FALSE(fci.has_two_body_integral(0, 4, 2, 0));
    CHECK_FALSE(fci.has_two_body_integral(1, 3, 5, 1));
    CHECK(entries(fci).size() == 1);
}

TEST_CASE("OptOrbFCI receives the same spatial tensor from packed RHF")
{
    Fixture    fixture;
    const auto records   = sparse_records();
    const auto reference = reference_rhf(records);
    Option     option;
    option["hamiltonian"]["molecule"]["fcidump_path"] = fixture.write(records);
    option["optimal_orbitals"]                        = {{"init_iteration", 0}, {"max_iteration", 1}, {"num_orbitals", 2}};
    option["rdm"] = {{"compute_1RDM", true}, {"compute_2RDM", true},
                     {"spin_seperate", false}};
    OptOrbFCIProgram<1> program(option);
    for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q)
        {
            CHECK(program.one_int(p, q) == reference.get_one_body_integral(2 * p, 2 * q));
            for (int r = 0; r < 3; ++r)
                for (int s = 0; s < 3; ++s)
                {
                    const double expected = p <= r
                                                ? reference.get_two_body_integral(2 * p, 2 * r, 2 * q, 2 * s)
                                                : reference.get_two_body_integral(2 * r, 2 * p, 2 * s, 2 * q);
                    CHECK(program.two_int(p, q, r, s) == expected);
                }
        }
    CHECK(program.zero_int == reference.core_energy);
}
