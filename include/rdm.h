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

#ifndef CDFCI_RDM_H
#define CDFCI_RDM_H 1

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <sstream>
#include <filesystem>

#include "wavefunction.h"

template<class W>
class Observable
{
public:
    virtual ~Observable() = default;
    // Matrix in the stored (not necessarily orthonormal) basis X.
    virtual Eigen::MatrixXd compute(const W &wf) const = 0;
};

template<class W>
class SpinSquared final : public Observable<W>
{
public:
    // Compute each row of Y = S^2 X from diagonal and spin-exchange contributions.
    // Accumulate C = X^T Y row by row without storing Y or constructing the 2-RDM.
    Eigen::MatrixXd compute(const W &wf) const override
    {
        using Det = typename W::key_type;
        const int w = W::STATE_CAPACITY == 1 ? 1 : wf.num_working_states;
        Eigen::MatrixXd c = Eigen::MatrixXd::Zero(w, w);
        Eigen::VectorXd y(w);
        std::array<Orbital, Det::size * Det::det_size / 2> alpha, beta;
        wf.loop([&](const auto &entry, const auto &get_x) {
            const auto &[det, row] = entry;
            const Eigen::Map<const Eigen::VectorXd> x(row.data(), w);
            if (x.isZero(0.)) return; // Z-only row

            int na = 0, nb = 0;
            for (int i = 0; i < Det::size; ++i)
            {
                // Interleaved alpha/beta bits: keep only singly occupied pairs.
                const size_t bits = det.repr[i];
                constexpr size_t even = ~size_t(0) / 3;
                for (size_t singles = (bits ^ (bits >> 1)) & even; singles; singles &= singles - 1)
                {
                    const int p = CTZ(singles);
                    const int orbital = i * Det::det_size + p;
                    // Store the even bit of each pair, regardless of its spin.
                    if ((bits >> p) & 1) alpha[na++] = orbital;
                    else beta[nb++] = orbital;
                }
            }
            const double ms = (na - nb) * 0.5;
            y = (ms * ms + (na + nb) * 0.5) * x;
            // Each local spin flip moves between adjacent spin orbitals,
            // so the exchange matrix element is +1 in this determinant order.
            const auto flip = [](Det &d, int p) {
                d.repr[p / Det::det_size] ^= size_t(3) << (p % Det::det_size);
            };
            for (int a = 0; a < na; ++a)
            {
                Det flipped = det;
                flip(flipped, alpha[a]);
                for (int b = 0; b < nb; ++b)
                {
                    Det other = flipped;
                    flip(other, beta[b]);
                    const auto neighbor = get_x(other);
                    for (int j = 0; j < w; ++j) y[j] += vecmath::index(neighbor, j);
                }
            }
            c.noalias() += x * y.transpose();
        });
        return c;
    }
};

// This class defines RDM
template <typename W>
class RDM
{
    using det_type = typename W::key_type;

private:
    /* Options */
    Option      opt = {{"spin_seperate", false},
                       {"compute_1RDM", false},
                       {"compute_2RDM", false},
                       {"method_2RDM", "auto"},
                       {"dump_path", ""},
                       {"verbose", 1}};
    int         norb_;
    int         norb2_; // norb^2
    int         norb3_; // norb^3
    int         nelec_;
    bool        spinsep_; // Spin seperate
    bool        flag1RDM_;
    bool        flag2RDM_;
    std::string method2RDM_;
    std::string dump_path_;
    int         verbose_;
    const symmetry::AbelianSymmetry *symmetry_;
    // data are viewed as a matrix
    NumericalType              data0RDM_;
    std::vector<NumericalType> data1RDM_;           // orbital 1rdm
    std::vector<NumericalType> data2RDM_;           // orbital 2rdm
    std::vector<NumericalType> alpha_data1RDM_;     // orbital 1rdm
    std::vector<NumericalType> alpha_data2RDM_;     // orbital 2rdm
    std::vector<NumericalType> beta_data1RDM_;      // orbital 1rdm
    std::vector<NumericalType> beta_data2RDM_;      // orbital 2rdm
    std::vector<NumericalType> alphabeta_data2RDM_; // alpha/beta spin, aabb

public:
    RDM(Option &option, int norb, int nelec, const symmetry::AbelianSymmetry *sym = nullptr)
        : symmetry_(sym)
    {
        opt.merge_patch(option);

        norb_  = norb;
        norb2_ = norb * norb;
        norb3_ = norb2_ * norb;
        nelec_ = nelec;

        spinsep_    = opt["spin_seperate"];
        flag1RDM_   = opt["compute_1RDM"];
        flag2RDM_   = opt["compute_2RDM"];
        method2RDM_ = opt["method_2RDM"];
        if (method2RDM_ != "auto" && method2RDM_ != "linear" &&
            method2RDM_ != "square" && method2RDM_ != "two_hole")
            throw std::invalid_argument("Unknown rdm.method_2RDM: " + method2RDM_);
        dump_path_  = opt["dump_path"];
        verbose_    = opt["verbose"];
    }

    void compute1RDM(W &vec_xz);

    void compute1RDM();

private:
    // Enumerate canonical alpha-alpha, alpha-beta and beta-beta annihilations.
    // Removing occupied positions i < j gives (-1)^(i+j-1); beta-alpha swaps sign.
    template<class F>
    static void for_each_hole(const det_type &det, F visit)
    {
        const auto occ = det.get_occupied_orbitals();
        for (size_t i = 0; i < occ.size(); ++i)
            for (size_t j = i + 1; j < occ.size(); ++j)
            {
                int a = occ[i], b = occ[j];
                bool negative = (i + j - 1) % 2;
                if ((a & 1) && !(b & 1)) {
                    std::swap(a, b);
                    negative = !negative;
                }
                auto hole = det;
                hole.clear_orbital(a);
                hole.clear_orbital(b);
                visit(hole, a, b, negative);
            }
    }

    auto &spin_block(int a, int b)
    {
        if (a & 1) return beta_data2RDM_;
        return (b & 1) ? alphabeta_data2RDM_ : alpha_data2RDM_;
    }

    // Count candidate creations per row, including reinsertion of removed orbitals.
    // Compare against the lower triangle instead of running two trial calculations.
    bool prefer_linear(const W &wf) const
    {
        if (wf.size_x() < 2) return false;
        for (const auto &entry : wf)
        {
            if (!entry.second[0]) continue;
            const double na = entry.first.get_occupied_alpha_orbitals().size();
            const double nb = nelec_ - na;
            const double va = norb_ - na, vb = norb_ - nb;
            const auto pairs = [](double n) { return n * (n - 1) / 2; };
            const double q = pairs(na) * pairs(va + 2) + pairs(nb) * pairs(vb + 2)
                           + na * nb * (va + 1) * (vb + 1);
            // A lookup costs more than a popcount, but linear visits only one
            // orientation of each pair. This is a heuristic, not a time bound.
            return wf.size_x() > 2 * q;
        }
        return false;
    }

    void allocate_pairs()
    {
        const size_t n4 = size_t(norb3_) * norb_;
        alpha_data2RDM_.assign(n4, 0);
        beta_data2RDM_.assign(n4, 0);
        alphabeta_data2RDM_.assign(n4, 0);
        if (!spinsep_) data2RDM_.assign(n4, 0);
    }

    void finish_pairs()
    {
        if (!spinsep_)
        {
            std::vector<NumericalType>().swap(alpha_data2RDM_);
            std::vector<NumericalType>().swap(beta_data2RDM_);
            std::vector<NumericalType>().swap(alphabeta_data2RDM_);
        }
        if (flag1RDM_) compute1RDM();
    }

public:
    // An index is built on the union of nonzero X rows, not on a particular
    // Ritz state. The signed, one-based row number includes the fermionic phase.
    class TwoHoleIndex
    {
        friend class RDM;
        struct Link {
            det_type hole;
            std::int32_t row;
            std::uint16_t a, b;
        };
        std::vector<det_type> rows;
        std::vector<Link> links;
        int electrons;
        int max_orbital = -1;
    public:
        template<class Source>
        TwoHoleIndex(const Source &wf, int nelec) : electrons(nelec)
        {
            if (nelec < 2 || nelec > det_type::size * det_type::det_size)
                throw std::invalid_argument("Invalid two-hole electron count.");
            const size_t pairs = size_t(nelec) * (nelec - 1) / 2;
            // Experimental path: never reserve an unbounded M * binom(N,2) array.
            constexpr size_t budget = 64u << 20;
            if (wf.size_x() > budget / (sizeof(det_type) + pairs * sizeof(Link)))
                throw std::length_error("Two-hole index exceeds 64 MiB; use linear or auto.");
            rows.reserve(wf.size_x());
            links.reserve(wf.size_x() * pairs);
            int nalpha = -1;
            wf.loop([&](const auto &entry) {
                const auto *x = entry.second.data();
                if (std::all_of(x, x + wf.num_working_states, [](double c) { return c == 0.; })) return;
                if (entry.first.popcount() != nelec || rows.size() >= wf.size_x())
                    throw std::invalid_argument("Inconsistent two-hole support.");
                const int na = entry.first.get_occupied_alpha_orbitals().size();
                if (nalpha < 0) nalpha = na;
                if (na != nalpha)
                    throw std::invalid_argument("Two-hole contraction requires fixed M_s.");
                rows.push_back(entry.first);
                const auto row = static_cast<std::int32_t>(rows.size());
                for_each_hole(entry.first, [&](const det_type &hole, int a, int b, bool neg) {
                    max_orbital = std::max(max_orbital, std::max(a, b));
                    links.push_back({hole, neg ? -row : row, std::uint16_t(a), std::uint16_t(b)});
                });
            });
            std::sort(links.begin(), links.end(), [](const Link &x, const Link &y) {
                return x.hole.repr < y.hole.repr;
            });
        }

        std::vector<double> coefficients(const W &wf) const
        {
            std::vector<double> x;
            x.reserve(rows.size());
            size_t nonzero = 0;
            for (const auto &d : rows) {
                x.push_back(wf.get_x(d));
                if (x.back() != 0.) ++nonzero;
            }
            if (nonzero != wf.size_x())
                throw std::invalid_argument("Two-hole index does not cover the state.");
            return x;
        }
    };

    // For each common (N-2)-electron string, accumulate B_bra^T B_ket.
    // Unlike a state density, a transition density need not be Hermitian.
    void computeTwoHoleRDM(const TwoHoleIndex &index, const W &bra, const W &ket)
    {
        if (!flag2RDM_ || index.electrons != nelec_ || index.max_orbital >= 2 * norb_)
            throw std::invalid_argument("Two-hole contraction requires a matching 2-RDM.");
        const auto left = index.coefficients(bra);
        const auto ket_coeff = &bra == &ket ? std::vector<double>{} : index.coefficients(ket);
        const auto &right = &bra == &ket ? left : ket_coeff;
        data0RDM_ = 0;
        for (size_t i = 0; i < left.size(); ++i) data0RDM_ += left[i] * right[i];
        allocate_pairs();
        const auto &links = index.links;
        for (size_t first = 0, end; first < links.size(); first = end)
        {
            end = first + 1;
            while (end < links.size() && links[end].hole.repr == links[first].hole.repr) ++end;
            for (size_t i = first; i < end; ++i)
            {
                const auto &p = links[i];
                auto &block = spin_block(p.a, p.b);
                const double c = left[std::abs(p.row)-1];
                if (!c) continue;
                for (size_t j = first; j < end; ++j)
                {
                    const auto &q = links[j];
                    // Fixed M_s implies identical removed spin pairs in each group.
                    const double v = c * right[std::abs(q.row)-1];
                    block[idx2RDM(p.a/2, q.a/2, p.b/2, q.b/2)] += (p.row < 0) == (q.row < 0) ? v : -v;
                }
            }
        }
        symmetrize2RDMLin();
        finish_pairs();
    }

    void compute2RDMLin(const W &wf);
    void symmetrize2RDMLin();
    void compute2RDMSqr(const W &wf);
    void symmetrize2RDMSqr();

    void computeRDM(W &wf)
    {
        data0RDM_ = static_cast<double>(wf.get_xx());
        if (flag2RDM_) compute2RDM(wf);
        else if (flag1RDM_) compute1RDM(wf);
    }

    void compute2RDM(W &wf)
    {
        if (nelec_ < 2)
        {
            allocate_pairs();
            if (flag1RDM_) compute1RDM(wf);
            return;
        }

        const auto start = std::chrono::steady_clock::now();
        const auto method = method2RDM_ == "auto" ? (prefer_linear(wf) ? "linear" : "square") : method2RDM_;
        if (method == "two_hole")
            computeTwoHoleRDM(TwoHoleIndex(wf, nelec_), wf, wf);
        else
        {
            allocate_pairs();
            if (method == "linear")
            {
                compute2RDMLin(wf);
                symmetrize2RDMLin();
            }
            else
            {
                compute2RDMSqr(wf);
                symmetrize2RDMSqr();
            }
            finish_pairs();
        }
        if (verbose_ > 0)
        {
            const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
            std::cout << "RDM method: " << method << ", compute seconds: "
                      << std::fixed << std::setprecision(6) << elapsed.count() << std::endl;
        }
    }

    void dumpFile()
    {
        if (dump_path_.empty())
            return;

        std::filesystem::create_directories(dump_path_);
        auto write = [&](const std::string &name, auto print) {
            const auto path = dump_path_ + "/" + name;
            std::ofstream out(path);
            if (out) print(out);
            out.close();
            if (!out) throw std::runtime_error("Failed to write RDM file: " + path);
        };
        write("ZeroRDM.out", [&](auto &out) { out << std::setprecision(16) << data0RDM_ << '\n'; });
        if (flag1RDM_) write("OneRDM.out", [&](auto &out) { print1RDM(out); });
        if (flag2RDM_) write("TwoRDM.out", [&](auto &out) { print2RDM(out); });
    }

    void print1RDM(std::ostream &stream) const;
    void print2RDM(std::ostream &stream) const;

    void output_rdm(NumericalType &zero_rdm, Matrix &one_rdm, Tensor4 &two_rdm);

    ~RDM(){};

    // Get info
    int num_elec() const { return nelec_; }

    int num_orb() const { return norb_; }

    bool spin_seperate() const { return spinsep_; }

    // Get 1RDM
    NumericalType get1RDM(int i, int a) const
    {
        return data1RDM_[i * norb_ + a];
    }

    NumericalType aget1RDM(int i, int a) const
    {
        return alpha_data1RDM_[i * norb_ + a];
    }

    NumericalType bget1RDM(int i, int a) const
    {
        return beta_data1RDM_[i * norb_ + a];
    }

    // Get 2RDM
    NumericalType get2RDM(int i, int a, int j, int b) const
    {
        return data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b];
    }

    NumericalType aget2RDM(int i, int a, int j, int b) const
    {
        return alpha_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b];
    }

    NumericalType bget2RDM(int i, int a, int j, int b) const
    {
        return beta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b];
    }

    NumericalType abget2RDM(int i, int a, int j, int b) const
    {
        return alphabeta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b];
    }

private:
    // Idx 1RDM
    int idx1RDM(int i, int a)
    {
        return i * norb_ + a;
    }

    // Set 1RDM
    void set1RDM(int i, int a, NumericalType value)
    {
        data1RDM_[i * norb_ + a] = value;
    }

    void aset1RDM(int i, int a, NumericalType value)
    {
        alpha_data1RDM_[i * norb_ + a] = value;
    }

    void bset1RDM(int i, int a, NumericalType value)
    {
        beta_data1RDM_[i * norb_ + a] = value;
    }

    // Update 1RDM
    void update1RDM(int i, int a, NumericalType value)
    {
        data1RDM_[i * norb_ + a] += value;
    }

    void aupdate1RDM(int i, int a, NumericalType value)
    {
        alpha_data1RDM_[i * norb_ + a] += value;
    }

    void bupdate1RDM(int i, int a, NumericalType value)
    {
        beta_data1RDM_[i * norb_ + a] += value;
    }

    // Idx 2RDM
    int idx2RDM(int i, int a, int j, int b)
    {
        return i * norb3_ + a * norb2_ + j * norb_ + b;
    }

    // Set 2RDM
    void set2RDM(int i, int a, int j, int b, NumericalType value)
    {
        data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] = value;
    }

    void aset2RDM(int i, int a, int j, int b, NumericalType value)
    {
        alpha_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] = value;
    }

    void bset2RDM(int i, int a, int j, int b, NumericalType value)
    {
        beta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] = value;
    }

    void abset2RDM(int i, int a, int j, int b, NumericalType value)
    {
        alphabeta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] = value;
    }

    // Update 2RDM
    void update2RDM(int i, int a, int j, int b, NumericalType value)
    {
        data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] += value;
    }

    void aupdate2RDM(int i, int a, int j, int b, NumericalType value)
    {
        alpha_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] += value;
    }

    void bupdate2RDM(int i, int a, int j, int b, NumericalType value)
    {
        beta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] += value;
    }

    void abupdate2RDM(int i, int a, int j, int b, NumericalType value)
    {
        alphabeta_data2RDM_[i * norb3_ + a * norb2_ + j * norb_ + b] += value;
    }
};

/************************************
  Compute 1RDM
*************************************/
// Compute 1RDM from wavefunction
template <typename W>
void RDM<W>::compute1RDM(W &vec_xz)
{
    if (spinsep_)
    {
        alpha_data1RDM_.assign(norb_ * norb_, 0);
        beta_data1RDM_.assign(norb_ * norb_, 0);
    }
    else
        data1RDM_.assign(norb_ * norb_, 0);

    auto time_start = std::chrono::high_resolution_clock::now();
    for (auto iter : vec_xz)
    {
        auto itervalue = iter.second[0];
        if (itervalue == 0)
            continue;
        auto det            = iter.first;
        auto occ_orbitals   = det.get_occupied_orbitals();
        auto unocc_orbitals = det.get_unoccupied_orbitals(2 * norb_);
        // Single annihilation from orbital a
        for (auto a : occ_orbitals)
        {
            int aa = a / 2;
            // Single excitation from orbital i
            for (auto i : unocc_orbitals)
            {
                if ((i % 2) ^ (a % 2))
                    continue;

                int ii = i / 2;

                det_type det_ia(det);
                det_ia.clear_orbital(a);
                auto sign = det_ia.parity(i, a);
                det_ia.set_orbital(i);
                auto value = itervalue * vec_xz.get_x(det_ia);
                if (sign)
                    value = -value;

                if (spinsep_)
                {
                    if (a % 2)
                        bupdate1RDM(ii, aa, value);
                    else
                        aupdate1RDM(ii, aa, value);
                }
                else
                    update1RDM(ii, aa, value);
                det_ia.clear_orbital(i);
            }

            // Single excitation from orbital a
            if (spinsep_)
            {
                if (a % 2)
                    bupdate1RDM(aa, aa, itervalue * itervalue);
                else
                    aupdate1RDM(aa, aa, itervalue * itervalue);
            }
            else
                update1RDM(aa, aa, itervalue * itervalue);
        }
    }
    auto                                 time_end   = std::chrono::high_resolution_clock::now();
    std::chrono::duration<NumericalType> time_elpse = time_end - time_start;
    if (verbose_ > 0)
    {
        std::cout << "One RDM runtime: " << std::setw(10) << std::fixed
                  << std::setprecision(2) << time_elpse.count()
                  << std::endl;
    }
}

// Compute 1RDM from 2RDM
template <typename W>
void RDM<W>::compute1RDM()
{
    if (spinsep_)
    {
        alpha_data1RDM_.assign(norb_ * norb_, 0);
        beta_data1RDM_.assign(norb_ * norb_, 0);
    }
    else
        data1RDM_.assign(norb_ * norb_, 0);

    for (auto a = 0; a < norb_; ++a)
        for (auto i = 0; i < norb_; ++i)
            for (auto k = 0; k < norb_; ++k)
            {
                if (spinsep_)
                {
                    aupdate1RDM(i, a, aget2RDM(i, a, k, k));
                    aupdate1RDM(i, a, abget2RDM(i, a, k, k));
                    bupdate1RDM(i, a, bget2RDM(i, a, k, k));
                    // In the alpha-beta block the beta indices are the last pair.
                    bupdate1RDM(i, a, abget2RDM(k, k, i, a));
                }
                else
                    update1RDM(i, a, get2RDM(i, a, k, k));
            }
    for (auto k = 0; k < norb_ * norb_; ++k)
        if (spinsep_)
        {
            alpha_data1RDM_[k] /= (nelec_ - 1);
            beta_data1RDM_[k] /= (nelec_ - 1);
        }
        else
            data1RDM_[k] /= (nelec_ - 1);
    // Very fast, no need to report runtime
}

/************************************
  Compute 2RDM
*************************************/
template <typename W>
void RDM<W>::compute2RDMLin(const W &wf)
{
    // A checkpoint or a non-sector solve can contain several irreps. In that
    // case cross-irrep contributions to the density must not be filtered.
    const auto *sym = symmetry_;
    if (sym)
    {
        int sector = -1;
        for (const auto &entry : wf)
        {
            if (!entry.second[0]) continue;
            const int g = sym->determinant_irrep(entry.first);
            if (sector < 0) sector = g;
            else if (sector != g) { sym = nullptr; break; }
        }
    }

    // Group possible creation pairs by spin and (when valid) product irrep.
    const int groups = sym ? sym->group().order : 1;
    std::vector<std::vector<OrbitalPair>> pairs(3 * groups);
    const auto channel = [&](int a, int b) {
        const int g = sym ? sym->orbital_irrep(a) ^ sym->orbital_irrep(b) : 0;
        return ((a & 1) + (b & 1)) * groups + g;
    };
    for (int i = 0; i < 2 * norb_; ++i)
        for (int j = 0; j < 2 * norb_; ++j)
            if ((i % 2 < j % 2) || (i % 2 == j % 2 && i < j))
                pairs[channel(i, j)].emplace_back(i, j);

    auto accumulate = [&](const auto &entry, const auto &get_x, auto parallel) {
        const double c = entry.second[0];
        if (!c) return;
        for_each_hole(entry.first, [&](const det_type &hole, int a, int b, bool negative) {
            auto &block = spin_block(a, b);
            // The real state density is symmetric under bra/ket interchange.
            // Emit both orientations from one lookup; the diagonal needs none.
            const auto &list = pairs[channel(a, b)];
            for (auto it = std::lower_bound(list.begin(), list.end(), OrbitalPair{a, b});
                 it != list.end(); ++it)
            {
                const auto [i, j] = *it;
                if (hole.is_occupied(i) || hole.is_occupied(j)) continue;
                const bool diagonal = i == a && j == b;
                double value = c * c;
                if (!diagonal)
                {
                    auto other = hole;
                    other.set_orbital(i);
                    other.set_orbital(j);
                    const double x = get_x(other);
                    if (!x) continue;
                    const bool creation_negative = hole.parity(i, j) ^ (i > j);
                    value = negative == creation_negative ? c * x : -c * x;
                }
                auto add = [&](int k) {
#ifndef CDFCI_RDM_SERIAL
                    if constexpr (decltype(parallel)::value)
                    {
#pragma omp atomic update
                        block[k] += value;
                    }
                    else
#endif
                        block[k] += value;
                };
                add(idx2RDM(i/2, a/2, j/2, b/2));
                if (!diagonal) add(idx2RDM(a/2, i/2, b/2, j/2));
            }
        });
    };

#ifndef CDFCI_RDM_SERIAL
    // The solver has stopped; iterators stay valid. Store one boundary per
    // chunk, not a second wavefunction or a dense tensor per thread.
    if (wf.size_x() >= 256 && omp_get_max_threads() > 1)
    {
        std::vector<typename W::const_iterator> cuts;
        const auto end = wf.end();
        size_t count = 0;
        for (auto it = wf.begin(); it != end; ++it)
            if (it->second[0] && count++ % 64 == 0) cuts.push_back(it);
        cuts.push_back(end);
        const auto lookup = [&](const auto &d) { return wf.get_x(d); };
        const auto chunks = static_cast<std::ptrdiff_t>(cuts.size() - 1);
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t k = 0; k < chunks; ++k)
            for (auto it = cuts[k]; it != cuts[k+1]; ++it)
                accumulate(*it, lookup, std::true_type{});
        return;
    }
#endif
    wf.loop([&](const auto &entry, const auto &lookup) {
        accumulate(entry, lookup, std::false_type{});
    });
}

template <typename W>
void RDM<W>::symmetrize2RDMLin()
{
    for (auto ii = 0; ii < norb_; ++ii)
        for (auto jj = ii + 1; jj < norb_; ++jj)
            for (auto aa = 0; aa < norb_; ++aa)
                for (auto bb = aa + 1; bb < norb_; ++bb)
                {
                    alpha_data2RDM_[idx2RDM(jj, aa, ii, bb)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(ii, bb, jj, aa)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(jj, bb, ii, aa)] =
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];

                    beta_data2RDM_[idx2RDM(jj, aa, ii, bb)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(ii, bb, jj, aa)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(jj, bb, ii, aa)] =
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                }

    if (spinsep_)
        return;

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = 0; aa < norb_; ++aa)
            for (auto jj = 0; jj < norb_; ++jj)
                for (auto bb = 0; bb < norb_; ++bb)
                {
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alphabeta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alphabeta_data2RDM_[idx2RDM(jj, bb, ii, aa)];
                }
}

template <typename W>
void RDM<W>::compute2RDMSqr(const W &wf)
{
    std::vector<std::pair<det_type, double>> sub_xz;
    sub_xz.reserve(wf.size_x());
    wf.loop([&](const auto &entry) {
        if (entry.second[0]) sub_xz.emplace_back(entry.first, entry.second[0]);
    });

#ifndef CDFCI_RDM_SERIAL
    // Bound only the extra thread-local dense tensors, not the requested output.
    const size_t scratch = 3 * alpha_data2RDM_.size() * sizeof(double);
    const int threads = std::max<size_t>(1, std::min({size_t(omp_get_max_threads()),
                                                      sub_xz.size(), (64u << 20) / std::max<size_t>(1, scratch)}));
#pragma omp parallel num_threads(threads) if(threads > 1)
    {
        int num_threads = omp_get_num_threads();
        int tid         = omp_get_thread_num();
#else
    int num_threads = 1;
    int tid         = 0;
#endif

        std::vector<double> local_aa, local_bb, local_ab;
        auto buffer = [&](auto &local, auto &result) -> auto & {
            if (num_threads == 1) return result;
            local.resize(result.size());
            return local;
        };
        auto &alpha_data2RDM = buffer(local_aa, alpha_data2RDM_);
        auto &beta_data2RDM = buffer(local_bb, beta_data2RDM_);
        auto &alphabeta_data2RDM = buffer(local_ab, alphabeta_data2RDM_);

        // Equalize triangular pair counts, including when the team is larger than M.
        auto boundary = [&](int t) {
            return sub_xz.begin() + std::llround(std::sqrt(double(t) / num_threads) * sub_xz.size());
        };
        const auto it_start = boundary(tid);
        const auto it_end = boundary(tid + 1);

        for (auto lit = it_start; lit != it_end; ++lit)
        {
            auto ldet               = (*lit).first;
            auto lval               = lit->second;
            auto occ_alpha_orbitals = ldet.get_occupied_alpha_orbitals();
            auto occ_beta_orbitals  = ldet.get_occupied_beta_orbitals();
            // aaaa
            for (auto aiter = occ_alpha_orbitals.begin();
                 aiter != occ_alpha_orbitals.end(); ++aiter)
                for (auto biter = aiter + 1;
                     biter != occ_alpha_orbitals.end(); ++biter)
                {
                    int  aa    = *aiter / 2;
                    int  bb    = *biter / 2;
                    auto value = lval * lval;
                    alpha_data2RDM[idx2RDM(aa, aa, bb, bb)] += value;
                }

            // bbbb
            for (auto aiter = occ_beta_orbitals.begin();
                 aiter != occ_beta_orbitals.end(); ++aiter)
                for (auto biter = aiter + 1;
                     biter != occ_beta_orbitals.end(); ++biter)
                {
                    int  aa    = *aiter / 2;
                    int  bb    = *biter / 2;
                    auto value = lval * lval;
                    beta_data2RDM[idx2RDM(aa, aa, bb, bb)] += value;
                }

            // aabb
            for (auto a : occ_alpha_orbitals)
                for (auto b : occ_beta_orbitals)
                {
                    int  aa    = a / 2;
                    int  bb    = b / 2;
                    auto value = lval * lval;
                    alphabeta_data2RDM[idx2RDM(aa, aa, bb, bb)] += value;
                }

            for (auto rit = sub_xz.begin(); rit != lit; ++rit)
            {
                auto rdet     = (*rit).first;
                auto diff_det = ldet ^ rdet;
                int  cnt      = diff_det.popcount();

                // No 3 or more body terms in 2RDM
                if (cnt > 4)
                    continue;

                auto rval = rit->second;
                auto diff_occ_alpha_orbitals =
                    diff_det.get_occupied_alpha_orbitals();
                auto diff_occ_beta_orbitals =
                    diff_det.get_occupied_beta_orbitals();

                if (cnt == 2)
                {
                    int i, a;
                    if (diff_occ_alpha_orbitals.size() > 0)
                    {
                        i = diff_occ_alpha_orbitals[0];
                        a = diff_occ_alpha_orbitals[1];
                    }
                    else
                    {
                        i = diff_occ_beta_orbitals[0];
                        a = diff_occ_beta_orbitals[1];
                    }
                    int      ii    = i / 2;
                    int      aa    = a / 2;
                    auto     value = lval * rval;
                    det_type det(ldet);
                    if (ldet.is_occupied(a))
                    {
                        det.clear_orbital(a);
                        auto sign = det.parity(a, i);
                        if (sign)
                            value = -value;
                    }
                    else
                    {
                        det.clear_orbital(i);
                        auto sign = det.parity(i, a);
                        if (sign)
                            value = -value;
                    }
                    if (diff_occ_alpha_orbitals.size() > 0)
                    {
                        // aaaa
                        for (auto biter = occ_alpha_orbitals.begin();
                             biter != occ_alpha_orbitals.end(); ++biter)
                        {
                            if ((*biter == i) || (*biter == a))
                                continue;
                            int bb = *biter / 2;
                            alpha_data2RDM[idx2RDM(ii, aa, bb, bb)] += value;
                        }

                        // aabb
                        for (auto biter = occ_beta_orbitals.begin();
                             biter != occ_beta_orbitals.end(); ++biter)
                        {
                            int bb = *biter / 2;
                            alphabeta_data2RDM[idx2RDM(ii, aa, bb, bb)] += value;
                        }
                    }
                    else
                    {
                        // bbbb
                        for (auto biter = occ_beta_orbitals.begin();
                             biter != occ_beta_orbitals.end(); ++biter)
                        {
                            if ((*biter == i) || (*biter == a))
                                continue;
                            int bb = *biter / 2;
                            beta_data2RDM[idx2RDM(ii, aa, bb, bb)] += value;
                        }

                        // aabb
                        for (auto biter = occ_alpha_orbitals.begin();
                             biter != occ_alpha_orbitals.end(); ++biter)
                        {
                            int bb = *biter / 2;
                            alphabeta_data2RDM[idx2RDM(bb, bb, ii, aa)] += value;
                        }
                    }
                }

                if (cnt == 4)
                {
                    // aaaa or bbbb
                    if (diff_occ_alpha_orbitals.size() != 2)
                    {
                        std::vector<int> ldiff_occ_orbitals;
                        std::vector<int> ldiff_unocc_orbitals;
                        if (diff_occ_alpha_orbitals.size() == 4)
                        {
                            for (auto pos : diff_occ_alpha_orbitals)
                                if (ldet.is_occupied(pos))
                                    ldiff_occ_orbitals.push_back(pos);
                                else
                                    ldiff_unocc_orbitals.push_back(pos);
                        }
                        else
                        {
                            for (auto pos : diff_occ_beta_orbitals)
                                if (ldet.is_occupied(pos))
                                    ldiff_occ_orbitals.push_back(pos);
                                else
                                    ldiff_unocc_orbitals.push_back(pos);
                        }
                        int      i, j, a, b;
                        auto     value = lval * rval;
                        det_type det(ldet);
                        if (ldiff_occ_orbitals[0] < ldiff_unocc_orbitals[0])
                        {
                            i = ldiff_occ_orbitals[0];
                            j = ldiff_occ_orbitals[1];
                            a = ldiff_unocc_orbitals[0];
                            b = ldiff_unocc_orbitals[1];
                            det.clear_orbital(i);
                            auto sign1 = det.parity(i, a);
                            det.set_orbital(a);
                            det.clear_orbital(j);
                            auto sign2 = det.parity(j, b);
                            if (sign1 ^ sign2)
                                value = -value;
                        }
                        else
                        {
                            i = ldiff_unocc_orbitals[0];
                            j = ldiff_unocc_orbitals[1];
                            a = ldiff_occ_orbitals[0];
                            b = ldiff_occ_orbitals[1];
                            det.clear_orbital(a);
                            auto sign1 = det.parity(a, i);
                            det.set_orbital(i);
                            det.clear_orbital(b);
                            auto sign2 = det.parity(b, j);
                            if (sign1 ^ sign2)
                                value = -value;
                        }
                        int ii = i / 2;
                        int jj = j / 2;
                        int aa = a / 2;
                        int bb = b / 2;
                        if (diff_occ_alpha_orbitals.size() == 4)
                            alpha_data2RDM[idx2RDM(ii, aa, jj, bb)] += value;
                        else
                            beta_data2RDM[idx2RDM(ii, aa, jj, bb)] += value;
                    }
                    else // if (diff_occ_alpha_orbitals.size() == 2)
                    {
                        int      i = diff_occ_alpha_orbitals[0];
                        int      a = diff_occ_alpha_orbitals[1];
                        int      j = diff_occ_beta_orbitals[0];
                        int      b = diff_occ_beta_orbitals[1];
                        det_type det(ldet);
                        auto     value = lval * rval;
                        if (ldet.is_occupied(a))
                        {
                            if (ldet.is_occupied(j))
                            {
                                j = diff_occ_beta_orbitals[1];
                                b = diff_occ_beta_orbitals[0];
                            }
                            det.clear_orbital(a);
                            auto sign1 = det.parity(a, i);
                            det.set_orbital(i);
                            det.clear_orbital(b);
                            auto sign2 = det.parity(b, j);
                            if (sign1 ^ sign2)
                                value = -value;
                        }
                        else
                        {
                            if (ldet.is_occupied(b))
                            {
                                j = diff_occ_beta_orbitals[1];
                                b = diff_occ_beta_orbitals[0];
                            }
                            det.clear_orbital(i);
                            auto sign1 = det.parity(i, a);
                            det.set_orbital(a);
                            det.clear_orbital(j);
                            auto sign2 = det.parity(j, b);
                            if (sign1 ^ sign2)
                                value = -value;
                        }
                        int ii = i / 2;
                        int jj = j / 2;
                        int aa = a / 2;
                        int bb = b / 2;
                        alphabeta_data2RDM[idx2RDM(ii, aa, jj, bb)] += value;
                    }
                }
            }
        }

        if (num_threads > 1)
        {
#ifndef CDFCI_RDM_SERIAL
#pragma omp critical
#endif
            {
                for (size_t it = 0; it < alpha_data2RDM.size(); ++it)
                {
                    alpha_data2RDM_[it] += alpha_data2RDM[it];
                    beta_data2RDM_[it] += beta_data2RDM[it];
                    alphabeta_data2RDM_[it] += alphabeta_data2RDM[it];
                }
            }
        }
#ifndef CDFCI_RDM_SERIAL
    } // end omp parallel
#endif
}

template <typename W>
void RDM<W>::symmetrize2RDMSqr()
{
    for (auto aa = 0; aa < norb_; ++aa)
        for (auto bb = aa + 1; bb < norb_; ++bb)
        {
            alpha_data2RDM_[idx2RDM(bb, bb, aa, aa)] =
                alpha_data2RDM_[idx2RDM(aa, aa, bb, bb)];
            alpha_data2RDM_[idx2RDM(bb, aa, aa, bb)] =
                -alpha_data2RDM_[idx2RDM(aa, aa, bb, bb)];
            alpha_data2RDM_[idx2RDM(aa, bb, bb, aa)] =
                -alpha_data2RDM_[idx2RDM(aa, aa, bb, bb)];

            beta_data2RDM_[idx2RDM(bb, bb, aa, aa)] =
                beta_data2RDM_[idx2RDM(aa, aa, bb, bb)];
            beta_data2RDM_[idx2RDM(bb, aa, aa, bb)] =
                -beta_data2RDM_[idx2RDM(aa, aa, bb, bb)];
            beta_data2RDM_[idx2RDM(aa, bb, bb, aa)] =
                -beta_data2RDM_[idx2RDM(aa, aa, bb, bb)];
        }

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = ii + 1; aa < norb_; ++aa)
            for (auto bb = 0; bb < norb_; ++bb)
            {
                if ((bb == ii) || (bb == aa))
                    continue;

                alpha_data2RDM_[idx2RDM(bb, aa, ii, bb)] =
                    -alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(ii, bb, bb, aa)] =
                    -alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(bb, bb, ii, aa)] =
                    alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(aa, ii, bb, bb)] =
                    alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(bb, ii, aa, bb)] =
                    -alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(aa, bb, bb, ii)] =
                    -alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                alpha_data2RDM_[idx2RDM(bb, bb, aa, ii)] =
                    alpha_data2RDM_[idx2RDM(ii, aa, bb, bb)];

                beta_data2RDM_[idx2RDM(bb, aa, ii, bb)] =
                    -beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(ii, bb, bb, aa)] =
                    -beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(bb, bb, ii, aa)] =
                    beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(aa, ii, bb, bb)] =
                    beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(bb, ii, aa, bb)] =
                    -beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(aa, bb, bb, ii)] =
                    -beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
                beta_data2RDM_[idx2RDM(bb, bb, aa, ii)] =
                    beta_data2RDM_[idx2RDM(ii, aa, bb, bb)];
            }

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = ii + 1; aa < norb_; ++aa)
            for (auto jj = ii + 1; jj < norb_; ++jj)
                for (auto bb = aa + 1; bb < norb_; ++bb)
                {
                    if (bb == jj)
                        continue;
                    alpha_data2RDM_[idx2RDM(jj, aa, ii, bb)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(ii, bb, jj, aa)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(jj, bb, ii, aa)] =
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(aa, ii, bb, jj)] =
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(aa, jj, bb, ii)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(bb, ii, aa, jj)] =
                        -alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    alpha_data2RDM_[idx2RDM(bb, jj, aa, ii)] =
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];

                    beta_data2RDM_[idx2RDM(jj, aa, ii, bb)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(ii, bb, jj, aa)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(jj, bb, ii, aa)] =
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(aa, ii, bb, jj)] =
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(aa, jj, bb, ii)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(bb, ii, aa, jj)] =
                        -beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    beta_data2RDM_[idx2RDM(bb, jj, aa, ii)] =
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                }

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = ii + 1; aa < norb_; ++aa)
            for (auto bb = 0; bb < norb_; ++bb)
                alphabeta_data2RDM_[idx2RDM(bb, bb, aa, ii)] =
                    alphabeta_data2RDM_[idx2RDM(bb, bb, ii, aa)];

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = ii + 1; aa < norb_; ++aa)
            for (auto jj = 0; jj < norb_; ++jj)
                for (auto bb = 0; bb < norb_; ++bb)
                    alphabeta_data2RDM_[idx2RDM(aa, ii, bb, jj)] =
                        alphabeta_data2RDM_[idx2RDM(ii, aa, jj, bb)];

    if (spinsep_)
        return;

    for (auto ii = 0; ii < norb_; ++ii)
        for (auto aa = 0; aa < norb_; ++aa)
            for (auto jj = 0; jj < norb_; ++jj)
                for (auto bb = 0; bb < norb_; ++bb)
                {
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alpha_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        beta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alphabeta_data2RDM_[idx2RDM(ii, aa, jj, bb)];
                    data2RDM_[idx2RDM(ii, aa, jj, bb)] +=
                        alphabeta_data2RDM_[idx2RDM(jj, bb, ii, aa)];
                }
}

/************************************
  Print RDMs
*************************************/
template <typename W>
void RDM<W>::print1RDM(std::ostream &stream) const
{
    if (spinsep_)
    {
        for (auto val : alpha_data1RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";
        for (auto val : beta_data1RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";
    }
    else
    {
        for (auto val : data1RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";
    }
    return;
}

template <typename W>
void RDM<W>::print2RDM(std::ostream &stream) const
{
    if (spinsep_)
    {
        for (auto val : alpha_data2RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";

        for (auto val : beta_data2RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";

        for (auto val : alphabeta_data2RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";
    }
    else
    {
        for (auto val : data2RDM_)
            stream << std::setprecision(16) << val << " ";
        stream << "\n";
    }
    return;
}

template <typename W>
void RDM<W>::output_rdm(NumericalType &zero_rdm, Matrix &one_rdm, Tensor4 &two_rdm)
{
    zero_rdm = data0RDM_;
    // Our flat buffers are row-major. For transition densities reversing the
    // indices would silently exchange bra and ket.
    one_rdm = Eigen::Map<Matrix>(data1RDM_.data(), norb_, norb_).transpose();
    two_rdm = Eigen::TensorMap<Tensor4>(data2RDM_.data(), norb_, norb_, norb_, norb_)
                  .shuffle(Eigen::array<int, 4>{3, 2, 1, 0});
}

#endif
