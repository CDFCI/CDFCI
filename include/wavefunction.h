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

#ifndef CDFCI_WAVEFUNCTION_H
#define CDFCI_WAVEFUNCTION_H 1

#include "config.h"
#include "vecmath.h"
#include "container.h"
#include "determinant.h"
#include "hamiltonian.h"
#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <cstddef>
#include <type_traits>

#define DEFINE_ACCESSORS(NAME, MEMBER)                                 \
    data_matrix_type get_##NAME##_double() const {                     \
         return to_double_precision(MEMBER); }                         \
    quad_data_matrix_type get_##NAME() const { return MEMBER; }        \
    void set_##NAME(quad_data_matrix_type val) { MEMBER = val; }       \
    void set_##NAME(data_matrix_type val) {                            \
        MEMBER = to_quad_precision(val); }                             \
    void update_##NAME(quad_data_matrix_type inc) {                    \
         add_assign(MEMBER, inc); }                                    \
    void update_##NAME(data_matrix_type inc) {                         \
         add_assign(MEMBER, to_quad_precision(inc)); }

#define IDX(i, j) ((i) + (j) * (CAPACITY))
#define X(i) ((i))
#define Z(i) ((i) + (CAPACITY))

using namespace vecmath;

template <typename Container, int CAPACITY = 1>
class WaveFunctionBase
{
public:
    using key_type = typename Container::key_type;
    using mapped_type = typename Container::mapped_type; // {x, z}
    using hasher = typename Container::hasher;
    using key_equal = typename Container::key_equal;
    using iterator = typename Container::iterator;
    using const_iterator = typename Container::const_iterator;

    using data_type = std::conditional_t<(CAPACITY == 1), NumericalType, std::array<NumericalType, CAPACITY>>;
    using data_matrix_type = std::conditional_t<(CAPACITY == 1), NumericalType, std::array<NumericalType, CAPACITY * CAPACITY>>;
    using quad_data_type = std::conditional_t<(CAPACITY == 1), QUAD_PRECISION, std::array<QUAD_PRECISION, CAPACITY>>;
    using quad_data_matrix_type = std::conditional_t<(CAPACITY == 1), QUAD_PRECISION, std::array<QUAD_PRECISION, CAPACITY * CAPACITY>>;

    static constexpr int STATE_CAPACITY = CAPACITY;
    int num_working_states = CAPACITY; // active columns, with CAPACITY as the physical stride

protected:
    /* Data */
    // Store the wavefunction {i, {x_i, z_i}} where z approximates Hx
    Container data_;
    // {x'x, z'z}
    std::array<quad_data_matrix_type, 2> norm_square_ = {};
    // x'z
    quad_data_matrix_type dot_product_ = {};
    // scale factor
    ScaleFactorType scale_factor_ = static_cast<ScaleFactorType>(1.0);
    // energy estimate
    data_type energy_ = {};

    size_t capacity_ = 0;

public:
    /* Constructors */
    WaveFunctionBase(size_t capacity = 16)
    {
        data_.reserve(capacity);
        capacity_ = capacity;
    }

    WaveFunctionBase(const WaveFunctionBase &) = default;
    WaveFunctionBase &operator=(const WaveFunctionBase &) = default;
    WaveFunctionBase(WaveFunctionBase &&) = default;
    WaveFunctionBase &operator=(WaveFunctionBase &&) = default;

    /* Destructor */
    virtual ~WaveFunctionBase() = default;

    virtual void clear()
    {
        data_.clear();
        norm_square_ = {};
        dot_product_ = {};
        scale_factor_ = static_cast<ScaleFactorType>(1.0);
    }

    void reserve_capacity(size_t capacity = 16)
    {
        //TODO: return a flag indicating whether reserve is successful.
        data_.reserve(capacity);
        capacity_ = capacity;
    }

    /* Iterators */
    // WARNING:
    //   Iterator may be invalidated by other threads if
    // running in parallel.
    const_iterator begin() const { return data_.begin(); }

    const_iterator end() const { return data_.end(); }

    iterator begin() { return data_.begin(); }

    iterator end() { return data_.end(); }

    /* Other member functions */
    size_t size() const { return data_.size(); }

    DEFINE_ACCESSORS(xx, norm_square_[0])
    DEFINE_ACCESSORS(zz, norm_square_[1])
    DEFINE_ACCESSORS(xz, dot_product_)

    ScaleFactorType get_scale() const { return scale_factor_; }
    void set_scale(ScaleFactorType s) { scale_factor_ = s; }
    void set_scale(NumericalType s) { scale_factor_ = (ScaleFactorType)s; }

    size_t capacity() const { return capacity_; }

    // Ground state: normalize wavefunction
    // Excited states: solve AU = BUΛ
    void compute_variational_energy(Eigen::MatrixXd *U = nullptr)
    {
        if constexpr (CAPACITY == 1) {
            const double xx = static_cast<double>(norm_square_[0]);
            if (U && (!(xx > 0) || !std::isfinite(xx)))
                throw std::runtime_error("Invalid norm for a single Ritz state.");
            energy_ = dot_product_ / norm_square_[0];
            if (U) {
                if (!std::isfinite(energy_))
                    throw std::runtime_error("Non-finite Ritz energy.");
                U->resize(1, 1);
                (*U)(0, 0) = 1.0 / std::sqrt(xx);
            }
        }
        else {
            Eigen::MatrixXd A(num_working_states, num_working_states);
            Eigen::MatrixXd B(num_working_states, num_working_states);

            for (int i = 0; i < num_working_states; ++i)
            for (int j = 0; j < num_working_states; ++j)
            {
                A(i, j) = dot_product_[IDX(i, j)];
                B(i, j) = norm_square_[0][IDX(i, j)];
            }

            // Eigen's generalized solver does not report a failed Cholesky
            // factorization of B. Check it only when extracting physical states.
            if (U && (!A.allFinite() || !B.allFinite() || B.llt().info() != Eigen::Success))
                throw std::runtime_error("Ritz matrices must be finite with positive definite X^T X.");

            Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(
                A, B, U ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly);
            if (solver.info() != Eigen::Success || !solver.eigenvalues().allFinite())
                throw std::runtime_error("Generalized Ritz eigensolver failed.");

            if (U) {
                const auto &vectors = solver.eigenvectors();
                const Eigen::MatrixXd gram = vectors.transpose() * B * vectors;
                if (!gram.allFinite() || !gram.isIdentity(1e-10))
                    throw std::runtime_error("Ritz states are not orthonormal in the X^T X metric.");
                *U = vectors;
            }

            for (int i = 0; i < num_working_states; ++i)
                energy_[i] = solver.eigenvalues()[i];
        }
    }

    data_type get_variational_energy() const {  return energy_; }

    data_type get_x(const key_type &det) const
    {
        data_type x = {};
        auto val = data_.find_val(det);
        if (val)
            x = slice_first_half(*val);
        return x;
    }

    data_type get_z(const key_type &det) const
    {
        data_type z = {};
        auto val = data_.find_val(det);
        if (val)
            z = slice_second_half(*val);
        return z;
    }

    data_type get_grad(const data_type &x, const data_type &z) const
    {
        return get_grad(x, z, get_xx_double());
    }

    data_type get_grad(const data_type &x, const data_type &z, const data_matrix_type &xx) const
    {
        if constexpr (CAPACITY == 1) {
            return (x * xx + z);
        } else {
            data_type g = {};
            for (int i = 0; i < num_working_states; ++i) {
                g[i] = z[i];
                for (int k = 0; k < num_working_states; ++k)
                    g[i] += x[k] * xx[IDX(k, i)];
            }
            return g;
        }
    }

    /* Helper function */
    quad_data_matrix_type to_quad_precision(const data_matrix_type &input) const {
        if constexpr (CAPACITY == 1) {
            return static_cast<QUAD_PRECISION>(input);
        } else {
            quad_data_matrix_type result = {};
            for (int j = 0; j < num_working_states; ++j)
                for (int i = 0; i < num_working_states; ++i)
                    result[IDX(i, j)] = static_cast<QUAD_PRECISION>(input[IDX(i, j)]);
            return result;
        }
    }

    data_matrix_type to_double_precision(const quad_data_matrix_type &input) const {
        if constexpr (CAPACITY == 1) {
            return static_cast<NumericalType>(input);
        } else {
            data_matrix_type result = {};
            for (int j = 0; j < num_working_states; ++j)
                for (int i = 0; i < num_working_states; ++i)
                    result[IDX(i, j)] = static_cast<NumericalType>(input[IDX(i, j)]);
            return result;
        }
    }

    void add_xz_outer(const data_type &left, const data_type &right)
    {
        if constexpr (CAPACITY == 1)
            dot_product_ += left * right;
        else
            for (int j = 0; j < num_working_states; ++j)
                for (int i = 0; i < num_working_states; ++i)
                    dot_product_[IDX(i, j)] += left[i] * right[j];
    }

    /* Debug function */
    void print_xx_xz(data_matrix_type &xx, data_matrix_type &xz) {
        if constexpr (CAPACITY == 1) {
            std::cout << "xx = " << static_cast<NumericalType>(xx)
                      << std::endl;
            std::cout << "xz = " << static_cast<NumericalType>(xz)
                      << std::endl;
        } else {
            std::cout << "xx = " << std::endl;
            for (int i = 0; i < num_working_states; i++) {
                for (int j = 0; j < num_working_states; j++) {
                    std::cout << static_cast<NumericalType>(xx[IDX(i, j)]) << " ";
                }
                std::cout << std::endl;
            }
            std::cout << "xz = " << std::endl;
            for (int i = 0; i < num_working_states; i++) {
                for (int j = 0; j < num_working_states; j++) {
                    std::cout << static_cast<NumericalType>(xz[IDX(i, j)]) << " ";
                }
                std::cout << std::endl;
            }
        }
    }

    void print_xx_xz() {
        auto xx = to_double_precision(norm_square_[0]);
        auto xz = to_double_precision(dot_product_);
        print_xx_xz(xx, xz);
    }

    void calculate_xx_xz() {
        data_matrix_type xx = {};
        data_matrix_type xz = {};
        for (auto it = begin(); it != end(); ++it) {
            if constexpr (CAPACITY == 1) {
                xx += it->second[0] * it->second[0];
                xz += it->second[0] * it->second[1];
            } else {
                for (int i = 0; i < num_working_states; i++)
                for (int j = 0; j < num_working_states; j++)
                {
                    xx[IDX(i, j)] += it->second[X(i)] * it->second[X(j)];
                    xz[IDX(i, j)] += it->second[X(i)] * it->second[Z(j)];
                }
            }
        }
        print_xx_xz(xx, xz);
    }
};

template <typename Container, int CAPACITY = 1>
class WaveFunctionFragment : public WaveFunctionBase<Container, CAPACITY>
{
public:
    using Base = WaveFunctionBase<Container, CAPACITY>;
    using typename Base::key_type;
    using typename Base::mapped_type;
    using typename Base::hasher;
    using typename Base::key_equal;
    using typename Base::iterator;
    using typename Base::const_iterator;
    using value_type = typename Container::value_type;

protected:
    using Base::data_;
    using Base::norm_square_;
    using Base::dot_product_;
    using Base::scale_factor_;
    using Base::capacity_;

    // A fragment carries signed changes, never wavefunction nonzero totals.
    int z_count_delta_ = 0;

public:
    WaveFunctionFragment(size_t capacity_ = 16)
        : Base(capacity_){}

    void clear() override
    {
        Base::clear();
        z_count_delta_ = 0;
    }

    int z_count_delta() const { return z_count_delta_; }
    void add_z_count_delta(int delta)
    {
#ifdef _OPENMP
#pragma omp atomic update
#endif
        z_count_delta_ += delta;
    }

    void push_back(const value_type &val) { data_.push_back(val); } // const reference
    void push_back(value_type &&val) { data_.push_back(std::move(val)); } // rvalue reference

    void push_back(const key_type &det, const mapped_type &val) { data_.emplace_back(det, val); }
    void push_back(key_type &&det, mapped_type &&val) { data_.emplace_back(std::move(det), std::move(val)); }

    void append(WaveFunctionFragment<Container, CAPACITY> &sub_xz)
    { data_.append(sub_xz); }
};

template <typename Container, int CAPACITY = 1, bool CACHE_HII = false>
class WaveFunction : public WaveFunctionBase<typename Container::template rebind<
    std::array<NumericalType, 2 * CAPACITY + (CACHE_HII ? 1 : 0)>>, CAPACITY>
{
public:
    static constexpr bool cache_hii = CACHE_HII;
    static_assert(!CACHE_HII || CAPACITY == 1, "H_ii caching supports one state");
    using container_type = typename Container::template rebind<
        std::array<NumericalType, 2 * CAPACITY + (CACHE_HII ? 1 : 0)>>;
    using Base = WaveFunctionBase<container_type, CAPACITY>;
    using typename Base::key_type;
    using typename Base::mapped_type;
    using typename Base::hasher;
    using typename Base::key_equal;
    using typename Base::iterator;
    using typename Base::const_iterator;
    using ContainerVectorType =
        ContainerVector<key_type, mapped_type, hasher, key_equal>;
    using wff_type = WaveFunctionFragment<ContainerVectorType, CAPACITY>;

    using typename Base::data_type;
    using typename Base::data_matrix_type;
    using typename Base::quad_data_type;
    using typename Base::quad_data_matrix_type;

protected:
    /* Data */
    using Base::data_;
    using Base::norm_square_;
    using Base::dot_product_;
    using Base::scale_factor_;
    using Base::capacity_;

    // Only the main wavefunction owns nonnegative nonzero counts.
    std::array<size_t, 2> size_ = {};

    static void apply_count_delta(size_t &count, int delta)
    {
        if (delta >= 0) {
            const auto increase = static_cast<size_t>(delta);
            if (increase > std::numeric_limits<size_t>::max() - count)
                throw std::overflow_error("Wavefunction nonzero count overflow");
            count += increase;
        } else {
            // Avoid negating the minimum signed value.
            const auto decrease = static_cast<size_t>(-(delta + 1)) + 1;
            if (decrease > count)
                throw std::logic_error("Wavefunction nonzero count would become negative");
            count -= decrease;
        }
    }

    NumericalType max_load_factor_;

    static mapped_type empty_record()
    {
        mapped_type value{};
        if constexpr (CACHE_HII) value[2] = std::numeric_limits<NumericalType>::quiet_NaN();
        return value;
    }

public:
    /* Constructors */
    WaveFunction(){}
    WaveFunction(size_t capacity_, NumericalType max_load_factor = 0.79)
        : Base(capacity_)
    { max_load_factor_ = max_load_factor;}

    void clear() override
    {
        Base::clear();
        size_ = {};
    }

    size_t size_x() const { return size_[0]; }
    size_t size_z() const { return size_[1]; }

    void apply_x_count_delta(int delta) { apply_count_delta(size_[0], delta); }
    void apply_z_count_delta(int delta) { apply_count_delta(size_[1], delta); }

    // Call after loading/initialization and any Hamiltonian energy shift.
    // Every stored row then has an ordinary double H_ii in its third slot.
    template <typename H>
    void cache_diagonals(const H &ham, bool only_missing = true)
    {
        if constexpr (CACHE_HII) {
            data_.loop([&](auto &entry) {
                if (only_missing && !std::isnan(entry.second[2])) return;
                auto det = entry.first;
                entry.second[2] = ham.get_diagonal(det);
            });
        }
    }

    // Reuse a stored diagonal if possible
    template <typename H>
    NumericalType get_diagonal(const H &ham, key_type det)
    {
        if constexpr (CACHE_HII) {
            NumericalType diagonal = 0;
            if (update_fn(data_, det, [&](auto &value) {
                    if (std::isnan(value[2])) value[2] = ham.get_diagonal(det);
                    diagonal = value[2];
                    return false;
                }))
                return diagonal;
        }
        return ham.get_diagonal(det);
    }

    NumericalType max_load_factor() const { return max_load_factor_; }

    void apply_energy_shift(NumericalType shift)
    {
        data_.loop([&](auto &entry) {
            const bool had_z = !is_zero_on_second_half(entry.second);
            add_assign_second_half(entry.second,
                multiply(slice_first_half(entry.second), -shift));
            this->apply_z_count_delta(static_cast<int>(!is_zero_on_second_half(entry.second)) - had_z);
            if constexpr (CACHE_HII) entry.second[2] -= shift;
        });
        add_assign(dot_product_, multiply(norm_square_[0], -static_cast<QUAD_PRECISION>(shift)));
        if (this->size_x() != 0) this->compute_variational_energy();
    }

private:
    // Update one entry and return its previous record (zero if newly inserted).
    mapped_type add_x_entry(key_type &det, data_type dx)
    {
        mapped_type val_new = empty_record();
        add_assign_first_half(val_new, dx);
        mapped_type old_value = {};
        auto update_functor = [dx, &old_value](mapped_type &val) {
            old_value = val;
            add_assign_first_half(val, dx);
            return false;
        };
        upsert(data_, det, update_functor, val_new);
        return old_value;
    }

    mapped_type add_z_entry(key_type &det, data_type dz)
    {
        mapped_type val_new = empty_record();
        add_assign_second_half(val_new, dz);
        mapped_type old_value = {};
        auto update_functor = [dz, &old_value](mapped_type &val) {
            old_value = val;
            add_assign_second_half(val, dz);
            return false;
        };
        upsert(data_, det, update_functor, val_new);
        return old_value;
    }

    mapped_type set_z_entry(key_type &det, data_type new_z)
    {
        mapped_type old_value = {};
        mapped_type val_new = empty_record();
        assign_second_half(val_new, new_z);
        auto update_functor = [new_z, &old_value](mapped_type &val) {
            old_value = val;
            assign_second_half(val, new_z);
            return false;
        };
        upsert(data_, det, update_functor, val_new);
        return old_value;
    }

public:

    void reserve_capacity(size_t capacity = 16, NumericalType max_load_factor = 0.79)
    {
        data_.reserve(capacity);
        capacity_ = capacity;
        max_load_factor_ = max_load_factor;
    }

    mapped_type local_get_value_or_zero(const key_type &det) const
    {
        mapped_type value = empty_record();
        auto found = data_.find_val(det);
        if (found)
            value = *found;
        return value;
    }

    void local_add_x(key_type &det, data_type dx)
    {
        const auto old_value = add_x_entry(det, dx);
        auto new_value = old_value;
        add_assign_first_half(new_value, dx);
        apply_x_count_delta(static_cast<int>(!is_zero_on_first_half(new_value)) -
                            static_cast<int>(!is_zero_on_first_half(old_value)));
    }

    void local_add_z(key_type &det, data_type dz)
    {
        local_add_z_and_get_x(det, dz);
    }

    data_type local_add_z_and_get_x(key_type &det, data_type dz)
    {
        const auto old_value = add_z_entry(det, dz);
        auto new_value = old_value;
        add_assign_second_half(new_value, dz);
        apply_z_count_delta(static_cast<int>(!is_zero_on_second_half(new_value)) -
                            static_cast<int>(!is_zero_on_second_half(old_value)));
        return slice_first_half(old_value);
    }

    int local_add_z_and_get_size_delta(key_type &det, data_type dz)
    {
        const auto old_value = add_z_entry(det, dz);
        auto new_value = old_value;
        add_assign_second_half(new_value, dz);
        return static_cast<int>(!is_zero_on_second_half(new_value)) -
               static_cast<int>(!is_zero_on_second_half(old_value));
    }

    mapped_type local_set_z(key_type &det, data_type new_z)
    {
        mapped_type old_value = set_z_entry(det, new_z);
        bool old_has_z = !is_zero_on_second_half(old_value);
        mapped_type new_value = old_value;
        assign_second_half(new_value, new_z);
        bool new_has_z = !is_zero_on_second_half(new_value);
        apply_z_count_delta(static_cast<int>(new_has_z) - static_cast<int>(old_has_z));
        return new_value;
    }

    void set_global_scalars(data_matrix_type xx,
                            data_matrix_type xz,
                            ScaleFactorType scale)
    {
        this->set_xx(xx);
        this->set_xz(xz);
        this->set_scale(scale);
        this->compute_variational_energy();
    }

    /* Update x or z */
    data_type update_x(key_type &det, data_type dx)
    {
        const auto vec_xz = add_x_entry(det, dx);

        // Update xx, xz and size
        // (x + dx)'*(x + dx) = x'*x + dx'*x + x'*dx +  dx'*dx
        // (x + dx)'*(z + dz) = x'*z + dx'*z + (x+dx)'*dz (the third part updated later)
        if constexpr (CAPACITY == 1) {
            this->update_xx(2.0 * vec_xz[0] * dx + dx * dx);
            this->update_xz(vec_xz[1] * dx);
        } else {
            for (int j = 0; j < this->num_working_states; ++j)
                for (int i = 0; i < this->num_working_states; ++i)
                {
                    norm_square_[0][IDX(i, j)] += dx[i] * vec_xz[X(j)] +
                        vec_xz[X(i)] * dx[j] + dx[i] * dx[j];
                    dot_product_[IDX(i, j)] += dx[i] * vec_xz[Z(j)];
                }
        }
        auto new_value = vec_xz;
        add_assign_first_half(new_value, dx);
        this->apply_x_count_delta(static_cast<int>(!is_zero_on_first_half(new_value)) -
                                 static_cast<int>(!is_zero_on_first_half(vec_xz)));
        return slice_first_half(new_value);
    }

    // Update z and store the updated wavefunction into sub_xz.
    // Return new_z.
    // Note:
    //   This function may be called in parallel. So dot_product_
    // and size_ are updated into sub_xz not *this, the wavefunction
    // itself, to avoid confliction. dot_product_ and size_
    // of *this need to be updated outside this function.
    //   Assume sub_xz is properly initialized.
    //   At zero threshold, apply every nonzero increment, even if x_new is zero.
    // Otherwise, missing rows and stored rows with zero x and z require
    // max_norm(scale * H_ji * x_i_new) > z_threshold.
    // Rows with nonzero x or z are always updated.
    // Applied increments remain H_ji * dx_i.
    template<typename C, typename H>
    data_type update_z(C &column, data_type dx, data_type x_new, H &ham,
                  const key_type &parent, NumericalType parent_diagonal,
                  wff_type &sub_xz,
                  NumericalType z_threshold = 0.0)
    {
        auto new_z = accumulate_hx(column, dx, x_new, ham, parent, parent_diagonal, sub_xz, z_threshold);
        if constexpr (CAPACITY > 1)
        {
            sub_xz.num_working_states = this->num_working_states;
            sub_xz.add_xz_outer(new_z, dx);
        }
        return new_z;
    }

private:
    template<typename C, typename H>
    data_type accumulate_hx(C &column, data_type dx, data_type x_new, H &ham,
                          const key_type &parent, NumericalType parent_diagonal,
                          wff_type &sub_xz, NumericalType z_threshold)
    {
        if (z_threshold == 0.0)
            return update_z_impl<false>(column, dx, x_new, ham, parent, parent_diagonal, sub_xz, z_threshold);
        return update_z_impl<true>(column, dx, x_new, ham, parent, parent_diagonal, sub_xz, z_threshold);
    }

    template<bool Compressed, typename C, typename H>
    data_type update_z_impl(C &column, data_type dx, data_type x_new, H &ham,
                            const key_type &parent, NumericalType parent_diagonal,
                            wff_type &sub_xz, NumericalType z_threshold)
    {
        data_type new_z = {}; // Store the recalculated z_i.
        NumericalType delta_xz = 0;
        NumericalType scale = this->get_scale();
        // Loop over the column
        for (auto &entry : column)
        {
            auto &det = entry.first;
            auto h = entry.second;
            mapped_type val_new = empty_record();

            // Determine whether to insert a new row or update an existing row.
            bool allow_insert = false;
            if constexpr (CAPACITY == 1)
            {
                val_new[1] = h * dx;
                if constexpr (Compressed)
                    allow_insert = std::abs(x_new * h * scale) > z_threshold;
            }
            else
            {
                for (int i = 0; i < this->num_working_states; ++i)
                {
                    val_new[Z(i)] = h * dx[i];
                    if constexpr (Compressed)
                        allow_insert |= std::abs(x_new[i] * h * scale) > z_threshold;
                }
            }
            int new_element = !is_zero_on_second_half(val_new);
            if constexpr (!Compressed) allow_insert = new_element != 0;
            mapped_type vec_xz = val_new;
            auto update_functor = [&](mapped_type &val) {
                if constexpr (CACHE_HII) {
                    if (std::isnan(val[2]))
                        val[2] = ham.get_connected_diagonal(parent, det, parent_diagonal);
                }
                new_element = -static_cast<int>(!is_zero_on_second_half(val));
                if constexpr (CAPACITY == 1)
                    val[1] += val_new[1];
                else
                    for (int i = 0; i < this->num_working_states; ++i)
                        val[Z(i)] += val_new[Z(i)];
                new_element += !is_zero_on_second_half(val);
                vec_xz = val;
                return false;
            };

            // Insert or update
            if (allow_insert)
            {
                // Only a missing row needs a new diagonal.
                if constexpr (CACHE_HII) {
                    if (!update_fn(data_, det, update_functor)) {
                        val_new[2] = ham.get_connected_diagonal(parent, det, parent_diagonal);
                        vec_xz[2] = val_new[2];
                        upsert(data_, det, update_functor, val_new);
                    }
                } else {
                    upsert(data_, det, update_functor, val_new);
                }
            }
            else
            {
                bool updated = false;
                update_fn(data_, det, [&](mapped_type &val) {
                    if (is_zero_on_first_half(val) && is_zero_on_second_half(val))
                        return false;
                    update_functor(val);
                    updated = true;
                    return false;
                });
                if (!updated) continue;
            }

            sub_xz.add_z_count_delta(new_element);
            sub_xz.push_back(det, vec_xz);
            if constexpr (CAPACITY == 1)
            {
                delta_xz += vec_xz[0] * val_new[1];
                new_z += vec_xz[0] * h;
            }
            else
                for (int i = 0; i < this->num_working_states; ++i)
                    new_z[i] += vec_xz[X(i)] * h;
        }

        if constexpr (CAPACITY == 1) sub_xz.update_xz(delta_xz);
        return new_z;
    }

public:
    // Return one final candidate row per touched determinant.
    // return the original visit count (including repeats)
    template<typename H>
    size_t update_coordinate(wff_type &selected, H &h, wff_type &candidates,
                             NumericalType threshold = 0.0)
    {
        candidates.clear();
        candidates.num_working_states = this->num_working_states;
        const size_t k = selected.size();
        if (!k) return 0;

        // Update all x.
        const auto src = selected.begin();
        std::vector<data_type> x_new(k);
        std::vector<NumericalType> diagonal(k);
        for (size_t j = 0; j < k; ++j) {
            auto &[det, value] = src[j];
            x_new[j] = update_x(det, slice_first_half(value));
            if constexpr (CACHE_HII) {
                if (!std::isnan(value[2]))
                    update_fn(data_, det, [&](auto &row) {
                        if (std::isnan(row[2])) row[2] = value[2];
                        return false;
                    });
                diagonal[j] = get_diagonal(h, det);
            }
        }

        // Assign updates to workers based on target determinant
        size_t workers = 1;
#ifndef CDFCI_SOLVER_SERIAL
        workers = omp_get_max_threads();
#endif
        const auto owner = [workers](const key_type &det) { return hasher{}(det) % workers; };

        using Column = typename H::Column;
        std::vector<wff_type> visits(workers); // update log for each destination group s
        // exact[s][j] = contribution from group s to the exact z of source j.
        std::vector<std::vector<data_type>> exact(workers, std::vector<data_type>(k));
        // routes[t][s] = Hamiltonian entries from task t to destination group s.
        std::vector<std::vector<Column>> routes(workers, std::vector<Column>(workers));
        const size_t lanes = std::max<size_t>(1, workers / k); // tasks per column

        for (size_t first = 0; first < k; first += workers) {
            const size_t tasks = std::min(workers, k - first) * lanes;
            parallel_for(tasks, [&](size_t task) {
                const size_t j = first + task / lanes;
                auto det = src[j].first;
                auto &route = routes[task];
                for (auto &column : route) column.clear();
                auto send = [&](Column column) {
                    if (workers == 1) {
                        route[0] = std::move(column);
                    } else {
                        for (const auto &edge : column)
                            route[owner(edge.first)].push_back(edge);
                    }
                };
#ifndef CDFCI_SOLVER_SERIAL
                if (lanes > 1) {
                    const auto *diag = CACHE_HII ? &diagonal[j] : nullptr;
                    const int lane = task % lanes;
                    if (lane == 0) send(h.get_column_serial_part(det, diag));
                    send(h.get_column_parallel_part(det, lane, lanes));
                    return;
                }
#endif
                if constexpr (CACHE_HII) send(h.get_column(det, &diagonal[j]));
                else send(h.get_column(det));
            });

            // Update z for each destination group in source order.
            parallel_for(workers, [&](size_t s) {
                for (size_t task = 0; task < tasks; ++task) {
                    const size_t j = first + task / lanes;
                    add_assign(exact[s][j], accumulate_hx(routes[task][s],
                        slice_first_half(src[j].second), x_new[j], h, src[j].first,
                        diagonal[j], visits[s], threshold));
                }
            });
        }

        int delta = 0;
        size_t count = 0;
        for (const auto &part : visits) {
            count += part.size();
            delta += part.z_count_delta();
            if constexpr (CAPACITY == 1) candidates.update_xz(part.get_xz());
        }
        candidates.add_z_count_delta(delta);
        this->apply_z_count_delta(delta);
        if constexpr (CAPACITY == 1) this->update_xz(candidates.get_xz());

        for (size_t j = 0; j < k; ++j) {
            auto &[det, value] = src[j];
            data_type z{};
            for (const auto &part : exact) add_assign(z, part[j]);
            // After summing all contributions to (H X)_j, add its outer
            // product with dx_j to X^T Z once, before correcting the stored z.
            if constexpr (CAPACITY > 1)
                this->add_xz_outer(z, slice_first_half(value));
            reinsert_new_z(det, z);
            assign_second_half(value, z);
            // Correct the last visit only.
            auto &part = visits[owner(det)];
            for (auto it = part.end(); it != part.begin();) {
                if (key_equal{}((--it)->first, det)) {
                    assign_second_half(it->second, z);
                    break;
                }
            }
        }

        // Groups are disjoint. In reverse order the first occurrence is final.
        if (candidates.capacity() < count) candidates.reserve_capacity(count);
        robin_hood::unordered_flat_set<key_type, hasher, key_equal> seen;
        for (const auto &part : visits) {
            seen.clear();
            seen.reserve(part.size());
            for (auto it = part.end(); it != part.begin();) {
                --it;
                if (seen.insert(it->first).second) candidates.push_back(*it);
            }
        }
        return count;
    }

private:
    template<typename F>
    static void parallel_for(size_t n, F work)
    {
        std::exception_ptr error;
#ifndef CDFCI_SOLVER_SERIAL
#pragma omp parallel for schedule(static) if(n > 1)
#endif
        for (size_t i = 0; i < n; ++i) {
            try { work(i); }
            catch (...) {
#ifndef CDFCI_SOLVER_SERIAL
#pragma omp critical(cdfci_update_error)
#endif
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
    }

public:
    // Check overflow
    // The purpose is to prevent the container to expand automatically, since
    // I do not find a way to disable automatic expansion.
    void check_overflow() const {
        if (this->size() > max_load_factor() * this->capacity())
        {
            std::cout << this->size() << ' ' << max_load_factor() << ' '
                      << this->capacity() << std::endl;
            throw std::overflow_error(
                "The wave function is almost full. Please increase max_memory "
                "(max_wavefunction_size) or z_threshold.");
        }
    }

    void reinsert_new_z(key_type &det, data_type new_z)
    {
        mapped_type vec_xz = set_z_entry(det, new_z);
        mapped_type new_value{};
        assign_second_half(new_value, new_z);
        const int size_delta = static_cast<int>(!is_zero_on_second_half(new_value)) -
                               static_cast<int>(!is_zero_on_second_half(vec_xz));
        this->apply_z_count_delta(size_delta);

        // Update xz
        // x*(z+dz) = xz + x*dz
        if constexpr (CAPACITY == 1) {
            this->update_xz(vec_xz[0] * (new_z - vec_xz[1]));
        } else {
            data_type correction = {};
            for (int j = 0; j < this->num_working_states; ++j)
                correction[j] = new_z[j] - vec_xz[Z(j)];
            this->add_xz_outer(slice_first_half(vec_xz), correction);
        }
    }

    // loop(f) accepts f(entry) or a read-only f(entry, get_x). The supplied
    // get_x is valid only during traversal. wf.get_x would relock the table.
    template <typename Func>
    void loop(Func&& f) {
        if constexpr (std::is_invocable_v<Func&, typename container_type::value_type&>)
            data_.loop(std::forward<Func>(f));
        else
            std::as_const(*this).loop(std::forward<Func>(f));
    }

    template <typename Func>
    void loop(Func&& f) const {
        if constexpr (std::is_invocable_v<Func&, const typename container_type::value_type&>)
            data_.loop(std::forward<Func>(f));
        else
            data_.loop(std::forward<Func>(f), [](const mapped_type &row) {
                if constexpr (CAPACITY == 1) return row[0];
                else {
                    data_type x;
                    std::copy_n(row.begin(), CAPACITY, x.begin());
                    return x;
                }
            });
    }
    template <typename Func>
    auto sum(Func &&f) const {
        return data_.sum(std::forward<Func>(f));
    }

    /* I/O: keep develop's coefficient/Hc format for single-state CDFCI. */
    int load_wavefunction(const std::string& path)
    {
        std::ifstream file(path, std::ios::in | std::ios::binary);
        if (!file) {
            std::cerr << "Error opening file for reading: " << path << "\n";
            return -1;
        }
        try {
            if constexpr (CACHE_HII) {
                // Files retain develop's {c, Hc} layout; H_ii is rebuilt after loading.
                uint64_t count = 0;
                if (!load(file, count)) return -2;
                data_.clear();
                for (uint64_t i = 0; i < count; ++i) {
                    key_type det{};
                    std::array<NumericalType, 2> coefficients{};
                    if (!load(file, det) || !load(file, coefficients)) return -2;
                    mapped_type value = empty_record();
                    value[0] = coefficients[0];
                    value[1] = coefficients[1];
                    upsert(data_, det, [&](auto &existing) {
                        existing = value;
                        return false;
                    }, value);
                }
            } else {
                const int status = data_.load_from_file(file);
                if (status != 0) return status;
            }
            size_t size_x = 0, size_z = 0;
            data_matrix_type xx = {}, xz = {};
            // develop writes scale as double, regardless of ScaleFactorType.
            double scale = 1;
            if (!load(file, size_x) || !load(file, size_z) ||
                !load(file, xx) || !load(file, xz) || !load(file, scale)) return -2;
            size_ = {size_x, size_z};
            norm_square_[0] = this->to_quad_precision(xx);
            dot_product_ = this->to_quad_precision(xz);
            scale_factor_ = static_cast<ScaleFactorType>(scale);
            this->energy_ = {};
            if (size_x != 0) this->compute_variational_energy();
            std::cout << "Load wavefunction with size_x = " << size_x
                      << ", size_z = " << size_z << std::endl;
        } catch (const std::exception& error) {
            std::cerr << "Exception: " << error.what() << std::endl;
            return -1;
        }
        return 0;
    }

    // Legacy checkpoints have no energy-origin metadata. Undo the supplied
    // Hamiltonian shift in the serialized b and c^T b, without changing *this.
    int dump_wavefunction(const std::string& path, NumericalType energy_shift = 0.0)
    {
        std::ofstream file(path, std::ios::out | std::ios::binary);
        if (!file) {
            std::cerr << "Error opening file for writing: " << path << "\n";
            return -1;
        }
        try {
            const uint64_t count = static_cast<uint64_t>(data_.size());
            dump(file, count);
            size_t size_z = 0;
            data_.loop([&](const auto &entry) {
                auto value = entry.second;
                if (energy_shift != 0)
                    add_assign_second_half(value,
                        multiply(slice_first_half(value), energy_shift));
                size_z += !is_zero_on_second_half(value);
                dump(file, entry.first);
                if constexpr (CACHE_HII) {
                    const std::array<NumericalType, 2> coefficients{
                        value[0], value[1]};
                    dump(file, coefficients);
                } else {
                    dump(file, value);
                }
            });
            if (!file) return -2;
            const size_t size_x = this->size_x();
            dump(file, size_x);
            dump(file, size_z);
            auto product = this->get_xz();
            if (energy_shift != 0)
                add_assign(product, multiply(this->get_xx(), static_cast<QUAD_PRECISION>(energy_shift)));
            const data_matrix_type xx = this->get_xx_double(), xz = this->to_double_precision(product);
            const double scale = static_cast<double>(scale_factor_);
            dump(file, xx);
            dump(file, xz);
            dump(file, scale);
            file.close();
            return file ? 0 : -2;
        } catch (const std::exception& error) {
            std::cerr << "Exception: " << error.what() << std::endl;
            return -1;
        }
    }


};

#endif
