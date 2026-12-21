#include "test.h"
#include "../include/wavefunction.h"
#include <utility>

namespace {
using Det = Determinant<1>;
#ifdef CDFCI_SOLVER_SERIAL
using Table = ContainerRobinhood<Det, std::array<double, 2>,
                                DeterminantHash<1>, DeterminantEqual<1>>;
#else
using Table = ContainerCuckoo<Det, std::array<double, 2>,
                             DeterminantHashRobinhood<1>, DeterminantEqual<1>>;
#endif

template <bool Cached>
void check_transfers() {
    using W = WaveFunction<Table, 1, Cached>;
    Det key, old_key;
    key.repr[0] = 1;
    old_key.repr[0] = 2;
    W source(256);
    source.local_add_x(key, 2.0);
    source.local_add_z(key, 3.0);
    source.set_global_scalars(4.0, 6.0, 0.5);
    const auto *storage = &*source.begin();

    // MPI returns a wavefunction, then assigns it to the program's result.
    // Both transfers must retain the buckets, regardless of copy elision.
    W returned(std::move(source));
    CHECK(&*returned.begin() == storage);
    W result(64);
    result.local_add_x(old_key, 7.0);
    result = std::move(returned);
    CHECK(&*result.begin() == storage);
    REQUIRE(result.size() == 1);
    CHECK(result.size_x() == 1);
    CHECK(result.size_z() == 1);
    CHECK(result.local_get_value_or_zero(key)[0] == 2.0);
    CHECK(result.local_get_value_or_zero(key)[1] == 3.0);
    CHECK(result.get_scale() == 0.5);
    CHECK(result.get_variational_energy() == 1.5);
    if constexpr (Cached)
        CHECK(std::isnan(result.local_get_value_or_zero(key)[2]));

    // Explicit copies still provide independent storage and scalar state.
    W copied(result);
    CHECK(&*copied.begin() != storage);
    W assigned(64);
    assigned = result;
    CHECK(&*assigned.begin() != storage);
    result.local_add_x(key, 1.0);
    CHECK(copied.local_get_value_or_zero(key)[0] == 2.0);
    CHECK(assigned.local_get_value_or_zero(key)[0] == 2.0);
    CHECK(copied.get_scale() == 0.5);
    CHECK(assigned.get_variational_energy() == 1.5);
}
} // namespace

TEST_CASE("wavefunction moves transfer storage and copies remain independent") {
    Det::constuct_masks();
    check_transfers<false>();
    check_transfers<true>();
}
