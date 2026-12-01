# Test

CDFCI uses a regression-style test gate driven by doctest and input sets in
`regression_tests/`.

## What gets executed

* `cmake --build build --target cdfci_test` builds the single-thread test.
* When OpenMP is available, the default build also provides
  `cdfci_test_omp`.
* `ctest --test-dir build --output-on-failure` runs every case separately for
  the serial executable and, when available, the OpenMP executable. For
  example, `ctest --test-dir build -R cdfci.openmp.n2_ccpvdz_psi4` runs only
  that OpenMP case.

The main test entry is `test/test_system.cpp`, which loads each case from
`regression_tests/<system>/input.json`, runs the solver, and compares the final
energy against `result.txt` tolerance.

## Regression case layout

Each case directory under `regression_tests/` typically contains:

* `input.json`: CDFCI input configuration.
* `result.txt`: reference energy and allowed tolerance.
* `output` (optional): sample output snapshot.
* `README.md` (optional): case-specific notes.

## Notes

* These are regression tests for stability and reproducibility, not strict
  full-convergence proofs for every run length.
* Numerical tolerance is intentionally case-dependent.

## Optional MPI regression tests

Configure with `-DCDFCI_ENABLE_MPI=ON`, build `cdfci`, `cdfci_mpi`, and
`cdfci_mpi_serial`, then run `ctest --test-dir build -L mpi --output-on-failure`.
Up to six short cases use the existing H2O/STO-3G FCIDUMP and cover the
single-rank fallback against serial CDFCI, two-rank scalar and block updates,
four-rank block updates, two-rank hybrid MPI/OpenMP, and rejection of an invalid
block size. Hybrid coverage is registered only when OpenMP is available.

The multi-rank cases compare fixed-iteration final energies with a numerical
baseline. Each MPI launch has a 90-second timeout, and CTest runs these cases serially so
they do not compete for MPI slots.
The generated input is placed in the CMake build directory, which must be
visible to every rank when tests run across nodes. The hybrid case skips when
the allocation cannot provide two OpenMP threads per rank.
