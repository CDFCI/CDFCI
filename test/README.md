
# CDFCI Test Suite

CDFCI uses a regression-based test framework built on doctest and the input cases in `regression_tests/`. CMake/CTest is the authoritative entry point.

## 1. Running Tests

Build all enabled targets before running CTest:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

The default build provides:

| Target | Description |
| --- | --- |
| `cdfci_test` | Single-thread test suite |
| `cdfci_test_omp` | OpenMP test suite, when available |
| `cdfci_test_fcidump` | Integral and FCIDUMP tests |
| `cdfci_test_fcidump_omp` | OpenMP integral tests |

The legacy `make test` / `make check` commands cover only `test_fcidump.cpp` and `test_system.cpp` (serial and OpenMP). They include numerical correction regressions but omit separate checkpoint, correction-formula, shifted-cache, frontend, Python, MPI, and benchmark checks.

## 2. Core Test Coverage

### Integral and FCIDUMP Tests

`cdfci_test_fcidump` checks:

- Packed RHF storage against the previous sparse representation.
- Zero and duplicate records, spin symmetry, excitation tables and connectivity.
- Integral export, frozen orbitals and OptOrbFCI tensor storage.
- Sparse storage for UHF and manually constructed tensors.
- Shared RHF spin channels through matrix entries and column interfaces.
- Buffered numeric input against formatted extraction, including buffer boundaries, signed values, range limits and malformed records.

The OpenMP variant additionally compares excitation columns generated with one and multiple threads, including equal-magnitude entries and different thresholds.

```bash
ctest --test-dir build -R '^cdfci.integrals$' --output-on-failure
ctest --test-dir build -R '^cdfci.integrals.openmp$' --output-on-failure
```

### Coordinate updates

`cdfci.coordinate_updates` and its OpenMP variant check multiword keys,
ties, cancellation, compression, multi-state corrections, an empty block,
and exception propagation with one and two selection threads. Five columns
share one target across three batches in the two-thread test. The serial
fixture requires only a one-argument `get_column`.
The water test reads the wavefunction again after each update, ranks the
rows independently and checks that the solver selected the same block.
On QUEST water, the tests check the actual thread count during scoring
for `coordinate_pick_threads` = 1, 2 and 0, reject negative values, and
compare selected determinants and energies for one and three coordinates.
The sector solver test also compares XCDFCI iterations, energies, residuals
and spin in all four water sectors with 2 targets and 5 working states.
MPI tests compare candidate rows with the local wavefunction before and
after correcting the selected rows. They also check ties across ranks.
`cdfci.compressed_restart` resumes the same OpenMP checkpoint in serial and
OpenMP, with and without energy correction.

### Molecular Regression Tests

The main entry point is `test/test_system.cpp`.

Each case loads:

- `input.json`: Solver configuration.
- `result.txt`: Reference energy and tolerance.

The solver's final energy is compared against the reference.

```bash
ctest --test-dir build -R cdfci.openmp.n2_ccpvdz_psi4
```

The complete CTest suite runs each applicable case against both serial and OpenMP executables.

## 3. Energy Correction Tests

The default suite validates both correction formulas and their integration into CDFCI.

Coverage includes:

- PT2/Olsen formulas against independent calculations.
- Two- and three-column wavefunction storage.
- Memory capacity with correction enabled and disabled.
- Compatibility with existing wavefunction checkpoint formats.
- Reporting-time correction and JSON result fields.
- Shifted cached line-search behavior.
- Rejection of the removed final-perturbation configuration.
- Python frontend and orbital optimization behavior, including unchanged RDMs.

Correction unit tests additionally verify:

- Full-table and rank-partitioned reductions, including empty partitions.
- Fixed HF pivot, including cases where HF is not the largest coefficient.
- One- and four-thread reductions.
- PT2-only and Olsen modes.
- Excitation-relative diagonal calculations against full occupied-pair sums.
- Sparse UHF integrals, energy shifts and determinants crossing the 64-bit boundary.
- Double-precision PT2/Olsen calculations against an independent bordered matrix solve.
- Correct handling of changes in the current energy while external rows remain unchanged.

Run the relevant tests with:

```bash
ctest --test-dir build \
  -R 'correction|shifted_cache|checkpoint|storage_capacity|frontend' \
  --output-on-failure
```

## 4. Numerical Regression and Convergence Tests

### Fixed-Trajectory Regressions

Three H₂O/STO-3G cases use the existing FCIDUMP:

| Case | Coordinates | External Hc Threshold | Olsen |
| --- | ---: | ---: | --- |
| `pt2_scalar` | 1 | 0 | Off |
| `olsen_scalar` | 1 | 0 | On |
| `olsen_block_compressed` | 4 | 0.001 | On |

Each case runs for 101 iterations and checks reports at iterations 25, 50, 75, 100 and 101.

The tests compare variational energies, individual correction terms, corrected energies and residual diagnostics against fixed references. They also verify that enabling correction does not change the variational trajectory.

Both serial and OpenMP containers run the golden cases with one thread. Separate unit tests cover actual multi-thread updates.

Optional MPI integration tests additionally cover PT2/Olsen across one, two and four ranks, including hybrid MPI/OpenMP execution.

Run the numerical regression cases with:

```bash
ctest --test-dir build -L numerical_regression --output-on-failure
```

See `regression_tests/energy_correction/README.md` for reference provenance and tolerances.

### Full Convergence Tests

Additional H₂O/STO-3G and LiH/STO-3G cases use independently generated integrals.

Starting from Hartree–Fock, each system is tested in three modes:

1. Raw CDFCI.
2. CDFCI + External PT2.
3. CDFCI + External PT2 + Internal Olsen.

The tests require:

- Actual convergence.
- Agreement with independent FCI references.
- Vanishing correction terms.
- Agreement at fixed intermediate checkpoints.

Serial and OpenMP execution produce four CTest cases.

```bash
ctest --test-dir build -L convergence --output-on-failure
```

To rerun the tests and plot the complete measured energy trajectories:

```bash
python3 test/plot_convergence.py \
    --test-binary build/bin/cdfci_test \
    --output-dir build/convergence-report
```

Plotting requires NumPy and Matplotlib. The C++ convergence tests do not require PySCF or plotting packages.

Fixture details are documented in:

`regression_tests/energy_correction/convergence/README.md`

## 5. Optional Test Components

### Python Tests

Configure with:

```bash
-D CDFCI_BUILD_PYTHON=ON
```

The `cdfci.python_correction` test checks:

- File-based and in-memory integral frontends.
- Python correction result fields.
- RDM compatibility during orbital optimization.

### Benchmark Tests

Configure with:

```bash
-D CDFCI_BUILD_BENCHMARKS=ON
```

This adds serial and, when available, OpenMP tests for benchmark output and streaming behavior.

Tests use temporary directories and do not modify historical experiment manifests or results.

### MPI Tests

Configure with:

```bash
-D CDFCI_ENABLE_MPI=ON
```

Build the required targets:

```bash
cmake --build build --target \
    cdfci cdfci_mpi cdfci_mpi_serial cdfci_mpi_result_test
```

Run:

```bash
ctest --test-dir build -L mpi --output-on-failure
```

Up to fifteen short integration cases cover:

- Single-rank fallback against serial CDFCI.
- Two-rank scalar and block updates.
- Four-rank block updates.
- Hybrid two-rank MPI/OpenMP execution.
- Invalid block-size rejection.
- Single-rank correction agreement with serial CDFCI.
- Two-rank PT2-only and Olsen runs.
- Four-rank Olsen execution.
- Hybrid MPI/OpenMP Olsen execution.

The tests compare fixed-iteration energies and verify unchanged variational trajectories and consistent external PT2 results.

**Execution constraints:**

- Each MPI test has a 90-second timeout.
- CTest runs MPI cases serially to avoid competing for MPI slots.
- Generated inputs must be accessible from every rank when running across nodes.
- Hybrid tests are skipped if the allocation cannot provide two OpenMP threads per rank.

## 6. Regression Case Structure

A typical directory under `regression_tests/` contains:

| File | Purpose |
| --- | --- |
| `input.json` | CDFCI input configuration |
| `result.txt` | Reference energy and tolerance |
| `reference.json` | Correction report records and absolute tolerance |
| `output` | Optional sample output |
| `README.md` | Optional case-specific documentation |

Numerical tolerances are case-dependent. These tests primarily establish stability and reproducibility, rather than proving full convergence for every prescribed run length.

## 7. CI Execution Strategy

The CI pipeline balances comprehensive coverage against build and execution costs.

| Platform / Job | Coverage |
| --- | --- |
| Linux | Complete serial benchmark-output checks and one OpenMP output smoke test |
| macOS | Full numerical regressions; optional benchmark tools are not rebuilt |
| MPI | Combined raw, PT2-only and Olsen correction checks |
| Molecular regression | Executed on every CI run |
| Unit/frontend/correction | Executed in a separate timed step |

Additional CI optimizations include:

- Molecular regressions use two CTest CPU slots.
- OpenMP tests reserve their requested slots to avoid oversubscription.
- Linux builds application/test binaries, Python modules and available dependency sources once.
- Regression and example jobs reuse these artifacts in parallel.
- CTest paths are regenerated without rebuilding CDFCI targets.
- Tag packaging reuses installed Linux binaries after regressions pass.
- Linux and MPI use GCC 11 with compatible ccache entries; macOS maintains its own compiler cache.
- Test logs and cache statistics are retained.
- New updates cancel older CI runs for the same PR or ref.

Full molecular-regression frequency remains unchanged until remote execution timings are reviewed.

## Summary

The CDFCI test framework has several complementary layers:

| Layer | Main purpose |
| --- | --- |
| Unit tests | Validate individual algorithms and data structures |
| Integral tests | Verify FCIDUMP parsing and Hamiltonian construction |
| Numerical regressions | Detect changes in established solver trajectories |
| Formula tests | Independently validate PT2/Olsen corrections |
| Convergence tests | Verify convergence and agreement with FCI |
| Python tests | Check frontend and result compatibility |
| MPI tests | Validate distributed execution and synchronization |
| Benchmark tests | Verify benchmark output and streaming behavior |

CMake/CTest provides the complete test gate. The legacy Makefile targets cover only a subset and should not be treated as equivalent to the full test suite.
