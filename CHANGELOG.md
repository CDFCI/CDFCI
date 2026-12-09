# Changelog

All notable changes to **CDFCI** will be documented in this file.
This project follows [Semantic Versioning](https://semver.org/) and Git Flow branching model.

---

## [v1.2.0] - Unreleased

### Added

* Single-state serial/OpenMP/MPI external PT2 with an optional internal Olsen
  term. Enabling correction automatically caches diagonals, changing records
  from `{c,b}` to `{c,b,H_ii}`; disabled runs retain two-column records.
* More regression tests, benchmarks and convergence plotting tools.
* Python exposure of correction.
* CI coverage for the compiled module.

### Changed

* RHF FCIDUMP integrals use eightfold-symmetric packed spatial storage.
  RHF double-excitation tables share equivalent spin channels.
  Construction uses parallel sorting. UHF remains sparse.
* Improve FCIDUMP parsing performance, robustness, and compatibility.
* Cached diagonals are reused whenever possible.
* Ensure accurate nnz counts, capacity checks, and energy-shift-consistent
  checkpointing while preserving backward compatibility.

### Compatibility and scope

* Removed the public C++ parsing helpers `Fcidump::read_parameter()` and
  `Fcidump::read_parameters()`.
* Removed the top-level `perturbation` entry and final Hc reconstruction.
  Use `solver.cdfci.energy_correction.external=true` (or the MPI equivalent),
  with `internal` selecting the optional Olsen term. Results use stored Hc;
  `Result.energy` remains variational.
* OptOrbFCI requires both `rdm.compute_1RDM=true` and `rdm.compute_2RDM=true`,
  with `rdm.spin_seperate=false`. Nonzero `optimal_orbitals.init_iteration`
  is rejected because OptOrbFCI resume is not implemented.
* MPI supports correction, but doesn't support RDMs and wavefunction save/load
  yet.

---

## [v1.1.0] - 2026-12-01

### Added

* Added an optional MPI version of CDFCI that supports single-coordinate and block updates. When OpenMP is available, each MPI process can also use multiple threads.
* MPI regression coverage for single-rank fallback, multi-rank scalar and block
  updates, hybrid execution, and invalid configuration handling.
* CMake and CI support for opt-in MPI builds and tests.

### Changed

* Shared coordinate update and convergence interface between serial and MPI solvers.
* Project and executable version set to 1.1.0.

### Validation

* All 18 serial/OpenMP and 6 MPI CTest cases passed. MPI cases ran under
  Slurm and the ranks could communicate normally.
* Two-node CDFCI regression passed with MPICH 4.2.0 and OpenMPI 5.0.6.
* The MPICH solver produced matching energies at two, three, and four nodes for
  a fixed-iteration H2O/cc-pVDZ case.

### Limitations

* MPI is disabled by default and is built from source against the target cluster's MPI implementation. Standard release binaries omit MPI targets.
* MPI solver does not support excited states, perturbation or RDM calculation, or wavefunction load/save.

---

## [v1.0.0] - 2026-04-29

### Highlights

* First stable public release of the CDFCI C++ solver family.
* Regression tests pass on current `develop` branch release candidate.
* Release pipeline and packaging workflow hardened for reproducible delivery.

### Recap from v0.9.0-pre

The following feature-complete foundations from `v0.9.0-pre` remain part of `v1.0.0`:

* Solver executables: `cdfci`, `cdfci_omp`, `xcdfci`, `optorbfci`, and `cdfci_tools`.
* JSON-based configuration interface for Hamiltonian/solver options.
* Regression test framework with reference systems in `regression_tests/`.
* Reproducibility inputs and scripts in `examples/` and `papers/`.
* Developer and contributor documentation (`README`, `README_zh`, `DEVELOPING`, `CONTRIBUTING`).

### Added

* Build/release targets in `Makefile`:
    * `check` (alias of test gate)
    * `install` / `uninstall` for system deployment
    * `release-check` for end-to-end pre-release validation
* CI trigger expansion:
    * `develop` + `master` branch validation
    * tag trigger `v*` for release builds
* Release artifact workflow in GitHub Actions:
    * build binaries
    * package tarball with `bin/`, `README.md`, `CHANGELOG.md`, `LICENSE`
    * upload versioned release artifact

### Changed

* `clean` target now removes actual generated binaries under `bin/` and debug/test outputs.
* Changelog status aligned with implementation (checkpoint/restart support exists in solver options).
* Release narrative updated from pre-release planning to stable release record.

### Validation

* `make test` passes for regression suite.
* Release targets validated via dry-run (`make -n install`, `make -n uninstall`, `make -n clean`).

### Known Limitations

* Python interface is intentionally not included in v1.0.0.

### License

* BSD 3-Clause License

---

## [v0.9.0-pre] - 2025-09-22

### Highlights

* First feature-complete implementation of CDFCI and its variants (OptOrbFCI, xCDFCI, mCDFCI)
* Provides reproducible workflows, regression tests, and CI integration.
* Pre-release version intended for collaborator testing and feedback.

### Added

* Solvers:
    * `cdfci` (single-threaded) and `cdfci_omp` (OpenMP parallel)
    * `optorbfci` (single-threaded)
    * `xcdfci` (single-threaded)
* Auxiliary executable: `cdfci_tools`
* JSON-based configuration interface
* Regression test framework and example systems
* Reproducibility scripts for benchmark datasets
* GitHub Actions workflow for CI testing
* CONTRIBUTING and DEVELOPING guides

### Changed

* Project restructured with dedicated  `examples`, `regression_tests` and `papers` directories
* New `README` and `README_zh` with algorithm overview and usage guide
* Legacy `develop/xxx` branches migrated to `feature/xxx`

### License

* BSD 3-Clause License

### Limitations

* Convergence depends strongly on the choice of initial state
* Python interface not yet available

### Missing Features

* Python interface
