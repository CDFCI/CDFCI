# CDFCI

[![CDFCI\_Test](https://github.com/CDFCI/CDFCI/actions/workflows/cdfci_test.yml/badge.svg?branch=master)](https://github.com/CDFCI/CDFCI/actions/workflows/cdfci_test.yml)

CDFCI (Coordinate Descent Full Configuration Interaction) is a modern, efficient solver for ground-state electronic structure calculations in quantum chemistry. Implemented in C++17, it supports compression of large-scale sparse wavefunctions and high-performance iterative solution. The symmetry-aware solver searches Abelian symmetry sectors independently and reports symmetry-resolved states.

Chinese version: [README_zh.md](doc/README_zh.md)

See the [User Guide](doc/USER_GUIDE.md) for symmetry, sector, and regression-workflow details.

---

## ✨ Algorithm Overview

CDFCI reformulates the full configuration interaction (FCI) eigenvalue problem as an unconstrained nonconvex optimization problem and solves it using adaptive coordinate descent with compression.

Key features:

* Coordinate-wise updates based on Slater determinants
* Controllable compression accuracy (`z_threshold`)
* Memory-aware truncation strategies
* Optional parallel implementation using OpenMP
* Optional MPI solver for calculations across multiple nodes
* Abelian symmetry-sector search with symmetry-resolved excited states and spin diagnostics

---

## 📄 References

The primary paper for this software package is:

* **CDFCI Software Paper**:
  Y. Zhang, Z. Wang, J. Lu, Y. Li, [*DOI: 10.1145/3862630*, 2026](https://dl.acm.org/doi/10.1145/3862630)

Papers on the individual algorithms include:

* **Original CDFCI Algorithm**:
  Z. Wang, Y. Li, J. Lu, [*JCTC*, 15(6), 2019](https://pubs.acs.org/doi/10.1021/acs.jctc.9b00138)

* **Optimal Orbital Selection (OptOrbFCI) Extension**:
  Y. Li, J. Lu, [*JCTC*, 16(10), 2020](https://pubs.acs.org/doi/10.1021/acs.jctc.0c00613)

* **Low-lying Excited States (xCDFCI)**
  Z. Wang, Z. Zhang, J. Lu, Y.Li, [*JCTC*, 19(21), 2023](https://pubs.acs.org/doi/abs/10.1021/acs.jctc.3c00452)

* **Multicoordinate Parallel Extension (mCDFCI)**:
  Y. Zhang, W. Gao, Y. Li, [*JCTC*, 21(5), 2025](https://pubs.acs.org/doi/10.1021/acs.jctc.4c01530)

Convergence guarantees are provided by:

* **Theoretical Analysis and Convergence Proof**:
  Y. Li, J. Lu, Z. Wang, [*SIAM J. Sci. Comput.*, 41(4), 2019](https://doi.org/10.1137/18M1202505)

Please cite the relevant papers if you use this software package or the CDFCI algorithms.

---

## 🚀 Getting Started

For Python workflows and advanced scripting usage, see the [Python Interface User Manual](./PYTHON_INTERFACE_USER_MANUAL.md).

### Clone and Build

```bash
git clone https://github.com/CDFCI/CDFCI.git
cd CDFCI
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
```

CMake prefers a system installation of Eigen and downloads it automatically if none is found.
Executables are generated in `build/bin`; OpenMP variants are built only when OpenMP is available:

* `cdfci`: single-threaded main program
* `cdfci_omp`: multithreaded version with OpenMP enabled
* `xcdfci`: excited-state calculations
* `xcdfci_omp`: excited-state version with OpenMP enabled
* `optorbfci`: orbital rotation and compression
* `cdfci_tools`: utility programs

You can also build a specific program using commands such as `cmake --build build --target cdfci`.

Main build options:

* `CDFCI_ENABLE_OPENMP=ON|OFF`: build OpenMP variants when OpenMP is available; default `ON`
* `CDFCI_ENABLE_MPI=ON|OFF`: build MPI variants; requires an available MPI implementation; default `OFF`
* `CDFCI_BUILD_PYTHON=ON|OFF`: build the `_cdfci` Python extension; default `OFF`
* `CDFCI_BUILD_BENCHMARKS=ON|OFF`: build energy-correction benchmark tools; default `OFF`
* `BUILD_TESTING=ON|OFF`: build regression-test executables; default `ON`
* `CDFCI_ARCH_FLAGS="..."`: add compiler flags for a specific processor architecture

Common commands for release preparation:

* `ctest --test-dir build --output-on-failure`: run regression tests
* `cmake --build build --target examples`: run examples
* `cmake --install build --prefix /path`: install programs

CMake is the officially supported build system and is validated by CI. The legacy Makefile remains available for existing workflows.
`make test` / `make check` run only the legacy integral and solver regression tests and do not cover the full CTest suite.
See the [test documentation](test/README.md) for complete test commands and optional Python, MPI, and benchmark checks.

### Build Requirements

* A C++17 compiler (GCC ≥ 9 or Clang ≥ 10 recommended)
* CMake 3.20 or newer
* Required library: Eigen3 (downloaded automatically by CMake if not installed on the system)
* Optional dependency: OpenMP
* Optional dependency: MPI (required only for MPI builds)

---

### MPI Build and Run

The standard release binary package does not include MPI support.
Users who need MPI should build CDFCI from source.

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DCDFCI_ENABLE_MPI=ON
cmake --build build-mpi --target cdfci_mpi_serial cdfci_mpi --parallel
mpirun -n 2 build-mpi/bin/cdfci_mpi_serial /path/to/input.json
```

Two MPI build targets are available:
`cdfci_mpi_serial` uses one CPU thread per MPI rank,
while `cdfci_mpi` additionally enables OpenMP parallelism when OpenMP is available.

MPI input uses the same Hamiltonian format as serial input.
Set `solver.type` to `mpi_cdfci` and specify the corresponding parameters under `solver.mpi_cdfci`. An example input is shown below:

```json
{
  "hamiltonian": {
    "type": "molecule",
    "molecule": {"fcidump_path": "/path/to/FCIDUMP", "threshold": 0.0}
  },
  "solver": {
    "type": "mpi_cdfci",
    "mpi_cdfci": {
      "num_iterations": 2000,
      "report_interval": 2000,
      "num_coordinates": 4,
      "z_threshold": 0.0
    }
  }
}
```

When running with only one MPI rank, `mpi_cdfci` uses the corresponding serial or OpenMP solver path.

MPI regression test command:
`ctest --test-dir build-mpi -L mpi --output-on-failure`.

---

## 📥 Input Format (JSON)

CDFCI uses a JSON configuration file to control the calculation.

```json
{
    "hamiltonian": {
        "type": "molecule",
        "molecule": {
            "fcidump_path": "/path/to/FCIDUMP",
            "threshold": 0.0
        }
    },
    "solver":{
        "type": "cdfci",
        "cdfci": {
            "num_iterations": 150000,
            "report_interval": 10000,
            "z_threshold": 0,
            "z_threshold_search": false
        }
    },
    "max_memory": 0.005
}
```

More example inputs are available in `examples/`. See the [example documentation](examples/README.md) for complete input and output descriptions.

---

## 🧪 Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Regression inputs and reference energies are in `regression_tests/`. The default tests also cover energy corrections, checkpoint I/O,
caching, and parameter parsing. Python, MPI, and benchmark checks require the corresponding build options to be enabled.

---

## 📊 Reproducing Published Results

The `examples/` and `papers/` directories contain all input files and scripts used to reproduce the experiments. Install [PySCF](https://github.com/pyscf/pyscf) to generate FCIDUMP files.

---

## 👥 Authors

* Zhe Wang (Department of Mathematics, Duke University)
* [Jianfeng Lu](https://services.math.duke.edu/~jianfeng/) (Department of Mathematics, Duke University)
* [Yingzhou Li](http://yingzhouli.com/) (School of Mathematical Sciences, Fudan University)
* [Yuejia Zhang](https://yuejiazhang.com/) (School of Mathematical Sciences, Fudan University)

---

## 🪙 Acknowledgements

This work was supported in part by the National Natural Science Foundation of China under Grant Nos. 12271109 and 12526211, by the U.S. National Science Foundation (NSF) under Grant Nos. DMS-1454939 and DMS-2012286, by the Shanghai Pilot Program for Basic Research-Fudan University under Grant No. 21TQ1400100 (22TQ017), by the Scientific Research Innovation Capability Support Project for Young Faculty under Grant No. SRICSPYF-ZY2025159, by the Xuemin Institute of Advanced Studies, Fudan University, and by the Fudan Kunpeng & Ascend Center of Cultivation.

---

## ⚖️ License

This project is licensed under the BSD 3-Clause License. See the [LICENSE](LICENSE) file in the repository root for details.
