# CDFCI user guide

Start with the [build instructions and water example](../README.md).
The paths below assume you run commands from the repository root.

- [Input and convergence](#input-and-convergence)
- [HF, CIS and CISD](#single-state-initialization)
- [XCDFCI and symmetry sectors](#xcdfci-and-symmetry-sectors)
- [Spin, state assignments and density matrices](#observables)
- [Checkpoints and energy corrections](#checkpoints-and-energy-corrections)
- [Build options, OpenMP and MPI](#build-options-and-parallel-runs)
- [Troubleshooting](#troubleshooting) · [Benchmarks](#benchmarks) · [References](#references)

## Input and convergence

Save this input as `water.json` and run `build/bin/cdfci water.json`. It uses
the same integrals as the introductory example and makes the CI size and cutoffs explicit.

```json
{
    "hamiltonian": {
        "type": "molecule",
        "molecule": {
            "fcidump_path": "regression_tests/quest/h2o/FCIDUMP",
            "threshold": 0.0
        }
    },
    "solver":{
        "type": "cdfci",
        "cdfci": {
            "initialization": "CISD",
            "num_initial_determinants": 32,
            "num_iterations": 150000,
            "report_interval": 10000,
            "z_threshold": 0,
            "z_threshold_search": false
        }
    },
    "max_memory": 0.005
}
```

### Input fields

| Field | Default | Meaning |
|---|---|---|
| `hamiltonian.type` | `molecule` | Read molecular integrals or select the [Hubbard model](../examples/README.md#hamiltonian-block) with `hubbard_k`. |
| `hamiltonian.molecule.fcidump_path` | `FCIDUMP` | Integral file, relative to the process working directory unless absolute. |
| `hamiltonian.molecule.threshold` | `1e-14` | Integral screening cutoff, distinct from wavefunction compression. |
| `solver.type` | `cdfci` | Select `cdfci`, `xcdfci` or `mpi_cdfci` and put its settings under the matching key in `solver`. |
| `solver.symmetry_search` | `off` | Use `all_sectors` to solve every nonempty molecular symmetry block. |
| `num_states` | `1` | Number of target states for XCDFCI, including the ground state. |
| `max_memory` | `0.5` | Wavefunction table budget in GiB, not a limit on total process memory. |
| `max_load_factor` | `0.79` | Fraction of the table available for entries; must be strictly between zero and one. |
| `verbose` | `2` | Driver output level. The Hamiltonian and solver have separate verbosity settings. |

The following settings go in `solver.cdfci` or `solver.xcdfci`, not at the top level.

| Setting | Default | Meaning |
|---|---|---|
| `num_iterations` | `10` | Iteration limit. Set a larger budget for production calculations. |
| `report_interval` | `1` | Iterations between reports; from 1 to `num_iterations`. |
| `residual_threshold` | `1e-8` | Maximum allowed residual in Ha for each target state. |
| `residual_check_interval` | `1000` | Iterations between checks (at least 1). The last iteration is always checked. |
| `ref_det_occ` | `[]` | Occupied spin-orbital indices, starting at zero. An empty list selects the HF reference. |
| `num_coordinates` | `1` | CDFCI selects one row with line search or multiple rows with a block eigensolve. XCDFCI requires one. |
| `coordinate_pick_threads` | `1` | Threads for scoring candidate rows only; see [OpenMP](#openmp). |
| `z_threshold` | `0` | Nonnegative compression cutoff for updates to the stored Hamiltonian product Z. Zero disables compression. |
| `z_threshold_search` | `false` | Retry with a larger cutoff if the table fills up (experimental; requires `report_interval` ≥ 1000). |
| `verbose` | `2` | Set to 1 for solver progress or 0 to suppress it. |

CDFCI checks `||z − E x||₂ / ||x||₂`. XCDFCI checks `||Z uᵢ − Eᵢ X uᵢ||₂`
for each normalized target Ritz state `X uᵢ`. Early exit requires **all target
residuals** to meet the threshold. The printed update norm `dx` does not decide
convergence. The deprecated `stopping_dx_threshold` is ignored when positive;
zero requests a fixed iteration count. `stopping_dx_damping_factor` affects
only the reported update norm.

Residuals use stored X and Z, including rows with zero X. Compression can
underestimate the full residual. Even an exact zero residual does not
prove that the state is the lowest one.

### Single-state initialization

**We recommend `CISD` with 32 initial determinants** for molecular ground-state
calculations. Set `solver.cdfci.initialization` in the JSON input. This choice
affects only the starting wavefunction.

| Mode | Candidate determinants | Trade-off |
|---|---|---|
| `HF` | The Hartree–Fock reference, or the occupation in `ref_det_occ` | Cheapest start, but a single determinant can have little overlap with the lowest state. |
| `CIS` | Reference and spin-preserving single excitations | Less setup than CISD, but singles alone can miss entire symmetry sectors. |
| `CISD` | Reference, spin-preserving singles and doubles | Includes pair excitations and can give a substantially lower initial energy. Costs more at startup. |

For CIS and CISD, `solver.cdfci.num_initial_determinants` is a **positive
integer cap per sector** (default 32). CDFCI selects up to this many candidates
with the lowest diagonal energies, diagonalizes their small Hamiltonian once,
and uses its lowest eigenvector.
For m selected determinants, dense diagonalization takes O(m³) time and O(m²)
temporary storage.

- With `solver.symmetry_search` omitted or set to `"off"`, the default is
  `HF` for compatibility. Explicit CIS/CISD uses the reference irrep if
  symmetry labels are enabled.
- With [`"all_sectors"`](../regression_tests/quest/README.md#independent-sector-baseline),
  the default is `CISD`. Each nonempty sector is solved independently.
  HF starts its own sector from the reference and the others from their
  lowest-diagonal single or double excitation. If a sector has no candidates
  of the requested rank, a single determinant is selected by sector index
  so the sector is not skipped.
- A loaded checkpoint takes precedence over fresh initialization. These
  settings apply to serial and OpenMP `cdfci`, not `xcdfci` or `mpi_cdfci`.

## XCDFCI and symmetry sectors

Save this example as `spectrum.json` and run `build/bin/xcdfci spectrum.json`.
It requests five states of water and uses seven working vectors per block
where the block dimension permits.

```json
{
  "hamiltonian": {
    "molecule": {
      "fcidump_path": "regression_tests/quest/h2o/FCIDUMP",
      "symmetry": {"enabled": true, "point_group": "C2v", "orbsym_convention": "pyscf"}
    }
  },
  "num_states": 5,
  "max_memory": 0.004,
  "solver": {
    "type": "xcdfci",
    "symmetry_search": "all_sectors",
    "xcdfci": {
      "num_working_states": 7,
      "num_iterations": 150000,
      "report_interval": 10000,
      "residual_threshold": 1e-8
    }
  },
  "observables": {"spin_squared": true}
}
```

- `num_states` is the target count K. `solver.xcdfci.num_working_states`
  is the number W of vectors optimized together (default K, **1 ≤ K ≤ W ≤ 32**).
  Extra vectors cost memory and work but need not meet the target tolerance.
  For example, with K = 8 and W = 12, XCDFCI allocates 16 columns each
  for X and Z, optimizes 12, and tests the residuals of the lowest 8 states.
  Tied diagonal energies can give more than W initial determinants.
- Enabling symmetry labels alone does not search every block. Use
  `solver.symmetry_search: "all_sectors"` with reliable FCIDUMP `ORBSYM` labels.
  Choose `pyscf` or `molpro` to match the file. Supported point groups are
  C1, Ci, Cs, C2, C2v, C2h, D2 and D2h.
- For a block of dimension d, XCDFCI optimizes min(W, d) vectors and
  contributes min(K, d) targets. The solver sorts all targets by energy
  and returns the lowest K, counting every degenerate state separately.
  CDFCI solves for one state per block and returns the lowest energy.
  Check convergence in every block before interpreting the ordering.

## Observables

### Total spin of the final Ritz states

Add this top-level option to a serial or OpenMP CDFCI/XCDFCI input:

```json
{
  "observables": { "spin_squared": true }
}
```

This reports `<S^2>` in units of ℏ² for each target state, not the extra
working states. It requires common orthonormal alpha and beta spatial
orbitals. UHF integrals and `mpi_cdfci` are not supported. The default is
off and does not scan the wavefunction for spin.

At the end of a solve, one pass over the stored wavefunction accumulates
`C = Xᵀ S² X` using spin exchanges, without building a 2-RDM. The expectation
for Ritz state `X u_i` is `u_iᵀ C u_i`. With `all_sectors`, each block is
processed before its wavefunction is released. Only scalar results survive
the merge. No iteration or convergence criterion changes.

In C++ and Python, `result.state_spin_squared` follows `state_energies`.
In sector mode, `result.states[i].spin_squared` and
`result.sectors[g].spin_squared` give the global state and per-block values
respectively. Select blocks by their `irrep` or `sector` field: empty blocks
are omitted. `spin_seconds` records postprocessing time, included in each
block's `solve_seconds`. When disabled, the vectors are empty and the
individual state field is NaN.

At positive solver verbosity, multiplicity labels are estimates: `Singlet`
for S² ≈ 0, `Triplet` for S² ≈ 2, etc. Values farther than 1e-5 from an
allowed S(S+1) are labeled `Mixed`. A matching expectation does not prove
spin purity. Degenerate Ritz vectors are not rotated; compare the sum of
expectations within a complete degenerate subspace, not its individual
vectors. Treat unconverged states as provisional.

### Excitations and state assignments

With `solver.symmetry_search: "all_sectors"`, CDFCI and XCDFCI report the
merged spectrum at positive solver verbosity. The same fields are available
in C++ and Python on `result.states[i]` even in quiet mode. `excitation_ev` is
`(energy - result.energy) * 27.211386246`, relative to the lowest returned
variational energy in this fixed-Ms space. Global and local indices start at
zero. The residual (Ha) and convergence flag refer to that individual root.

Enable `observables.spin_squared` to get a spectroscopic `assignment`.
For example, `2^1A1` means the **second singlet A1**, counting the ground
state if applicable. The ordinal starts at one for each (irrep, multiplicity)
pair. `multiplicity` is the estimated integer 2S+1 (zero if mixed or missing).
Labels refer to the specified Abelian group, not a higher molecular group.

- A numerical tie groups roots less than 1e-9 Ha above the first energy of
  the group. `cluster_id` numbers ties from one; isolated roots have ID zero
  and `cluster_size` one. Sizes count computed target roots **before** the
  global cutoff, not extra working vectors. A size can exceed the number of
  rows printed, but cannot account for unseen roots beyond a local cutoff.
- Distinct irreps or spin classes can share an energy. Tied roots with the
  same irrep and multiplicity count toward later ordinals but are not
  individually numbered. Mixed or unconverged roots also prevent reliable
  numbering in that irrep at this and higher energies. Unassigned roots use
  an empty string (`-` in the table). Spin columns are omitted if disabled.

### Reduced density matrices for XCDFCI Ritz states

The following single-sector example computes three target states using four
working vectors. It writes spin-resolved densities for the ground state and
the second excited state **of this solve**, not of the merged spectrum.
Run it with `xcdfci` or `xcdfci_omp` from the repository root.

```json
{
  "hamiltonian": {"molecule": {"fcidump_path": "regression_tests/quest/h2o/FCIDUMP"}},
  "num_states": 3,
  "max_memory": 0.004,
  "solver": {
    "type": "xcdfci",
    "xcdfci": {
      "num_working_states": 4, "num_iterations": 150000, "report_interval": 2000,
      "z_threshold": 0.0, "residual_threshold": 1e-10
    }
  },
  "observables": {"spin_squared": true},
  "rdm": {
    "states": [0, 2],
    "compute_1RDM": true,
    "compute_2RDM": true,
    "spin_seperate": true,
    "method_2RDM": "auto",
    "dump_path": "./rdm"
  }
}
```

- Omit `rdm` to skip density calculations. Inside it, `states` defaults to
  `[0]`. Use `"all"` for all target roots or a nonempty list of distinct
  zero-based indices below `num_states`. Extra working vectors are not targets.
  XCDFCI rejects RDM requests with `solver.symmetry_search = "all_sectors"`.
  Densities describe the final Ritz vectors even at the iteration limit;
  check each requested root's residual before using its output.
- XCDFCI requires a nonempty `dump_path`. Each `state_<index>/` contains
  `ZeroRDM.out` (squared norm, approximately one) and the requested
  `OneRDM.out` and/or `TwoRDM.out`. Each computation flag defaults to false.
  With the existing spelling `spin_seperate: true`, rows contain α, β for
  1-RDM and αα, ββ, αβ for 2-RDM. Otherwise each file has one spin-summed row.
  The tensors are flattened in row-major order, with 2-RDM indices
  `(i,a,j,b)` for ⟨a†ᵢ a†ⱼ aᵦ aₐ⟩. Existing single-state CDFCI output stays
  directly under `dump_path`, with its original wavefunction normalization.
- Each normalized Ritz state `X u_i` is reconstructed once, without truncation.
  The temporary single-state table and RDM buffers are released before the next
  state. Budget for this memory separately from the solver's `max_memory`.
  Dense 2-RDM buffers scale as the fourth power of the spatial orbital count.
  For total spin alone, use `observables.spin_squared` without `rdm`.

### Choosing `rdm.method_2RDM`

- `auto` (default) selects between `square` and `linear` without timing trial
  calculations. For M nonzero determinants, it uses `linear` if M > 2Q,
  where Q counts spin-preserving ways to remove and reinsert two electrons
  per determinant, including reinsertion into the same orbitals, before
  point-group filtering. This is a heuristic, not a guarantee of fastest time.
- `square` (quadratic) compares the M(M+1)/2 determinant pairs. It works well
  for short lists in large orbital spaces. OpenMP uses fewer threads if the
  extra per-thread tensors would exceed 64 MiB in total.
- `linear` enumerates orbital pairs and looks up connected determinants.
  Its cost is linear in M at fixed orbital and electron counts. It filters
  pairs by symmetry only if every nonzero determinant has the same irrep.
  Threads share the output tensors rather than duplicating them.
- `two_hole` (experimental, opt-in) groups determinants by the string left
  after removing two electrons. XCDFCI reuses the sorted index across the
  requested roots. The index stores one link per occupied pair per nonzero
  determinant in the support. It rejects estimates above 64 MiB; use
  `linear` or `auto` instead. This limit excludes coefficients and dense
  tensors. The CLI writes state densities only, not transition densities.

## Checkpoints and energy corrections

### Save and restart

For a serial or OpenMP solve with sector search off, set
`save_configuration: true` and `save_configuration_location: "water.wf"`
inside the selected solver's settings. On the next run, set
`load_configuration: true` and `load_configuration_location: "water.wf"`.
The default output and input names differ (`./wavefunction.out` and
`./wavefunction.in`).

Keep the Hamiltonian, solver and working-state count unchanged. A restart
loads the stored X and Z, not a fresh calculation of HX. Lowering the cutoff
does not restore previously omitted entries. Single-file checkpoints are
not supported with `all_sectors` or MPI.

### Energy corrections

For single-state CDFCI, add the following object inside `solver.cdfci`
(or `solver.mpi_cdfci` for MPI):

```json
{
  "energy_correction": {"external": true, "internal": true, "store_history": false}
}
```

All three flags default to false. External PT2 estimates contributions
from stored rows with zero coefficient. Internal Olsen estimates the error
on the current support and requires `external: true`. Set `store_history`
to retain each report. Corrections use stored Hc and do not change the
wavefunction or the variational energy in `Result.energy`. The corrected
energy is not a variational bound. See the [worked example](../examples/README.md#perturbation)
and [derivation in Chinese](PERTURBATION_zh.md).

## Build options and parallel runs

Main build options:

* `CDFCI_ENABLE_OPENMP=ON|OFF`: build OpenMP variants when OpenMP is available; default `ON`
* `CDFCI_ENABLE_MPI=ON|OFF`: build MPI variants; requires an available MPI implementation; default `OFF`
* `CDFCI_BUILD_PYTHON=ON|OFF`: build the `_cdfci` Python extension; default `OFF`
* `CDFCI_BUILD_BENCHMARKS=ON|OFF`: build energy-correction benchmark tools; default `OFF`
* `BUILD_TESTING=ON|OFF`: build regression-test executables; default `ON`
* `CDFCI_ARCH_FLAGS="..."`: add compiler flags for a specific processor architecture

Pass options as `-DNAME=value` when configuring CMake. Use
`cmake --build build --target examples` for the demos or
`cmake --install build --prefix /path` to install binaries. CMake is the
build system tested in CI. The legacy Makefile's `make test` and `make check`
only run integral and solver regressions.

### OpenMP

```bash
OMP_NUM_THREADS=4 build/bin/cdfci_omp water.json
OMP_NUM_THREADS=4 build/bin/xcdfci_omp spectrum.json
```

Candidate selection uses one thread by default, even in these examples.
Set `coordinate_pick_threads` to 0 to use the OpenMP maximum or to a
positive number to request that many selection threads. Selection never
uses more threads than candidate rows. This option does not change the
wavefunction update thread count. Serial binaries always use one thread.
For single-state runs, start with the default. For XCDFCI with many working
states, compare 1 and 0 on the same input and check the total run time,
not just the time spent selecting rows.

### MPI

The standard release binary package does not include MPI support.
Users who need MPI should build CDFCI from source.

```bash
cmake -S . -B build-mpi -DCMAKE_BUILD_TYPE=Release -DCDFCI_ENABLE_MPI=ON
cmake --build build-mpi --target cdfci cdfci_mpi_serial cdfci_mpi cdfci_mpi_result_test --parallel
```

Two MPI build targets are available:
`cdfci_mpi_serial` uses one CPU thread per MPI rank,
while `cdfci_mpi` additionally enables OpenMP parallelism when OpenMP is available.

MPI input uses the same Hamiltonian format as serial input.
Set `solver.type` to `mpi_cdfci` and put the solver parameters under
`solver.mpi_cdfci`. Save the following example as `mpi.json`:

```json
{
  "hamiltonian": {
    "type": "molecule",
    "molecule": {"fcidump_path": "regression_tests/quest/h2o/FCIDUMP", "threshold": 0.0}
  },
  "max_memory": 0.005,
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

```bash
mpirun -n 2 build-mpi/bin/cdfci_mpi_serial mpi.json
```

With multiple ranks, `coordinate_pick_threads` defaults to 0, using the
available threads on each rank. A positive value caps that number.
A single rank uses the corresponding serial or OpenMP solver path.

MPI regression test command:
`ctest --test-dir build-mpi -L mpi --output-on-failure`.

## Troubleshooting

- **Cannot open FCIDUMP:** check the working directory, not just the location
  of the input JSON. Try an absolute path.
- **Only one irrep appears:** verify the orbital labels and their convention,
  then check that `symmetry_search` is directly under `solver`. Placeholder
  labels cannot identify the missing sectors.
- **Unconverged target:** inspect per-state residuals and raise the iteration
  limit. For a close group of levels, try increasing W without changing K.
  Compare with an uncompressed calculation when feasible.
- **Table full:** increase `max_memory` within your allocation or try a positive
  `z_threshold` and recheck accuracy. Reserve additional memory for RDMs.

## Benchmarks

From the repository root on Linux, use the small QUEST geometry cases
with the serial binaries, then compare with OpenMP if available:

```bash
python3 -B regression_tests/quest/baseline.py build/bin
OMP_NUM_THREADS=2 python3 -B regression_tests/quest/baseline.py build/bin --openmp
```

These tests use fixed active-space FCI references, **not** published QUEST
excitation energies as tolerances. Match Hamiltonians, spin, symmetry and
degeneracies before comparing states. The [QUEST and QP2 instructions](../regression_tests/quest/README.md)
cover reference generation, RDM tests, larger basis sets and state matching.

For the optional energy-correction benchmarks, configure with
`-DCDFCI_BUILD_BENCHMARKS=ON`, rebuild, then run
`ctest --test-dir build -L benchmark --output-on-failure`.
See [test options](../test/README.md#5-optional-test-components).
The [examples](../examples/README.md) and [paper inputs](../papers/)
provide additional calculations. Use [PySCF](https://github.com/pyscf/pyscf)
to generate new FCIDUMP files.

## References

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

## Authors

* Zhe Wang (Department of Mathematics, Duke University)
* [Jianfeng Lu](https://services.math.duke.edu/~jianfeng/) (Department of Mathematics, Duke University)
* [Yingzhou Li](http://yingzhouli.com/) (School of Mathematical Sciences, Fudan University)
* [Yuejia Zhang](https://yuejiazhang.com/) (School of Mathematical Sciences, Fudan University)

## Acknowledgements

This work was supported in part by the National Natural Science Foundation of China under Grant Nos. 12271109 and 12526211, by the U.S. National Science Foundation (NSF) under Grant Nos. DMS-1454939 and DMS-2012286, by the Shanghai Pilot Program for Basic Research-Fudan University under Grant No. 21TQ1400100 (22TQ017), by the Scientific Research Innovation Capability Support Project for Young Faculty under Grant No. SRICSPYF-ZY2025159, by the Xuemin Institute of Advanced Studies, Fudan University, and by the Fudan Kunpeng & Ascend Center of Cultivation.
