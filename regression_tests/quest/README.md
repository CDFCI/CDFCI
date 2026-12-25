# QUEST geometry regression tests

These small, frozen-core Hamiltonians test Abelian determinant labels and
block spectra in a fixed Ms = 0 space. The reference energies are active-space
FCI values in Hartree, including the frozen-core and nuclear constant. The
QUESTDB aug-cc-pVTZ theoretical best estimates use different Hamiltonians.
Do not use those estimates as tolerances for these fixtures.

## Sources and active spaces

Coordinates in angstrom are from [QUESTDB v1.4.0](https://github.com/pfloos/QUESTDB/tree/v1.4.0/geometries/xyz)
by the QUESTDB contributors ([DOI](https://doi.org/10.5281/zenodo.15671384)).
The geometry files retain the [CC BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/).
The table maps the local filenames to the original XYZ files. Coordinate values
and orientations are unchanged. All integrals use RHF/aug-cc-pVDZ.

| Directory | Source XYZ | Group | Frozen spatial MOs | CAS | Determinants |
|---|---|---|---:|---|---:|
| h2o | water.xyz | C2v | 1 | (8,7) | 1225 |
| bh | BH_1.xyz (ground geometry) | C2v | 1 | (4,7) | 441 |
| be | beryllium.xyz | D2h | 1 | (2,9) | 81 |
| n2 | dinitrogen.xyz | D2h | 2 | (10,8) | 3136 |

Water lies in the yz plane. BH and N2 lie along z. For the linear molecules
and Be the labels refer to the indicated Abelian subgroup. BH skips MO 6
to include both components of the second pi pair. Be includes the first
p triplet and the full d shell. Indices are zero-based in RHF energy order.
Each reference.json records the active MOs, PySCF version, spatial ORBSYM
labels, block sizes and the first 16 roots including ties (17 for Be).
Spin expectations come from PySCF and are reserved for spin tests.

## Run from the repository root

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target cdfci_symmetry_test -j1
ctest --test-dir build -R '^cdfci\.symmetry$' -V
```

The test needs no Python or network access. It enumerates determinants,
checks block membership of Hamiltonian couplings above the numerical cutoff,
and diagonalizes each block with Eigen. Both the irrep-resolved and combined
spectra must agree with PySCF to 1e-9 Ha. This checks the input and Hamiltonian
before iterative XCDFCI convergence is considered.

To regenerate all FCIDUMP and reference.json files with PySCF and NumPy, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 regression_tests/quest/generate.py
```

For the four default fixtures the generator reads back each FCIDUMP and builds the full PySCF FCI matrix.
It is intended only for these tiny spaces. Orbital phases or rotations in a
degenerate space can change stored integrals across installations.

## Driver options

Set the symmetry options inside `hamiltonian.molecule` for the water fixture.

```json
{
  "hamiltonian": {
    "molecule": {
      "fcidump_path": "regression_tests/quest/h2o/FCIDUMP",
      "symmetry": {
        "enabled": true,
        "point_group": "C2v",
        "orbsym_convention": "pyscf"
      }
    }
  }
}
```

Omitting the field or setting enabled to false leaves symmetry disabled.
Point groups are C1, Ci, Cs, C2, C2v, C2h, D2 and D2h. Use pyscf for PySCF
XOR codes or molpro for Molpro labels. Supply the convention used to write
the file. A placeholder ORBSYM list of all ones cannot recover orbital labels.

## Independent sector baseline

Symmetry metadata alone leaves the legacy calculation in place. To visit all
nonempty sectors, add one of the following fragments to the same input.

For the ground state, CDFCI compares one variational energy per sector.

```json
{
  "solver": {
    "type": "cdfci",
    "symmetry_search": "all_sectors",
    "cdfci": {
      "initialization": "CISD",
      "num_initial_determinants": 32,
      "num_iterations": 150000,
      "report_interval": 10000,
      "residual_threshold": 1e-8,
      "residual_check_interval": 1000
    }
  }
}
```

XCDFCI returns the lowest K roots counting multiplicity. Set
`num_states` to K and optionally `solver.xcdfci.num_working_states` to W
(default K, K <= W <= 32). Each sector optimizes min(W, dimension)
columns and contributes min(K, dimension) target roots to the merge.
The memory estimate uses W. Each sector uses the smallest template capacity
that fits its working states.

```json
{
  "num_states": 5,
  "observables": {"spin_squared": true},
  "solver": {
    "type": "xcdfci",
    "symmetry_search": "all_sectors",
    "xcdfci": {
      "num_iterations": 150000,
      "report_interval": 10000,
      "num_working_states": 7,
      "residual_threshold": 1e-8,
      "residual_check_interval": 1000
    }
  }
}
```

The default `solver.symmetry_search` is `"off"`. The only other supported
value is `"all_sectors"`, which requires enabled molecular symmetry and ORBSYM
data. The experimental `sector_allocation` option is rejected.

In this mode the Hamiltonian checks entries as it builds the excitation
tables, after the ordinary integral cutoff. A forbidden entry is discarded
if its magnitude is at most 1e-12 Ha. A larger violation raises an error.
The check uses the maximum absolute coefficient for a single excitation
and the stored coefficient after any antisymmetrization for a double.
When molecular verbosity is positive, a nonzero discard count is printed.

For single-state CDFCI, see [HF, CIS and CISD](../../doc/USER_GUIDE.md#single-state-initialization).
The recommended all-sector default is CISD with up to 32 determinants per
sector, not 32 states. The lowest candidate diagonal is shifted to -1 Ha
before the initial small diagonalization. Its lowest eigenvector is scaled
to the square root of the negative shifted eigenvalue. The initialization
columns count towards `hamiltonian_columns`, not the iteration budget.

XCDFCI streams spin-preserving singles/doubles from the reference, supplements
short lists by unranking occupation strings, and caps each sector's candidate
pool at four times its number of working states. Within
1e-12 Ha of the diagonal cutoff it prefers distinct spatial occupations
and mixes in the remaining tied candidates by seeded orthogonal rotations.
The candidate cap limits the coverage of large shells. The highest initial
Ritz energy in each sector is shifted to -1 Ha for the coordinate updates.
Reported energies include the original energy offset.

CDFCI checks `||z - E x||_2 / ||x||_2` and XCDFCI checks each target
Ritz residual `||Z u_i - E_i X u_i||_2` every
`residual_check_interval` iterations (default 1000) and on the last iteration.
All target norms must be at most `residual_threshold` (default 1e-8 Ha).
The coordinate update norm `dx` is diagnostic only. Each check scans the stored
X and Z rows once, including rows where only Z is nonzero. When Z equals HX
the norm is the full-space residual. Compressed Z, including compressed data
restored from a checkpoint, can underestimate it. Residual checks never
generate Hamiltonian columns. These checks also apply when `symmetry_search`
is off.

The C++ and Python result has `states` (global order, zero-based local indices)
and `sectors` (target energies, number of working states, iteration/column counts, final
table sizes and timings). Both solvers report `state_residuals` in global energy
order, `block.residuals` in local order, and a convergence flag for
each target.
Global convergence requires all sectors to stop successfully. Small residuals
alone cannot certify that the spectrum contains every low-energy root.
`sector_setup_seconds` covers dimension counting and common seed preparation.
The symmetry checks are part of Hamiltonian construction.
`solve_seconds` includes the block's `initialization_seconds`. Sector solves
run sequentially. Ground-state RDM requests retain the best wavefunction so
far while solving the next block. The single-file checkpoint options and
MPI solver are unsupported with `all_sectors`.

Run the unit tests and the full iterative regression on Linux with GNU time.

```sh
cmake --build build --target cdfci xcdfci cdfci_sector_solver_test -j1
ctest --test-dir build -R '^cdfci\.sector_solver$' --output-on-failure
python3 regression_tests/quest/baseline.py build/bin
```

For the threaded executables build `cdfci_omp` and `xcdfci_omp` and use
`OMP_NUM_THREADS=2 python3 regression_tests/quest/baseline.py build/bin --openmp`.
The script launches one process per case and reports requested roots across
all blocks, maximum absolute energy error, elapsed seconds and peak RSS in
KiB. It checks a positive-energy one-electron example with the lowest two
states outside the reference sector, all four QUEST geometries, local
indices, irrep multiplicities inside ties and convergence of every block.
The energy tolerance is 1e-7 Ha for the stored active-space Hamiltonians.
The merged state table is checked against the local residuals and the
reference excitation energies, cluster sizes and spectroscopic assignments.
Within a tie we compare the multiset of (irrep, multiplicity, assignment)
labels, not their row order. For example, Be has two indistinguishable
triplet Ag components in a fivefold cluster. They both remain in the table
without arbitrary ordinals. See [assignment conventions](../../doc/USER_GUIDE.md#excitations-and-state-assignments).
The regression enables `observables.spin_squared` and compares each complete
cluster's S² trace per irrep with PySCF (absolute tolerance 1e-7). For an
isolated root this is simply its expectation value. `spin_s` is summed over
all sectors. `spin_%` is its share of total block solve time, including
initialization and spin but excluding common sector setup.

## QUESTDB vertical excitations and all-virtual Be

The opt-in Be test is separate from the four small CAS fixtures. It freezes
RHF 1s, keeps **all** virtual orbitals and uses spherical functions, D2h and
Ms = 0. This gives 484 determinants for aug-cc-pVDZ (2,22) and 2025 for
aug-cc-pVTZ (2,45). The frozen-core choice is our input convention; the
QUESTDB JSON alone does not establish the original frozen-core treatment.

From the repository root, with the [QP2 prerequisites](#optional-quantum-package-2-cross-check):

```sh
source ../QuantumPackage/quantum_package.rc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
q=regression_tests/quest
d=build/quest-be
python3 -B "$q/generate.py" --be-full "$d" --qp-basis "$QP_ROOT/data/basis"
python3 -B "$q/qp2.py" build/bin --be-full "$d" --output "$d/results.json"
```

Without QP2, omit the `source` line, generate into **another** directory
without `--qp-basis` to use PySCF's built-in bases, and run
`python3 -B "$q/baseline.py" build/bin --be-full "$d"` there. Either checker
can read either set of generated files. Generation replaces the two basis
subdirectories' FCIDUMP and reference.json, not the tracked Be CAS fixture.
The basis source is independent of the solver: PySCF builds the RHF orbitals
and integrals in both cases. The reference records PySCF's version, the
parsed Be basis, geometry and FCIDUMP fingerprints (SHA256), and, for QP2,
the BSE version and basis file fingerprint. Both checkers verify the
geometry and FCIDUMP fingerprints and require a reference root beyond K.

1. **Numerical validation.** The dense reference, QP2 and CDFCI read the same
   FCIDUMP. For these two-electron spaces PySCF 2.5 can fail in its string
   indexing routines. Instead we use PySCF integrals to construct the matrix
   directly: H[ij,ab] = (ia|jb) + h[ia]δjb + δia h[jb] in the |iα jβ⟩ basis,
   with S²C = C − Cᵀ. NumPy diagonalizes each block. QP2 independently checks
   matrix elements, blocks and the full spectrum as described below.
   The drivers request one and 17 roots respectively per sector. The QP2
   report's XCDFCI `max_error_ha` compares with QP2; `max_pyscf_error_ha`
   compares with the stored dense reference rounded to 12 decimal places.
2. **Physical comparison.** Among the 17 global roots require exactly one
   complete singlet cluster with **two Ag, one B1g, one B2g and one B3g**.
   The match never uses the target energy or a hard-coded root number.
   The solver keeps all five states. The report counts one ¹D transition
   per basis, giving the mean excitation, max–min splitting, maximum |⟨S²⟩|
   and signed difference (computed − reference). Compare AVDZ with the
   corresponding CIPSI entry, AVTZ with the curated TBE. Never average
   those two errors. Missing, ambiguous or numerically invalid matches fail
   the check instead of being scored. A nonzero QUEST difference alone
   does not fail numerical validation.

Example excitation energies in eV (QP2 2.3.1, BSE version 1 from ccRepo/Grant
Hill, versus PySCF 2.5.0 built-ins):

| Basis | QP2 basis | PySCF basis | QUESTDB reference |
|---|---:|---:|---:|
| aug-cc-pVDZ | 7.221487 | 7.230030 | 7.225 (CIPSI) |
| aug-cc-pVTZ | 7.149763 | 7.174223 | 7.151 (TBE, FCI/AVTZ) |

These are different Hamiltonians despite identical basis names. The
remaining deviations from QUESTDB have not been attributed to a specific
input convention. The dense path is **not** suitable for full-virtual BH,
water or N2.

## All-virtual BH: aug-cc-pVDZ

Run on a compute node, not as part of the quick regression. The generator
writes both basis sets under a separate directory; this check selects AVDZ.
It uses BH_1.xyz, spherical RHF orbitals, frozen B 1s, all virtual orbitals,
C2v and Ms = 0. The (4,31) space has 216,225 determinants: 56,467 A1,
51,706 A2 and 54,026 each in B1 and B2.

```sh
source ../QuantumPackage/quantum_package.rc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
q=regression_tests/quest
d=build/quest-bh
python3 -B "$q/generate.py" --bh-full "$d" --qp-basis "$QP_ROOT/data/basis"
python3 -B "$q/qp2.py" build/bin --bh-full "$d" --output "$d/avdz.json"
```

Unlike the tiny CAS tests, this path never constructs the dense FCI matrix.
QP2 Davidson runs on each complete determinant list, requesting seven roots
per sector (six plus a guard). The merged reference must have a gap after
root six. CDFCI requests one root per sector; XCDFCI requests six with eight
working vectors. Both use uncompressed Z, a residual limit of 1e-8 Ha and
at most 4,000,000 iterations per sector. The same energy, spin and assignment
checks as for the small cases apply, including local roots outside the top six.

For QUESTDB transition `d8ac8cca79a4ff31dd14`, require exactly one complete
singlet B1 + B2 pair. The lower triplet pair is not the target. Report the
mean excitation relative to the ground state, splitting and signed deviation
from the AVDZ CIPSI value (2.947 eV), **not** the AVTZ TBE (2.901 eV).
An incomplete run, missing component or ambiguous match is not a score.

With the QP2 2.3.1 basis files and PySCF 2.5.0 integrals, the independent
QP2 Davidson reference gives −25.218100778164 Ha for the ground state and
−25.109784449069 Ha for the singlet pair (global indices 3 and 4). This
corresponds to 2.94743747 eV, +0.437 meV relative to the tabulated CIPSI
value. The lower triplet pair is at 1.30697868 eV. These reference numbers
are not used to select roots or to certify CDFCI convergence.

In a serial-driver run, all 4 CDFCI roots and all 24 XCDFCI targets passed
the residual and QP2 checks. The largest local energy differences were
4.62e-14 and 1.17e-10 Ha, respectively. The six
globally selected XCDFCI energies had a maximum error of 4.97e-14 Ha. The two singlet
components were split by 3.87e-13 eV. The CDFCI and XCDFCI processes ran
concurrently on one node and took 431.52 s and 1693.29 s, with respective
peak RSS of 15,596 and 31,620 KiB. These timings exclude QP2 and Python.

## All-virtual BH: aug-cc-pVTZ (compute nodes only)

With the same generated directory, select AVTZ explicitly with
`--bh-full "$d" --bh-basis aug-cc-pVTZ`. Omitting `--bh-basis` still selects
only AVDZ. Use a scheduler wall-time limit: for million-determinant blocks
the Python launcher does not time out the QP2 diagonalization. The comparison
uses the **AVTZ TBE** of 2.901 eV and the same two-component singlet criterion.
A short, unconverged pilot is not a measurement of the excitation energy.

The (4,68) space contains 5,189,284 determinants: 1,319,122 A1, 1,275,858 A2
and 1,297,152 each in B1 and B2. QP2 stores two signed 64-bit words per
spin, least significant word first. CDFCI packs the 136 spin orbitals into
three words per determinant. Both drivers reserve 2^21 hash slots, or
1,656,750 usable entries at load factor 0.79; this is a per-sector capacity,
not a limit on total process RSS.

## Offline reference subset

[`quest.json`](quest.json) is an adapted subset of [QUESTDB v1.4.0 MAIN](https://github.com/pfloos/QUESTDB/tree/v1.4.0/data/json/MAIN)
by the QUESTDB contributors ([DOI](https://doi.org/10.5281/zenodo.15671384)),
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
It contains 22 vertical excitations from the ground state: Be (1), BH (1,
BH_GS only, not fluorescence), water (6) and N2 (14). Only the all-virtual
Be and BH checks score transitions.
The transition IDs locate the original records; null symmetry roots are not
ordinal assignments. The curated AVTZ TBE includes its construction and
safety flag. CIPSI uncertainties are attached only to their own calculations;
neither a reported zero nor a missing uncertainty defines a solver tolerance.
To refresh from an offline checkout, run
`python3 -B regression_tests/quest/generate.py --quest-json /path/to/QUESTDB/data/json`.
The extractor checks the pinned manifest and each source file before writing.

## Single-sector XCDFCI RDM check

Run from the repository root with NumPy, PySCF and GNU time:

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
python3 -B regression_tests/quest/baseline.py build/bin --rdm
python3 -B regression_tests/quest/baseline.py build/bin --rdm --openmp
```

For Be, BH, H₂O and N₂, this checks the lowest three roots of the
closed-shell reference sector (A1 or Ag), not the global lowest three.
XCDFCI uses four working vectors, no Z compression and a 1e-10 Ha residual
threshold. PySCF diagonalizes the same FCIDUMP block. The check compares
spin-resolved `linear`, `square` and `two_hole` densities and spin-summed `auto` densities
with PySCF to 1e-7 per element. For a complete degeneracy (Be roots 1–2)
it compares sums over the cluster. Per-root tests check normalization,
traces, contraction, energy including ECORE and, for spin-resolved output,
S² from the αβ block against the direct spin calculation (tolerance 1e-9).
Additional H₂O runs check default and explicit selection, requesting only
one tensor at a time with spin diagnostics off and two targets in three
working columns. Projection, computation and file-writing times are summed
over selected roots in seconds. Molecular symmetry is enabled for all methods.
The `two_hole` compute time includes building one index for the three roots.
Wall time and peak RSS (KiB) refer to the
XCDFCI process only. All test outputs go to a temporary directory.

## Optional Quantum Package 2 cross-check

The QP2 test uses the same FCIDUMP files and serial drivers as the baseline
(or the threaded drivers with `--openmp`).
It needs GNU time, Python 3.10+, NumPy, PySCF, TREXIO with HDF5, and a QP2
build with the EZFIO Python bindings and the `tools` and `trexio` modules.
The workspace build uses QP2 2.3.1, TREXIO 2.6.1 and PySCF 2.5.0.
From the CDFCI repository root, run these commands in Bash.

```sh
source ../QuantumPackage/quantum_package.rc
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B regression_tests/quest/qp2.py build/bin --case be --case bh --case h2o
python3 -B regression_tests/quest/qp2.py build/bin --output build/qp2-results.json
```

The first command with `--case` selects the three smallest fixtures. The full
run also includes N2 (3136 determinants). Use `--case n2` to isolate it.
QP2 is optional for the original `baseline.py` and C++ tests.

The script converts the active-space integrals to TREXIO and imports them
into a temporary EZFIO database. It uses the active MOs as the basis, converts
two-electron indices from (ij|kl) to <ik|jl>, and includes ECORE once.
There is no new SCF calculation. It runs three QP2 binaries directly under
`$QP_ROOT/src` with the database path as the argument.

- `trexio/import_trexio_integrals` loads the same one- and two-body integrals.
- `tools/print_hamiltonian` checks a sample of electronic matrix elements
  against PySCF, including diagonal entries and nonzero single and double
  excitations where available. The tolerance is 1e-11 Ha.
- `tools/diagonalize_h` uses dense LAPACK for the small cases on explicit
  determinant lists with spin filtering disabled. The script assigns irreps
  by XOR of the occupied ORBSYM codes. QP2 supplies energies and spin
  expectations. Both the full fixed-Ms calculation and each non-exhausted
  sector include one extra reference root to detect a cutoff inside a
  degenerate cluster.

The test compares the full-space and merged spectra with the stored PySCF
reference for K = 17 (Be), 6 (BH), 5 (H2O) and 8 (N2). It also compares the
first min(K+1, dimension) QP2 energies in each sector with a fresh PySCF block
diagonalization. The energy and degeneracy tolerances are 1e-9 Ha. Within a
degenerate cluster the test checks irrep multiplicities and the trace of S²
(tolerance 1e-7), both across the cluster and within each labeled subspace
where available. This allows rotations of degenerate eigenvectors.

Both CDFCI drivers must pass the global checks above. The QP2 regression
additionally checks every requested local energy to 1e-7 Ha, including roots
outside the global selection, and compares CDFCI/XCDFCI S² traces against
QP2 for complete local clusters. A cluster cut by the local target count is
excluded only from the spin comparison. Compression is disabled and the residual limit
is 1e-8 Ha. The JSON report contains QP2 roots, global and sector errors,
and timings. Each solver's `states` list includes its excitation energies
(eV), assignments, cluster IDs and sizes, local indices and stored residuals.
`max_excitation_error_ev` compares the printed gaps with QP2, not QUEST TBE.
`qp2_wall_s` sums wall times of the QP2 subprocesses and
`qp2_rss_kib` is the largest individual peak RSS. These exclude the Python
process. `validation_seconds` includes Python setup and reference checks
before the CDFCI runs. A local energy mismatch is saved in `mismatches`
before the script exits with a nonzero status.

### N2 B1g single-state regression

The B1g sector has 388 determinants. Neither its lowest nor its third root is
in the global top eight. Comparing only global energies misses this failure.
With `initialization: "HF"` the original serial calculation reached the third
root (-108.077884850107 Ha) with residual 8.23e-9 Ha and stopped early. CIS
has no single excitation in this sector. CISD with a cap of 32 gives an
initial energy of -108.081227029840 Ha, already below the second root
(-108.079812223118 Ha), and converges to -108.096143908800 Ha. The regression
checks that local energy with a single working state and one coordinate per
iteration. A small residual alone does not establish the root index.
