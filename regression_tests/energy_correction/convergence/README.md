# Small systems from Hartree–Fock to convergence

These are full-electron RHF/STO-3G fixtures with no frozen orbitals:

| System | Geometry (angstrom) | Spatial orbitals | Electrons | Independent FCI energy (hartree) |
| --- | --- | ---: | ---: | ---: |
| H₂O | O (0,0,0); H (0,±0.757,0.587) | 7 | 10 | -75.01264711899282 |
| LiH | Li (0,0,0); H (0,0,1.6) | 6 | 4 | -7.882324378883488 |

`FCIDUMP` and `system.json` were generated with PySCF 2.5.0 on 2026-12-02.
The metadata records the geometry, basis, RHF energy, exported-integral SHA256,
and FCI reference. PySCF's `direct_spin1` solver independently solves the
exported Hamiltonian to a 1e-14 solver tolerance. The legacy file
`data/h2o_sto3g_psi4.FCIDUMP` contains 12 orbitals and 8 electrons; these new
fixtures use their own explicit geometries and integral files.

Each C++ regression starts three fresh solves from the reference determinant:
correction disabled, scalar PT2, and scalar PT2+Olsen. All use one coordinate,
uncompressed Hc (`z_threshold=0`), a report at every iteration, and
`stopping_dx_threshold=1e-10`. The iteration limit of 10000 is a failure guard:
the test requires `stop_reason=converged` before reaching it. On the initial
Linux runs, H₂O took 886 iterations and LiH took 512. The stopping iteration
is not a golden constant because rounding can affect the final tiny updates.

The tests require every final estimate to agree with independent FCI within
1e-10 hartree, each final correction to be below 1e-10, and the final internal
residual norm to be below 1e-7. They also verify all report iteration numbers,
validity and diagnostic fields, matching variational trajectories with/without
correction, and matching PT2 terms with/without Olsen.

`reference.json` freezes checkpoints at iterations 1, 2, 3, 5, 10, 20, 50,
100, 200, and 400 with a 1e-11 absolute tolerance. These nonconverged points
were recorded from the serial implementation on local develop `41fa034` plus
the perturbation port. They detect incorrect correction terms even if the
final converged energy remains correct. After removal of historical PT2
denominators, external PT2 and corrected totals were updated using an independent
extended-precision full-table calculation, checked at every report through
iteration 400 for both systems. Variational and internal Olsen references and
the 1e-11 tolerance were preserved. Normal tests never rewrite references.

## Run the regressions and reproduce the figure

```sh
cmake --build build --target cdfci_test cdfci_test_omp --parallel 2
ctest --test-dir build -L convergence --output-on-failure
python3 test/plot_convergence.py --test-binary build/bin/cdfci_test \
  --output-dir build/convergence-report
```

CTest runs two serial and, when OpenMP is available, two OpenMP-container
cases, all with one thread for reproducibility. Plotting additionally needs
NumPy and Matplotlib >= 3.8; neither is required by these C++ regression tests.
The script verifies integral hashes, reruns the regression executable, and
plots its actual exported data. It produces `convergence.png`,
`convergence.pdf`, and per-system CSV/JSON files. It does not plot the sparse
golden checkpoints as though they were a full trajectory.

The three colored curves are **E_var**, **E_var + ΔE_PT2**, and
**E_var + ΔE_PT2 + ΔE_Olsen**. The PT2 term uses the current common
Rayleigh energy, `sum_external b_i² / (E - H_ii) / norm`, as described
in `doc/PERTURBATION_zh.md`. Report-time PT2 uses the stored Hc. Olsen uses the fixed HF pivot;
the previous final-Hc-rebuild option has been removed.
The figure includes signed errors relative to independent FCI, showing early
overshoot. The central ±1e-12 error band is linear and includes numerical
roundoff. Correction is an energy estimate, not a variational bound, and
need not improve the error at every iteration.

An example generated from the tested serial run is in
[`doc/figures/perturbation_convergence`](../../../doc/figures/perturbation_convergence).

## Optional integral regeneration

PySCF is needed only when intentionally regenerating integrals/references:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 regression_tests/energy_correction/convergence/generate_integrals.py \
  --output-dir /tmp/new-cdfci-integrals
```

The generator refuses existing case directories. Compare the new integrals,
FCI energies, and trajectories before reviewing any baseline update. It does
not overwrite checked-in fixtures or the historical experiment manifests.
