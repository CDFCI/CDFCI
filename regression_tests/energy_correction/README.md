
# Energy Correction Numerical Regressions

## Regression Cases

Three short regression cases use the existing `data/h2o_sto3g_psi4.FCIDUMP`. Each case stops after 101 iterations, with both internal and external errors remaining nonzero. Convergence stopping and automatic compression-threshold search are disabled.

| Case | Coordinates | External Hc Threshold | Olsen |
| --- | ---: | ---: | --- |
| `pt2_scalar` | 1 | 0 | Off |
| `olsen_scalar` | 1 | 0 | On |
| `olsen_block_compressed` | 4 | 0.001 | On |

`reference.json` records the following quantities at iterations 25, 50, 75, 100, and 101:

- Variational energy
- External PT2 correction
- Internal Olsen correction
- Corrected energy
- Internal residual norm

The tests also verify validity/status, compression flags, report counts, the final `Result` snapshot, and the unchanged variational trajectory when correction is disabled.

When Olsen correction is disabled, the internal residual norm must be `NaN` (represented as `null` in JSON), rather than a misleading zero.

## Reference Generation

Reference snapshots were generated on 2026-12-02 using the perturbation port based on local `develop` commit `41fa034`.

The serial benchmark's single-run `ip-only` and `olsen-only` modes were used. For example:

```sh
OMP_NUM_THREADS=1 OMP_DYNAMIC=false \
build/bin/cdfci_energy_correction_benchmark \
    data/h2o_sto3g_psi4.FCIDUMP \
    101 25 none /tmp/pt2_scalar.json \
    ip-only 0 65536 1
```

The corresponding benchmark configurations are:

| Case | Benchmark Arguments |
| --- | --- |
| `pt2_scalar` | `ip-only 0 65536 1` |
| `olsen_scalar` | `olsen-only 0 65536 1` |
| `olsen_block_compressed` | `olsen-only 0.001 65536 4` |

Reference values are extracted from the `report` records in the JSONL journals, excluding timing fields.

The benchmark is optional and requires `CDFCI_BUILD_BENCHMARKS=ON`; regression tests do not depend on it. Both serial and single-thread OpenMP container paths are checked against the references.

## Independent Numerical Validation

Fixed trajectory references detect numerical regressions; they are not independently certified corrected energies or error bounds.

Formula correctness is tested separately in `test/test_energy_correction.cpp` using a dense projected solve and direct scans of internal rows.

External PT2 uses the current common Rayleigh energy:

$$
\Delta E_{\mathrm{PT2}}
=
\frac{1}{c^Tc}
\sum_{c_i=0}
\frac{b_i^2}{E-H_{ii}}.
$$

The references were updated after historical row denominators were removed.

An independent extended-precision full-table calculation verified all 815 report snapshots:

- 15 reports from the three short regression cases.
- 800 reports from the convergence cases.

The existing absolute tolerance of `1e-11` was retained. Variational energies and internal Olsen references were preserved.

Frontend regression tests also cover report-time correction and explicit rejection of the removed final-perturbation option.

## Convergence Tests

The additional `convergence/` cases use explicitly generated H₂O/STO-3G and LiH/STO-3G integrals.

Starting from Hartree–Fock, all three correction modes are run to convergence and compared against independent FCI references:

- Raw CDFCI
- External PT2
- External PT2 + Internal Olsen

A plotting script is provided to visualize the complete measured energy trajectories.

## Tolerance and Reproducibility

All recorded finite fields use the same absolute tolerance:

$$
\mathrm{atol}=10^{-11}.
$$

Golden runs use a single OpenMP thread to avoid scheduling-dependent compressed insertions and coordinate tie-breaking.

Separate unit tests exercise actual two-thread updates.

Baseline changes should be treated as reviewable numerical changes. Before updating expected values, inspect the complete energy trajectories and independent formula-validation tests.
