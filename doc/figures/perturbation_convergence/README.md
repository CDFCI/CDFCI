# Measured scalar energy convergence

`convergence.png` and `convergence.pdf` plot full trajectories measured by
the serial regression executable. Each system's CSV contains every iteration;
the adjacent JSON summarizes the three fresh solves (raw, PT2, PT2+Olsen).
The curves represent E_var, E_var + ΔE_PT2, and E_var + ΔE_PT2 + ΔE_Olsen.
PT2 uses the current energy and stored external Hc at each report. The lower panels show signed
errors, including overshoot, with a linear band within ±1e-12 hartree.

| System | Stopping iteration (all modes) | Final energy (hartree) | Absolute error vs independent FCI |
| --- | ---: | ---: | ---: |
| H₂O/STO-3G | 886 | -75.01264711899287 | 5.7e-14 |
| LiH/STO-3G | 512 | -7.882324378883480 | 8.9e-15 |

Generated on 2026-12-02 from the perturbation port based on local develop
`41fa034`. Reproduce with:

```sh
python3 test/plot_convergence.py --test-binary build/bin/cdfci_test \
  --output-dir build/convergence-report
```

The script reruns the convergence tests and requires newly exported files
before plotting. Inputs, independent FCI references, integral hashes,
baseline checkpoints, and regeneration instructions are documented in
[`regression_tests/energy_correction/convergence`](../../../regression_tests/energy_correction/convergence/README.md).
