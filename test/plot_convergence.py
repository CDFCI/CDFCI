"""Run the small-system convergence regressions and plot the measured curves.

Plotting needs Matplotlib/NumPy; the C++ regression tests themselves do not.
This script reads fixed references and never regenerates them.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    systems = ("h2o_sto3g", "lih_sto3g")
    metadata = []
    for name in systems:
        fixture = root / "regression_tests/energy_correction/convergence" / name
        system = json.loads((fixture / "system.json").read_text())
        if hashlib.sha256((fixture / "FCIDUMP").read_bytes()).hexdigest() != system["fcidump_sha256"]:
            raise RuntimeError(f"Integral provenance mismatch: {name}")
        metadata.append(system)

    # Require fresh exports from this invocation. An old binary with no
    # matching test cases must not silently reuse data from a previous run.
    with tempfile.TemporaryDirectory(prefix="cdfci-convergence-") as temporary:
        environment = dict(os.environ, OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE",
                           CDFCI_CONVERGENCE_OUTPUT_DIR=temporary)
        run = subprocess.run(
            [str(args.test_binary.resolve()),
             "--test-case=correction_h2o_sto3g_convergence,correction_lih_sto3g_convergence"],
            cwd=root / "test", env=environment, text=True, capture_output=True, timeout=120)
        if run.returncode:
            raise RuntimeError(run.stdout + run.stderr)
        for name in systems:
            for extension in ("csv", "json"):
                source = Path(temporary) / (name + "." + extension)
                if not source.is_file():
                    raise RuntimeError(f"Test executable did not export {source.name}")
                shutil.copyfile(source, output / source.name)
    print(run.stdout)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullLocator
    import numpy as np

    colors = ("#2563ab", "#db7317", "#17864f")
    labels = (r"$E_{\mathrm{var}}$", r"$E_{\mathrm{var}}+\Delta E_{\mathrm{PT2}}$",
              r"$E_{\mathrm{var}}+\Delta E_{\mathrm{PT2}}+\Delta E_{\mathrm{Olsen}}$")
    fields = ("E_var", "E_var_PT2", "E_var_PT2_Olsen")
    figure, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col", layout="constrained")
    for column, (name, system) in enumerate(zip(systems, metadata)):
        with (output / (name + ".csv")).open() as stream:
            rows = list(csv.DictReader(stream))
        iterations = np.array([int(row["iteration"]) for row in rows])
        reference = system["fci_energy"]
        for field, label, color, style in zip(fields, labels, colors, ("-", "--", "-")):
            energy = np.array([float(row[field]) for row in rows])
            axes[0, column].plot(iterations, energy, color=color, label=label, linewidth=1.6, linestyle=style)
            axes[1, column].plot(iterations, energy - reference, color=color, linewidth=1.4, linestyle=style)
        axes[0, column].axhline(reference, color="0.45", linestyle=":", linewidth=0.9)
        axes[1, column].axhline(0, color="0.45", linestyle=":", linewidth=0.9)
        axes[1, column].set_yscale("symlog", linthresh=1e-12, linscale=0.6)
        lower, upper = axes[1, column].get_ylim()
        ticks = [0.0] + [sign * 10.0 ** exponent
                         for exponent in range(-10, 3, 2) for sign in (-1, 1)
                         if lower <= sign * 10.0 ** exponent <= upper]
        axes[1, column].yaxis.set_major_locator(FixedLocator(sorted(ticks)))
        axes[1, column].yaxis.set_minor_locator(NullLocator())
        title = "H₂O / STO-3G" if name == "h2o_sto3g" else "LiH / STO-3G"
        axes[0, column].set_title(f"{title}  ({system['nelec']} electrons, {system['norb']} orbitals)")
        axes[0, column].set_ylabel("Energy (hartree)")
        axes[0, column].ticklabel_format(axis="y", style="plain", useOffset=False)
        axes[1, column].set_ylabel(r"Signed error $E-E_{\mathrm{FCI}}$ (hartree)")
        axes[1, column].set_xlabel("Scalar coordinate iterations")
        axes[0, column].text(0.98, 0.97, f"FCI = {reference:.12f} Ha\nConverged in {iterations[-1]} iterations",
                             transform=axes[0, column].transAxes, ha="right", va="top", fontsize=9)
        for axis in axes[:, column]:
            axis.set_xscale("log")
            axis.set_xlim(1, iterations[-1])
            axis.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncol=3, frameon=False)
    figure.get_layout_engine().set(rect=(0, 0.035, 1, 0.94))
    figure.text(0.5, 0.008,
                "Uncompressed Hc; scalar updates; ΔE_PT2 uses the current energy. Signed error shows overshoot; linear band: ±10⁻¹² Ha.",
                ha="center", fontsize=9)
    for extension in ("png", "pdf"):
        target = output / ("convergence." + extension)
        figure.savefig(target, dpi=180)
        print(target)
    plt.close(figure)


if __name__ == "__main__":
    main()
