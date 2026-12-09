"""Correction dispatch uses cached diagonals and rejects the removed legacy entry."""
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

app, fcidump = [str(Path(value).resolve()) for value in sys.argv[1:]]
with tempfile.TemporaryDirectory(prefix="cdfci-correction-") as directory:
    source = Path(directory) / "input.json"
    energies = []
    for enabled in (False, True):
        options = {
            "verbose": 0, "max_memory": 0.02,
            "hamiltonian": {"type": "molecule", "molecule": {
                "fcidump_path": fcidump, "verbose": 0}},
            "solver": {"type": "cdfci", "cdfci": {
                "num_iterations": 100, "report_interval": 100,
                "num_coordinates": 1, "stopping_dx_threshold": 0,
                "z_threshold": 0, "verbose": 1,
                "energy_correction": {"external": enabled, "internal": True}}},
        }
        source.write_text(json.dumps(options))
        run = subprocess.run([app, str(source)], capture_output=True, text=True, timeout=25)
        if run.returncode:
            raise AssertionError(run.stdout + run.stderr)
        energies.append(float(re.search(r"Final FCI Energy:\s+([-+0-9.eE]+)", run.stdout)[1]))
        assert "Perturbation Energy:" not in run.stdout
        if enabled:
            row = next(line.split() for line in run.stdout.splitlines()
                       if line.split() and line.split()[0] == "100")
            assert math.isclose(float(row[2]), -0.03417850133487681, abs_tol=1e-11)
            assert all(math.isfinite(float(value)) for value in row[1:5])
    assert abs(energies[0] - energies[1]) < 1e-12
    options["perturbation"] = {"z_threshold": 0}
    source.write_text(json.dumps(options))
    run = subprocess.run([app, str(source)], capture_output=True, text=True, timeout=25)
    assert run.returncode != 0
    assert "Hc reconstruction) has been removed" in run.stdout + run.stderr
    assert "energy_correction.external" in run.stdout + run.stderr
print("Reporting correction frontend checks passed")
