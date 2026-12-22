"""Compare serial and OpenMP restarts from the same compressed checkpoint."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

serial, parallel, fcidump = [str(Path(arg).resolve()) for arg in sys.argv[1:]]


def run(app, directory, *, error=None, **settings):
    options = {
        "verbose": 0, "max_memory": 0.005,
        "hamiltonian": {"type": "molecule", "molecule": {
            "fcidump_path": fcidump, "threshold": 0., "verbose": 0}},
        "solver": {"type": "cdfci", "cdfci": {
            "num_iterations": 32, "report_interval": 1, "num_coordinates": 8,
            "stopping_dx_threshold": 0., "z_threshold": 0.02,
            "z_threshold_search": False, "verbose": 2, **settings}},
    }
    source = directory / "input.json"
    source.write_text(json.dumps(options))
    result = subprocess.run([app, str(source)], capture_output=True, text=True, timeout=20)
    if error:
        assert result.returncode and error in result.stderr, result
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert "recalculate_z_on_load" not in result.stdout
    energy = float(re.search(r"Final FCI Energy:\s+([-+0-9.eE]+)", result.stdout)[1])
    row = [line.split() for line in result.stdout.splitlines()
           if line.split() and line.split()[0] == str(settings.get("num_iterations", 32))][-1]
    corrected = settings.get("energy_correction", {}).get("external", False)
    counts = row[6:8] if corrected else row[3:5]
    corrections = tuple(map(float, row[2:5])) if corrected else ()
    return energy, counts, corrections


with tempfile.TemporaryDirectory(prefix="cdfci-step-") as tmp:
    directory = Path(tmp)
    checkpoint = str(directory / "compressed.bin")
    run(parallel, directory, save_configuration=True, save_configuration_location=checkpoint)
    resume = dict(load_configuration=True, load_configuration_location=checkpoint, num_iterations=96)
    run(parallel, directory, error="recalculate_z_on_load has been removed", **resume,
        recalculate_z_on_load=True)
    reference, counts, _ = run(serial, directory, **resume, recalculate_z_on_load=False)
    corrections = []
    for app, enabled in [(parallel, False), (serial, True), (parallel, True)]:
        energy, actual, terms = run(app, directory, **resume,
                                    energy_correction={"external": enabled, "internal": True})
        assert abs(energy - reference) < 1e-10, (reference, energy)
        assert counts == actual, (counts, actual)
        if enabled:
            corrections.append(terms)
    for a, b in zip(*corrections):
        assert abs(a - b) < 1e-9, (a, b)
