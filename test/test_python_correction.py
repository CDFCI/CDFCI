"""Exercise correction dispatch and result propagation through the compiled module."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
import _cdfci

options = {
    "verbose": 0, "max_memory": 0.02,
    "hamiltonian": {"type": "molecule", "molecule": {
        "fcidump_path": str(Path(sys.argv[2]).resolve()), "verbose": 0}},
    "solver": {"type": "cdfci", "cdfci": {
        "num_iterations": 100, "report_interval": 50,
        "stopping_dx_threshold": 0, "z_threshold": 0, "verbose": 0}},
}
energies = []
for enabled in (False, True):
    solver = options["solver"]["cdfci"]
    solver["energy_correction"] = {
        "external": enabled, "internal": True, "store_history": True}
    result = _cdfci.run_cdfci_json(json.dumps(options))
    assert result.iterations == 100
    assert len(result.energy_history) == 2
    assert math.isclose(result.energy_history[-1], result.energy, abs_tol=1e-12)
    assert result.hamiltonian_columns == 100
    assert result.hamiltonian_columns_history == [50, 100]
    assert not result.converged
    assert result.energy_correction.valid == enabled
    assert len(result.energy_correction_history) == (2 if enabled else 0)
    if enabled:
        correction = result.energy_correction
        assert math.isfinite(correction.internal_residual_norm)
        assert math.isnan(correction.stored_residual_norm)
        assert math.isclose(correction.variational_energy, result.energy, abs_tol=1e-12)
        assert math.isclose(correction.corrected_energy,
                            result.energy + correction.external_correction
                            + correction.internal_correction, abs_tol=1e-12)
    energies.append(result.energy)
assert abs(energies[0] - energies[1]) < 1e-12

# A non-HF initial determinant must not silently become the Olsen pivot.
custom = copy.deepcopy(options)
custom["solver"]["cdfci"].update({
    "num_iterations": 1, "report_interval": 1,
    "ref_det_occ": [0, 1, 2, 3, 4, 5, 6, 9],
})
custom_result = _cdfci.run_cdfci_json(json.dumps(custom))
assert math.isfinite(custom_result.energy)
assert not custom_result.energy_correction.valid
# This open-shell state can also have singular external denominators; the
# fixed-HF Olsen failure must still be explicit instead of selecting a new pivot.
assert custom_result.energy_correction.status == "zero_hf_coefficient"

# The in-memory RHF frontend must select the same extended record type.
energies = []
for enabled in (False, True):
    options["solver"]["cdfci"]["energy_correction"]["external"] = enabled
    result = _cdfci.run_cdfci_rhf_integrals_json(
        json.dumps(options), [-1.0, -0.1, -0.1, -0.5], [0.0] * 16, 2, 2, 0.25)
    assert result.energy_correction.valid == enabled
    energies.append(result.energy)
expected = -1.5 - math.sqrt(0.29) + 0.25
assert all(abs(energy - expected) < 1e-11 for energy in energies), energies
# Positive-energy solves save checkpoints in the original energy origin.
with tempfile.TemporaryDirectory(prefix="cdfci-shifted-checkpoint-") as directory:
    shifted = copy.deepcopy(options)
    shifted_solver = shifted["solver"]["cdfci"]
    shifted_solver.update({"num_iterations": 100, "report_interval": 100})
    expected_positive = expected + 100
    for enabled in (False, True):
        shifted_solver["energy_correction"]["external"] = enabled
        shifted_solver.update({
            "load_configuration": False, "save_configuration": True,
            "save_configuration_location": str(Path(directory) / "state.bin"),
        })
        _cdfci.run_cdfci_rhf_integrals_json(
            json.dumps(shifted), [-1.0, -0.1, -0.1, -0.5], [0.0] * 16, 2, 2, 100.25)
        shifted_solver.update({
            "save_configuration": False, "load_configuration": True,
            "load_configuration_location": shifted_solver["save_configuration_location"],
            "recalculate_z_on_load": False,
        })
        resumed = _cdfci.run_cdfci_rhf_integrals_json(
            json.dumps(shifted), [-1.0, -0.1, -0.1, -0.5], [0.0] * 16, 2, 2, 100.25)
        assert math.isclose(resumed.energy, expected_positive, rel_tol=0, abs_tol=1e-10), resumed.energy

# RDMs feed the next orbital iteration and must read c rather than external d.
orbital = copy.deepcopy(options)
orbital["rdm"] = {"compute_1RDM": True, "compute_2RDM": True, "verbose": 0}
orbital["optimal_orbitals"] = {
    "num_orbitals": 6, "max_iteration": 2,
    "optimizer": {"max_iterations": 5, "report_freq": 5, "max_rand_iter": 0}}
# Reject incomplete or spin-separated RDMs before solving or mapping their data.
for rdm in (None, {}, {"compute_1RDM": True}, {"compute_2RDM": True},
            {"compute_1RDM": False, "compute_2RDM": True},
            {"compute_1RDM": True, "compute_2RDM": False},
            {"compute_1RDM": True, "compute_2RDM": True, "spin_seperate": True}):
    invalid = copy.deepcopy(orbital)
    if rdm is None:
        del invalid["rdm"]
    else:
        invalid["rdm"] = rdm
    try:
        _cdfci.run_optorbfci_json(json.dumps(invalid))
    except ValueError as error:
        assert "OptOrbFCI requires rdm.compute_1RDM=true" in str(error), error
        assert "rdm.compute_2RDM=true" in str(error), error
        assert "rdm.spin_seperate=false" in str(error), error
    else:
        raise AssertionError(f"OptOrbFCI accepted invalid RDM options: {rdm}")
energies = []
for enabled in (False, True):
    orbital["solver"]["cdfci"]["energy_correction"]["external"] = enabled
    energies.append(_cdfci.run_optorbfci_json(json.dumps(orbital)))
assert abs(energies[0] - energies[1]) < 1e-11, energies
driver = _cdfci.CDFCI(options["hamiltonian"]["molecule"]["fcidump_path"])
driver.set_num_iterations(10)
driver.set_report_interval(10)
driver.set_max_memory(0.02)
assert driver.run().iterations == 10

# Stored-Hc reports preserve coefficients consumed by RDM computation.
options["rdm"] = {"compute_1RDM": True, "compute_2RDM": True, "verbose": 0}
options["solver"]["cdfci"]["z_threshold"] = 0.005
with tempfile.TemporaryDirectory(prefix="cdfci-correction-rdm-") as directory:
    for enabled in (False, True):
        options["solver"]["cdfci"]["energy_correction"]["external"] = enabled
        options["rdm"]["dump_path"] = str(Path(directory) / str(enabled))
        result = _cdfci.run_cdfci_json(json.dumps(options))
        assert result.energy_correction.valid == enabled
        assert not hasattr(result, "final_perturbation")
    for filename in ("ZeroRDM.out", "OneRDM.out", "TwoRDM.out"):
        before = list(map(float, (Path(directory) / "False" / filename).read_text().split()))
        after = list(map(float, (Path(directory) / "True" / filename).read_text().split()))
        assert len(before) == len(after)
        assert all(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12) for a, b in zip(before, after))
print("Python correction, RDM, and result propagation checks passed")
