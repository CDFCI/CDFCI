"""Optional fixture generation; normal CTest runs need neither PySCF nor NumPy.

Generate into a new directory, then review numerical differences before
replacing any checked-in integral/reference file.
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyscf
from pyscf import fci, gto, scf
from pyscf.tools import fcidump


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    for name, geometry in (
        ("h2o_sto3g", "O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587"),
        ("lih_sto3g", "Li 0 0 0; H 0 0 1.6"),
    ):
        path = args.output_dir / name
        path.mkdir(parents=True, exist_ok=False)
        molecule = gto.M(atom=geometry, basis="sto-3g", unit="Angstrom", verbose=0)
        mean_field = scf.RHF(molecule).run(conv_tol=1e-13)
        if not mean_field.converged:
            raise RuntimeError(f"RHF did not converge: {name}")
        integrals = path / "FCIDUMP"
        fcidump.from_scf(mean_field, str(integrals), tol=1e-15)
        # Read back the actual exported Hamiltonian for the independent FCI
        # reference, rather than comparing against unexported integral arrays.
        data = fcidump.read(str(integrals), verbose=False)
        solver = fci.direct_spin1.FCI()
        solver.conv_tol = 1e-14
        energy, _ = solver.kernel(data["H1"], data["H2"], data["NORB"],
                                  data["NELEC"], ecore=data["ECORE"])
        if not solver.converged:
            raise RuntimeError(f"FCI did not converge: {name}")
        metadata = {
            "geometry": geometry, "unit": "Angstrom", "basis": "sto-3g",
            "charge": 0, "spin": 0, "frozen_orbitals": 0,
            "norb": int(molecule.nao), "nelec": int(molecule.nelectron),
            "pyscf_version": pyscf.__version__,
            "rhf_energy": float(mean_field.e_tot), "fci_energy": float(energy),
            "fci_solver": "pyscf.fci.direct_spin1", "fci_tolerance": 1e-14,
            "integral_export_threshold": 1e-15,
            "fcidump_sha256": hashlib.sha256(integrals.read_bytes()).hexdigest(),
        }
        (path / "system.json").write_text(json.dumps(metadata, indent=4) + "\n")
        print(name, "FCI:", energy)


if __name__ == "__main__":
    main()
