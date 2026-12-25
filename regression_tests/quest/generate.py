"""Regenerate the small frozen-core QUEST geometry fixtures with PySCF."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pyscf
from pyscf import ao2mo, fci, gto, mcscf, scf, symm
from pyscf.tools import fcidump

ROOT = Path(__file__).resolve().parent
BASIS = "aug-cc-pVDZ"
# Point group, frozen spatial orbitals, active RHF MO indices (zero-based).
# Keep both components of BH pi and all five components of Be d.
CASES = {
    "h2o": ("C2v", 1, [1, 2, 3, 4, 5, 6, 7]),
    "bh": ("C2v", 1, [1, 2, 3, 4, 5, 7, 8]),
    "be": ("D2h", 1, [1, 2, 3, 4, 9, 10, 11, 12, 13]),
    "n2": ("D2h", 2, [2, 3, 4, 5, 6, 7, 8, 9]),
}


def extract_quest(directory):
    """Refresh the offline subset from QUESTDB v1.4.0 data/json, not from solver output."""
    manifest = (directory / "manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != "41dfbe8ec056b4d1c88ab0cac65b0b8bccdd5ec1b5f074725232f309811830e5":
        raise ValueError("Expected the QUESTDB v1.4.0 manifest")
    hashes = json.loads(manifest)["file_sha256"]
    subset = dict(source="https://github.com/pfloos/QUESTDB/tree/v1.4.0/data/json/MAIN",
                  attribution="QUESTDB contributors, https://doi.org/10.5281/zenodo.15671384",
                  license="https://creativecommons.org/licenses/by-sa/4.0/",
                  process="vertical_excitation", unit="eV", tbe_basis="aug-cc-pVTZ", molecules={})
    for molecule, geometry in (("beryllium", "beryllium"), ("BH", "BH_GS"),
                               ("water", "water"), ("dinitrogen", "dinitrogen")):
        filename = f"MAIN/{molecule}.json"
        raw = (directory / filename).read_bytes()
        if sha256(raw).hexdigest() != hashes[filename]:
            raise ValueError(f"Checksum mismatch: {filename}")
        rows = []
        for state in json.loads(raw)["states"]:
            for t in state["transitions"]:
                if (t["process"], t["from"], t["geometry_id"]) != (subset["process"], "gs", geometry):
                    continue
                energies = t["energies"]
                refs = [r for r in energies["references"]
                        if r["method"] == "TBE" and r["basis"] == subset["tbe_basis"]]
                tbe, = [r for r in refs if "construction" in r and "safe" in r]
                if energies["unit"] != "eV" or any(abs(r["value"] - tbe["value"]) > 0.0005 for r in refs):
                    raise ValueError(f"Conflicting QUEST references for {t['id']}")
                row = {key: state[key] for key in ("label", "multiplicity", "symmetry_root",
                                                   "character", "transition_type")}
                row.update(transition_id=t["id"], tbe=tbe["value"], safe=tbe["safe"],
                           construction=tbe["construction"])
                for calc in energies["calculations"]:
                    if calc["method"] == "CIPSI" and (calc["basis"] == subset["tbe_basis"] or
                            (molecule in ("beryllium", "BH") and calc["basis"] == BASIS)):
                        row.setdefault("cipsi", {})[calc["basis"]] = dict(
                            value=calc["value"], uncertainty=calc.get("uncertainty"))
                rows.append(row)
        subset["molecules"][molecule] = dict(geometry_id=geometry, sha256=hashes[filename], transitions=rows)
    (ROOT / "quest.json").write_text(json.dumps(subset, indent=2, ensure_ascii=False) + "\n")


def sector_matrix(data):
    """Return the electronic Hamiltonian, PySCF CI addresses and XOR sectors."""
    n, ne, labels = data["NORB"], data["NELEC"], data["ORBSYM"]
    strings = fci.cistring.make_strings(range(n), ne // 2)
    ids = np.zeros(len(strings), dtype=int)
    for p, label in enumerate(labels):
        ids[(strings & (1 << p)) != 0] ^= label
    sectors = np.bitwise_xor.outer(ids, ids).ravel()
    if ne == 2 and n >= 22:
        # PySCF 2.5 pspace can SIGFPE in addrs2str for large orbital counts.
        # In |iα jβ> order H[ij,ab] = (ia|jb) + h[ia]δjb + δia h[jb].
        h = ao2mo.restore(1, data["H2"], n).transpose(0, 2, 1, 3).copy()
        for i in range(n):
            h[i, :, i, :] += data["H1"]
            h[:, i, :, i] += data["H1"]
        return h.reshape(n * n, n * n), np.arange(n * n), sectors
    addr, h = fci.direct_spin1.pspace(data["H1"], data["H2"], n, ne, np=sectors.size)
    return h, addr, sectors[addr]


def reference(path, group, count=16):
    # Diagonalize the serialized Hamiltonian, including the core constant.
    data = fcidump.read(str(path), molpro_orbsym=False, verbose=False)
    n, ne, labels = data["NORB"], data["NELEC"], data["ORBSYM"]
    h, addr, sectors = sector_matrix(data)
    nstrings = fci.cistring.num_strings(n, ne // 2)
    dimensions, roots = {}, []
    for label in np.unique(sectors):
        idx = np.flatnonzero(sectors == label)
        name = symm.irrep_id2name(group, int(label))
        dimensions[name] = len(idx)
        if np.max(np.abs(h[np.ix_(idx, sectors != label)]), initial=0) > 1e-10:
            raise ValueError(f"Off-block coupling in {path} ({name})")
        energy, vectors = np.linalg.eigh(h[np.ix_(idx, idx)])
        block_cutoff = energy[min(count, len(energy)) - 1] + 1e-9
        for j, value in enumerate(energy):
            if value > block_cutoff:
                break
            ci = np.zeros(sectors.size)
            ci[addr[idx]] = vectors[:, j]
            ci = ci.reshape(nstrings, -1)
            if ne == 2 and n >= 22:
                # The same string-index issue affects spin_square0. Here S²C = C - Cᵀ.
                s2 = np.sum(ci * (ci - ci.T))
            else:
                s2, _ = fci.spin_op.spin_square0(ci, n, ne)
            roots.append({"energy_ha": round(float(value + data["ECORE"]), 12),
                          "irrep": name, "s2": round(float(s2), 10)})
    roots.sort(key=lambda state: state["energy_ha"])
    # Include the whole last multiplet even when the cutoff is degenerate.
    cutoff = roots[count - 1]["energy_ha"] + 1e-9
    return {"norb": n, "nelec": ne, "orbsym": labels, "dimensions": dimensions,
            "states": [state for state in roots if state["energy_ha"] <= cutoff]}


def qp_atom_basis(path, atom):
    """Read uncombined shells in QP2's BSE GAMESS files."""
    section = path.read_text().split("\n" + atom + "\n")[1].split("\n\n")[0]
    lines = iter(section.splitlines())
    shells = []
    for line in lines:
        angular, size = line.split()
        primitives = []
        for _ in range(int(size)):
            _, exponent, coefficient = next(lines).split()
            primitives.append([float(exponent), float(coefficient)])
        shells.append(["SPDF".index(angular), *primitives])
    return shells


def spin_strings(labels, nelec):
    """Return one spin's occupations and XOR labels, also for more than 64 MOs."""
    occ = np.array(list(combinations(range(len(labels)), nelec)), dtype=int)
    return occ, np.bitwise_xor.reduce(np.asarray(labels)[occ], axis=1)


def sector_dimensions(labels, nelec, group):
    """Count pairs by irrep without enumerating the determinant product."""
    _, ids = spin_strings(labels, nelec // 2)
    counts = np.bincount(ids)
    dimensions = {}
    for a in np.flatnonzero(counts):
        for b in np.flatnonzero(counts):
            name = symm.irrep_id2name(group, int(a ^ b))
            dimensions[name] = dimensions.get(name, 0) + int(counts[a] * counts[b])
    return dimensions


def generate(case, group, core, active, *, directory=None, basis=BASIS, qp_basis=None):
    geometry = ROOT / case / "geometry.xyz"
    full_be = active is None and case == "be"
    full_bh = active is None and case == "bh"
    if active is None and (not (full_be or full_bh) or directory is None):
        raise ValueError("Full-space generation requires Be or BH and a separate output directory")
    directory = directory or ROOT / case
    definition = basis
    if full_be:
        definition = {"Be": qp_atom_basis(qp_basis, "BERYLLIUM") if qp_basis else gto.basis.load(basis, "Be")}
    elif full_bh:
        definition = ({"B": qp_atom_basis(qp_basis, "BORON"),
                       "H": qp_atom_basis(qp_basis, "HYDROGEN")}
                      if qp_basis else
                      {"B": gto.basis.load(basis, "B"),
                       "H": gto.basis.load(basis, "H")})
    mol = gto.M(atom=str(geometry), unit="Angstrom",
                basis=definition, symmetry=group, verbose=0)
    if full_be or full_bh:
        active = list(range(core, mol.nao_nr()))
        expected = {"aug-cc-pVDZ": {"be": 22, "bh": 31},
                    "aug-cc-pVTZ": {"be": 45, "bh": 68}}[basis][case]
        if len(active) != expected:
            raise ValueError(f"Unexpected {case} orbital count for {basis}")
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    if not mf.converged:
        raise RuntimeError(f"RHF failed for {case}")
    for i in active:
        for j, energy in enumerate(mf.mo_energy):
            if j not in active and abs(mf.mo_energy[i] - energy) < 1e-8:
                raise ValueError(f"Split degenerate orbitals {i}, {j} in {case}")
    n, ne = len(active), mol.nelectron - 2 * core
    cas = mcscf.CASCI(mf, n, ne)
    mo = cas.sort_mo(active, base=0)
    h1, ecore = cas.get_h1eff(mo)
    eri = ao2mo.kernel(mol, mo[:, core:core + n])
    path = directory / "FCIDUMP"
    fcidump.from_integrals(str(path), h1, eri, n, ne, nuc=ecore,
                           orbsym=mf.mo_coeff.orbsym[active], tol=1e-12)
    if full_bh:
        labels = list(map(int, mf.mo_coeff.orbsym[active]))
        spectrum = dict(norb=n, nelec=ne, orbsym=labels,
                        dimensions=sector_dimensions(labels, ne, group), states=[])
    else:
        spectrum = reference(path, group, 18 if full_be else 16)
    result = {"pyscf": pyscf.__version__, "basis": basis, "frozen_core": core,
              "active_mos": active, "symmetry": {"enabled": True, "point_group": group,
                                                 "orbsym_convention": "pyscf"},
              **spectrum}
    if full_be or full_bh:
        basis_data = definition["Be"] if full_be else definition
        result.update(basis_source="QP2" if qp_basis else "PySCF",
                      basis_sha256=sha256(json.dumps(basis_data, sort_keys=True).encode()).hexdigest(),
                      geometry_sha256=sha256(geometry.read_bytes()).hexdigest(),
                      fcidump_sha256=sha256(path.read_bytes()).hexdigest())
        if qp_basis:
            result["basis_file_sha256"] = sha256(qp_basis.read_bytes()).hexdigest()
            result["basis_version"] = next(line.split(":", 1)[1].strip()
                                           for line in qp_basis.read_text().splitlines()
                                           if line.startswith("!") and "Version:" in line)
    (directory / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(case, basis, result["dimensions"], result["states"][0] if result["states"] else "no dense reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--be-full", type=Path, help="Write both all-virtual Be cases under DIR", metavar="DIR")
    task.add_argument("--bh-full", type=Path, help="Write all-virtual BH cases under DIR", metavar="DIR")
    task.add_argument("--quest-json", type=Path, help="Extract quest.json from QUESTDB data/json", metavar="DIR")
    parser.add_argument("--qp-basis", type=Path, help="QP2 data/basis directory instead of PySCF bases")
    args = parser.parse_args()
    if args.be_full or args.bh_full:
        case, group = ("be", "D2h") if args.be_full else ("bh", "C2v")
        output = args.be_full or args.bh_full
        for basis in ("aug-cc-pVDZ", "aug-cc-pVTZ"):
            directory = output / basis
            directory.mkdir(parents=True, exist_ok=True)
            generate(case, group, 1, None, directory=directory, basis=basis,
                     qp_basis=args.qp_basis / basis.lower() if args.qp_basis else None)
    elif args.qp_basis:
        parser.error("--qp-basis requires --be-full or --bh-full")
    elif args.quest_json:
        extract_quest(args.quest_json)
    else:
        for case, arguments in CASES.items():
            generate(case, *arguments)
