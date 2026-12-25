"""Validate QUEST active spaces with Quantum Package 2."""
import argparse
from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
from pyscf import ao2mo, fci, gto, symm
from pyscf.tools import fcidump

try:
    import trexio
    from ezfio import ezfio
    QP = Path(os.environ["QP_ROOT"])
except (ImportError, KeyError) as exc:
    raise SystemExit("Source quantum_package.rc and check the TREXIO and EZFIO Python bindings.") from exc

import baseline
from generate import sector_matrix, spin_strings

ROOT = Path(__file__).resolve().parent


def run(program, db, *, timeout=1800):
    binary = QP / "src" / ("trexio" if program == "import_trexio_integrals" else "tools") / program
    proc = subprocess.run(["/usr/bin/time", "-a", "-o", db.parent / "qp2.time",
                           "-f", "%e %M", binary, db], cwd=db.parent, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if proc.returncode:
        raise RuntimeError(f"{program} failed ({proc.returncode})\n{proc.stdout[-1500:]}")
    return proc.stdout


def setup(db, data, geometry):
    n, ne = data["NORB"], data["NELEC"]
    ezfio.set_file(str(db))
    # The active MOs form an orthonormal basis. The frozen-core constant
    # already includes nuclear repulsion, so import it exactly once.
    atoms = gto.format_atom(str(geometry), unit="Angstrom")
    ezfio.nuclei_nucl_num = len(atoms)
    ezfio.nuclei_nucl_label = [label for label, _ in atoms]
    ezfio.nuclei_nucl_charge = [gto.charge(label) for label, _ in atoms]
    ezfio.nuclei_nucl_coord = np.array([xyz for _, xyz in atoms]).T.tolist()
    ezfio.ao_basis_ao_num = n
    ezfio.mo_basis_mo_num = n
    ezfio.mo_basis_mo_label = "Canonical"
    ezfio.mo_basis_mo_coef = np.eye(n).tolist()
    ezfio.mo_basis_mo_symmetry = data["ORBSYM"]
    ezfio.electrons_elec_alpha_num = ne // 2
    ezfio.electrons_elec_beta_num = ne // 2
    ezfio.determinants_mo_label = "Canonical"
    ezfio.determinants_n_int = (n + 63) // 64
    ezfio.determinants_bit_kind = 8
    ezfio.determinants_read_wf = True
    ezfio.determinants_weight_one_e_dm = 2
    ezfio.determinants_s2_eig = False
    ezfio.davidson_keywords_csf_based = False
    ezfio.davidson_keywords_threshold_davidson = 1.e-10
    ezfio.davidson_keywords_davidson_sze_max = 15
    ezfio.davidson_keywords_state_following = False
    ezfio.davidson_keywords_disk_based_davidson = True
    ezfio.davidson_keywords_threshold_davidson_from_pt2 = False
    ezfio.davidson_keywords_distributed_davidson = False
    ezfio.mo_two_e_ints_do_mo_cholesky = False
    ezfio.mol_properties_calc_osc_str = False
    ezfio.mol_properties_calc_tr_dipole_moment = False
    ezfio.mol_properties_calc_dipole_moment = False
    ezfio.mol_properties_calc_energy_components = False
    ezfio.davidson_keywords_only_expected_s2 = False
    ezfio.davidson_keywords_n_states_diag = 1
    ezfio.davidson_keywords_n_det_max_full = 4096
    ezfio.mo_two_e_ints_mo_integrals_cache_shift = 4
    ezfio.work_empty = True
    path = db.parent / "active.h5"
    ezfio.trexio_trexio_file = str(path)
    with trexio.File(str(path), "w", trexio.TREXIO_HDF5) as out:
        trexio.write_mo_num(out, n)
        trexio.write_nucleus_repulsion(out, data["ECORE"])
        trexio.write_mo_1e_int_core_hamiltonian(out, data["H1"])
        # One entry per eightfold symmetry orbit, (ij|kl) -> <ik|jl>.
        pairs = [(i, j) for i in range(n) for j in range(i + 1)]
        indices = [(i, k, j, l) for p, (i, j) in enumerate(pairs)
                   for k, l in pairs[:p + 1]]
        values = ao2mo.restore(8, data["H2"], n)
        mask = values != 0
        trexio.write_mo_2e_int_eri(out, 0, int(mask.sum()), np.array(indices)[mask], values[mask])
    log = run("import_trexio_integrals", db)
    if "MO integrals read from TREXIO file" not in log:
        raise RuntimeError(log[-1500:])


def set_space(dets, k):
    ezfio.determinants_n_det = len(dets)
    ezfio.determinants_n_states = k
    # EZFIO flattens Python lists recursively. Pass flat arrays for large blocks.
    ezfio.determinants_psi_det = dets.ravel().tolist() if isinstance(dets, np.ndarray) else dets
    ezfio.determinants_psi_coef = np.eye(k, len(dets)).ravel().tolist()


def diagonalize(db, dets, k):
    set_space(dets, k)
    # For million-determinant blocks the Slurm job sets the wall-time limit.
    log = run("diagonalize_h", db, timeout=None if len(dets) >= 1000000 else 1800)
    marker = "Davidson Diagonalization" if len(dets) > 4096 else "Diagonalization of H using Lapack"
    if (marker not in log or "Davidson failed" in log or "Read psi_det" not in log
            or not re.search(rf"\* N_int\s+{ezfio.determinants_n_int}\b", log)
            or not re.search(rf"N_det =\s*{len(dets)}\b", log)):
        raise RuntimeError(log[-1600:])

    def column(label):
        rows = re.findall(rf"\* {re.escape(label)} of state\s+(\d+)\s+(\S+)", log)
        if [int(i) for i, _ in rows] != list(range(1, k + 1)):
            raise ValueError(f"Incomplete QP2 {label} output")
        return [float(value) for _, value in rows]

    roots = [{"energy_ha": e, "s2": s} for e, s in zip(column("Energy"), column("S^2"))]
    if not all(np.isfinite([r["energy_ha"], r["s2"]]).all() for r in roots):
        raise ValueError("Non-finite QP2 root")
    return sorted(roots, key=lambda r: r["energy_ha"])


def check_elements(db, dets, h):
    # Include large nonzero single and double excitations, where available.
    sample = {0, len(dets) - 1}
    missing = {1, 2}
    for i in range(len(dets)):
        a, b = dets[i]
        for j in np.flatnonzero(abs(h[i, :i]) > 1e-8):
            c, d = dets[j]
            rank = ((a ^ c).bit_count() + (b ^ d).bit_count()) // 2
            if rank in missing:
                sample.update((i, int(j)))
                missing.remove(rank)
        if not missing:
            break
    idx = sorted(sample)
    set_space([dets[i] for i in idx], 1)
    log = run("print_hamiltonian", db)
    matrix = np.zeros((len(idx), len(idx)))
    for line in log.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0].isdigit() and fields[1].isdigit():
            matrix[int(fields[0]) - 1, int(fields[1]) - 1] = float(fields[2])
    error = np.max(abs(matrix - h[np.ix_(idx, idx)]))
    if not error < 1e-11:
        raise ValueError(f"QP2 electronic matrix error {error} Ha")
    return float(error)


def read_input(directory, ref):
    data = fcidump.read(str(directory / "FCIDUMP"), molpro_orbsym=False, verbose=False)
    n, ne, labels = data["NORB"], data["NELEC"], data["ORBSYM"]
    if (n, ne, labels, data["MS2"]) != (ref["norb"], ref["nelec"], ref["orbsym"], 0):
        raise ValueError("Inconsistent active space or orbital labels")
    return data


def verify(directory, geometry, k, tmp, ref):
    data = read_input(directory, ref)
    n, ne, labels = data["NORB"], data["NELEC"], data["ORBSYM"]
    strings = list(map(int, fci.cistring.make_strings(range(n), ne // 2)))
    dets = list(product(strings, repeat=2))
    sectors = {}
    for i, (a, b) in enumerate(dets):
        g = 0
        for p, code in enumerate(labels):
            if (a ^ b) & (1 << p):
                g ^= code
        irrep = symm.irrep_id2name(ref["symmetry"]["point_group"], g)
        sectors.setdefault(irrep, []).append(i)
    if {g: len(idx) for g, idx in sectors.items()} != ref["dimensions"]:
        raise ValueError("Sector dimensions disagree")
    h, addr, _ = sector_matrix(data)
    order = np.argsort(addr)
    h = h[np.ix_(order, order)]
    db = tmp / "case.ezfio"
    setup(db, data, geometry)
    element_error = check_elements(db, dets, h)
    full = diagonalize(db, dets, k + 1)
    if full[k]["energy_ha"] - full[k - 1]["energy_ha"] < baseline.TIE_TOL:
        raise ValueError(f"{directory} K={k} cuts a degenerate cluster")
    blocks, merged = {}, []
    block_errors = {}
    for g, idx in sectors.items():
        # Retain a guard root to detect a partial cluster at the local cutoff.
        count = min(k + 1, len(idx))
        roots = diagonalize(db, [dets[i] for i in idx], count)
        expected = np.linalg.eigvalsh(h[np.ix_(idx, idx)])[:count] + data["ECORE"]
        err = np.max(abs(np.array([r["energy_ha"] for r in roots]) - expected))
        if not err < 1e-9:
            raise ValueError(f"{g} QP2 vs PySCF block error {err} Ha")
        block_errors[g] = float(err)
        blocks[g] = roots
        merged.extend(dict(r, irrep=g) for r in roots)
    merged.sort(key=lambda r: r["energy_ha"])
    return full, merged[:k], blocks, element_error, block_errors


def large_sector_determinants(data, group):
    """Yield one block at a time in QP2 Fortran order (N_int, 2, N_det)."""
    occ, ids = spin_strings(data["ORBSYM"], data["NELEC"] // 2)
    words = np.zeros((len(ids), (data["NORB"] + 63) // 64), dtype=np.uint64)
    # EZFIO writes signed 64-bit words, least significant word first per spin.
    for p in occ.T:
        words[np.arange(len(ids)), p // 64] |= np.left_shift(np.uint64(1), (p % 64).astype(np.uint64))
    words = words.view(np.int64)
    sectors = np.bitwise_xor.outer(ids.astype(np.uint8), ids.astype(np.uint8))
    for label in np.unique(sectors):
        a, b = np.nonzero(sectors == label)
        yield symm.irrep_id2name(group, int(label)), np.stack((words[a], words[b]), axis=1)


def verify_large(directory, geometry, k, tmp, ref):
    """Use QP2 Davidson as the reference for a non-dense full space."""
    data = read_input(directory, ref)
    sectors = large_sector_determinants(data, ref["symmetry"]["point_group"])
    db = tmp / "case.ezfio"
    setup(db, data, geometry)
    ezfio.davidson_keywords_n_states_diag = 2
    blocks, merged = {}, []
    for label, dets in sectors:
        if len(dets) != ref["dimensions"].get(label):
            raise ValueError(f"Unexpected {label} dimension: {len(dets)}")
        count = min(k + 1, len(dets))
        roots = diagonalize(db, dets, count)
        blocks[label] = roots
        merged.extend(dict(root, irrep=label) for root in roots)
        print(f"QP2 Davidson {label}: {len(dets)} determinants, {count} roots", flush=True)
    if blocks.keys() != ref["dimensions"].keys():
        raise ValueError("Sector labels disagree")
    merged.sort(key=lambda root: root["energy_ha"])
    if len(merged) < k + 1 or merged[k]["energy_ha"] - merged[k - 1]["energy_ha"] < baseline.TIE_TOL:
        raise ValueError(f"{directory} K={k} missing guard root or cuts a degenerate cluster")
    return merged[:k], blocks


def compare(full, merged, reference):
    """Check clusters without assuming a particular basis within a multiplet."""
    def trace(rows, group=None):
        return sum(r["s2"] for r in rows if group is None or r["irrep"] == group)

    energies = np.array([r["energy_ha"] for r in reference])
    error = 0.
    for roots in (full, merged):
        values = np.array([r["energy_ha"] for r in roots])
        err = np.max(abs(values - energies))
        if not err < 1e-9:
            raise ValueError(f"QP2 vs PySCF spectrum error {err} Ha")
        error = max(error, float(err))
    for start, end in baseline.clusters(reference):
        expected = reference[start:end]
        observed = merged[start:end]
        labels = Counter(r["irrep"] for r in expected)
        if Counter(r["irrep"] for r in observed) != labels:
            raise ValueError(f"Wrong irrep multiplicities for roots [{start}, {end})")
        # A rotation within a degenerate subspace preserves the trace of S².
        for group in (None, *labels):
            actual = full[start:end] if group is None else observed
            if not abs(trace(actual, group) - trace(expected, group)) < 1e-7:
                raise ValueError(f"S² mismatch for roots [{start}, {end}), {group}")
    return error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="Directory containing cdfci and xcdfci")
    parser.add_argument("--openmp", action="store_true", help="Use cdfci_omp and xcdfci_omp")
    cases = parser.add_mutually_exclusive_group()
    cases.add_argument("--case", choices=baseline.CASES, action="append", help="Repeat to select cases")
    cases.add_argument("--be-full", type=Path, metavar="DIR", help="Generated all-virtual Be cases")
    cases.add_argument("--bh-full", type=Path, metavar="DIR", help="Generated all-virtual BH cases")
    parser.add_argument("--bh-basis", choices=("aug-cc-pVDZ", "aug-cc-pVTZ"),
                        help="Select one BH basis (default: aug-cc-pVDZ)")
    parser.add_argument("--output", type=Path, help="Save QP2 roots and validation metrics as JSON")
    args = parser.parse_args()
    if args.bh_basis and not args.bh_full:
        parser.error("--bh-basis requires --bh-full")
    report, failures = {}, []
    runs = baseline.cases(args.be_full, args.case, args.bh_full, args.bh_basis or "aug-cc-pVDZ")
    for name, directory, ref, k in runs:
        with tempfile.TemporaryDirectory() as work:
            tmp = Path(work)
            start = time.perf_counter()
            if args.bh_full:
                merged, blocks = verify_large(directory, ROOT / "bh/geometry.xyz", k, tmp, ref)
                report[name] = {}
            else:
                geometry = ROOT / ("be" if args.be_full else name) / "geometry.xyz"
                full, merged, blocks, matrix_error, errors = verify(directory, geometry, k, tmp, ref)
                spectrum_error = compare(full[:k], merged, ref["states"][:k])
                report[name] = dict(full_space=full, matrix_error_ha=matrix_error,
                                    block_errors_ha=errors, spectrum_error_ha=spectrum_error)
                print(f"{name} QP2 vs PySCF (Ha)  matrix {matrix_error:.3e}  "
                      f"blocks {max(errors.values()):.3e}  spectrum {spectrum_error:.3e}", flush=True)
            wall, rss = np.loadtxt(tmp / "qp2.time").T
            report[name].update(states=merged, sectors=blocks, qp2_wall_s=float(wall.sum()),
                                qp2_rss_kib=int(rss.max()), validation_seconds=time.perf_counter() - start)
            print(f"{name} QP2 {wall.sum():.2f} s  {int(rss.max())} KiB", flush=True)
            if args.be_full or args.bh_full:
                report[name]["input"] = {key: val for key, val in ref.items() if key != "states"}
            print("case       solver   K work max_err_Ha S²_trace   spin_s spin_%  wall_s  RSS_KiB")
            for mode, count in (("cdfci", 1), ("xcdfci", k)):
                binary = args.bin / (mode + ("_omp" if args.openmp else ""))
                options = {}
                if args.bh_full:
                    # Both AVTZ drivers reserve 2^21 slots for the largest block.
                    memory = {"aug-cc-pVDZ": {"cdfci": 0.004, "xcdfci": 0.025},
                              "aug-cc-pVTZ": {"cdfci": 0.1, "xcdfci": 0.5}}
                    options = dict(max_memory=memory[ref["basis"]][mode], num_iterations=4000000,
                                   working_states=8, report_interval=25000)
                try:
                    report[name][mode] = baseline.check(
                        binary, mode, directory / "FCIDUMP",
                        dict(ref, states=merged, sectors=blocks), count, tmp, **options)
                except ValueError as exc:
                    if not (args.be_full or args.bh_full):
                        raise
                    failures.append(f"{name} {mode}: {exc}")
                    report[name]["quest"] = dict(coverage=0, status="validation_failed", reason=str(exc))
                    break
                for mismatch in report[name][mode]["mismatches"]:
                    failures.append(f"{name} {mode} {mismatch['irrep']} root {mismatch['local_index']} "
                                    f"got {mismatch['energy_ha']:.12f} Ha, "
                                    f"expected {mismatch['expected_ha']:.12f} Ha, "
                                    f"residual {mismatch['residual_ha']:.3e} Ha")
            if (args.be_full or args.bh_full) and "quest" not in report[name]:
                if any(report[name][mode]["mismatches"] for mode in ("cdfci", "xcdfci")):
                    report[name]["quest"] = dict(coverage=0, status="sector_mismatch")
                    continue
                states = report[name]["xcdfci"]["states"]
                if args.be_full:
                    report[name]["xcdfci"]["max_pyscf_error_ha"] = max(
                        abs(s["energy_ha"] - r["energy_ha"]) for s, r in zip(states, ref["states"]))
                    comparison = baseline.be_comparison(ref, states)
                else:
                    comparison = baseline.bh_comparison(ref, states)
                report[name]["quest"] = comparison
                if not comparison["coverage"]:
                    failures.append(f"{name} {comparison['label']}: {comparison['status']}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if failures:
        raise SystemExit("Sector validation failed\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
