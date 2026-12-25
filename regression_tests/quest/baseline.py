"""Check the two sector drivers against fixed-Ms FCI spectra on Linux."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent
CASES = {"be": 17, "bh": 6, "h2o": 5, "n2": 8}
ENERGY_TOL = 1e-7
TIE_TOL = 1e-9
SPIN_TOL = 1e-7
EV_PER_HA = 27.211386246


def cases(be_full=None, names=None, bh_full=None, bh_basis="aug-cc-pVDZ"):
    if not be_full and not bh_full:
        for name in names or CASES:
            directory = ROOT / name
            yield name, directory, json.loads((directory / "reference.json").read_text()), CASES[name]
        return
    if bh_full:
        n = {"aug-cc-pVDZ": 31, "aug-cc-pVTZ": 68}[bh_basis]
        directory = bh_full / bh_basis
        ref = json.loads((directory / "reference.json").read_text())
        if (ref.get("basis") != bh_basis or ref.get("norb") != n or
                ref.get("nelec") != 4 or ref.get("frozen_core") != 1 or
                ref.get("active_mos") != list(range(1, n + 1)) or
                ref.get("symmetry") != dict(enabled=True, point_group="C2v", orbsym_convention="pyscf") or
                sha256((ROOT / "bh/geometry.xyz").read_bytes()).hexdigest() != ref.get("geometry_sha256") or
                sha256((directory / "FCIDUMP").read_bytes()).hexdigest() != ref.get("fcidump_sha256")):
            raise ValueError(f"Expected all-virtual frozen-core BH in {directory}")
        yield ("BH-AVDZ" if n == 31 else "BH-AVTZ"), directory, ref, 6
        return
    for basis, n in (("aug-cc-pVDZ", 22), ("aug-cc-pVTZ", 45)):
        directory = be_full / basis
        ref = json.loads((directory / "reference.json").read_text())
        k = 17
        if (ref["basis"] != basis or ref["norb"] != n or ref["nelec"] != 2 or
                ref["frozen_core"] != 1 or ref["active_mos"] != list(range(1, n + 1)) or
                sha256((ROOT / "be/geometry.xyz").read_bytes()).hexdigest() != ref["geometry_sha256"] or
                sha256((directory / "FCIDUMP").read_bytes()).hexdigest() != ref["fcidump_sha256"]):
            raise ValueError(f"Expected all-virtual frozen-core Be in {directory}")
        roots = ref["states"]
        if len(roots) <= k or roots[k]["energy_ha"] - roots[k - 1]["energy_ha"] < TIE_TOL:
            raise ValueError(f"Missing guard root or truncated multiplet at K={k} in {directory}")
        yield basis, directory, ref, k


def be_comparison(ref, states):
    """Identify the unique complete singlet D term without using the QUEST energy."""
    db = json.loads((ROOT / "quest.json").read_text())
    target, = db["molecules"]["beryllium"]["transitions"]
    basis = ref["basis"]
    result = dict(transition_id=target["transition_id"], label=target["label"], coverage=0)
    if target["label"] != "¹D" or not target["safe"]:
        raise ValueError("Expected the safe Be ¹D transition")
    if not all(s["converged"] for s in states):
        return dict(result, status="unconverged")
    components = Counter(Ag=2, B1g=1, B2g=1, B3g=1)
    matches = [(a, b) for a, b in clusters(states) if b - a == 5
               and Counter(s["irrep"] for s in states[a:b]) == components
               and all(abs(s["s2"]) < SPIN_TOL and s["cluster_size"] == 5 for s in states[a:b])]
    if len(matches) != 1:
        return dict(result, status="ambiguous" if matches else "missing_or_incomplete")
    start, end = matches[0]
    # Use 15-decimal energies instead of the rounded 9-decimal excitation column.
    gaps = [(s["energy_ha"] - states[0]["energy_ha"]) * EV_PER_HA for s in states[start:end]]
    gap = sum(gaps) / len(gaps)
    # AVDZ is a same-basis CIPSI comparison, not an AVTZ TBE error.
    tbe = basis == db["tbe_basis"]
    value = target["tbe"] if tbe else target["cipsi"][basis]["value"]
    method = "TBE" if tbe else "CIPSI"
    result.update(status="matched", coverage=1, indices=list(range(start, end)),
                  excitation_ev=gap, splitting_ev=max(gaps) - min(gaps),
                  method=method, reference_ev=value, delta_ev=gap - value,
                  uncertainty_ev=None if tbe else target["cipsi"][basis]["uncertainty"],
                  max_spin_error=max(abs(s["s2"]) for s in states[start:end]))
    print(f"Be {basis} ({ref['basis_source']}) {target['label']} 5/5  {gap:.8f} eV  "
          f"split {result['splitting_ev']:.2e} eV  {method} {value:.3f}  Δ {gap - value:+.8f} eV", flush=True)
    return result


def bh_comparison(ref, states):
    """Identify the two C2v components of the singlet Pi excitation."""
    db = json.loads((ROOT / "quest.json").read_text())
    target, = db["molecules"]["BH"]["transitions"]
    result = dict(transition_id=target["transition_id"], label=target["label"], coverage=0)
    if target["label"] != "¹Π" or not target["safe"]:
        raise ValueError("Expected the safe BH ¹Π transition")
    if not all(s["converged"] for s in states):
        return dict(result, status="unconverged")
    components = Counter(B1=1, B2=1)
    matches = [(a, b) for a, b in clusters(states) if b - a == 2
               and Counter(s["irrep"] for s in states[a:b]) == components
               and all(abs(s["s2"]) < SPIN_TOL and s["cluster_size"] == 2 for s in states[a:b])]
    if len(matches) != 1:
        return dict(result, status="ambiguous" if matches else "missing_or_incomplete")
    start, end = matches[0]
    gaps = [(s["energy_ha"] - states[0]["energy_ha"]) * EV_PER_HA
            for s in states[start:end]]
    basis = ref["basis"]
    value = target["tbe"] if basis == db["tbe_basis"] else target["cipsi"][basis]["value"]
    method = "TBE" if basis == db["tbe_basis"] else "CIPSI"
    result.update(status="matched", coverage=1, indices=list(range(start, end)),
                  excitation_ev=sum(gaps) / len(gaps), splitting_ev=max(gaps) - min(gaps),
                  method=method, reference_ev=value,
                  delta_ev=sum(gaps) / len(gaps) - value,
                  uncertainty_ev=None if method == "TBE" else target["cipsi"][basis]["uncertainty"],
                  max_spin_error=max(abs(s["s2"]) for s in states[start:end]))
    print(f"BH {basis} {target['label']} 2/2  {result['excitation_ev']:.8f} eV  "
          f"split {result['splitting_ev']:.2e} eV  {method} {value:.3f}  "
          f"delta {result['delta_ev']:+.8f} eV", flush=True)
    return result


def clusters(states):
    """Group sorted reference roots, keeping all members of a tie together."""
    start = 0
    while start < len(states):
        end = start + 1
        while end < len(states) and abs(states[end]["energy_ha"] -
                                        states[start]["energy_ha"]) < TIE_TOL:
            end += 1
        yield start, end
        start = end


def check_spin(actual, reference, where):
    """Compare traces per irrep, not individual vectors inside a degenerate space."""
    errors = []
    for start, end in clusters(reference):
        if end > len(actual):  # A guard root may reveal an incomplete last cluster.
            break
        expected, observed = reference[start:end], actual[start:end]
        for label in {r.get("irrep") for r in expected}:
            def trace(rows):
                return sum(r["s2"] for r in rows if r.get("irrep") == label)
            error = abs(trace(observed) - trace(expected))
            if not error < SPIN_TOL:
                raise ValueError(f"{where} [{start}, {end}) {label}: S² trace error {error}")
            errors.append(error)
    return errors


def check_assignments(actual, reference, where):
    """Compare complete reference clusters, allowing permutations within ties."""
    names = ("Mixed", "Singlet", "Doublet", "Triplet", "Quartet", "Quintet", "Sextet", "Septet")
    ordinal = Counter()
    cluster = 0
    for start, end in clusters(reference):
        if end - start > 1:
            cluster += 1
        observed = actual[start:end]
        for row in observed:
            if (row["cluster_size"] != end - start or
                    row["cluster_id"] != (cluster if end - start > 1 else 0)):
                raise ValueError(f"Incorrect cluster in {where} roots [{start}, {end})")
        # In these fixtures the reference spin is unique within each tied irrep.
        # Count labels as a multiset, not in the solver's order inside a tie.
        labels = Counter((r["irrep"], round(math.sqrt(1 + 4*r["s2"]))) for r in reference[start:end])
        expected = Counter()
        for (irrep, m), count in labels.items():
            ordinal[irrep, m] += count
            assignment = f"{ordinal[irrep, m]}^{m}{irrep}" if count == 1 else ""
            expected[irrep, names[m] if m < len(names) else str(m), assignment] += count
        got = Counter((r["irrep"], r["multiplicity"], r["assignment"]) for r in observed)
        if got != expected:
            raise ValueError(f"Wrong assignments in {where} roots [{start}, {end}): {got} vs {expected}")


def check(binary, mode, path, ref, k, tmp, *, max_memory=0.004,
          num_iterations=150000, working_states=None, report_interval=10000):
    options = {
        "num_states": k, "max_memory": max_memory, "verbose": 0,
        "observables": {"spin_squared": True},
        "hamiltonian": {"molecule": {"fcidump_path": str(path),
                                     "symmetry": ref["symmetry"], "verbose": 0}},
        "solver": {"type": mode, "symmetry_search": "all_sectors", mode: {
            "num_iterations": num_iterations,
            "report_interval": report_interval, "residual_threshold": 1e-8,
            "z_threshold": 0., "verbose": 1,
        }},
    }
    if mode == "xcdfci" and working_states is not None:
        options["solver"]["xcdfci"]["num_working_states"] = working_states
    config, timing = tmp / "input.json", tmp / "metrics"
    config.write_text(json.dumps(options))
    proc = subprocess.run(["/usr/bin/time", "-f", "%e %M", "-o", timing,
                           binary, config], capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(proc.stderr or proc.stdout[-500:])
    wall, rss = timing.read_text().split()
    return check_output(proc.stdout, mode, path, ref, k, working_states, wall, rss)


def check_output(log, mode, path, ref, k, working_states, wall, rss):
    # The sector header reports W, while the solver prints only K target roots.
    width = working_states if mode == "xcdfci" and working_states is not None else k
    working = {g: min(n, width) for g, n in ref["dimensions"].items() if n}
    expected = {g: min(n, k) for g, n in working.items()}
    blocks = re.findall(r"^Sector (\S+), states (\d+)$", log, re.M)
    if Counter(blocks) != Counter((g, str(n)) for g, n in working.items()):
        raise ValueError(f"Wrong sector requests {blocks}")
    residuals = re.findall(r"^Ritz residual \d+: (\S+) (\w+)$", log, re.M)
    if len(residuals) != sum(expected.values()) or any(
            status != "converged" or not 0 <= float(eta) <= 1e-8 for eta, status in residuals):
        raise ValueError(f"Missing or unconverged sector residuals in {path}: {residuals}")
    header = re.search(r"^State +Energy \(Ha\) +Excitation \(eV\) +Irrep +Local +Converged"
                       r" +Residual \(Ha\) +Cluster +Size +<S\^2> +Multiplicity +Assignment\n", log, re.M)
    if not header:
        raise ValueError(f"Missing spectrum table in {path}")
    table = log[header.end():]
    rows = table.splitlines()[:k]
    if len(rows) != k or "All sectors converged: yes" not in table:
        raise ValueError(f"Incomplete spectrum or unconverged sector in {path}")
    sections = re.split(r"^Sector (?=\S+, states \d+$)", log, flags=re.M)[1:]
    logs = {text.split(",")[0]: text for text in sections}
    local_norms = {g: re.findall(r"^Ritz residual (\d+): (\S+)", text, re.M) for g, text in logs.items()}
    errors, excitation_errors, counts, actual = [], [], Counter(), []
    for i, row in enumerate(rows):
        index, energy, excitation, label, local, converged, eta, cluster, size, s2, multiplicity, assignment = row.split()
        if (int(index) != i or int(local) != counts[label] or converged != "yes"
                or (local, eta) != local_norms[label][int(local)]):
            raise ValueError(row)
        counts[label] += 1
        actual.append(dict(energy_ha=float(energy), excitation_ev=float(excitation), irrep=label,
                           local_index=int(local), residual_ha=float(eta), converged=True,
                           cluster_id=int(cluster), cluster_size=int(size), s2=float(s2),
                           multiplicity=multiplicity, assignment="" if assignment == "-" else assignment))
        gap = (float(energy) - actual[0]["energy_ha"]) * EV_PER_HA
        ref_gap = (ref["states"][i]["energy_ha"] - ref["states"][0]["energy_ha"]) * EV_PER_HA
        if not abs(float(excitation) - gap) < 1e-9:
            raise ValueError(f"Inconsistent excitation energy: {row}")
        excitation_errors.append(abs(float(excitation) - ref_gap))
        error = abs(float(energy) - ref["states"][i]["energy_ha"])
        if not math.isfinite(error) or error > ENERGY_TOL:
            raise ValueError(f"{path} root {i} error {error} Ha")
        errors.append(error)
    check_assignments(actual, ref["states"][:k], path)
    spin_errors = check_spin(actual, ref["states"], path)
    times = re.findall(r"^Spin seconds: (\S+)$", log, re.M)
    total = re.search(r"^Sector solve seconds \(including spin\): (\S+)$", table, re.M)
    if len(times) != len(expected) or not total:
        raise ValueError(f"Missing spin timings in {path}")
    spin_seconds, solve_seconds = sum(map(float, times)), float(total[1])
    metrics = dict(wall_s=float(wall), rss_kib=int(rss), max_error_ha=max(errors),
                   max_excitation_error_ev=max(excitation_errors),
                   states=actual, spin_seconds=spin_seconds, solve_seconds=solve_seconds,
                   max_residual_ha=max(float(v) for v, _ in residuals))
    if "sectors" in ref:
        # Also check roots that did not enter the global top K.
        pattern = r"^State \d+:\s+(\S+)" if mode == "xcdfci" else r"^Final FCI Energy:\s+(\S+)"
        local_errors, mismatches = {}, []
        for label, text in logs.items():
            values = list(map(float, re.findall(pattern, text, re.M)))
            targets = ref["sectors"][label][:expected[label]]
            norms = local_norms[label]
            spins = re.findall(r"^Ritz S\^2 (\d+): (\S+)", text, re.M)
            if (len(values) != expected[label] or len(targets) != expected[label]
                    or [int(i) for i, _ in spins] != list(range(expected[label]))
                    or [int(i) for i, _ in norms] != list(range(expected[label]))):
                raise ValueError(f"Incomplete {mode} output in {label}")
            observed = [dict(s2=float(s)) for _, s in spins]
            spin_errors.extend(check_spin(observed, ref["sectors"][label], f"{path} {label}"))
            diffs = [abs(e - t["energy_ha"]) for e, t in zip(values, targets)]
            if not all(map(math.isfinite, diffs)):
                raise ValueError(f"Non-finite {mode} sector error in {label}")
            local_errors[label] = max(diffs)
            for i, delta in enumerate(diffs):
                if delta > ENERGY_TOL:
                    mismatches.append(dict(irrep=label, local_index=i, energy_ha=values[i],
                                           expected_ha=targets[i]["energy_ha"], error_ha=delta,
                                           residual_ha=float(norms[i][1])))
        metrics["sector_errors_ha"] = local_errors
        metrics["mismatches"] = mismatches
    metrics["max_spin_trace_error"] = max(spin_errors)
    print(f"{path.parent.name:10} {mode:7} {k:2} {sum(working.values()):4} "
          f"{max(errors):.3e} {max(spin_errors):.3e} {spin_seconds:.6f} "
          f"{spin_seconds / solve_seconds:6.2%} {wall:>7} {rss:>8}", flush=True)
    return metrics


def check_rdms(binary, directory, tmp):
    """Compare the first three roots in the closed-shell reference sector."""
    import numpy as np
    from pyscf import ao2mo, fci
    from pyscf.tools import fcidump
    from generate import sector_matrix

    path = directory / "FCIDUMP"
    data = fcidump.read(str(path), molpro_orbsym=False, verbose=False)
    n, ne = data["NORB"], data["NELEC"]
    eri = ao2mo.restore(1, data["H2"], n)
    h, addr, sectors = sector_matrix(data)
    idx = np.flatnonzero(sectors == 0)
    energy, vectors = np.linalg.eigh(h[np.ix_(idx, idx)])
    k = 3
    if energy[k] - energy[k - 1] < TIE_TOL:
        raise ValueError(f"Partial multiplet at root {k - 1} in {path}")
    reference = []
    for i in range(k):
        ci = np.zeros(len(addr))
        ci[addr[idx]] = vectors[:, i]
        one, (aa, ab, bb) = fci.direct_spin1.make_rdm12s(ci, n, ne)
        reference.append((np.array(one), np.array([aa, bb, ab])))

    options = {
        "num_states": k, "max_memory": 0.004, "verbose": 0,
        "observables": {"spin_squared": True},
        "hamiltonian": {"molecule": {"fcidump_path": str(path), "verbose": 0,
                                     "symmetry": json.loads((directory / "reference.json").read_text())["symmetry"]}},
        "solver": {"type": "xcdfci", "xcdfci": {
            "num_working_states": 4, "num_iterations": 150000, "report_interval": 2000,
            "residual_threshold": 1e-10, "z_threshold": 0., "verbose": 1}},
    }
    config, timing = tmp / "input.json", tmp / "metrics"
    for method in ("linear", "square", "two_hole", "auto"):
        separate = method != "auto"
        out = tmp / directory.name / method
        options["rdm"] = dict(compute_1RDM=True, compute_2RDM=True, method_2RDM=method,
                              spin_seperate=separate, states="all", dump_path=str(out))
        config.write_text(json.dumps(options))
        log = subprocess.check_output(["/usr/bin/time", "-f", "%e %M", "-o", timing,
                                       binary, config], text=True)
        if len(re.findall(r"^Ritz residual \d+: \S+ converged$", log, re.M)) != k:
            raise ValueError(f"Unconverged XCDFCI roots in {path}")
        energies = np.array(re.findall(r"^State \d+:\s+(\S+)", log, re.M), float)
        spins = np.array(re.findall(r"^Ritz S\^2 \d+: (\S+)", log, re.M), float)
        np.testing.assert_allclose(energies, energy[:k] + data["ECORE"], atol=1e-9, rtol=0)
        if set(out.iterdir()) != {out / f"state_{i}" for i in range(k)}:
            raise ValueError(f"Incorrect target selection in {out}")
        differences, energy_errors, spin_errors = [], [], []
        for i in range(k):
            root = out / f"state_{i}"
            one = np.loadtxt(root / "OneRDM.out").reshape(-1, n, n)
            two = np.loadtxt(root / "TwoRDM.out").reshape(-1, n, n, n, n)
            ref1, ref2 = reference[i]
            if separate:
                mixed = two[2]
                spin_errors.append(abs(ne / 2 - np.einsum("pqqp", mixed) - spins[i]))
                np.testing.assert_allclose(one.trace(axis1=1, axis2=2), [ne/2, ne/2], atol=1e-9, rtol=0)
                gamma = one.sum(axis=0)
                pair = two.sum(axis=0) + mixed.transpose(2, 3, 0, 1)
            else:
                gamma, pair = one[0], two[0]
                ref1 = ref1.sum(axis=0, keepdims=True)
                ref2 = ref2.sum(axis=0, keepdims=True) + ref2[2].transpose(2, 3, 0, 1)
            if one.shape != ref1.shape or two.shape != ref2.shape:
                raise ValueError(f"Incorrect RDM dimensions in {root}")
            differences.append(np.concatenate([(one - ref1).ravel(), (two - ref2).ravel()]))
            np.testing.assert_allclose([float((root / "ZeroRDM.out").read_text()), gamma.trace(),
                                        np.einsum("ppqq", pair)], [1, ne, ne*(ne-1)], atol=1e-9, rtol=0)
            np.testing.assert_allclose(np.einsum("pqrr->pq", pair), (ne-1)*gamma, atol=1e-9, rtol=0)
            e = data["ECORE"] + np.sum(data["H1"] * gamma) + .5 * np.sum(eri * pair)
            energy_errors.append(abs(e - energies[i]))

        # A degenerate cluster may have a different orthonormal basis in PySCF.
        groups = clusters([{"energy_ha": e} for e in energy[:k]])
        delta = [np.max(abs(np.sum(differences[a:b], axis=0))) for a, b in groups]
        if not (np.max(delta) < 1e-7 and np.max(energy_errors) < 1e-9 and
                (not separate or np.max(spin_errors) < 1e-9)):
            raise ValueError(f"{out}: RDM {delta}, energy {energy_errors}, spin {spin_errors}")
        times = re.findall(r"^RDM state \d+ seconds: project (\S+) compute (\S+) write (\S+)", log, re.M)
        project, compute, write = np.array(times, float).sum(axis=0)
        wall, rss = timing.read_text().split()
        spin_error = f"{max(spin_errors):.2e}" if separate else "       -"
        print(f"{directory.name:6} {method:8} {max(delta):.2e} {max(energy_errors):.2e} "
              f"{spin_error} {project:.6f} {compute:.6f} {write:.6f} {wall:>6} {rss:>8}", flush=True)

    # Exercise independent requests without S², with K=2 < W=3 < capacity=4.
    if directory.name == "h2o":
        del options["observables"]
        options["num_states"] = 2
        options["solver"]["xcdfci"]["num_working_states"] = 3
        for i, filename, expected in [(0, "OneRDM.out", reference[0][0]),
                                      (1, "TwoRDM.out", reference[1][1])]:
            out = tmp / filename
            options["rdm"] = dict(compute_1RDM=i == 0, compute_2RDM=i == 1,
                                  spin_seperate=True, dump_path=str(out))
            if i:
                options["rdm"]["states"] = [i]
            config.write_text(json.dumps(options))
            subprocess.run([binary, config], stdout=subprocess.DEVNULL, check=True)
            root = out / f"state_{i}"
            if set(out.iterdir()) != {root} or set(root.iterdir()) != {root / "ZeroRDM.out", root / filename}:
                raise ValueError(f"Unexpected RDM files in {out}")
            np.testing.assert_allclose(np.loadtxt(root / filename).reshape(expected.shape),
                                       expected, atol=1e-7, rtol=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="Directory containing cdfci and xcdfci")
    parser.add_argument("--openmp", action="store_true")
    task = parser.add_mutually_exclusive_group()
    task.add_argument("--rdm", action="store_true", help="Run the single-sector PySCF RDM check instead")
    task.add_argument("--be-full", type=Path, metavar="DIR", help="Generated all-virtual Be cases")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        if args.rdm:
            print("case   method   RDM_err  E_err_Ha S²_err   project  compute  write_s  wall_s  RSS_KiB")
            for name in CASES:
                check_rdms(args.bin / ("xcdfci_omp" if args.openmp else "xcdfci"), ROOT / name, tmp)
            return
        print("case       solver   K work max_err_Ha S²_trace   spin_s spin_%  wall_s  RSS_KiB")
        # Reference orbital 1 is in A1. Both lowest roots are in A2.
        path = tmp / "synthetic" / "FCIDUMP"
        path.parent.mkdir()
        path.write_text(""" &FCI NORB=4,NELEC=1,MS2=1,
 ORBSYM=0,1,1,2,
 ISYM=1,
 &END
 5.0 1 1 0 0
 1.0 2 2 0 0
 2.0 3 3 0 0
 6.0 4 4 0 0
 0.0 0 0 0 0
""")
        synthetic = {"symmetry": {"enabled": True, "point_group": "C2v", "orbsym_convention": "pyscf"},
                     "dimensions": {"A1": 1, "A2": 2, "B1": 1, "B2": 0},
                     "states": [{"energy_ha": e, "irrep": "A2", "s2": .75} for e in (1., 2.)]}
        runs = list(cases(args.be_full))
        if not args.be_full:
            runs.insert(0, ("synthetic", path.parent, synthetic, 2))
        for name, directory, ref, k in runs:
            for mode, width in (("cdfci", 1), ("xcdfci", k)):
                binary = args.bin / (mode + ("_omp" if args.openmp else ""))
                result = check(binary, mode, directory / "FCIDUMP", ref, width, tmp)
                if args.be_full and mode == "xcdfci":
                    comparison = be_comparison(ref, result["states"])
                    if not comparison["coverage"]:
                        raise ValueError(f"{name} ¹D: {comparison['status']}")


if __name__ == "__main__":
    main()
