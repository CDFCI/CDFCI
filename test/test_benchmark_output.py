"""Integration checks for benchmark precision, stopping, and interrupted runs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time


parser = argparse.ArgumentParser()
parser.add_argument("app", type=Path)
parser.add_argument("fcidump", type=Path)
parser.add_argument("--smoke", action="store_true")
options = parser.parse_args()
app, fcidump = str(options.app.resolve()), str(options.fcidump.resolve())
environment = dict(os.environ, CDFCI_BENCHMARK_VERBOSE="0")


def command(output, mode="olsen-only", reference="0", steps="11", threshold=None):
    args = [app, fcidump, steps, "5", reference, str(output), mode,
            "0", "65536", "4", "1", "20", "0"]
    if threshold is not None:
        args.append(str(threshold))
    return args


def events(output):
    return [json.loads(line) for line in Path(str(output) + ".jsonl").read_text().splitlines()]


def check_errors(row, reference):
    energies = {
        "raw": row["variational_energy"],
        "external_only": row["variational_energy"] + row["external_correction"],
        "corrected": row["corrected_energy"],
    }
    for name, energy in energies.items():
        assert row[name + "_signed_error"] == energy - reference, row
        assert row[name + "_error"] == abs(row[name + "_signed_error"]), row


def check_statistics(data, journal, cached):
    assert data["schema_version"] == journal[0]["schema_version"] == 2
    for event in journal:
        if event["record_type"] not in ("report", "run_end"):
            continue
        row = event["summary"] if event["record_type"] == "run_end" else event
        assert 0 < row["nonzero_coefficients"] <= row["stored_entries"]
        assert 0 <= row["nonzero_hc_entries"] <= row["stored_entries"]
        assert "stored_determinants" not in row
        assert "stored_wavefunction_entries" not in row
        assert 0 <= row["compute_seconds"] <= row["wall_seconds"]
        if event["record_type"] == "run_end":
            assert math.isclose(row["wall_seconds"],
                                row["compute_seconds"] + row["reporting_seconds"],
                                rel_tol=1e-12, abs_tol=1e-12)
            size = 24 if event["phase"] in ("ip", "ip+olsen") else 16
            assert row["coefficient_bytes_per_entry"] == size
            reports = [r for r in journal if r["record_type"] == "report"
                       and r["run_id"] == event["run_id"]]
            for field in ("nonzero_coefficients", "nonzero_hc_entries", "stored_entries"):
                assert row[field] == reports[-1][field], (field, row, reports[-1])
    assert data["trajectory_run"]["coefficient_bytes_per_entry"] == (24 if cached else 16)
    for row in data["trajectory"]:
        assert 0 <= row["compute_seconds"] <= row["wall_seconds"]
        assert row["nonzero_coefficients"] <= row["stored_entries"]
        assert row["nonzero_hc_entries"] <= row["stored_entries"]


with tempfile.TemporaryDirectory(prefix="cdfci-benchmark-test-") as directory:
    root = Path(directory)
    if options.smoke:
        output = root / "openmp-smoke.json"
        subprocess.run(command(output), env=environment, stdout=subprocess.DEVNULL,
                       check=True, timeout=15)
        data = json.loads(output.read_text())
        check_statistics(data, events(output), cached=True)
        reports = [row for row in events(output) if row["record_type"] == "report"]
        assert [row["iteration"] for row in reports] == [5, 10, 11]
        assert len(data["trajectory"]) == len(reports)
        for saved, streamed in zip(data["trajectory"], reports):
            check_errors(saved, 0.0)
            check_errors(streamed, 0.0)
            for field in ("variational_energy", "external_correction", "internal_correction", "corrected_energy"):
                assert math.isfinite(saved[field]) and saved[field] == streamed[field]
        print("OpenMP benchmark output smoke check passed")
        raise SystemExit(0)
    for mode in ("raw-only", "ip-only", "olsen-only"):
        output = root / (mode + "-no-reference.json")
        subprocess.run(command(output, mode, "none"), env=environment,
                       stdout=subprocess.DEVNULL, check=True, timeout=15)
        data = json.loads(output.read_text())
        check_statistics(data, events(output), cached=mode != "raw-only")
        assert data["reference_energy"] is None
        for row in data["trajectory"] + events(output):
            assert not any("error" in key for key in row), row
        assert len(data["trajectory"]) == 3
    for reference in ('0', '-100'):
        output = root / ('raw-only-' + reference + '.json')
        subprocess.run(command(output, 'raw-only', reference), env=environment,
                       stdout=subprocess.DEVNULL, check=True, timeout=15)
        data = json.loads(output.read_text())
        check_statistics(data, events(output), cached=False)
        assert not data['options']['energy_correction']['external']
        assert data['trajectory_run']['correction_evaluations'] == 0
        assert [r['iteration'] for r in data['trajectory']] == [5, 10, 11]
        streamed = [r for r in events(output) if r['record_type'] == 'report']
        for a, b in zip(data['trajectory'], streamed):
            assert a['variational_energy'] == b['variational_energy']
            assert a['wall_seconds'] == b['wall_seconds']
            assert a['nonzero_coefficients'] == b['nonzero_coefficients']
            assert a['raw_signed_error'] == a['variational_energy'] - float(reference)
    for mode in ("olsen-only", "ip-only", "trajectory-only", "timed"):
        for reference in ("0", "-100"):
            output = root / (mode + reference + ".json")
            subprocess.run(command(output, mode, reference), env=environment,
                           stdout=subprocess.DEVNULL, check=True, timeout=15)
            data = json.loads(output.read_text())
            check_statistics(data, events(output), cached=True)
            assert data["options"]["stopping_dx_threshold"] == 0
            assert [row["iteration"] for row in data["trajectory"]] == [5, 10, 11]
            for row in data["trajectory"]:
                check_errors(row, float(reference))
                for name in ("raw", "external_only", "corrected"):
                    assert (row[name + "_signed_error"] < 0) == (reference == "0")
            journal = events(output)
            run_ids = [event["run_id"] for event in journal if event["record_type"] == "run_start"]
            assert len(run_ids) == len(set(run_ids))
            reports = [event for event in journal if event["record_type"] == "report"
                       and event["phase"] == ("ip" if mode == "ip-only" else "ip+olsen")]
            assert [row["iteration"] for row in reports] == [5, 10, 11]
            for saved, streamed in zip(data["trajectory"], reports):
                check_errors(streamed, float(reference))
                for field in ("variational_energy", "external_correction", "internal_correction",
                              "corrected_energy"):
                    assert saved[field] == streamed[field], field
                time_key = "wall_seconds" if mode in ("ip-only", "olsen-only") else "corrected_wall_seconds"
                assert saved[time_key] == streamed["wall_seconds"]
                for field in ("compute_seconds", "nonzero_coefficients", "nonzero_hc_entries", "stored_entries"):
                    assert saved[field] == streamed[field]
                if mode in ("trajectory-only", "timed"):
                    assert abs(saved["baseline_variational_energy"] - saved["variational_energy"]) < 1e-11
                    assert saved["corrected_compute_seconds"] == streamed["compute_seconds"]
                    assert math.isclose(saved["interval_correction_fraction"],
                                        saved["correction_seconds"] / saved["interval_compute_seconds"])
                    assert "interval_correction_overhead" not in saved
            if mode == "ip-only":
                assert all(row["internal_correction"] == 0 for row in reports)
                assert all(row["internal_residual_norm"] is None for row in reports)

    # Exercise alternating repeat order and retain the corrected trajectory options.
    repeated = root / "repeated.json"
    args = command(repeated, "timed")
    args[10] = "2"
    subprocess.run(args, env=environment, stdout=subprocess.DEVNULL, check=True, timeout=15)
    data = json.loads(repeated.read_text())
    check_statistics(data, events(repeated), cached=True)
    assert len(data["timings"]) == 2
    assert data["options"]["energy_correction"]["external"]
    assert all(pair["baseline"]["coefficient_bytes_per_entry"] == 16 and
               pair["enabled"]["coefficient_bytes_per_entry"] == 24 for pair in data["timings"])

    # A slow journal consumer forces flushes to block, which must be excluded
    # from compute_seconds while reports remain available during the solve.
    slow = root / "slow-journal.json"
    fifo = Path(str(slow) + ".jsonl")
    os.mkfifo(fifo)

    def consume_slowly():
        journal = []
        with fifo.open() as stream:
            for line in stream:
                journal.append(json.loads(line))
                time.sleep(0.01)
        return journal

    with ThreadPoolExecutor(max_workers=1) as executor:
        reader = executor.submit(consume_slowly)
        subprocess.run(command(slow, steps="1001"), env=environment,
                       stdout=subprocess.DEVNULL, check=True, timeout=15)
        journal = reader.result(timeout=15)
    data = json.loads(slow.read_text())
    check_statistics(data, journal, cached=True)
    summary = data["trajectory_run"]
    assert summary["reporting_seconds"] > 0.02
    assert data["trajectory"][-1]["wall_seconds"] - data["trajectory"][-1]["compute_seconds"] > 0.02

    early = root / "early.json"
    subprocess.run(command(early, threshold=100), env=environment,
                   stdout=subprocess.DEVNULL, check=True, timeout=15)
    assert [row["iteration"] for row in json.loads(early.read_text())["trajectory"]] == [1]
    assert [row["iteration"] for row in events(early) if row["record_type"] == "report"] == [1]

    fixed = root / "fixed-length.json"
    subprocess.run(command(fixed, steps="1001"), env=environment,
                   stdout=subprocess.DEVNULL, check=True, timeout=15)
    assert json.loads(fixed.read_text())["trajectory"][-1]["iteration"] == 1001

    for threshold in ("-1", "nan", "inf"):
        result = subprocess.run(command(root / "invalid.json", threshold=threshold),
                                env=environment, capture_output=True, text=True, timeout=15)
        assert result.returncode != 0
        assert "finite and nonnegative" in result.stderr

    result = subprocess.run(command(root / "missing-directory" / "output.json"),
                            env=environment, capture_output=True, text=True, timeout=15)
    assert result.returncode != 0
    assert "Cannot write benchmark journal" in result.stderr

    automatic = root / "auto.json"
    subprocess.run(command(automatic, "trajectory-only", "auto"), env=environment,
                   stdout=subprocess.DEVNULL, check=True, timeout=15)
    journal = events(automatic)
    assert journal[0]["reference_energy"] is None
    computed_reference = next(row["reference_energy"] for row in journal
                              if row["record_type"] == "reference")
    assert math.isfinite(computed_reference)
    assert all("raw_signed_error" not in row for row in journal
               if row.get("phase") == "reference" and row["record_type"] == "report")
    for row in journal:
        if row["record_type"] == "report" and row.get("phase") == "ip+olsen":
            check_errors(row, computed_reference)

    auto_early = root / "auto-early.json"
    subprocess.run(command(auto_early, "trajectory-only", "auto", threshold=100),
                   env=environment, stdout=subprocess.DEVNULL, check=True, timeout=15)
    reference_run = json.loads(auto_early.read_text())["reference_run"]
    assert reference_run["iterations"] == 1
    assert reference_run["requested_iterations"] == 20

    # Read full-precision points while the solve is still running, then kill it.
    # The final JSON must not exist, but flushed report lines remain recoverable.
    interrupted = root / "interrupted.json"
    process = subprocess.Popen(command(interrupted, steps="1000000000"), env=environment,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            path = Path(str(interrupted) + ".jsonl")
            if path.exists():
                lines = path.read_text().splitlines()
                # Ignore only an in-flight last line, never an earlier record.
                complete = [json.loads(line) for line in lines[:-1]]
                if any(row["record_type"] == "report" for row in complete):
                    assert process.poll() is None
                    break
            assert process.poll() is None
            time.sleep(0.01)
        else:
            raise AssertionError("No report was persisted during the running solve")
    finally:
        process.kill()
        process.communicate(timeout=5)
    assert not interrupted.exists()
    reports = [row for row in complete if row["record_type"] == "report"]
    for row in reports:
        check_errors(row, 0)

print("Benchmark output checks passed")
