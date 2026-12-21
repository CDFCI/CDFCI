"""Small end-to-end regression checks for the optional MPI solver."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


ENERGY_RE = re.compile(r"Final FCI Energy:\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)")


def run(command, env, timeout):
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, env=env, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"process timed out after {timeout}s: {command}") from exc
    return completed


def energy_from(completed):
    if completed.returncode != 0:
        raise AssertionError(
            f"process exited with {completed.returncode}:\n{completed.stdout}\n{completed.stderr}"
        )
    matches = ENERGY_RE.findall(completed.stdout)
    if len(matches) != 1:
        raise AssertionError(f"expected one final energy, found {len(matches)}:\n{completed.stdout}")
    energy = float(matches[0])
    if not math.isfinite(energy):
        raise AssertionError(f"non-finite final energy: {energy}")
    return energy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpi-executable", required=True)
    parser.add_argument("--mpi-launcher", required=True)
    parser.add_argument("--numproc-flag", default="-n")
    parser.add_argument("--launcher-arg", action="append", default=[])
    parser.add_argument("--serial-executable")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--coordinates", type=int, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--z-threshold", type=float, default=0.0)
    parser.add_argument("--compare-zero-threshold", action="store_true")
    parser.add_argument("--zero-threshold-tolerance", type=float, default=1e-3)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--report-interval", type=int)
    parser.add_argument("--expected-energy", type=float)
    parser.add_argument("--tolerance", type=float, default=1e-7)
    parser.add_argument("--compare-serial", action="store_true")
    parser.add_argument("--expect-error")
    parser.add_argument("--energy-correction", action="store_true")
    parser.add_argument("--pt2-only", action="store_true")
    parser.add_argument("--min-nodes", type=int, default=1)
    args = parser.parse_args()
    if not math.isfinite(args.z_threshold) or args.z_threshold < 0:
        parser.error("--z-threshold must be finite and nonnegative")
    if not math.isfinite(args.zero_threshold_tolerance) or args.zero_threshold_tolerance <= 0:
        parser.error("--zero-threshold-tolerance must be finite and positive")
    if args.compare_zero_threshold and args.z_threshold <= 0:
        parser.error("--compare-zero-threshold requires --z-threshold > 0")

    config = json.loads(args.input.read_text())
    fcidump = (Path(__file__).resolve().parent / config["hamiltonian"]["molecule"]["fcidump_path"]).resolve()
    if not fcidump.is_file():
        parser.error(f"FCIDUMP is missing: {fcidump}")
    config["hamiltonian"]["molecule"]["fcidump_path"] = str(fcidump)
    config["solver"] = {
        "type": "mpi_cdfci",
        "mpi_cdfci": {
            "num_iterations": args.iterations,
            "report_interval": args.iterations,
            "num_coordinates": args.coordinates,
            "z_threshold": args.z_threshold,
            "verbose": 1,
        },
    }
    if args.z_threshold > 0:
        config["solver"]["mpi_cdfci"]["stopping_dx_threshold"] = 0.0
    if args.report_interval is not None:
        config["solver"]["mpi_cdfci"]["report_interval"] = args.report_interval
        config["solver"]["mpi_cdfci"]["stopping_dx_threshold"] = 0.0
    config["verbose"] = 2 if args.min_nodes > 1 else 0
    if args.energy_correction:
        config["solver"]["mpi_cdfci"]["energy_correction"] = {"external": True, "internal": not args.pt2_only}
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads)

    with tempfile.TemporaryDirectory(
        prefix="cdfci-mpi-test-", dir=args.temp_root
    ) as temp_dir:
        input_path = Path(temp_dir) / "input.json"
        input_path.write_text(json.dumps(config))
        command = [
            args.mpi_launcher,
            args.numproc_flag,
            str(args.ranks),
            *args.launcher_arg,
            args.mpi_executable,
            str(input_path),
        ]
        mpi_result = run(command, env, timeout=90)
        if args.expect_error:
            output = mpi_result.stdout + mpi_result.stderr
            if mpi_result.returncode == 0 or args.expect_error not in output:
                raise AssertionError(
                    f"expected nonzero exit and {args.expect_error!r}:\n{output}"
                )
            print(f"MPI rejected invalid configuration: {args.expect_error}")
            return

        mpi_energy = energy_from(mpi_result)
        if args.report_interval is not None:
            reports = [int(match.group(1)) for line in mpi_result.stdout.splitlines()
                       if (match := re.match(r"^\s*(\d+)\s+[-+]?\d+\.\d+\s", line))]
            expected = list(range(args.report_interval, args.iterations, args.report_interval))
            expected.append(args.iterations)
            assert reports == expected, (reports, expected, mpi_result.stdout)
            # Reporting must not change the final iterate, including its tail.
            one_report = json.loads(json.dumps(config))
            one_report["solver"]["mpi_cdfci"]["report_interval"] = args.iterations
            input_path.write_text(json.dumps(one_report))
            one_report_result = run(command, env, timeout=90)
            assert abs(mpi_energy - energy_from(one_report_result)) < 1e-10
            input_path.write_text(json.dumps(config))
        if f"MPI ranks: {args.ranks}" not in mpi_result.stdout:
            raise AssertionError(
                f"MPI_COMM_WORLD did not report {args.ranks} ranks:\n{mpi_result.stdout}"
            )
        if args.min_nodes > 1:
            hosts = re.findall(
                r"MPI rank\s+\d+:\s+\d+ OpenMP thread\(s\), host\s+(\S+)",
                mpi_result.stdout,
            )
            if len(hosts) != args.ranks or len(set(hosts)) < args.min_nodes:
                raise AssertionError(
                    f"expected {args.ranks} ranks on at least {args.min_nodes} nodes, "
                    f"got hosts {hosts}:\n{mpi_result.stdout}"
                )
            print(f"MPI rank hosts: {', '.join(hosts)}")
        if args.threads > 1:
            thread_match = re.search(
                r"OpenMP threads on this rank:\s*(\d+)", mpi_result.stdout
            )
            if not thread_match:
                raise AssertionError(f"missing OpenMP thread count:\n{mpi_result.stdout}")
            actual_threads = int(thread_match.group(1))
            if actual_threads < args.threads:
                print(
                    f"MPI runtime limited the root rank to {actual_threads} OpenMP "
                    f"threads; {args.threads} required for this case"
                )
                raise SystemExit(77)
            print(f"OpenMP threads on root rank: {actual_threads}")
        if args.compare_zero_threshold:
            reference = json.loads(json.dumps(config))
            reference["solver"]["mpi_cdfci"]["z_threshold"] = 0.0
            input_path.write_text(json.dumps(reference))
            reference_energy = energy_from(run(command, env, timeout=90))
            input_path.write_text(json.dumps(config))
            difference = abs(mpi_energy - reference_energy)
            if difference > args.zero_threshold_tolerance:
                raise AssertionError(
                    f"threshold energy difference {difference} exceeds "
                    f"{args.zero_threshold_tolerance}: "
                    f"{mpi_energy} versus {reference_energy}"
                )
            print(f"Threshold energy difference: {difference:.12g}")
        if args.energy_correction:
            def correction_from(result):
                energy_from(result)
                rows = [line.split() for line in result.stdout.splitlines()
                        if line.split() and line.split()[0].isdigit()]
                assert rows, result.stdout
                values = list(map(float, rows[-1][2:5]))
                assert len(values) == 3 and all(math.isfinite(v) for v in values), result.stdout
                return values
            correction = correction_from(mpi_result)
            if args.report_interval is not None:
                reference_correction = correction_from(one_report_result)
                assert all(abs(a-b) < 1e-9 for a,b in zip(correction, reference_correction))
            raw = json.loads(json.dumps(config))
            raw["solver"]["mpi_cdfci"]["energy_correction"]["external"] = False
            input_path.write_text(json.dumps(raw))
            baseline = energy_from(run(command, env, timeout=90))
            assert abs(mpi_energy - baseline) < 1e-10, (mpi_energy, baseline)
            other = json.loads(json.dumps(config))
            other["solver"]["mpi_cdfci"]["energy_correction"]["internal"] = args.pt2_only
            input_path.write_text(json.dumps(other))
            alternate_result = run(command, env, timeout=90)
            alternate_energy = energy_from(alternate_result)
            alternate = correction_from(alternate_result)
            assert abs(mpi_energy - alternate_energy) < 1e-10
            assert abs(alternate[2] - (alternate_energy + alternate[0] + alternate[1])) < 3e-9
            assert abs(correction[0] - alternate[0]) < 1e-10, (correction, alternate)
            assert (correction if args.pt2_only else alternate)[1] == 0
            assert abs(correction[2] - (mpi_energy + correction[0] + correction[1])) < 3e-9
            print(f"MPI correction PT2={correction[0]:.12g}, Olsen={correction[1]:.12g}")
        if args.compare_serial:
            if not args.serial_executable:
                parser.error("--compare-serial requires --serial-executable")
            config["solver"] = {
                "type": "cdfci",
                "cdfci": {
                    "num_iterations": args.iterations,
                    "report_interval": args.iterations,
                    "num_coordinates": args.coordinates,
                    "z_threshold": args.z_threshold,
                    "energy_correction": {"external": args.energy_correction, "internal": not args.pt2_only},
                    "verbose": 1,
                },
            }
            if args.z_threshold > 0:
                config["solver"]["cdfci"]["stopping_dx_threshold"] = 0.0
            input_path.write_text(json.dumps(config))
            serial_result = run([args.serial_executable, str(input_path)], env, timeout=90)
            serial_energy = energy_from(serial_result)
            if args.energy_correction:
                serial_correction = correction_from(serial_result)
                assert all(abs(a-b) < 1e-9 for a,b in zip(correction, serial_correction))
            if abs(mpi_energy - serial_energy) > args.tolerance:
                raise AssertionError(
                    f"single-rank MPI {mpi_energy} differs from serial {serial_energy} "
                    f"by more than {args.tolerance}"
                )
            print(f"MPI energy {mpi_energy:.12f}; serial energy {serial_energy:.12f}")
        if args.expected_energy is not None:
            if abs(mpi_energy - args.expected_energy) > args.tolerance:
                raise AssertionError(
                    f"MPI energy {mpi_energy} differs from expected {args.expected_energy} "
                    f"by more than {args.tolerance}"
                )
            print(f"MPI energy {mpi_energy:.12f}; expected {args.expected_energy:.12f}")
        if not args.compare_serial and args.expected_energy is None:
            print(f"MPI energy {mpi_energy:.12f}")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
