#!/usr/bin/env python
"""Benchmark this fork against an upstream FINCHES ref.

The script is intentionally self-contained and writes only to a temporary
directory unless --keep-temp is passed. It prints a JSON report to stdout.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_BASELINE_REF = "origin/main"
DEFAULT_OPTIMIZED_REF = "HEAD"
DEFAULT_SIZES = (96, 192, 384)
DEFAULT_WINDOW = 31


def run(command: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    return completed.stdout


def git_output(repo: Path, *args: str) -> str:
    return run(["git", *args], cwd=repo).strip()


def thread_limited_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONHASHSEED": "0",
            "MPLCONFIGDIR": tempfile.gettempdir(),
        }
    )
    return env


def clone_ref(source_repo: Path, ref: str, destination: Path) -> str:
    run(["git", "clone", str(source_repo), str(destination)])
    run(["git", "checkout", ref], cwd=destination)
    commit = git_output(destination, "rev-parse", "HEAD")

    version_file = destination / "finches" / "_version.py"
    if not version_file.exists():
        version_file.write_text('__version__ = "benchmark"\n', encoding="utf-8")

    run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=destination, env=thread_limited_env())
    return commit


def random_matrix(n: int, m: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=-0.10, scale=0.35, size=(n, m)).astype(np.float64)
    matrix[::17, ::19] = -0.15
    return matrix


def random_sequence(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(AMINO_ACIDS) for _ in range(length))


def clear_finches_modules() -> None:
    for name in list(sys.modules):
        if name == "finches" or name.startswith("finches."):
            del sys.modules[name]


def load_finches(repo: Path):
    if not hasattr(np, "trapz") and hasattr(np, "trapezoid"):
        np.trapz = np.trapezoid

    clear_finches_modules()
    sys.path.insert(0, str(repo))
    try:
        from finches import epsilon_calculation
        from finches.forcefields import mpipi
        from finches.utils import matrix_manipulation
    finally:
        try:
            sys.path.remove(str(repo))
        except ValueError:
            pass

    return matrix_manipulation, epsilon_calculation, mpipi


def summarize(times: list[float]) -> dict[str, float | int | list[float]]:
    return {
        "min_s": min(times),
        "median_s": statistics.median(times),
        "mean_s": statistics.mean(times),
        "repeats": len(times),
        "all_s": times,
    }


def time_call(fn, repeats: int):
    result = None
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, times


def worker_matrix(repo: Path, size: int, window: int, repeats: int, result_path: Path | None):
    matrix_manipulation, _, _ = load_finches(repo)
    matrix = random_matrix(size, size + 7, size)
    result, times = time_call(lambda: matrix_manipulation.matrix_scan(matrix, window, -0.15), repeats)
    values, seq1, seq2 = result

    if result_path is not None:
        np.savez(result_path, values=values, seq1=seq1, seq2=seq2)

    return {
        "size": [size, size + 7],
        "window": window,
        "shape": list(values.shape),
        "seq1_first_last": [int(seq1[0]), int(seq1[-1])],
        "seq2_first_last": [int(seq2[0]), int(seq2[-1])],
        "checksum": float(np.sum(values)),
        "timing": summarize(times),
    }


def worker_full(repo: Path, size: int, window: int, repeats: int, result_path: Path | None):
    _, epsilon_calculation, mpipi = load_finches(repo)
    model = mpipi.Mpipi_model(version="Mpipi_GGv1")
    imc = epsilon_calculation.InteractionMatrixConstructor(model)
    seq1 = random_sequence(size, size)
    seq2 = random_sequence(size + 9, 10_000 + size)

    result, times = time_call(
        lambda: imc.calculate_sliding_epsilon(seq1, seq2, window_size=window, use_cython=True),
        repeats,
    )
    values, seq1_indices, seq2_indices = result

    if result_path is not None:
        np.savez(result_path, values=values, seq1=seq1_indices, seq2=seq2_indices)

    return {
        "lengths": [size, size + 9],
        "window": window,
        "shape": list(values.shape),
        "seq1_first_last": [int(seq1_indices[0]), int(seq1_indices[-1])],
        "seq2_first_last": [int(seq2_indices[0]), int(seq2_indices[-1])],
        "checksum": float(np.sum(values)),
        "timing": summarize(times),
    }


def compare_npz(left_path: Path, right_path: Path) -> dict[str, bool | float]:
    left = np.load(left_path)
    right = np.load(right_path)
    return {
        "max_abs_diff": float(np.max(np.abs(left["values"] - right["values"]))),
        "allclose": bool(np.allclose(left["values"], right["values"])),
        "seq1_indices_equal": bool(np.array_equal(left["seq1"], right["seq1"])),
        "seq2_indices_equal": bool(np.array_equal(left["seq2"], right["seq2"])),
    }


def run_worker(args: argparse.Namespace) -> None:
    repo = Path(args.repo).resolve()
    result_path = Path(args.result_path).resolve() if args.result_path else None
    if args.mode == "matrix":
        result = worker_matrix(repo, args.size, args.window, args.repeats, result_path)
    else:
        result = worker_full(repo, args.size, args.window, args.repeats, result_path)
    print(json.dumps(result, sort_keys=True))


def call_worker(repo: Path, mode: str, size: int, window: int, repeats: int, result_path: Path) -> dict:
    output = run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--repo",
            str(repo),
            "--mode",
            mode,
            "--size",
            str(size),
            "--window",
            str(window),
            "--repeats",
            str(repeats),
            "--result-path",
            str(result_path),
        ],
        env=thread_limited_env(),
    )
    return json.loads(output)


def benchmark(args: argparse.Namespace) -> dict:
    source_repo = Path(args.repo).resolve()
    temp_root = Path(tempfile.mkdtemp(prefix="finches-benchmark-"))

    try:
        baseline_repo = temp_root / "baseline"
        optimized_repo = temp_root / "optimized"
        baseline_commit = clone_ref(source_repo, args.baseline_ref, baseline_repo)
        optimized_commit = clone_ref(source_repo, args.optimized_ref, optimized_repo)

        report = {
            "source_repo": str(source_repo),
            "baseline_ref": args.baseline_ref,
            "baseline_commit": baseline_commit,
            "optimized_ref": args.optimized_ref,
            "optimized_commit": optimized_commit,
            "window": args.window,
            "repeats": args.repeats,
            "python": sys.version,
            "numpy": np.__version__,
            "thread_env": {key: thread_limited_env()[key] for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "PYTHONHASHSEED",
            )},
            "results": [],
        }

        for mode in ("matrix", "full"):
            for size in args.sizes:
                baseline_result_path = temp_root / f"{mode}_{size}_baseline.npz"
                optimized_result_path = temp_root / f"{mode}_{size}_optimized.npz"
                baseline = call_worker(baseline_repo, mode, size, args.window, args.repeats, baseline_result_path)
                optimized = call_worker(optimized_repo, mode, size, args.window, args.repeats, optimized_result_path)
                equivalence = compare_npz(baseline_result_path, optimized_result_path)

                speedup = baseline["timing"]["median_s"] / optimized["timing"]["median_s"]
                report["results"].append(
                    {
                        "mode": mode,
                        "size": size,
                        "baseline": baseline,
                        "optimized": optimized,
                        "median_speedup": speedup,
                        "equivalence": equivalence,
                    }
                )

        if args.keep_temp:
            report["temp_root"] = str(temp_root)
        return report
    finally:
        if not args.keep_temp:
            shutil.rmtree(temp_root, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=Path(__file__).resolve().parents[2], help="Source FINCHES git repo.")
    parser.add_argument("--baseline-ref", default=DEFAULT_BASELINE_REF, help="Git ref for upstream/baseline.")
    parser.add_argument("--optimized-ref", default=DEFAULT_OPTIMIZED_REF, help="Git ref for optimized fork.")
    parser.add_argument("--sizes", nargs="+", type=int, default=list(DEFAULT_SIZES), help="Base sizes to benchmark.")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW, help="Sliding window size.")
    parser.add_argument("--repeats", type=int, default=5, help="Timing repeats per case.")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary clones and result arrays.")

    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("matrix", "full"), help=argparse.SUPPRESS)
    parser.add_argument("--size", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--result-path", help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        run_worker(args)
        return

    report = benchmark(args)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
