r"""Probe repeated checkpoint-style replacements without running the RAG pipeline.

Examples (PowerShell, from the repository root)::

    .\.venv\Scripts\python.exe -u scripts\probe_checkpoint_replacements.py
    .\.venv\Scripts\python.exe -u scripts\probe_checkpoint_replacements.py `
      --directory evals\reports --queries 400 --intervals 10 20 `
      --repeats 3 --payload-bytes 1048576

The probe creates isolated temporary files under the selected directory and
deletes them when finished. It does not read or modify evaluation checkpoints,
load models, or connect to Qdrant. The default compares the number of
replace-in-place operations produced by two checkpoint intervals while keeping
the simulated query count and payload size fixed.
"""
from __future__ import annotations

import argparse
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RunResult:
    interval: int
    repetition: int
    attempts: int
    failures: int
    elapsed_seconds: float


def run_schedule(
    directory: Path,
    *,
    query_count: int,
    interval: int,
    repetition: int,
    payload: bytes,
    pause_between_replacements: float,
) -> RunResult:
    attempts = 0
    failures = 0
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=".checkpoint-replace-probe-", dir=directory) as temp_name:
        scratch = Path(temp_name)
        target = scratch / "checkpoint.json"
        temporary = scratch / "checkpoint.json.tmp"
        query_numbers = list(range(interval, query_count + 1, interval))
        if not query_numbers or query_numbers[-1] != query_count:
            query_numbers.append(query_count)

        for query_number in query_numbers:
            attempts += 1
            write_started = time.perf_counter()
            try:
                temporary.write_bytes(payload)
                os.replace(temporary, target)
                outcome = "ok"
            except OSError as exc:
                failures += 1
                code = getattr(exc, "winerror", None) or getattr(exc, "errno", None)
                outcome = f"FAILED {type(exc).__name__} code={code}: {exc}"

            duration = time.perf_counter() - write_started
            print(
                f"interval={interval} run={repetition} replace={attempts} "
                f"simulated_query={query_number}/{query_count} "
                f"duration={duration:.4f}s {outcome}",
                flush=True,
            )
            if pause_between_replacements and attempts < len(query_numbers):
                time.sleep(pause_between_replacements)

    return RunResult(
        interval=interval,
        repetition=repetition,
        attempts=attempts,
        failures=failures,
        elapsed_seconds=time.perf_counter() - started,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path("evals/reports"),
        help="Filesystem location for temporary probe files (default: evals/reports)",
    )
    parser.add_argument("--queries", type=int, default=400, help="Simulated query count per run")
    parser.add_argument(
        "--intervals",
        type=int,
        nargs="+",
        default=[10, 20],
        help="Checkpoint intervals to compare (default: 10 20)",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Runs per interval")
    parser.add_argument(
        "--payload-bytes",
        type=int,
        default=262144,
        help="Fixed payload size per checkpoint replacement (default: 256 KiB)",
    )
    parser.add_argument(
        "--pause-between-replacements-seconds",
        type=float,
        default=0.0,
        help="Optional pause between saves to approximate real checkpoint timing",
    )
    args = parser.parse_args()

    if args.queries < 1 or args.repeats < 1 or args.payload_bytes < 1:
        parser.error("--queries, --repeats, and --payload-bytes must be positive")
    if any(interval < 1 for interval in args.intervals):
        parser.error("Every checkpoint interval must be positive")
    if args.pause_between_replacements_seconds < 0:
        parser.error("--pause-between-replacements-seconds cannot be negative")

    directory = args.directory.resolve()
    if not directory.is_dir():
        parser.error(f"Probe directory does not exist: {directory}")

    print(f"Probe directory: {directory}", flush=True)
    print(
        f"Simulated queries={args.queries}; payload={args.payload_bytes} bytes; "
        f"repetitions={args.repeats}; intervals={args.intervals}",
        flush=True,
    )
    print("Only temporary probe files will be created; no RAG data is read or changed.", flush=True)

    results: list[RunResult] = []
    payload = b"x" * args.payload_bytes
    for repetition in range(1, args.repeats + 1):
        schedule_order = args.intervals if repetition % 2 else list(reversed(args.intervals))
        for interval in schedule_order:
            results.append(
                run_schedule(
                    directory,
                    query_count=args.queries,
                    interval=interval,
                    repetition=repetition,
                    payload=payload,
                    pause_between_replacements=args.pause_between_replacements_seconds,
                )
            )

    print("\nSummary", flush=True)
    for interval in args.intervals:
        selected = [result for result in results if result.interval == interval]
        total_attempts = sum(result.attempts for result in selected)
        total_failures = sum(result.failures for result in selected)
        print(
            f"interval={interval}: attempts={total_attempts}, failures={total_failures}, "
            f"runs={len(selected)}, elapsed={sum(r.elapsed_seconds for r in selected):.2f}s",
            flush=True,
        )
    print(
        "Interpretation: compare failure rates and the replacement number where failures occur. "
        "A clean probe does not rule out a timing-dependent OneDrive or antivirus lock.",
        flush=True,
    )


if __name__ == "__main__":
    main()
