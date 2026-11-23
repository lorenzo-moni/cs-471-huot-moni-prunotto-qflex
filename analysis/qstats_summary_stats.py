"""
Mean and standard deviation of the `summary` of several runs.

Input: the JSONs written by `qstats_analyze.py --json out.json`, one per run.

Rates (work per host time, the MIPS) use the harmonic mean, all the other values
(times, counts, costs, fractions) the arithmetic mean. The std is the sample std
(ddof=1) of the values.

Usage:
analysis/qstats_summary_stats.py run1.json run2.json ... [--csv out.csv]
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

HARMONIC = {"mips_per_host_core_total", "mips_per_host_core_steady"}
CONFIG_KEYS = ("quantum_size_ns", "host_threads", "host_cores_M")


def load_summary(path: str) -> dict:
    with open(path) as f:
        summary = json.load(f).get("summary")
    if not summary:
        sys.exit(f"Error: no 'summary' in {path}")
    return summary


def check_runs(paths: list[str], summaries: list[dict]) -> None:
    for key in CONFIG_KEYS:
        values = {s.get(key) for s in summaries}
        if len(values) > 1:
            print(f"Warning: {key} differs between runs: {sorted(values)}", file=sys.stderr)
    for path, s in zip(paths, summaries):
        if s.get("consistency_issues"):
            print(
                f"Warning: {path}: {len(s['consistency_issues'])} consistency issues",
                file=sys.stderr,
            )


def harmonic_mean(x: np.ndarray) -> float:
    return float(len(x) / (1 / x).sum()) if (x > 0).all() else float("nan")


def compute_stats(summaries: list[dict]) -> pd.DataFrame:
    rows = []
    for key, value in summaries[0].items():
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            continue
        x = np.array([s[key] for s in summaries], dtype=float)
        harmonic = key in HARMONIC
        mean = harmonic_mean(x) if harmonic else float(x.mean())
        std = float(x.std(ddof=1)) if len(x) > 1 else float("nan")
        rows.append(
            {
                "metric": key,
                "n": len(x),
                "mean": mean,
                "std": std,
                "cv": std / mean if mean else float("nan"),
                "mean_kind": "harmonic" if harmonic else "arith",
            }
        )
    return pd.DataFrame(rows).set_index("metric")


def handle_arguments() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("json", nargs="+", help="outputs of qstats_analyze.py --json")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    return ap.parse_args()


def main():
    args = handle_arguments()
    summaries = [load_summary(p) for p in args.json]
    check_runs(args.json, summaries)
    stats = compute_stats(summaries)

    pd.set_option("display.width", 250)
    print(stats.to_string(float_format=lambda x: f"{x:.6g}"))
    if args.csv:
        stats.to_csv(args.csv)
        print(f"Wrote {args.csv}")


if __name__ == "__main__":
    main()
