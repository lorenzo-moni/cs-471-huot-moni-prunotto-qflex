"""
Check the WormCache coherence-miss counters on the false-sharing micro-benchmark

Input: one or more statistics.final.csv (header ts,core_id,<Event>,<Event>:u,<Event>:k,...;
one row per core; <Event> = <Event>:u + <Event>:k). Columns are read by name.

Check 1 (consistency), per core and for each of "", ":u", ":k":
  PrivateICacheCoherenceMiss + PrivateDCacheCoherenceMiss == PrivateCacheCoherenceMiss
  PrivateCacheCoherenceMiss <= PrivateCacheMiss
  With --expect-zero (plugin built with TRACK_COHERENCE_MISSES = false), the 9 new
  columns must all be 0, and check 2 is skipped.

Check 2 (meaning), per core:
  coherence MPKI     = 1000 * PrivateCacheCoherenceMiss / Instruction
  non-coherence MPKI = 1000 * (PrivateCacheMiss - PrivateCacheCoherenceMiss) / Instruction
  PASS if the mean coherence MPKI of the --shared cores is at least 10x that of the --padded cores.

Overhead (with --wall-on and --wall-off, host wall times in seconds):
  mean +- std of each, and (T_on - T_off) / T_off.

Exit code 1 if any check fails.

Usage:
analysis/coherence_check.py <run>/statistics.final.csv [...] [--shared 0,1] [--padded 2,3]
                            [--expect-zero] [--wall-on t1 t2 t3 --wall-off t1 t2 t3]
"""

import argparse
import statistics
import sys

import pandas as pd

TOTAL = "PrivateCacheCoherenceMiss"
ICACHE = "PrivateICacheCoherenceMiss"
DCACHE = "PrivateDCacheCoherenceMiss"
MISS = "PrivateCacheMiss"
INSTRUCTION = "Instruction"
SUFFIXES = ("", ":u", ":k")
MIN_RATIO = 10.0


def parse_cores(text: str) -> list[int]:
    return [int(c) for c in text.split(",") if c.strip()]


def read_stats(path: str) -> pd.DataFrame:
    """One row per core, indexed by core_id."""
    df = pd.read_csv(path)
    needed = [name + s for name in (TOTAL, ICACHE, DCACHE, MISS, INSTRUCTION) for s in SUFFIXES]
    missing = [c for c in needed if c not in df.columns]
    
    if missing:
        sys.exit(f"{path}: missing columns {missing} (plugin built without the coherence counters?)")

    return df.set_index("core_id")


def check_consistency(df: pd.DataFrame, expect_zero: bool) -> bool:
    """Check 1. Prints one PASS/FAIL line per core."""
    ok = True
    print("Check 1: I + D == total, total <= PrivateCacheMiss" + (", new columns all 0" if expect_zero else ""))

    for core, row in df.iterrows():
        errors = []

        for s in SUFFIXES:
            total, i, d, miss = row[TOTAL + s], row[ICACHE + s], row[DCACHE + s], row[MISS + s]
            if i + d != total:
                errors.append(f"{ICACHE}{s} + {DCACHE}{s} = {i + d} != {total}")
            if total > miss:
                errors.append(f"{TOTAL}{s} = {total} > {MISS}{s} = {miss}")
            if expect_zero and (total or i or d):
                errors.append(f"non-zero coherence counters{s}: {total}, {i}, {d}")
        print(f"  core {core}: {'PASS' if not errors else 'FAIL'}")
        
        for e in errors:
            print(f"    {e}")

        ok = ok and not errors
    return ok


def mpki(df: pd.DataFrame) -> pd.DataFrame:
    """Coherence and non-coherence MPKI per core (NaN if a core retired no instruction)."""
    kilo_instr = df[INSTRUCTION].where(df[INSTRUCTION] > 0) / 1000

    return pd.DataFrame({
        "instructions": df[INSTRUCTION],
        "misses": df[MISS],
        "coherence_misses": df[TOTAL],
        "coherence_mpki": df[TOTAL] / kilo_instr,
        "non_coherence_mpki": (df[MISS] - df[TOTAL]) / kilo_instr,
    })


def check_meaning(df: pd.DataFrame, shared: list[int], padded: list[int]) -> bool:
    """Check 2. Prints the MPKI per core and per group, and the shared / padded ratio."""
    table = mpki(df)
    group = {c: "shared" for c in shared} | {c: "padded" for c in padded}
    table.insert(0, "group", [group.get(c, "-") for c in table.index])
    print("Check 2: coherence MPKI, shared vs padded")
    print(table.to_string(float_format=lambda x: f"{x:.3f}"))

    means = {}
    for name, cores in (("shared", shared), ("padded", padded)):
        present = [c for c in cores if c in table.index]
        if not present:
            print(f"  FAIL: no {name} core {cores} in the file")
            return False
        means[name] = table.loc[present, ["coherence_mpki", "non_coherence_mpki"]].mean()
        print(f"  {name} {present}: coherence MPKI {means[name]['coherence_mpki']:.3f}, "
              f"non-coherence MPKI {means[name]['non_coherence_mpki']:.3f}")

    s, p = means["shared"]["coherence_mpki"], means["padded"]["coherence_mpki"]

    if p > 0:
        ratio = s / p
    else:
        ratio = float("inf") if s > 0 else float("nan")
    ok = ratio >= MIN_RATIO

    print(f"  shared / padded = {ratio:.1f}: {'PASS' if ok else 'FAIL'} (need >= {MIN_RATIO:g})")
    return ok


def mean_std(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def print_overhead(wall_on: list[float], wall_off: list[float]) -> None:
    on_mean, on_std = mean_std(wall_on)
    off_mean, off_std = mean_std(wall_off)

    print("Overhead (host wall time)")
    print(f"  on : {on_mean:.1f} +- {on_std:.1f} s  (n={len(wall_on)})")
    print(f"  off: {off_mean:.1f} +- {off_std:.1f} s  (n={len(wall_off)})")
    print(f"  (on - off) / off = {100 * (on_mean - off_mean) / off_mean:+.2f} %")


def handle_arguments() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    ap.add_argument("csv", nargs="+", help="statistics.final.csv files")
    ap.add_argument("--shared", type=parse_cores, default=[0, 1],
                    help="vCPUs running the false-sharing variant (default 0,1)")
    ap.add_argument("--padded", type=parse_cores, default=[2, 3],
                    help="vCPUs running the padded variant (default 2,3)")
    ap.add_argument("--expect-zero", action="store_true",
                    help="plugin built with TRACK_COHERENCE_MISSES = false: new columns must be 0")
    ap.add_argument("--wall-on", type=float, nargs="+", default=[],
                    help="host wall times (s) of the runs with tracking on")
    ap.add_argument("--wall-off", type=float, nargs="+", default=[],
                    help="host wall times (s) of the runs with tracking off")
    args = ap.parse_args()

    if bool(args.wall_on) != bool(args.wall_off):
        ap.error("--wall-on and --wall-off go together")

    return args


def main() -> int:
    args = handle_arguments()
    ok = True

    for path in args.csv:
        print(f"== {path}")
        df = read_stats(path)
        ok = check_consistency(df, args.expect_zero) and ok
        if not args.expect_zero:
            ok = check_meaning(df, args.shared, args.padded) and ok
        print()

    if args.wall_on:
        print_overhead(args.wall_on, args.wall_off)

    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
