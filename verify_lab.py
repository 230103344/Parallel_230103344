#!/usr/bin/env python3
"""Hash verifier, runtime auditor and ASCII Karp-Flatt table.

Usage:  python3 verify_lab.py | tee RESULTS.txt
"""
import json
import os
import sys

SMOKE = os.environ.get("KF_SMOKE") == "1"
LOG_DIR = "logs_smoke" if SMOKE else "logs"
MIN_TOTAL_S = 0.0 if SMOKE else 480.0

TASKS = [("task1.jsonl", 21), ("task2.jsonl", 12), ("task3.jsonl", 12), ("task4.jsonl", 10)]
REQUIRED = ["task", "record_type", "mode", "p", "parent_pid", "worker_pids", "wall_start_unix_ns",
            "wall_end_unix_ns", "perf_counter_ns_start", "perf_counter_ns_end", "process_time_ns",
            "wall_s", "T1_s", "Tp_s", "S", "E", "karp_flatt_e", "digest", "baseline_digest",
            "rusage_self", "rusage_children", "host"]
RU_KEYS = ["utime_s", "stime_s", "nvcsw", "nivcsw", "maxrss_peak"]

passed = []
failed = []


def check(ok, msg):
    (passed if ok else failed).append(msg)
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


def load(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError as e:
                    failed.append(f"{path}:{ln} invalid JSON ({e})")
    return out


def mean(v):
    return sum(v) / len(v)


def main():
    print("=" * 84)
    print(" Karp-Flatt lab - verification report")
    print("=" * 84)
    trials = {}
    for fname, expected in TASKS:
        path = os.path.join(LOG_DIR, fname)
        print(f"\n[{fname}]")
        if not os.path.exists(path):
            check(False, f"{path} exists")
            continue
        recs = load(path)
        tr = [r for r in recs if r.get("record_type") == "trial"]
        trials[fname] = tr
        check(any(r.get("record_type") == "calibration" for r in recs), "calibration record present")
        check(len(tr) >= expected, f"{len(tr)} timed trials (expected >= {expected})")
        missing = sorted({k for r in tr for k in REQUIRED if k not in r})
        check(not missing, "all telemetry fields present" + (f" (missing: {missing})" if missing else ""))
        check(all(all(k in r.get(w, {}) for k in RU_KEYS) for r in tr for w in ("rusage_self", "rusage_children")),
              "getrusage voluntary/involuntary context switches recorded")
        check(all(len(r.get("worker_pids", [])) >= 1 for r in tr), "parent + worker PIDs recorded")
        bad = [f"{r['mode']} p={r['p']}" for r in tr if r.get("digest") != r.get("baseline_digest")]
        check(not bad, "every run's SHA-256 matches its p=1 baseline" + (f" (mismatch: {bad})" if bad else ""))
        mono = all(tr[i]["wall_start_unix_ns"] < tr[i + 1]["wall_start_unix_ns"] for i in range(len(tr) - 1))
        check(mono, "wall-clock timestamps strictly increasing")
        if fname == "task3.jsonl":
            ref = {r.get("task2_reference_digest") for r in tr}
            ok = len(ref) == 1 and None not in ref and all(r["digest"] == r["task2_reference_digest"] for r in tr)
            check(ok, "Task 3 SharedMemory grid hash == Task 2 grid hash (bit-for-bit)")

    print("\n[global]")
    allt = [r for v in trials.values() for r in v]
    total = sum(r["wall_s"] for r in allt)
    check(total >= MIN_TOTAL_S, f"total recorded wall-clock {total:.1f}s = {total / 60:.1f} min "
                                f"(gate {MIN_TOTAL_S:.0f}s)")
    if allt:
        h = allt[0]["host"]
        span = (max(r["wall_end_unix_ns"] for r in allt) - min(r["wall_start_unix_ns"] for r in allt)) / 6e10
        print(f"  execution window: {span:.1f} min")
        print(f"  host: {h['nodename']} ({h['sysname']} {h['release']}, {h['machine']}, {h['cpu_count']} CPUs, "
              f"Python {h['python']}, start={h['start_method']})")

    hdr = ["task", "mode", "p", "T1 [s]", "Tp [s]", "S(p)", "E(p)", "e(p)", "runs"]
    rows = []
    for fname, tr in trials.items():
        groups = {}
        for r in tr:
            groups.setdefault((r["mode"], r["p"]), []).append(r)
        order = sorted(groups, key=lambda k: (k[1] != 1, k[0], k[1]))
        for mode, p in order:
            g = groups[(mode, p)]
            t1 = mean([r["T1_s"] for r in g])
            tp = mean([r["Tp_s"] for r in g])
            s = t1 / tp
            e = s / p
            kf = (p * tp - t1) / (t1 * (p - 1)) if p > 1 else None
            rows.append([fname.split(".")[0], mode, str(p), f"{t1:.2f}", f"{tp:.2f}", f"{s:.3f}",
                         f"{e:.3f}", "-" if kf is None else f"{kf:.4f}", str(len(g))])
    if rows:
        wd = [max(len(hdr[i]), *(len(r[i]) for r in rows)) for i in range(len(hdr))]
        sep = "+" + "+".join("-" * (w + 2) for w in wd) + "+"
        print("\nUnified Karp-Flatt summary (means over trials)")
        print(sep)
        print("| " + " | ".join(h.ljust(w) if i < 2 else h.rjust(w) for i, (h, w) in enumerate(zip(hdr, wd))) + " |")
        print(sep)
        prev = None
        for r in rows:
            if prev and r[0] != prev:
                print(sep)
            prev = r[0]
            print("| " + " | ".join(c.ljust(w) if i < 2 else c.rjust(w) for i, (c, w) in enumerate(zip(r, wd))) + " |")
        print(sep)

    print("\n" + "=" * 84)
    print(f" RESULT: {'PASS' if not failed else 'FAIL'}  ({len(passed)} checks passed, {len(failed)} failed)")
    for f in failed:
        print(f"   - {f}")
    print("=" * 84)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
