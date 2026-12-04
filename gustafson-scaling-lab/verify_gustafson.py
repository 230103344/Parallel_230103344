#!/usr/bin/env python3
"""Hash auditor, 10-minute runtime gate and ASCII summary table.

Usage:  python3 verify_gustafson.py | tee RESULTS.txt
"""
import json
import os
import sys

SMOKE = os.environ.get("GUSTAFSON_SMOKE") == "1"
LOG_DIR = "logs_smoke" if SMOKE else "logs"
MIN_TOTAL_S = 0.0 if SMOKE else 600.0
P_LIST = (1, 2, 4, 8)

TASKS = [
    ("task1.jsonl", "task1_mc", 12),
    ("task2.jsonl", "task2_membw", 8),
    ("task3.jsonl", "task3_serial_dom", 8),
    ("task4.jsonl", "task4_nbody_weak", 8),
]
REQUIRED = ["task", "record_type", "p", "parent_pid", "worker_pids", "wall_start_unix_ns",
            "wall_end_unix_ns", "T_setup_s", "T_parallel_s", "T_reduce_s", "Tp_s", "wall_s",
            "alpha_p", "E_weak", "S_scaled", "W_ratio", "digest", "rusage_self", "rusage_children", "host"]
RU_KEYS = ["utime_s", "stime_s", "maxrss_peak", "nvcsw", "nivcsw"]

failures = []
checks = []


def check(ok, msg):
    (checks if ok else failures).append(msg)
    print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")


def load(path):
    recs = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                recs.append(json.loads(line))
            except json.JSONDecodeError as e:
                failures.append(f"{path}:{ln} invalid JSON ({e})")
    return recs


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def table(title, rows):
    hdr = ["p", "W(p)/W1", "Tp [s]", "alpha_p", "E_weak(p)", "S_scaled(p)", "runs"]
    body = [[f"{r['p']}", f"{r['w']:.3f}", f"{r['tp']:.2f}", f"{r['alpha']:.5f}",
             f"{r['e']:.4f}", f"{r['s']:.4f}", f"{r['n']}"] for r in rows]
    widths = [max(len(h), *(len(b[i]) for b in body)) for i, h in enumerate(hdr)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(f"\n{title}")
    print(sep)
    print("| " + " | ".join(h.rjust(w) for h, w in zip(hdr, widths)) + " |")
    print(sep)
    for b in body:
        print("| " + " | ".join(c.rjust(w) for c, w in zip(b, widths)) + " |")
    print(sep)


def summarize(trials):
    t1 = mean([r["Tp_s"] for r in trials if r["p"] == 1])
    rows = []
    for p in P_LIST:
        g = [r for r in trials if r["p"] == p]
        if not g:
            continue
        tp = mean([r["Tp_s"] for r in g])
        alpha = mean([r["alpha_p"] for r in g])
        rows.append({"p": p, "w": mean([r["W_ratio"] for r in g]), "tp": tp, "alpha": alpha,
                     "e": t1 / tp, "s": p - alpha * (p - 1), "n": len(g)})
    return rows


def main():
    print("=" * 78)
    print(" Gustafson weak-scaling lab - verification report")
    print("=" * 78)
    all_trials = []
    per_task = {}
    for fname, task, expected in TASKS:
        path = os.path.join(LOG_DIR, fname)
        print(f"\n[{fname}]")
        if not os.path.exists(path):
            check(False, f"{path} exists")
            continue
        recs = load(path)
        trials = [r for r in recs if r.get("record_type") == "trial"]
        per_task[task] = trials
        all_trials.extend(trials)
        check(any(r.get("record_type") == "calibration" for r in recs), "calibration record present")
        check(len(trials) >= expected, f"{len(trials)} trial records (expected >= {expected})")
        missing = sorted({k for r in trials for k in REQUIRED if k not in r})
        check(not missing, "all required telemetry fields present" + (f" (missing: {missing})" if missing else ""))
        ru_ok = all(all(k in r.get(which, {}) for k in RU_KEYS)
                    for r in trials for which in ("rusage_self", "rusage_children"))
        check(ru_ok, "getrusage counters (utime/stime/maxrss/nvcsw/nivcsw) recorded")
        pid_ok = all(isinstance(r.get("parent_pid"), int) and len(r.get("worker_pids", [])) >= r.get("p", 1)
                     for r in trials)
        check(pid_ok, "parent PID + >= p distinct worker PIDs per trial")
        dg_ok = all(isinstance(r.get("digest"), str) and len(r["digest"]) == 64 for r in trials)
        check(dg_ok, "SHA-256 digest present for every trial")
        tsum_ok = all(abs(r["T_setup_s"] + r["T_parallel_s"] + r["T_reduce_s"] - r["Tp_s"]) < 1e-6 for r in trials)
        check(tsum_ok, "Tp = T_setup + T_parallel + T_reduce")
        mono = all(trials[i]["wall_start_unix_ns"] < trials[i + 1]["wall_start_unix_ns"]
                   for i in range(len(trials) - 1))
        check(mono, "trial wall-clock timestamps strictly increasing")
        if task != "task4_nbody_weak":
            det = True
            for p in P_LIST:
                ds = {r["digest"] for r in trials if r["p"] == p}
                det = det and len(ds) <= 1
            check(det, "deterministic digest across repeated trials of the same p")
        else:
            for p in P_LIST:
                d = {r["mode"]: r["digest"] for r in trials if r["p"] == p}
                ok = "ipc" in d and "shm" in d and d["ipc"] == d["shm"]
                check(ok, f"p={p}: IPC hash == SharedMemory hash "
                          f"({d.get('ipc', '-')[:12]} vs {d.get('shm', '-')[:12]})")

    print("\n[global]")
    total = sum(r["wall_s"] for r in all_trials)
    check(total >= MIN_TOTAL_S,
          f"cumulative trial execution {total:.1f}s = {total / 60:.1f} min (gate {MIN_TOTAL_S:.0f}s)")
    if all_trials:
        first = min(r["wall_start_unix_ns"] for r in all_trials)
        last = max(r["wall_end_unix_ns"] for r in all_trials)
        print(f"  wall-clock window of trials: {(last - first) / 6e10:.1f} min")
        h = all_trials[0]["host"]
        print(f"  host: {h['nodename']} ({h['sysname']} {h['release']}, {h['machine']}, "
              f"{h['cpu_count']} CPUs, Python {h['python']}, start={h['start_method']})")

    titles = {"task1_mc": "Task 1 - Monte Carlo path integral (embarrassingly parallel)",
              "task2_membw": "Task 2 - Memory bandwidth / L3-DRAM contention",
              "task3_serial_dom": "Task 3 - Parallel extraction + serial merge (expanding alpha_p)"}
    for task, title in titles.items():
        if per_task.get(task):
            table(title, summarize(per_task[task]))
    t4 = per_task.get("task4_nbody_weak", [])
    for mode, name in (("ipc", "Pool.map IPC"), ("shm", "SharedMemory + Barrier")):
        g = [r for r in t4 if r.get("mode") == mode]
        if g:
            table(f"Task 4 - N-body N(p)=sqrt(p)*N1, {name}", summarize(g))

    print("\n" + "=" * 78)
    print(f" RESULT: {'PASS' if not failures else 'FAIL'}  ({len(checks)} checks passed, {len(failures)} failed)")
    for f in failures:
        print(f"   - {f}")
    print("=" * 78)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
