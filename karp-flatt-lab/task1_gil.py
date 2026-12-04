#!/usr/bin/env python3
"""Task 1 - Calibration & GIL vs. process isolation (Karp-Flatt).

Kernel: deterministic SHA-256 proof-of-work + modular exponentiation
(1024-bit modulus) + Fermat probable-prime screening of 256-bit candidates,
seeded from sha256("<hostname>:<login>").

1) Calibration: find N such that T1(N) lies in the target window.
2) Sweep on sub-workload N/4: serial p=1 baseline, then ThreadPoolExecutor and
   ProcessPoolExecutor for p in {2, 4, 8}; 3 trials -> 21 timed runs.
Threads serialise on the GIL (e(p) -> 1), processes run in parallel (e(p) ~ const).
Output: logs/task1.jsonl
"""
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

# ----------------------------------------------------------------------------
# Common telemetry helpers (identical block in every task script)
# ----------------------------------------------------------------------------
SMOKE = os.environ.get("KF_SMOKE") == "1"      # short test mode -> logs_smoke/
LOG_DIR = "logs_smoke" if SMOKE else "logs"


def machine_identity():
    node = os.uname().nodename
    try:
        login = os.getlogin()
    except OSError:
        login = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    return node, login


def lab_seed_hex(node, login):
    return hashlib.sha256(f"{node}:{login}".encode()).hexdigest()


def ru_snapshot(who=resource.RUSAGE_SELF):
    r = resource.getrusage(who)
    return {"utime_s": r.ru_utime, "stime_s": r.ru_stime, "maxrss": r.ru_maxrss,
            "nvcsw": r.ru_nvcsw, "nivcsw": r.ru_nivcsw}


def ru_delta(a, b):
    d = {k: b[k] - a[k] for k in ("utime_s", "stime_s", "nvcsw", "nivcsw")}
    d["maxrss_peak"] = b["maxrss"]
    return d


def host_info(node, login):
    u = os.uname()
    return {"nodename": node, "login": login, "sysname": u.sysname, "release": u.release,
            "machine": u.machine, "cpu_count": os.cpu_count(),
            "python": sys.version.split()[0], "start_method": mp.get_start_method(),
            "maxrss_unit": "bytes" if u.sysname == "Darwin" else "KiB"}


def tele_start():
    return {"pc": time.perf_counter_ns(), "pt": time.process_time_ns(), "wall": time.time_ns(),
            "rs": ru_snapshot(resource.RUSAGE_SELF), "rc": ru_snapshot(resource.RUSAGE_CHILDREN)}


def tele_end(s):
    pc, pt, wall = time.perf_counter_ns(), time.process_time_ns(), time.time_ns()
    rs, rc = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    return {"parent_pid": os.getpid(),
            "wall_start_unix_ns": s["wall"], "wall_end_unix_ns": wall,
            "perf_counter_ns_start": s["pc"], "perf_counter_ns_end": pc,
            "wall_s": (pc - s["pc"]) / 1e9,
            "process_time_ns": pt - s["pt"],
            "rusage_self": ru_delta(s["rs"], rs), "rusage_children": ru_delta(s["rc"], rc)}


def karp_flatt(p, t1, tp):
    s = t1 / tp
    e = s / p
    kf = ((p * tp - t1) / (t1 * (p - 1))) if p > 1 else None
    return s, e, kf


def open_log(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    return open(os.path.join(LOG_DIR, name), "w", encoding="utf-8")


def write_rec(f, rec):
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())


def fmt_kf(kf):
    return "  -   " if kf is None else f"{kf:.4f}"


# ----------------------------------------------------------------------------
# Task 1 kernel
# ----------------------------------------------------------------------------
MOD = int(hashlib.sha256(b"karp-flatt-modulus").hexdigest() * 4, 16) | 1     # 1024-bit odd modulus
E_PUB = 65537
MASK64 = (1 << 64) - 1
P_SWEEP = (2, 4, 8)


def kernel_range(seed_bytes, start, end):
    sha = hashlib.sha256
    acc = 0
    probable = 0
    pow_hits = 0
    for i in range(start, end):
        h = sha(seed_bytes + i.to_bytes(8, "big")).digest()
        if h[0] == 0:                                   # proof-of-work: leading zero byte
            pow_hits += 1
        v = int.from_bytes(h + sha(h).digest(), "big")  # 512-bit value
        acc = (acc + pow(v, E_PUB, MOD)) & MASK64       # modular exponentiation
        q = int.from_bytes(h, "big") | 1                # 256-bit odd candidate
        if pow(2, q - 1, q) == 1:                       # Fermat probable-prime test
            probable += 1
    return acc, probable, pow_hits


def chunk_task(args):
    seed_hex, start, end = args
    t0 = time.perf_counter_ns()
    c0 = time.thread_time_ns()
    acc, probable, hits = kernel_range(bytes.fromhex(seed_hex), start, end)
    return {"pid": os.getpid(), "tid": threading.get_native_id(), "start": start, "end": end,
            "acc": acc, "probable": probable, "pow_hits": hits,
            "t_s": (time.perf_counter_ns() - t0) / 1e9, "thread_cpu_ns": time.thread_time_ns() - c0}


def digest_of(n, parts):
    acc = 0
    probable = 0
    hits = 0
    for r in parts:
        acc = (acc + r["acc"]) & MASK64
        probable += r["probable"]
        hits += r["pow_hits"]
    return hashlib.sha256(f"{n}:{acc}:{probable}:{hits}".encode()).hexdigest(), probable, hits


def chunks(seed_hex, n, p):
    b = [n * k // p for k in range(p + 1)]
    return [(seed_hex, b[k], b[k + 1]) for k in range(p)]


def run(mode, p, n, seed_hex):
    s = tele_start()
    if mode == "serial":
        parts = [chunk_task((seed_hex, 0, n))]
    else:
        cls = ThreadPoolExecutor if mode == "thread" else ProcessPoolExecutor
        with cls(max_workers=p) as ex:
            parts = list(ex.map(chunk_task, chunks(seed_hex, n, p)))
    tel = tele_end(s)
    digest, probable, hits = digest_of(n, parts)
    tel.update({"worker_pids": sorted({r["pid"] for r in parts}),
                "worker_tids": sorted({r["tid"] for r in parts}),
                "worker_times_s": [r["t_s"] for r in parts],
                "worker_thread_cpu_ns": [r["thread_cpu_ns"] for r in parts],
                "digest": digest, "probable_primes": probable, "pow_hits": hits})
    return tel


def calibrate(seed_hex, host, log):
    target, lo, hi = (1.5, 1.0, 2.0) if SMOKE else (45.0, 40.0, 50.0)
    n = 200
    while True:
        t = time.perf_counter_ns()
        kernel_range(bytes.fromhex(seed_hex), 0, n)
        dt = (time.perf_counter_ns() - t) / 1e9
        if dt >= (0.2 if SMOKE else 1.0):
            break
        n *= 2
    big_n = max(8, int(n * target / dt))
    print(f"[calibration] probe n={n} {dt:.2f}s -> N={big_n}", flush=True)
    for attempt in range(1, 5):
        tel = run("serial", 1, big_n, seed_hex)
        rec = {"task": "task1_gil", "record_type": "calibration", "attempt": attempt, "mode": "serial",
               "p": 1, "N": big_n, "Tp_s": tel["wall_s"], "target_window_s": [lo, hi],
               "probe_n": n, "probe_s": dt, "host": host}
        rec.update(tel)
        write_rec(log, rec)
        print(f"[calibration] attempt {attempt}: N={big_n} T1={tel['wall_s']:.2f}s", flush=True)
        if lo <= tel["wall_s"] <= hi:
            return big_n
        big_n = max(8, int(big_n * target / tel["wall_s"]))
    return big_n


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    seed_hex = lab_seed_hex(node, login)
    with open_log("task1.jsonl") as log:
        big_n = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(seed_hex, host, log)
        n = max(8, big_n // 4)                     # sub-workload for the multi-worker sweep
        for trial in range(1, 4):
            base = run("serial", 1, n, seed_hex)
            t1 = base["wall_s"]
            runs = [("serial", 1, base)]
            for mode in ("thread", "process"):
                for p in P_SWEEP:
                    runs.append((mode, p, run(mode, p, n, seed_hex)))
            for mode, p, tel in runs:
                sp, ep, kf = karp_flatt(p, t1, tel["wall_s"])
                rec = {"task": "task1_gil", "record_type": "trial", "trial": trial, "mode": mode, "p": p,
                       "N_calibrated": big_n, "N": n, "T1_s": t1, "Tp_s": tel["wall_s"],
                       "S": sp, "E": ep, "karp_flatt_e": kf, "baseline_digest": base["digest"],
                       "host": host}
                rec.update(tel)
                write_rec(log, rec)
                print(f"[task1] trial {trial} {mode:7s} p={p} Tp={tel['wall_s']:.2f}s S={sp:.3f} "
                      f"E={ep:.3f} e={fmt_kf(kf)} hash={tel['digest'][:12]}", flush=True)
    print(f"[task1] done -> {LOG_DIR}/task1.jsonl")


if __name__ == "__main__":
    main()
