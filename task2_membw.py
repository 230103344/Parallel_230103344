#!/usr/bin/env python3
"""Task 2 - Memory bandwidth & cache contention under weak scaling.

Each worker owns a private array('Q') of M1 64-bit integers (working set >> L2)
and performs 40 pseudo-random-stride read-modify-write sweeps (vector-hash transform).
Total footprint scales as p * M1; there is no algorithmic serial work (alpha_p ~ 0),
so any growth of Tp(p * M1) comes from shared L3 / DRAM / scheduler contention.

p in {1, 2, 4, 8}, 2 trials each.  Output: logs/task2.jsonl
"""
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import resource
import sys
import time
from array import array
from concurrent.futures import ProcessPoolExecutor

# ----------------------------------------------------------------------------
# Common telemetry helpers (identical block in every task script)
# ----------------------------------------------------------------------------
SMOKE = os.environ.get("GUSTAFSON_SMOKE") == "1"   # short test mode -> logs_smoke/
LOG_DIR = "logs_smoke" if SMOKE else "logs"
P_LIST = (1, 2, 4, 8)


def machine_identity():
    node = os.uname().nodename
    try:
        login = os.getlogin()
    except OSError:
        login = os.environ.get("USER") or os.environ.get("LOGNAME") or str(os.getuid())
    return node, login


def seed_hex(node, login, worker_id):
    return hashlib.sha256(f"{node}:{login}:{worker_id}".encode()).hexdigest()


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


def scaling_metrics(p, t_setup, t_par, t_red, t1_ref, t_serial_extra=0.0):
    tp = t_setup + t_par + t_red
    alpha = (t_setup + t_red + t_serial_extra) / tp
    e_weak = (t1_ref / tp) if t1_ref else 1.0
    s_scaled = p - alpha * (p - 1)
    return tp, alpha, e_weak, s_scaled


def open_log(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    return open(os.path.join(LOG_DIR, name), "w", encoding="utf-8")


def write_rec(f, rec):
    f.write(json.dumps(rec, sort_keys=True) + "\n")
    f.flush()
    os.fsync(f.fileno())


_BARRIER = None


def _init_barrier(b):
    global _BARRIER
    _BARRIER = b


def _ping(_):
    _BARRIER.wait(timeout=300)   # forces p distinct live worker processes
    return os.getpid()


def start_executor(ctx, p):
    barrier = ctx.Barrier(p)
    ex = ProcessPoolExecutor(max_workers=p, mp_context=ctx,
                             initializer=_init_barrier, initargs=(barrier,))
    pids = sorted(set(ex.map(_ping, range(p))))
    return ex, pids


def run_executor_trial(p, args, worker_fn, reduce_fn):
    """Generic timed trial: setup (spawn p workers) -> parallel map -> serial reduce."""
    ctx = mp.get_context()
    rs0, rc0 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    wall_start = time.time_ns()
    t0 = time.perf_counter_ns()
    ex, ping_pids = start_executor(ctx, p)
    t1 = time.perf_counter_ns()
    results = list(ex.map(worker_fn, args))
    t2 = time.perf_counter_ns()
    red = reduce_fn(results, args)
    t3 = time.perf_counter_ns()
    ex.shutdown(wait=True)
    t4 = time.perf_counter_ns()
    rs1, rc1 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    return {
        "parent_pid": os.getpid(),
        "worker_pids": sorted(set(ping_pids) | {r["pid"] for r in results}),
        "wall_start_unix_ns": wall_start,
        "wall_end_unix_ns": time.time_ns(),
        "ns": {"t0": t0, "t_setup_end": t1, "t_parallel_end": t2, "t_reduce_end": t3, "t_teardown_end": t4},
        "T_setup_s": (t1 - t0) / 1e9,
        "T_parallel_s": (t2 - t1) / 1e9,
        "T_reduce_s": (t3 - t2) / 1e9,
        "T_teardown_s": (t4 - t3) / 1e9,
        "wall_s": (t4 - t0) / 1e9,
        "rusage_self": ru_delta(rs0, rs1),
        "rusage_children": ru_delta(rc0, rc1),
        "worker_telemetry": [{k: v for k, v in r.items() if k in ("worker_id", "pid", "t_compute_s", "rusage")}
                             for r in results],
        "reduce": red,
    }


# ----------------------------------------------------------------------------
# Task 2 kernel
# ----------------------------------------------------------------------------
PASSES = 40
MASK = (1 << 64) - 1
MUL = 0x9E3779B97F4A7C15


def membw_worker(args):
    worker_id, s_hex, m, passes = args
    t0 = time.perf_counter_ns()
    rng = random.Random(int(s_hex, 16))
    buf = array("Q", range(m))
    t_alloc = time.perf_counter_ns()
    for ps in range(passes):
        stride = rng.randrange(m // 3, m) | 1
        while math.gcd(stride, m) != 1:
            stride += 2
            if stride >= m:
                stride = 1
        i = rng.randrange(m)
        salt = rng.getrandbits(64)
        for _ in range(m):
            x = buf[i] ^ salt
            x = ((x ^ (x >> 29)) * MUL) & MASK
            buf[i] = x ^ (x >> 32)
            i += stride
            if i >= m:
                i -= m
    digest = hashlib.sha256(buf).hexdigest()
    t1 = time.perf_counter_ns()
    return {"worker_id": worker_id, "pid": os.getpid(), "digest": digest, "m": m,
            "bytes": m * buf.itemsize, "t_alloc_s": (t_alloc - t0) / 1e9,
            "t_compute_s": (t1 - t0) / 1e9, "rusage": ru_snapshot(resource.RUSAGE_SELF)}


def membw_reduce(results, args):
    results = sorted(results, key=lambda r: r["worker_id"])
    h = hashlib.sha256()
    for r in results:
        h.update(f"{r['worker_id']}:{r['digest']};".encode())
    return {"digest": h.hexdigest(), "total_bytes": sum(r["bytes"] for r in results),
            "per_worker_digests": [r["digest"] for r in results],
            "worker_alloc_s": [r["t_alloc_s"] for r in results]}


def make_args(node, login, p, m1):
    return [(w, seed_hex(node, login, w), m1, PASSES) for w in range(p)]


def phys_mem_bytes():
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return None


def calibrate(node, login, host, log):
    target = 1.5 if SMOKE else 17.0
    probe_m = (1 << 16) if SMOKE else (1 << 22)       # 4M x 8B = 32 MiB probe (> L2)
    t = time.perf_counter_ns()
    membw_worker((0, seed_hex(node, login, 0), probe_m, 1))
    dt = (time.perf_counter_ns() - t) / 1e9
    cost = dt / probe_m                                # seconds per element-op (+alloc)
    m1 = int(target / (PASSES * cost))
    min_m = (1 << 12) if SMOKE else (1 << 21)          # >= 16 MiB per worker
    m1 = max(m1, min_m)
    capped = False
    mem = phys_mem_bytes()
    if mem:
        cap = int(0.45 * mem / (max(P_LIST) * 8))      # p=8 footprint <= 45% of RAM
        if m1 > cap:
            m1, capped = cap, True
    rec = {"task": "task2_membw", "record_type": "calibration", "probe_m": probe_m, "probe_s": dt,
           "cost_per_elem_op_s": cost, "M1": m1, "M1_bytes": m1 * 8, "passes": PASSES,
           "target_T1_s": target, "capped_by_ram": capped, "phys_mem_bytes": mem,
           "parent_pid": os.getpid(), "wall_start_unix_ns": time.time_ns(), "host": host}
    write_rec(log, rec)
    print(f"[calibration] probe {probe_m} elems {dt:.2f}s -> M1={m1} ({m1 * 8 / 2**20:.0f} MiB/worker)"
          f"{' [capped by RAM]' if capped else ''}", flush=True)
    return m1


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    trials = 2
    with open_log("task2.jsonl") as log:
        m1 = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(node, login, host, log)
        for trial in range(1, trials + 1):
            t1_ref = None
            for p in P_LIST:
                run = run_executor_trial(p, make_args(node, login, p, m1), membw_worker, membw_reduce)
                tp, alpha, e, s = scaling_metrics(p, run["T_setup_s"], run["T_parallel_s"],
                                                  run["T_reduce_s"], t1_ref)
                if p == 1:
                    t1_ref = tp
                rec = {"task": "task2_membw", "record_type": "trial", "trial": trial, "p": p,
                       "W1": m1, "W_p": p * m1, "W_ratio": float(p), "passes": PASSES,
                       "footprint_bytes": p * m1 * 8,
                       "Tp_s": tp, "T1_ref_s": t1_ref, "alpha_p": alpha, "E_weak": e, "S_scaled": s,
                       "worker_peak_rss": [w["rusage"]["maxrss"] for w in run["worker_telemetry"]],
                       "digest": run["reduce"]["digest"], "host": host}
                rec.update(run)
                write_rec(log, rec)
                print(f"[task2] trial {trial} p={p} footprint={p * m1 * 8 / 2**20:.0f}MiB Tp={tp:.2f}s "
                      f"alpha={alpha:.5f} E={e:.3f} S={s:.3f}", flush=True)
    print(f"[task2] done -> {LOG_DIR}/task2.jsonl")


if __name__ == "__main__":
    main()
