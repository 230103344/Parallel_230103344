#!/usr/bin/env python3
"""Task 1 - Calibration + embarrassingly parallel weak scaling.

Monte Carlo path integral (Feynman-Kac): estimates
    E[ exp(-1/2 * integral_0^1 B(t)^2 dt) ]   (exact value = 1/sqrt(cosh(1)) ~ 0.80501)
with p * N1 discretised Brownian trajectories split over p workers.

Weak scaling: W(p) = p * W1, p in {1, 2, 4, 8}, 3 trials each.
Output: logs/task1.jsonl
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
# Task 1 kernel
# ----------------------------------------------------------------------------
STEPS = 64                 # time slices per trajectory
DT = 1.0 / STEPS
EXACT = 1.0 / math.sqrt(math.cosh(1.0))


def mc_worker(args):
    worker_id, s_hex, n_samples = args
    t0 = time.perf_counter_ns()
    rng = random.Random(int(s_hex, 16))
    gauss = rng.gauss
    exp = math.exp
    sdt = math.sqrt(DT)
    half_dt = 0.5 * DT
    s = 0.0
    s2 = 0.0
    for _ in range(n_samples):
        x = 0.0
        acc = 0.0
        for _ in range(STEPS):
            x += gauss(0.0, sdt)
            acc += x * x
        w = exp(-half_dt * acc)
        s += w
        s2 += w * w
    return {"worker_id": worker_id, "pid": os.getpid(), "sum": s, "sumsq": s2, "n": n_samples,
            "t_compute_s": (time.perf_counter_ns() - t0) / 1e9,
            "rusage": ru_snapshot(resource.RUSAGE_SELF)}


def mc_reduce(results, args):
    results = sorted(results, key=lambda r: r["worker_id"])
    n = sum(r["n"] for r in results)
    total = math.fsum(r["sum"] for r in results)
    total2 = math.fsum(r["sumsq"] for r in results)
    mean = total / n
    var = max(total2 / n - mean * mean, 0.0)
    stderr = math.sqrt(var / n)
    h = hashlib.sha256()
    for r in results:
        h.update(f"{r['worker_id']}:{r['n']}:{r['sum'].hex()}:{r['sumsq'].hex()};".encode())
    h.update(mean.hex().encode())
    return {"estimate": mean, "stderr": stderr, "exact": EXACT, "abs_error": abs(mean - EXACT),
            "total_samples": n, "digest": h.hexdigest()}


def make_args(node, login, p, n1):
    return [(w, seed_hex(node, login, w), n1) for w in range(p)]


def trial_record(kind, trial, p, n1, run, t1_ref, host):
    tp, alpha, e, s = scaling_metrics(p, run["T_setup_s"], run["T_parallel_s"], run["T_reduce_s"], t1_ref)
    rec = {"task": "task1_mc", "record_type": kind, "trial": trial, "p": p,
           "W1": n1, "W_p": p * n1, "W_ratio": float(p),
           "Tp_s": tp, "T1_ref_s": t1_ref if t1_ref else tp,
           "alpha_p": alpha, "E_weak": e, "S_scaled": s,
           "digest": run["reduce"]["digest"], "host": host}
    rec.update(run)
    return rec


def calibrate(node, login, host, log):
    target, lo, hi = (2.0, 1.5, 2.5) if SMOKE else (21.0, 19.0, 23.0)
    probe_min = 0.3 if SMOKE else 1.0
    n = 100
    while True:
        t = time.perf_counter_ns()
        mc_worker((0, seed_hex(node, login, 0), n))
        dt = (time.perf_counter_ns() - t) / 1e9
        if dt >= probe_min:
            break
        n *= 2
    n1 = max(1, int(n * target / dt))
    print(f"[calibration] probe n={n} took {dt:.2f}s -> N1={n1}", flush=True)
    for attempt in range(1, 5):
        run = run_executor_trial(1, make_args(node, login, 1, n1), mc_worker, mc_reduce)
        rec = trial_record("calibration", attempt, 1, n1, run, None, host)
        rec.update({"probe_n": n, "probe_s": dt, "target_window_s": [lo, hi]})
        write_rec(log, rec)
        print(f"[calibration] attempt {attempt}: N1={n1} T1={rec['Tp_s']:.1f}s", flush=True)
        if lo <= rec["Tp_s"] <= hi:
            return n1
        n1 = max(1, int(n1 * target / rec["Tp_s"]))
    print("[calibration] WARNING: window not hit after 4 attempts, using last N1", flush=True)
    return n1


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    trials = 3
    with open_log("task1.jsonl") as log:
        n1 = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(node, login, host, log)
        for trial in range(1, trials + 1):
            t1_ref = None
            for p in P_LIST:
                run = run_executor_trial(p, make_args(node, login, p, n1), mc_worker, mc_reduce)
                rec = trial_record("trial", trial, p, n1, run, t1_ref, host)
                if p == 1:
                    t1_ref = rec["Tp_s"]
                write_rec(log, rec)
                print(f"[task1] trial {trial} p={p} Tp={rec['Tp_s']:.2f}s alpha={rec['alpha_p']:.5f} "
                      f"E={rec['E_weak']:.3f} S={rec['S_scaled']:.3f} est={run['reduce']['estimate']:.6f}",
                      flush=True)
    print(f"[task1] done -> {LOG_DIR}/task1.jsonl")


if __name__ == "__main__":
    main()
