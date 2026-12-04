#!/usr/bin/env python3
"""Task 3 - Non-negligible serial aggregation & expanding alpha_p.

Parallel phase: each of p workers derives K1 candidate tuples via an 8-round
SHA-256 chain and locally keeps ~1/32 of them (filter on digest byte 4).
Serial phase (parent only, T_reduce): collect all p*K1/32 records, cross-verify
every record by recomputing its hash chain, deterministic merge-sort, dedupe and
scan for 32-bit prefix collisions (incl. cross-worker collisions).

T_reduce grows ~linearly with p while T_parallel stays flat, so
alpha_p = (T_setup + T_reduce) / Tp expands and S_scaled(p) bends away from p.

p in {1, 2, 4, 8}, 2 trials each.  Output: logs/task3.jsonl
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
# Task 3 kernel
# ----------------------------------------------------------------------------
ROUNDS = 8            # SHA-256 chain length per candidate
KEEP_BELOW = 8        # keep candidate if digest[4] < 8  -> 1/32 survive
IDX_BITS = 28
IDX_MASK = (1 << IDX_BITS) - 1


def chain(seed_bytes, idx):
    sha = hashlib.sha256
    h = seed_bytes + idx.to_bytes(8, "big")
    for _ in range(ROUNDS):
        h = sha(h).digest()
    return h


def candidates_worker(args):
    worker_id, s_hex, k = args
    assert k <= IDX_MASK and worker_id < 16
    t0 = time.perf_counter_ns()
    seed = bytes.fromhex(s_hex)
    sha = hashlib.sha256
    out = array("Q")
    app = out.append
    wtag = worker_id << IDX_BITS
    for idx in range(k):
        h = seed + idx.to_bytes(8, "big")
        for _ in range(ROUNDS):
            h = sha(h).digest()
        if h[4] < KEEP_BELOW:
            app((int.from_bytes(h[:4], "big") << 32) | wtag | idx)
    return {"worker_id": worker_id, "pid": os.getpid(), "records": out, "k": k,
            "kept": len(out), "t_compute_s": (time.perf_counter_ns() - t0) / 1e9,
            "rusage": ru_snapshot(resource.RUSAGE_SELF)}


def serial_reduce(results, args):
    seeds = {a[0]: bytes.fromhex(a[1]) for a in args}
    t0 = time.perf_counter_ns()
    allrec = array("Q")
    for r in sorted(results, key=lambda r: r["worker_id"]):
        allrec.extend(r["records"])
    t1 = time.perf_counter_ns()
    # 1) cross-verification: recompute every surviving record's hash chain
    bad = 0
    for key in allrec:
        wid = (key >> IDX_BITS) & 0xF
        idx = key & IDX_MASK
        h = chain(seeds[wid], idx)
        if (int.from_bytes(h[:4], "big") != key >> 32) or h[4] >= KEEP_BELOW:
            bad += 1
    t2 = time.perf_counter_ns()
    # 2) deterministic merge-sort (Timsort) + dedupe
    srt = sorted(allrec)
    uniq = array("Q")
    prev = -1
    for key in srt:
        if key != prev:
            uniq.append(key)
            prev = key
    del srt
    t3 = time.perf_counter_ns()
    # 3) cross-correlation: 32-bit prefix collisions (same prefix, different origin)
    collisions = 0
    cross_worker = 0
    prev_pre = -1
    prev_w = -1
    for key in uniq:
        pre = key >> 32
        w = (key >> IDX_BITS) & 0xF
        if pre == prev_pre:
            collisions += 1
            if w != prev_w:
                cross_worker += 1
        prev_pre, prev_w = pre, w
    h = hashlib.sha256(uniq.tobytes())
    h.update(f"|{collisions}|{cross_worker}|{bad}".encode())
    t4 = time.perf_counter_ns()
    return {"digest": h.hexdigest(), "n_records": len(allrec), "n_unique": len(uniq),
            "collisions": collisions, "cross_worker_collisions": cross_worker, "verify_failures": bad,
            "phase_s": {"gather": (t1 - t0) / 1e9, "verify": (t2 - t1) / 1e9,
                        "sort_dedupe": (t3 - t2) / 1e9, "collision_scan_hash": (t4 - t3) / 1e9}}


def make_args(node, login, p, k1):
    return [(w, seed_hex(node, login, w), k1) for w in range(p)]


def calibrate(node, login, host, log):
    target = 1.5 if SMOKE else 17.0
    probe_min = 0.3 if SMOKE else 1.0
    k = 1000
    while True:
        t = time.perf_counter_ns()
        candidates_worker((0, seed_hex(node, login, 0), k))
        dt = (time.perf_counter_ns() - t) / 1e9
        if dt >= probe_min:
            break
        k *= 2
    k1 = min(int(k * target / dt), IDX_MASK)
    rec = {"task": "task3_serial_dom", "record_type": "calibration", "probe_k": k, "probe_s": dt,
           "K1": k1, "target_T1_s": target, "rounds": ROUNDS, "keep_fraction": KEEP_BELOW / 256,
           "parent_pid": os.getpid(), "wall_start_unix_ns": time.time_ns(), "host": host}
    write_rec(log, rec)
    print(f"[calibration] probe k={k} took {dt:.2f}s -> K1={k1}", flush=True)
    return k1


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    trials = 2
    with open_log("task3.jsonl") as log:
        k1 = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(node, login, host, log)
        for trial in range(1, trials + 1):
            t1_ref = None
            for p in P_LIST:
                run = run_executor_trial(p, make_args(node, login, p, k1), candidates_worker, serial_reduce)
                tp, alpha, e, s = scaling_metrics(p, run["T_setup_s"], run["T_parallel_s"],
                                                  run["T_reduce_s"], t1_ref)
                if p == 1:
                    t1_ref = tp
                rec = {"task": "task3_serial_dom", "record_type": "trial", "trial": trial, "p": p,
                       "W1": k1, "W_p": p * k1, "W_ratio": float(p),
                       "Tp_s": tp, "T1_ref_s": t1_ref, "alpha_p": alpha, "E_weak": e, "S_scaled": s,
                       "digest": run["reduce"]["digest"], "host": host}
                rec.update(run)
                write_rec(log, rec)
                r = run["reduce"]
                print(f"[task3] trial {trial} p={p} Tp={tp:.2f}s Tpar={run['T_parallel_s']:.2f}s "
                      f"Treduce={run['T_reduce_s']:.2f}s alpha={alpha:.4f} E={e:.3f} S={s:.3f} "
                      f"records={r['n_records']} collisions={r['collisions']}", flush=True)
    print(f"[task3] done -> {LOG_DIR}/task3.jsonl")


if __name__ == "__main__":
    main()
