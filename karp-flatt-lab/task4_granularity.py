#!/usr/bin/env python3
"""Task 4 - Skewed workload & granularity tuning (Karp-Flatt).

M tasks = M pixel rows of an escape-time (Mandelbrot) image over the asymmetric
region x in [-2.0, 0.6], y in [0.0, 1.3].  Rows near the real axis hit the
iteration cap for most pixels while rows near y = 1.3 escape almost at once,
so per-task cost is heavily skewed toward the first rows.

Pool.map under three chunking regimes, p in {2, 4, 8}:
  static  chunksize = M // p        (contiguous blocks -> stragglers)
  medium  chunksize = M // (8 * p)
  dynamic chunksize = 1             (fine-grained dispatch -> queue overhead)
plus one serial p = 1 baseline: 1 + 3 x 3 = 10 timed runs.
Output: logs/task4.jsonl
"""
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time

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
# Task 4 kernel
# ----------------------------------------------------------------------------
M = 128 if SMOKE else 1024        # number of tasks (rows)
MAX_ITER = 300
X0, X1 = -2.0, 0.6
Y0, Y1 = 0.0, 1.3
P_LIST = (2, 4, 8)
_W = None


def _init(w):
    global _W
    _W = w


def row_cost(r):
    w = _W
    cy = Y0 + (Y1 - Y0) * r / M
    total = 0
    for k in range(w):
        cx = X0 + (X1 - X0) * k / w
        zx = 0.0
        zy = 0.0
        it = 0
        while it < MAX_ITER and zx * zx + zy * zy <= 4.0:
            zx, zy = zx * zx - zy * zy + cx, 2.0 * zx * zy + cy
            it += 1
        total += it
    return total


def _pid(_):
    time.sleep(0.05)
    return os.getpid()


def chunk_sizes(p):
    return {"static": M // p, "medium": max(1, M // (8 * p)), "dynamic": 1}


def run(p, w, regime, chunksize):
    s = tele_start()
    pids = [os.getpid()]
    if p == 1:
        _init(w)
        counts = [row_cost(r) for r in range(M)]
    else:
        with mp.get_context().Pool(processes=p, initializer=_init, initargs=(w,)) as pool:
            pids = sorted(set(pool.map(_pid, range(p), chunksize=1)))
            counts = pool.map(row_cost, range(M), chunksize=chunksize)
    tel = tele_end(s)
    tel.update({"worker_pids": pids, "total_iterations": sum(counts),
                "max_row_iterations": max(counts), "min_row_iterations": min(counts),
                "digest": hashlib.sha256(",".join(map(str, counts)).encode()).hexdigest()})
    return tel


def calibrate(host, log):
    target = 1.0 if SMOKE else 20.0
    w0 = 32
    _init(w0)
    t = time.perf_counter_ns()
    for r in range(0, M, 8):
        row_cost(r)
    dt = (time.perf_counter_ns() - t) / 1e9 * 8          # estimated full-image time at width w0
    w = max(8, int(w0 * target / dt))
    rec = {"task": "task4_granularity", "record_type": "calibration", "M": M, "W": w, "max_iter": MAX_ITER,
           "probe_width": w0, "probe_est_s": dt, "target_T1_s": target, "parent_pid": os.getpid(),
           "wall_start_unix_ns": time.time_ns(), "host": host}
    write_rec(log, rec)
    print(f"[calibration] estimated {dt:.2f}s at width {w0} -> width {w}, M={M} tasks", flush=True)
    return w


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    with open_log("task4.jsonl") as log:
        w = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(host, log)
        runs = [(1, "serial", M)]
        for p in P_LIST:
            for regime, c in chunk_sizes(p).items():
                runs.append((p, regime, c))
        t1 = None
        base_digest = None
        for p, regime, c in runs:
            tel = run(p, w, regime, c)
            if p == 1:
                t1, base_digest = tel["wall_s"], tel["digest"]
            sp, ep, kf = karp_flatt(p, t1, tel["wall_s"])
            rec = {"task": "task4_granularity", "record_type": "trial", "trial": 1, "mode": regime,
                   "chunksize": c, "p": p, "M": M, "W": w, "T1_s": t1, "Tp_s": tel["wall_s"],
                   "S": sp, "E": ep, "karp_flatt_e": kf, "baseline_digest": base_digest, "host": host}
            rec.update(tel)
            write_rec(log, rec)
            print(f"[task4] p={p} {regime:7s} chunksize={c:4d} Tp={tel['wall_s']:.2f}s S={sp:.3f} "
                  f"E={ep:.3f} e={fmt_kf(kf)} hash={tel['digest'][:12]}", flush=True)
    print(f"[task4] done -> {LOG_DIR}/task4.jsonl")


if __name__ == "__main__":
    main()
