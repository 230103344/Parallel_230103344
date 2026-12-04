#!/usr/bin/env python3
"""Task 2 - Serialization & IPC pipe saturation (Karp-Flatt).

500-step 2D stencil relaxation on a flat H x W byte grid (periodic boundaries):
    new = (north + south + west + east + 4*centre + 4) >> 3
The domain is split into p contiguous row slices.  At every step each slice and
its two ghost rows are pickled through Pool.map and the new slice comes back as
the return value, so the whole grid crosses the pipes twice per step.

p = 1 is the serial in-process baseline; p in {1, 2, 4, 8} x 3 trials = 12 runs.
Output: logs/task2.jsonl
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
# Stencil kernel (identical in task2_ipc.py and task3_shm.py)
# ----------------------------------------------------------------------------
STEPS = 40 if SMOKE else 500
W = 64 if SMOKE else 256
P_LIST = (1, 2, 4, 8)


def step_block(args):
    block, top, bottom, w = args
    n = len(block) // w
    out = bytearray(len(block))
    prev = top
    for r in range(n):
        cur = block[r * w:(r + 1) * w]
        nxt = block[(r + 1) * w:(r + 2) * w] if r + 1 < n else bottom
        left = cur[-1:] + cur[:-1]
        right = cur[1:] + cur[:1]
        out[r * w:(r + 1) * w] = bytes((a + b + c + d + 4 * e + 4) >> 3
                                       for a, b, c, d, e in zip(prev, nxt, left, right, cur))
        prev = cur
    return bytes(out)


def init_grid(seed_hex, h, w):
    seed = bytes.fromhex(seed_hex)
    out = bytearray()
    k = 0
    while len(out) < h * w:
        out += hashlib.sha256(seed + k.to_bytes(8, "big")).digest()
        k += 1
    return bytes(out[:h * w])


def row_bounds(h, p):
    return [h * k // p for k in range(p + 1)]


def serial_run(grid, h, w, steps):
    for _ in range(steps):
        grid = step_block((grid, grid[-w:], grid[:w], w))
    return grid


# ----------------------------------------------------------------------------
# Task 2: Pool.map ghost exchange
# ----------------------------------------------------------------------------
def _pid(_):
    time.sleep(0.05)
    return os.getpid()


def run(p, h, seed_hex):
    grid = init_grid(seed_hex, h, W)
    s = tele_start()
    pids = [os.getpid()]
    pickled = 0
    if p == 1:
        final = serial_run(grid, h, W, STEPS)
    else:
        b = row_bounds(h, p)
        blocks = [grid[b[k] * W:b[k + 1] * W] for k in range(p)]
        with mp.get_context().Pool(processes=p) as pool:
            pids = sorted(set(pool.map(_pid, range(p), chunksize=1)))
            for _ in range(STEPS):
                args = [(blocks[k], blocks[k - 1][-W:], blocks[(k + 1) % p][:W], W) for k in range(p)]
                blocks = pool.map(step_block, args, chunksize=1)
                pickled += 2 * h * W + 2 * p * W
        final = b"".join(blocks)
    tel = tele_end(s)
    tel.update({"worker_pids": pids, "digest": hashlib.sha256(final).hexdigest(),
                "ipc_payload_bytes_est": pickled})
    return tel


def calibrate(seed_hex, host, log):
    target = 1.0 if SMOKE else 20.0
    h0 = 64
    g = init_grid(seed_hex, h0, W)
    steps = 0
    t = time.perf_counter_ns()
    while (time.perf_counter_ns() - t) / 1e9 < (0.2 if SMOKE else 1.0):
        g = step_block((g, g[-W:], g[:W], W))
        steps += 1
    dt = (time.perf_counter_ns() - t) / 1e9
    cost = dt / (steps * h0 * W)                     # seconds per cell-update
    h = int(target / (STEPS * cost * W))
    h = max(16, (h // 8) * 8)
    rec = {"task": "task2_ipc", "record_type": "calibration", "H": h, "W": W, "steps": STEPS,
           "cost_per_cell_s": cost, "target_T1_s": target, "parent_pid": os.getpid(),
           "wall_start_unix_ns": time.time_ns(), "host": host}
    write_rec(log, rec)
    print(f"[calibration] cell-update {cost * 1e9:.1f} ns -> grid {h} x {W}, {STEPS} steps", flush=True)
    return h


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    seed_hex = lab_seed_hex(node, login)
    with open_log("task2.jsonl") as log:
        h = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(seed_hex, host, log)
        for trial in range(1, 4):
            t1 = None
            base_digest = None
            for p in P_LIST:
                tel = run(p, h, seed_hex)
                if p == 1:
                    t1, base_digest = tel["wall_s"], tel["digest"]
                sp, ep, kf = karp_flatt(p, t1, tel["wall_s"])
                rec = {"task": "task2_ipc", "record_type": "trial", "trial": trial, "mode": "pool_map",
                       "p": p, "H": h, "W": W, "steps": STEPS, "T1_s": t1, "Tp_s": tel["wall_s"],
                       "S": sp, "E": ep, "karp_flatt_e": kf, "baseline_digest": base_digest, "host": host}
                rec.update(tel)
                write_rec(log, rec)
                print(f"[task2] trial {trial} p={p} Tp={tel['wall_s']:.2f}s S={sp:.3f} E={ep:.3f} "
                      f"e={fmt_kf(kf)} hash={tel['digest'][:12]}", flush=True)
    print(f"[task2] done -> {LOG_DIR}/task2.jsonl")


if __name__ == "__main__":
    main()
