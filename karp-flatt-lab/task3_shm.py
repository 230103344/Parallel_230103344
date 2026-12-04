#!/usr/bin/env python3
"""Task 3 - Zero-copy SharedMemory + Barrier (Karp-Flatt).

Same stencil, grid and seed as Task 2, but workers read/write two pre-allocated
multiprocessing.shared_memory.SharedMemory buffers directly (double buffering:
read A -> write B -> Barrier(p) -> swap).  No grid data crosses a pipe.
The final SHA-256 must equal Task 2's p = 1 hash bit-for-bit.

p in {1, 2, 4, 8} x 3 trials = 12 runs.  Output: logs/task3.jsonl
"""
import hashlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
from multiprocessing import shared_memory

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
# Task 3: SharedMemory double buffer + Barrier(p)
# ----------------------------------------------------------------------------
def shm_worker(wid, name_a, name_b, h, w, r0, r1, steps, barrier, ready_q, go_ev, done_q):
    sa = shared_memory.SharedMemory(name=name_a)
    sb = shared_memory.SharedMemory(name=name_b)
    bufs = (sa.buf, sb.buf)
    ready_q.put(os.getpid())
    go_ev.wait()
    t0 = time.perf_counter_ns()
    wait_ns = 0
    top_r = (r0 - 1) % h
    bot_r = r1 % h
    for step in range(steps):
        src = bufs[step % 2]
        dst = bufs[(step + 1) % 2]
        block = bytes(src[r0 * w:r1 * w])
        top = bytes(src[top_r * w:(top_r + 1) * w])
        bottom = bytes(src[bot_r * w:(bot_r + 1) * w])
        dst[r0 * w:r1 * w] = step_block((block, top, bottom, w))
        tb = time.perf_counter_ns()
        barrier.wait()
        wait_ns += time.perf_counter_ns() - tb
    t1 = time.perf_counter_ns()
    del src, dst, bufs
    sa.close()
    sb.close()
    done_q.put({"wid": wid, "pid": os.getpid(), "t_s": (t1 - t0) / 1e9, "barrier_wait_s": wait_ns / 1e9,
                "rusage": ru_snapshot(resource.RUSAGE_SELF)})


def run(p, h, seed_hex):
    grid = init_grid(seed_hex, h, W)
    s = tele_start()
    if p == 1:
        final = serial_run(grid, h, W, STEPS)
        tel = tele_end(s)
        tel.update({"worker_pids": [os.getpid()], "worker_telemetry": []})
    else:
        ctx = mp.get_context()
        sa = shared_memory.SharedMemory(create=True, size=h * W)
        sb = shared_memory.SharedMemory(create=True, size=h * W)
        sa.buf[:h * W] = grid
        barrier = ctx.Barrier(p)
        ready_q, done_q, go_ev = ctx.Queue(), ctx.Queue(), ctx.Event()
        b = row_bounds(h, p)
        procs = [ctx.Process(target=shm_worker, args=(k, sa.name, sb.name, h, W, b[k], b[k + 1], STEPS,
                                                     barrier, ready_q, go_ev, done_q)) for k in range(p)]
        for pr in procs:
            pr.start()
        pids = sorted(ready_q.get(timeout=300) for _ in range(p))
        go_ev.set()
        tele = sorted((done_q.get() for _ in range(p)), key=lambda r: r["wid"])
        for pr in procs:
            pr.join()
        final = bytes((sa if STEPS % 2 == 0 else sb).buf[:h * W])
        for sh in (sa, sb):
            sh.close()
            sh.unlink()
        tel = tele_end(s)
        tel.update({"worker_pids": pids, "worker_telemetry": tele})
    tel["digest"] = hashlib.sha256(final).hexdigest()
    return tel


def load_task2():
    path = os.path.join(LOG_DIR, "task2.jsonl")
    h = None
    ref = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record_type") == "calibration":
                    h = r["H"]
                elif r.get("record_type") == "trial" and r.get("p") == 1 and ref is None:
                    ref = r["digest"]
    return h, ref


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    seed_hex = lab_seed_hex(node, login)
    h, task2_hash = load_task2()
    if len(sys.argv) > 1:
        h = int(sys.argv[1])
    if h is None:
        sys.exit("run task2_ipc.py first (grid size and reference hash come from logs/task2.jsonl)")
    with open_log("task3.jsonl") as log:
        write_rec(log, {"task": "task3_shm", "record_type": "calibration", "H": h, "W": W, "steps": STEPS,
                        "source": "logs/task2.jsonl", "task2_reference_digest": task2_hash,
                        "parent_pid": os.getpid(), "wall_start_unix_ns": time.time_ns(), "host": host})
        for trial in range(1, 4):
            t1 = None
            base_digest = None
            for p in P_LIST:
                tel = run(p, h, seed_hex)
                if p == 1:
                    t1, base_digest = tel["wall_s"], tel["digest"]
                sp, ep, kf = karp_flatt(p, t1, tel["wall_s"])
                rec = {"task": "task3_shm", "record_type": "trial", "trial": trial, "mode": "shared_memory",
                       "p": p, "H": h, "W": W, "steps": STEPS, "T1_s": t1, "Tp_s": tel["wall_s"],
                       "S": sp, "E": ep, "karp_flatt_e": kf, "baseline_digest": base_digest,
                       "task2_reference_digest": task2_hash,
                       "matches_task2": tel["digest"] == task2_hash, "host": host}
                rec.update(tel)
                write_rec(log, rec)
                print(f"[task3] trial {trial} p={p} Tp={tel['wall_s']:.2f}s S={sp:.3f} E={ep:.3f} "
                      f"e={fmt_kf(kf)} hash={tel['digest'][:12]} task2-parity={rec['matches_task2']}",
                      flush=True)
    print(f"[task3] done -> {LOG_DIR}/task3.jsonl")
    compare_with_task2()


def mean_e_by_p(path):
    by_p = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("record_type") == "trial" and r.get("p", 1) > 1:
                    by_p.setdefault(r["p"], []).append(r["karp_flatt_e"])
    return {p: sum(v) / len(v) for p, v in by_p.items()}


def compare_with_task2():
    e2 = mean_e_by_p(os.path.join(LOG_DIR, "task2.jsonl"))
    e3 = mean_e_by_p(os.path.join(LOG_DIR, "task3.jsonl"))
    print("\nKarp-Flatt e(p): Task 2 (Pool.map pickling) vs Task 3 (SharedMemory + Barrier)")
    print("+---+-------------+-------------+-----------+")
    print("| p | e(p) task2  | e(p) task3  | reduction |")
    print("+---+-------------+-------------+-----------+")
    for p in sorted(set(e2) | set(e3)):
        a, b = e2.get(p), e3.get(p)
        red = f"{(1 - b / a) * 100:8.1f}%" if a and b is not None and a > 0 else "      -  "
        print(f"| {p} | {a if a is not None else float('nan'):11.5f} | "
              f"{b if b is not None else float('nan'):11.5f} | {red} |")
    print("+---+-------------+-------------+-----------+")


if __name__ == "__main__":
    main()
