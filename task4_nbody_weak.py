#!/usr/bin/env python3
"""Task 4 - Iso-work N-body weak scaling, N(p) = round(sqrt(p) * N1).

Direct all-pairs softened gravity, symplectic Euler, 25 timesteps.
Work per step = N(p)^2 ~ p * N1^2 -> constant N1^2 interactions per worker.

Two state-exchange mechanisms:
  (a) "ipc": full coordinate arrays pickled through Pool.map every timestep,
      parent integrates the new state;
  (b) "shm": zero-copy multiprocessing.shared_memory.SharedMemory + Barrier(p),
      every worker integrates its own slice in place.
Both use the same arithmetic in the same order -> identical final-state SHA-256.

p in {1, 2, 4, 8} x {ipc, shm} = 8 timed runs.  Output: logs/task4.jsonl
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
from multiprocessing import shared_memory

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
# Task 4 kernel
# ----------------------------------------------------------------------------
STEPS = 25
DT = 1e-3
EPS2 = 1e-4          # Plummer softening^2


def accel_slice(xs, ys, zs, ms, start, end):
    """Accelerations for particles [start, end) against all N particles (G = 1)."""
    axs, ays, azs = [], [], []
    for i in range(start, end):
        xi = xs[i]
        yi = ys[i]
        zi = zs[i]
        ax = ay = az = 0.0
        for xj, yj, zj, mj in zip(xs, ys, zs, ms):
            dx = xj - xi
            dy = yj - yi
            dz = zj - zi
            r2 = dx * dx + dy * dy + dz * dz + EPS2
            f = mj * r2 ** -1.5
            ax += dx * f
            ay += dy * f
            az += dz * f
        axs.append(ax)
        ays.append(ay)
        azs.append(az)
    return axs, ays, azs


def initial_state(node, login, n):
    rng = random.Random(int(seed_hex(node, login, 0), 16))
    xs, ys, zs, vx, vy, vz = [], [], [], [], [], []
    while len(xs) < n:
        x, y, z = rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)
        if x * x + y * y + z * z <= 1.0:
            xs.append(x); ys.append(y); zs.append(z)
            vx.append(rng.gauss(0.0, 0.05)); vy.append(rng.gauss(0.0, 0.05)); vz.append(rng.gauss(0.0, 0.05))
    ms = [1.0 / n] * n
    return xs, ys, zs, vx, vy, vz, ms


def state_digest(xs, ys, zs, vx, vy, vz):
    a = array("d", xs)
    for part in (ys, zs, vx, vy, vz):
        a.extend(part)
    return hashlib.sha256(a.tobytes()).hexdigest()


def slices(n, p):
    b = [n * w // p for w in range(p + 1)]
    return [(b[w], b[w + 1]) for w in range(p)]


# ---------------- (a) IPC: Pool.map with full coordinate arrays ----------------
_MS = None


def _ipc_init(ms):
    global _MS
    _MS = ms


def _ipc_pid(_):
    time.sleep(0.2)
    return os.getpid()


def _ipc_task(a):
    xs, ys, zs, start, end = a
    ax, ay, az = accel_slice(xs, ys, zs, _MS, start, end)
    return start, ax, ay, az, os.getpid()


def run_ipc(node, login, p, n):
    ctx = mp.get_context()
    rs0, rc0 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    wall_start = time.time_ns()
    t0 = time.perf_counter_ns()
    xs, ys, zs, vx, vy, vz, ms = initial_state(node, login, n)
    pool = ctx.Pool(processes=p, initializer=_ipc_init, initargs=(ms,))
    pids = set(pool.map(_ipc_pid, range(p), chunksize=1))
    sl = slices(n, p)
    t1 = time.perf_counter_ns()
    serial_ns = 0
    ipc_bytes_est = 0
    for _ in range(STEPS):
        out = pool.map(_ipc_task, [(xs, ys, zs, s, e) for s, e in sl], chunksize=1)
        ipc_bytes_est += p * 3 * n * 9 + 3 * n * 9           # pickled floats out + accels back
        ts = time.perf_counter_ns()
        for start, ax, ay, az, pid in out:
            pids.add(pid)
            for k in range(len(ax)):
                i = start + k
                v = vx[i] + ax[k] * DT; vx[i] = v; xs[i] = xs[i] + v * DT
                v = vy[i] + ay[k] * DT; vy[i] = v; ys[i] = ys[i] + v * DT
                v = vz[i] + az[k] * DT; vz[i] = v; zs[i] = zs[i] + v * DT
        serial_ns += time.perf_counter_ns() - ts
    t2 = time.perf_counter_ns()
    digest = state_digest(xs, ys, zs, vx, vy, vz)
    t3 = time.perf_counter_ns()
    pool.close()
    pool.join()
    t4 = time.perf_counter_ns()
    rs1, rc1 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    return {"parent_pid": os.getpid(), "worker_pids": sorted(pids),
            "wall_start_unix_ns": wall_start, "wall_end_unix_ns": time.time_ns(),
            "ns": {"t0": t0, "t_setup_end": t1, "t_parallel_end": t2, "t_reduce_end": t3, "t_teardown_end": t4},
            "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1) / 1e9, "T_reduce_s": (t3 - t2) / 1e9,
            "T_teardown_s": (t4 - t3) / 1e9, "wall_s": (t4 - t0) / 1e9,
            "T_serial_in_loop_s": serial_ns / 1e9, "ipc_bytes_est": ipc_bytes_est,
            "rusage_self": ru_delta(rs0, rs1), "rusage_children": ru_delta(rc0, rc1),
            "worker_telemetry": [], "digest": digest}


# ---------------- (b) SharedMemory + Barrier(p) ----------------
def _shm_worker(wid, n, start, end, pos_name, vel_name, mass_name, barrier, ready_q, go_ev, done_q):
    t0 = time.perf_counter_ns()
    shp = shared_memory.SharedMemory(name=pos_name)
    shv = shared_memory.SharedMemory(name=vel_name)
    shm_ = shared_memory.SharedMemory(name=mass_name)
    pos = shp.buf.cast("d")
    vel = shv.buf.cast("d")
    mv_m = shm_.buf.cast("d")
    ms = mv_m[:n].tolist()
    ready_q.put(os.getpid())
    go_ev.wait()
    tw = time.perf_counter_ns()
    wait_ns = 0
    n2 = 2 * n
    for _ in range(STEPS):
        xs = pos[0:n].tolist()
        ys = pos[n:n2].tolist()
        zs = pos[n2:3 * n].tolist()
        ax, ay, az = accel_slice(xs, ys, zs, ms, start, end)
        tb = time.perf_counter_ns()
        barrier.wait()                       # everyone finished reading step-t state
        wait_ns += time.perf_counter_ns() - tb
        for k in range(end - start):
            i = start + k
            v = vel[i] + ax[k] * DT; vel[i] = v; pos[i] = xs[i] + v * DT
            v = vel[n + i] + ay[k] * DT; vel[n + i] = v; pos[n + i] = ys[i] + v * DT
            v = vel[n2 + i] + az[k] * DT; vel[n2 + i] = v; pos[n2 + i] = zs[i] + v * DT
        tb = time.perf_counter_ns()
        barrier.wait()                       # everyone finished writing step-t+1 state
        wait_ns += time.perf_counter_ns() - tb
    t1 = time.perf_counter_ns()
    pos.release(); vel.release(); mv_m.release()
    shp.close(); shv.close(); shm_.close()
    done_q.put({"worker_id": wid, "pid": os.getpid(), "t_compute_s": (t1 - tw) / 1e9,
                "t_barrier_wait_s": wait_ns / 1e9, "t_attach_s": (tw - t0) / 1e9,
                "rusage": ru_snapshot(resource.RUSAGE_SELF)})


def run_shm(node, login, p, n):
    ctx = mp.get_context()
    rs0, rc0 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    wall_start = time.time_ns()
    t0 = time.perf_counter_ns()
    xs, ys, zs, vx, vy, vz, ms = initial_state(node, login, n)
    shp = shared_memory.SharedMemory(create=True, size=3 * n * 8)
    shv = shared_memory.SharedMemory(create=True, size=3 * n * 8)
    shm_ = shared_memory.SharedMemory(create=True, size=n * 8)
    pos = shp.buf.cast("d"); vel = shv.buf.cast("d"); mv_m = shm_.buf.cast("d")
    pos[:3 * n] = array("d", xs + ys + zs)        # macOS rounds SHM size up to a page,
    vel[:3 * n] = array("d", vx + vy + vz)        # so only the first 3n / n doubles are used
    mv_m[:n] = array("d", ms)
    barrier = ctx.Barrier(p)
    ready_q, done_q, go_ev = ctx.Queue(), ctx.Queue(), ctx.Event()
    procs = []
    for wid, (s, e) in enumerate(slices(n, p)):
        pr = ctx.Process(target=_shm_worker, args=(wid, n, s, e, shp.name, shv.name, shm_.name,
                                                   barrier, ready_q, go_ev, done_q))
        pr.start()
        procs.append(pr)
    pids = [ready_q.get(timeout=300) for _ in range(p)]
    t1 = time.perf_counter_ns()
    go_ev.set()
    tele = [done_q.get() for _ in range(p)]
    t2 = time.perf_counter_ns()
    a = pos[:3 * n].tolist()
    b = vel[:3 * n].tolist()
    digest = state_digest(a[0:n], a[n:2 * n], a[2 * n:], b[0:n], b[n:2 * n], b[2 * n:])
    t3 = time.perf_counter_ns()
    for pr in procs:
        pr.join()
    pos.release(); vel.release(); mv_m.release()
    for sh in (shp, shv, shm_):
        sh.close()
        sh.unlink()
    t4 = time.perf_counter_ns()
    rs1, rc1 = ru_snapshot(resource.RUSAGE_SELF), ru_snapshot(resource.RUSAGE_CHILDREN)
    tele.sort(key=lambda r: r["worker_id"])
    return {"parent_pid": os.getpid(), "worker_pids": sorted(pids),
            "wall_start_unix_ns": wall_start, "wall_end_unix_ns": time.time_ns(),
            "ns": {"t0": t0, "t_setup_end": t1, "t_parallel_end": t2, "t_reduce_end": t3, "t_teardown_end": t4},
            "T_setup_s": (t1 - t0) / 1e9, "T_parallel_s": (t2 - t1) / 1e9, "T_reduce_s": (t3 - t2) / 1e9,
            "T_teardown_s": (t4 - t3) / 1e9, "wall_s": (t4 - t0) / 1e9,
            "T_serial_in_loop_s": 0.0, "ipc_bytes_est": 0,
            "rusage_self": ru_delta(rs0, rs1), "rusage_children": ru_delta(rc0, rc1),
            "worker_telemetry": tele, "digest": digest}


def calibrate(node, login, host, log):
    target = 1.5 if SMOKE else 18.0
    probe_min = 0.3 if SMOKE else 1.0
    n = 100
    while True:
        xs, ys, zs, vx, vy, vz, ms = initial_state(node, login, n)
        t = time.perf_counter_ns()
        accel_slice(xs, ys, zs, ms, 0, n)
        dt = (time.perf_counter_ns() - t) / 1e9
        if dt >= probe_min:
            break
        n = int(n * 1.5)
    cost = dt / (n * n)
    n1 = max(8, int(round(math.sqrt(target / (STEPS * cost)))))
    rec = {"task": "task4_nbody_weak", "record_type": "calibration", "probe_n": n, "probe_s": dt,
           "cost_per_pair_s": cost, "N1": n1, "steps": STEPS, "target_T1_s": target,
           "parent_pid": os.getpid(), "wall_start_unix_ns": time.time_ns(), "host": host}
    write_rec(log, rec)
    print(f"[calibration] probe N={n} one force pass {dt:.2f}s -> N1={n1}", flush=True)
    return n1


def main():
    node, login = machine_identity()
    host = host_info(node, login)
    with open_log("task4.jsonl") as log:
        n1 = int(sys.argv[1]) if len(sys.argv) > 1 else calibrate(node, login, host, log)
        t1_ref = {"ipc": None, "shm": None}
        for p in P_LIST:
            n = int(round(math.sqrt(p) * n1))
            for mode, fn in (("ipc", run_ipc), ("shm", run_shm)):
                run = fn(node, login, p, n)
                tp, alpha, e, s = scaling_metrics(p, run["T_setup_s"], run["T_parallel_s"], run["T_reduce_s"],
                                                  t1_ref[mode], run["T_serial_in_loop_s"])
                if p == 1:
                    t1_ref[mode] = tp
                rec = {"task": "task4_nbody_weak", "record_type": "trial", "trial": 1, "mode": mode, "p": p,
                       "N1": n1, "N_p": n, "W1": n1 * n1, "W_p": n * n, "W_ratio": (n * n) / (n1 * n1),
                       "steps": STEPS, "Tp_s": tp, "T1_ref_s": t1_ref[mode],
                       "alpha_p": alpha, "E_weak": e, "S_scaled": s, "host": host}
                rec.update(run)
                write_rec(log, rec)
                print(f"[task4] {mode} p={p} N={n} Tp={tp:.2f}s alpha={alpha:.4f} E={e:.3f} S={s:.3f} "
                      f"sha256={run['digest'][:16]}", flush=True)
    print(f"[task4] done -> {LOG_DIR}/task4.jsonl")


if __name__ == "__main__":
    main()
