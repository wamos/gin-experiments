#!/usr/bin/env python3
"""E2 harness for pplx-garden fabric-lib.

Host-initiated reference line: the CPU submits WRITE(+IMM) to fabric-lib's
per-domain worker thread; the NIC reads GPU memory via dmabuf. There is no
GPU-side submission path, so there is no `issue` mode in the GPU sense —
`issue` here times the submit_write() *call* (enqueue to the worker), the
client-facing analog.

Python + callback overhead is deliberately inside the measurement: this IS
the library's shipped client path, reported as-is (~1-3 us interpreter
cost; fabriclib_native/ is the Rust driver without it).

Two ranks via SLURM_PROCID (no MPI): descriptor exchange + barriers through
files in --sync-dir (gpfs, both nodes see it). Rank 0 drives and emits one
CSV row (same 24 columns as mproxy/ucclep/mscclpp so rows merge); rank 1 is
the target (replies to imm in rtt/latload). Both ranks VALIDATE on stderr:
each side regenerates the peer's seeded pattern and compares the bytes that
must have landed.

Modes:
  issue    per-call submit_write() cost, completions drained out-of-band
  putc     submit_write + wait on_done (local CQE)  [E2 a]
  rtt      write-with-imm ping / imm-callback pong  [E2 a]
  msgrate  submit_paged_writes: K 8-B pages per call, W outstanding [E2 b]
  pyrate   plain submit_write loop, W outstanding — the Python-bound floor
  latload  bg = paged-write flood thread, probe = rtt; one domain worker
           serves both → measures worker-thread sharing  [E2 c, reduced]
"""

import argparse
import os
import socket
import sys
import threading
import time

import numpy as np
import torch

from pplx_garden.fabric_lib import (
    MemoryRegionDescriptor,
    PageIndices,
    TransferEngine,
)

BUF_SIZE = 64 << 20  # per-rank GPU buffer, page-aligned
SEED_BASE = 0xD15C  # per-rank fill seed = SEED_BASE + rank
STOP_IMM = 0xFFFFFFFF

# offset map (src offset == dst offset per direction; regions disjoint)
OFF_FWD = 0  # rank0 -> rank1 latency/pyrate writes (max 32 KiB)
OFF_REV = 1 << 16  # rank1 -> rank0 rtt replies
OFF_PAGED = 1 << 20  # msgrate paged region (K<=4096 * 8 B)
OFF_BG = 4 << 20  # latload background paged region


def log(msg: str) -> None:
    print(f"[fabriclib r{RANK}] {msg}", file=sys.stderr, flush=True)


def on_error(err: str) -> None:
    log(f"FABRIC ERROR: {err}")
    os._exit(3)


# ---------- file-based bootstrap (gpfs) ----------


def _put(path: str, data: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, path)


def _get(path: str, timeout: float = 180.0) -> bytes:
    t0 = time.monotonic()
    while not os.path.exists(path):
        if time.monotonic() - t0 > timeout:
            log(f"timeout waiting for {path}")
            os._exit(4)
        time.sleep(0.05)
    with open(path, "rb") as f:
        return f.read()


def exchange(tag: str, payload: bytes) -> bytes:
    _put(os.path.join(SYNC, f"{tag}.{RANK}"), payload)
    return _get(os.path.join(SYNC, f"{tag}.{1 - RANK}"))


def barrier(tag: str) -> None:
    exchange(f"bar_{tag}", b"x")


# ---------- stats / CSV ----------


def emit(mode: str, nbytes: int, iters: int, msgs: int, ms: float,
         samples_ns=None, bg_ctas: int = 0, bg_mmps: float = 0.0) -> None:
    if samples_ns is not None and len(samples_ns):
        a = np.asarray(samples_ns, dtype=np.float64)
        q = lambda p: int(np.percentile(a, p))
        p50, p99 = q(50), q(99)
        mn, p10, p90, p999, mx = int(a.min()), q(10), q(90), q(99.9), int(a.max())
        mean = float(a.mean())
    else:
        p50 = p99 = mn = p10 = p90 = p999 = mx = 0
        mean = 0.0
    mmps = msgs / (ms * 1e3) if ms > 0 else 0.0
    gbps = msgs * nbytes / (ms * 1e6) if ms > 0 else 0.0
    print(
        f"fabriclib_{mode},{socket.gethostname()},fabriclib_dom{NDOM},{nbytes},"
        f"1,1,{iters},{msgs},{ms:.4f},{mmps:.4f},{gbps:.4f},{p50},{p99},{RANK},"
        f"0.0,{mn},{p10},{p90},{p999},{mx},{mean:.1f},0,{bg_ctas},{bg_mmps:.4f}",
        flush=True,
    )


# ---------- validation ----------


def expected_bytes(rank: int) -> torch.Tensor:
    rng = torch.Generator("cpu")
    rng.manual_seed(SEED_BASE + rank)
    return torch.randint(0, 256, (BUF_SIZE,), dtype=torch.uint8, generator=rng)


def validate(mode: str, buf: torch.Tensor, regions: list[tuple[int, int]]) -> None:
    """regions: [(offset, len)] that the peer must have written into buf."""
    peer = expected_bytes(1 - RANK)
    checked = bad = 0
    for off, ln in regions:
        got = buf[off : off + ln].cpu()
        want = peer[off : off + ln]
        checked += ln
        bad += int((got != want).sum().item())
    log(f"VALIDATE mode={mode} pe={RANK} checked={checked} mismatched={bad}")


# ---------- main ----------


def main() -> None:
    global RANK, SYNC, NDOM
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["issue", "putc", "rtt", "msgrate", "pyrate", "latload"])
    ap.add_argument("--bytes", type=int, default=8)
    ap.add_argument("--iters", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--pages", type=int, default=512)      # msgrate: K pages/call
    ap.add_argument("--outstanding", type=int, default=4)  # msgrate batches in flight
    ap.add_argument("--window", type=int, default=64)      # pyrate writes in flight
    ap.add_argument("--bg-pages", type=int, default=512)   # latload bg batch size
    ap.add_argument("--probe-iters", type=int, default=1000)
    ap.add_argument("--sync-dir", required=True)
    ap.add_argument("--header", action="store_true")
    args = ap.parse_args()

    RANK = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))
    SYNC = args.sync_dir
    if RANK == 0:
        os.makedirs(SYNC, exist_ok=True)
    else:
        while not os.path.isdir(SYNC):
            time.sleep(0.05)

    # Engine on cuda:0 (srun exposes one GPU per task), 1 NIC domain.
    topo = TransferEngine.detect_topology()
    group = next(g for g in topo if g.cuda_device == 0)
    dom_names = [d.name for d in group.domains]
    log(f"topology: cuda:0 domains={dom_names} cpus={group.cpus[:6]}...")
    engine = TransferEngine(1, [0])
    NDOM = engine.num_domains

    # Pin the driver process away from the engine's worker/uvm CPUs
    # (constructor uses group.cpus[0]/[1]).
    try:
        allowed = os.sched_getaffinity(0) - {group.cpus[0], group.cpus[1]}
        if allowed:
            os.sched_setaffinity(0, allowed)
    except OSError as e:
        log(f"affinity: {e}")

    # Buffer: seeded pattern, registered via dmabuf.
    buf = expected_bytes(RANK).to("cuda:0")
    torch.cuda.synchronize()
    handle, desc = engine.register_tensor(buf)
    peer_desc = MemoryRegionDescriptor.from_bytes(
        exchange(f"mr_{args.mode}", bytes(desc.as_bytes()))
    )

    # imm plumbing (installed for every mode; STOP handled globally)
    imm_seen = threading.Event()
    imm_expect = [0]
    stop_seen = threading.Event()

    def reply(imm: int) -> None:  # rank 1 in rtt/latload
        if imm == STOP_IMM:
            stop_seen.set()
            return
        engine.submit_write(handle, OFF_REV, args.bytes, imm, peer_desc, OFF_REV,
                            _noop, on_error)

    def probe_recv(imm: int) -> None:  # rank 0 in rtt/latload
        if imm == imm_expect[0]:
            imm_seen.set()

    def _noop() -> None:
        pass

    engine.set_imm_callback(reply if RANK == 1 else probe_recv)

    barrier(f"ready_{args.mode}")
    mode, nb, iters = args.mode, args.bytes, args.iters

    if RANK == 0:
        done = threading.Event()
        counter = [0]
        lock = threading.Lock()

        def count_done() -> None:
            with lock:
                counter[0] += 1
            done.set()

        def putc_once(off: int, ln: int) -> None:
            done.clear()
            engine.submit_write(handle, off, ln, None, peer_desc, off, done.set,
                                on_error)
            done.wait()

        if mode in ("putc", "issue"):
            for _ in range(args.warmup):
                putc_once(OFF_FWD, nb)
            samples = np.empty(iters, dtype=np.int64)
            if mode == "putc":
                t_all0 = time.perf_counter_ns()
                for i in range(iters):
                    done.clear()
                    t0 = time.perf_counter_ns()
                    engine.submit_write(handle, OFF_FWD, nb, None, peer_desc,
                                        OFF_FWD, done.set, on_error)
                    done.wait()
                    samples[i] = time.perf_counter_ns() - t0
                ms = (time.perf_counter_ns() - t_all0) / 1e6
            else:  # issue: call cost; drain every 64 to bound the queue
                sem = threading.Semaphore(64)
                rel = sem.release
                t_all0 = time.perf_counter_ns()
                for i in range(iters):
                    sem.acquire()
                    t0 = time.perf_counter_ns()
                    engine.submit_write(handle, OFF_FWD, nb, None, peer_desc,
                                        OFF_FWD, rel, on_error)
                    samples[i] = time.perf_counter_ns() - t0
                for _ in range(64):
                    sem.acquire()  # drain
                ms = (time.perf_counter_ns() - t_all0) / 1e6
            emit(mode, nb, iters, iters, ms, samples)

        elif mode == "rtt":
            for i in range(args.warmup):
                imm_expect[0] = 1 << 20 | i
                imm_seen.clear()
                engine.submit_write(handle, OFF_FWD, nb, imm_expect[0], peer_desc,
                                    OFF_FWD, _noop, on_error)
                imm_seen.wait()
            samples = np.empty(iters, dtype=np.int64)
            t_all0 = time.perf_counter_ns()
            for i in range(iters):
                imm_expect[0] = i + 1
                imm_seen.clear()
                t0 = time.perf_counter_ns()
                engine.submit_write(handle, OFF_FWD, nb, i + 1, peer_desc,
                                    OFF_FWD, _noop, on_error)
                imm_seen.wait()
                samples[i] = time.perf_counter_ns() - t0
            ms = (time.perf_counter_ns() - t_all0) / 1e6
            emit(mode, nb, iters, iters, ms, samples)

        elif mode == "msgrate":
            k = args.pages
            idx = PageIndices(list(range(k)))
            sem = threading.Semaphore(args.outstanding)

            def batch_done() -> None:
                with lock:
                    counter[0] += 1
                sem.release()

            def submit_batch() -> None:
                engine.submit_paged_writes(nb, handle, idx, nb, OFF_PAGED,
                                           peer_desc, idx, nb, OFF_PAGED, None,
                                           batch_done, on_error)

            for _ in range(2):
                sem.acquire()
                submit_batch()
            while counter[0] < 2:
                time.sleep(0.001)
            t0 = time.perf_counter_ns()
            base = counter[0]
            for _ in range(iters):
                sem.acquire()
                submit_batch()
            for _ in range(args.outstanding):
                sem.acquire()  # drain
            ms = (time.perf_counter_ns() - t0) / 1e6
            emit(mode, nb, iters, iters * k, ms)

        elif mode == "pyrate":
            sem = threading.Semaphore(args.window)
            rel = sem.release
            for _ in range(args.warmup):
                putc_once(OFF_FWD, nb)
            t0 = time.perf_counter_ns()
            for _ in range(iters):
                sem.acquire()
                engine.submit_write(handle, OFF_FWD, nb, None, peer_desc,
                                    OFF_FWD, rel, on_error)
            for _ in range(args.window):
                sem.acquire()  # drain
            ms = (time.perf_counter_ns() - t0) / 1e6
            emit(mode, nb, iters, iters, ms)

        elif mode == "latload":
            k = args.bg_pages
            idx = PageIndices(list(range(k)))
            bg_stop = threading.Event()
            bg_batches = [0]

            def bg_loop() -> None:
                bsem = threading.Semaphore(2)

                def bdone() -> None:
                    bg_batches[0] += 1
                    bsem.release()

                while not bg_stop.is_set():
                    bsem.acquire()
                    if bg_stop.is_set():  # woken by the drain of the last batch
                        bsem.release()
                        break
                    engine.submit_paged_writes(nb, handle, idx, nb, OFF_BG,
                                               peer_desc, idx, nb, OFF_BG, None,
                                               bdone, on_error)
                for _ in range(2):
                    bsem.acquire()

            bg = threading.Thread(target=bg_loop, daemon=True)
            bt0 = time.perf_counter_ns()
            bg.start()
            time.sleep(0.2)  # let the flood establish
            samples = np.empty(args.probe_iters, dtype=np.int64)
            for i in range(args.probe_iters):
                imm_expect[0] = i + 1
                imm_seen.clear()
                t0 = time.perf_counter_ns()
                engine.submit_write(handle, OFF_FWD, nb, i + 1, peer_desc,
                                    OFF_FWD, _noop, on_error)
                imm_seen.wait()
                samples[i] = time.perf_counter_ns() - t0
            bg_stop.set()
            bg.join()
            bms = (time.perf_counter_ns() - bt0) / 1e6
            bg_mmps = bg_batches[0] * k / (bms * 1e3)
            ms = float(samples.sum()) / 1e6
            emit(mode, nb, args.probe_iters, args.probe_iters, ms, samples,
                 bg_ctas=1, bg_mmps=bg_mmps)

        # tell the target to stop replying (rtt/latload; harmless otherwise)
        engine.submit_imm(STOP_IMM, peer_desc, _noop, on_error)

    else:  # rank 1: reply via imm callback until STOP
        stop_seen.wait(timeout=1800)

    barrier(f"done_{mode}")

    # ---- validation ----
    if RANK == 1:
        if mode in ("putc", "issue", "pyrate"):
            validate(mode, buf, [(OFF_FWD, nb)])
        elif mode == "rtt":
            validate(mode, buf, [(OFF_FWD, nb)])
        elif mode == "msgrate":
            validate(mode, buf, [(OFF_PAGED, args.pages * nb)])
        elif mode == "latload":
            validate(mode, buf, [(OFF_FWD, nb), (OFF_BG, args.bg_pages * nb)])
    else:
        if mode in ("rtt", "latload"):
            validate(mode, buf, [(OFF_REV, nb)])
    barrier(f"valid_{mode}")
    engine.stop()


if __name__ == "__main__":
    main()
