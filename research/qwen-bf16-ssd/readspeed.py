#!/usr/bin/env python3
"""Sequential read speed of the volume holding the weights, three ways a runtime can read them:

  nocache   F_NOCACHE preads of BLOCK bytes from T threads (a streaming engine's read path; no page cache)
  buffered  plain preads through the page cache, one thread (what a non-mmap loader does)
  mmap      first touch of every 16 KiB page of a mapping, in order (llama.cpp's mmap decode: page faults,
            no read-ahead hint)

Each test reads its own file, so no test reads bytes an earlier one left in the page cache. The `nocache` tests run
first; the buffered and mmap tests leave their bytes in the page cache. Run it on files not read since they were
written (or after a reboot), so the first read of every file comes from the drive.

Usage: readspeed.py OUT.json FILE [FILE ...]   (at least 6 files of >= 2 GiB; each test reads LIMIT bytes)
"""
import fcntl
import json
import mmap
import os
import sys
import threading
import time

F_NOCACHE = 48
MiB, GiB = 1 << 20, 1 << 30
LIMIT = int(os.environ.get("MF_READ_LIMIT_GIB", 2)) * GiB


def nocache(path: str, block: int, threads: int) -> dict:
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    size = min(os.fstat(fd).st_size, LIMIT)
    nblocks = (size + block - 1) // block
    nxt, lock, total = [0], threading.Lock(), [0]

    def worker():
        while True:
            with lock:
                i = nxt[0]
                nxt[0] += 1
            if i >= nblocks:
                return
            n = len(os.pread(fd, block, i * block))
            with lock:
                total[0] += n

    t = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(threads)]
    for th in ts:
        th.start()
    for th in ts:
        th.join()
    dt = time.perf_counter() - t
    os.close(fd)
    return {"mode": "nocache", "block_mib": block / MiB, "threads": threads, "bytes": total[0], "s": round(dt, 2),
            "gb_per_s": round(total[0] / dt / 1e9, 3)}


def buffered(path: str, block: int) -> dict:
    fd = os.open(path, os.O_RDONLY)
    size, off = min(os.fstat(fd).st_size, LIMIT), 0
    t = time.perf_counter()
    while off < size:
        off += len(os.pread(fd, block, off))
    dt = time.perf_counter() - t
    os.close(fd)
    return {"mode": "buffered", "block_mib": block / MiB, "threads": 1, "bytes": off, "s": round(dt, 2), "gb_per_s": round(off / dt / 1e9, 3)}


def mmap_touch(path: str) -> dict:
    fd = os.open(path, os.O_RDONLY)
    size = min(os.fstat(fd).st_size, LIMIT)
    m = mmap.mmap(fd, size, prot=mmap.PROT_READ)
    page = 16 * 1024
    t = time.perf_counter()
    s = 0
    for off in range(0, size, page):
        s += m[off]
    dt = time.perf_counter() - t
    m.close()
    os.close(fd)
    return {"mode": "mmap", "block_mib": page / MiB, "threads": 1, "bytes": size, "s": round(dt, 2), "gb_per_s": round(size / dt / 1e9, 3)}


if __name__ == "__main__":
    out, files = sys.argv[1], sys.argv[2:]
    plan = [lambda f: nocache(f, 8 * MiB, 1), lambda f: nocache(f, 1 * MiB, 1), lambda f: nocache(f, 4 * MiB, 4),
            lambda f: nocache(f, 1 * MiB, 8), lambda f: buffered(f, 8 * MiB), lambda f: mmap_touch(f)]
    if len(files) < len(plan):
        sys.exit(f"need {len(plan)} files, one per test")
    res = []
    for test, f in zip(plan, files):
        r = test(f) | {"file": os.path.basename(f)}
        print(json.dumps(r), flush=True)
        res.append(r)
    st = os.statvfs(files[0])
    with open(out, "w") as fh:
        json.dump({"limit_gib_per_test": LIMIT / GiB, "fs_block": st.f_bsize, "tests": res}, fh, indent=2)
