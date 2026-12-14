#!/usr/bin/env python3
"""bench_lof_env.py -- time outsemble's brute-force LOF batch under an
interpreter, on a saved feature array, to compare numpy versions / blocks.

  python bench_lof_env.py /tmp/feats753.npz 500 8 32
"""
import sys
import time

import numpy as np

try:
    from outsemble import axo as O
except ImportError:
    sys.path.append(
        "/home/xwj/data/work/pyenv311/lib/python3.11/site-packages")
    from outsemble import axo as O


def main():
    path, n, *blocks = sys.argv[1:]
    n = int(n)
    d = np.load(path)
    feats = np.stack([d["q"], d["devi"]], -1)[:n]
    print("env numpy=%s python=%s genes=%d" % (np.__version__,
          sys.version.split()[0], n))
    for B in [int(b) for b in blocks]:
        t0 = time.perf_counter()
        out = np.empty(feats.shape[:2])
        for s in range(0, n, B):
            e = min(s + B, n)
            out[s:e] = O.lof_batch(feats[s:e], 20)
        dt = time.perf_counter() - t0
        print("  lof_block=%-4d %8.2f s  %6.2f ms/gene  -> 8719 genes %6.0f s"
              % (B, dt, 1000 * dt / n, 8719 * dt / n))


if __name__ == "__main__":
    main()
