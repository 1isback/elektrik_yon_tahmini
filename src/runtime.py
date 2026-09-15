"""Machine-specific runtime setup. Call setup_threads() at the very top of
every training/inference script, BEFORE importing numpy/scipy/sklearn/
lightgbm -- those libraries read the OMP_NUM_THREADS-family env vars once
at import time, so setting them any later has no effect.

Target machine: Intel i5-12450H (4 P-core + 4 E-core, 12 logical threads
via hyperthreading on the P-cores), 16 GB RAM, no GPU, Windows 11 -- and
the same machine also runs a FastAPI inference service.

Why 8 threads, not 12: this is a hybrid P-core/E-core CPU. A thread pool
sized to the full logical count makes every parallel region wait on the
slowest lane -- the E-cores are meaningfully slower than the P-cores, so
BLAS/OpenMP kernels sized to 12 threads spend part of every batch with
P-cores idle, waiting for E-cores to catch up, and end up SLOWER than a
smaller pool that only asks the P-cores to work. 8 leaves headroom for the
inference service running alongside training on the same box. See FAZ 4's
6/8/10-thread comparison (results/thread_bench.csv) for the measured
optimum on this specific machine -- re-run that if the target machine
changes.
"""

from __future__ import annotations

import os


def setup_threads(n: int = 8) -> int:
    os.environ["OMP_NUM_THREADS"] = str(n)
    os.environ["MKL_NUM_THREADS"] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(n)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    return n
