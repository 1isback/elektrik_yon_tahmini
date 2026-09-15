"""MLflow experiment tracking, local file-backed (mlruns/, gitignored --
this machine only, not transferred with the data or committed).

Every training run must log a standard provenance block so a result can
always be traced back to the exact data version and machine that produced
it -- see log_standard_params(). mlruns/ is the queryable/UI record;
each training script (src/baselines.py, src/train_lgbm.py, ...)
ADDITIONALLY exports its own results/*.csv, which IS committed, so the
result history survives independently of the local mlruns/ folder and is
git-diffable.
"""

from __future__ import annotations

import os
import platform
import sys

# This MLflow version puts its plain-filesystem backend ("./mlruns") into
# maintenance mode and raises unless this is set -- opting in deliberately
# here since a local file store (no server, nothing to run) is exactly
# what this project wants, and the maintenance-mode warning is about
# MLflow's own future feature development, not a sign the store is broken.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
# This session's PATH doesn't include git.exe (a known environment quirk,
# unrelated to MLflow) -- silence GitPython's noisy per-import warning
# about it rather than have every training run print a wall of text.
os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import lightgbm
import mlflow
import numpy as np
import sklearn

EXPERIMENT_NAME = "yal_yat_tahmini"


def init_experiment(name: str = EXPERIMENT_NAME) -> None:
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(name)


def log_standard_params(data_version: str, data_sha256: str, n_threads: int, split_config: dict) -> None:
    """Call once per run, right after mlflow.start_run(). split_config is a
    flat dict describing the split in use (e.g. {"n_folds": 5, "embargo_hours":
    240, "test_frac": 0.15}) -- logged as split_<key> params.
    """
    mlflow.log_params({
        "data_version": data_version,
        "data_sha256_short": data_sha256[:16],
        "machine": platform.node(),
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lightgbm.__version__,
        "numpy_version": np.__version__,
        "n_threads": n_threads,
        **{f"split_{k}": v for k, v in split_config.items()},
    })
