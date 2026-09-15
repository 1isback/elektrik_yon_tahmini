"""FAZ 6: MLP via sklearn (no PyTorch needed). This model's job is to try
to beat FAZ 5's LightGBM reference -- on this size of tabular data,
gradient boosting usually wins, so a loss here is an expected outcome,
not a bug.

QuantileTransformer(output_distribution="normal") is used instead of
StandardScaler because several engineered columns (NetTalimat
derivatives, deviation/rolling-std features) are heavy-tailed;
StandardScaler doesn't suppress those tails and destabilizes MLP
training.

MLPClassifier has no class_weight param, but DOES accept sample_weight
(verified: `inspect.signature(MLPClassifier.fit)` -> `(self, X, y,
sample_weight=None)`) -- so class balance is handled by passing
sklearn.utils.class_weight.compute_sample_weight("balanced", y_train)
through the pipeline, not by oversampling (banned by project rules).

No Optuna pruner here (unlike FAZ 5): MLPClassifier's own early_stopping
already caps epochs per trial, and the FAZ 6 brief doesn't call for one
the way FAZ 5 explicitly does for LightGBM.

CLI:
    python -m src.train_mlp
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import optuna
from optuna.samplers import TPESampler
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from sklearn.utils.class_weight import compute_sample_weight

from src.data_io import load_verified
from src.runtime import setup_threads
from src.splits import walk_forward_splits, validate_splits
from src.tracking import init_experiment, log_standard_params

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

STORAGE = "sqlite:///studies/mlp_v1.db"
STUDY_NAME = "mlp_v1"
TARGET_COL = "target_direction_binary"
N_THREADS = 8
N_TRIALS = 40
MAX_ITER = 500

HIDDEN_LAYER_CHOICES = {
    "128": (128,),
    "256": (256,),
    "256_128": (256, 128),
    "512_256": (512, 256),
    "256_128_64": (256, 128, 64),
}


def _fit_fold(params: dict, X, y, train_idx, val_idx):
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx, TARGET_COL], y.loc[val_idx, TARGET_COL]

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("qt", QuantileTransformer(output_distribution="normal")),
        ("clf", MLPClassifier(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            alpha=params["alpha"],
            learning_rate_init=params["learning_rate_init"],
            batch_size=params["batch_size"],
            early_stopping=True,
            n_iter_no_change=15,
            max_iter=MAX_ITER,
            random_state=42,
        )),
    ])
    sample_weight = compute_sample_weight("balanced", y_train)
    pipe.fit(X_train, y_train, clf__sample_weight=sample_weight)
    pred = pipe.predict(X_val)
    return pipe, balanced_accuracy_score(y_val, pred)


def make_objective(X, y, folds):
    def objective(trial: optuna.Trial) -> float:
        hidden_key = trial.suggest_categorical("hidden_layer_sizes", list(HIDDEN_LAYER_CHOICES.keys()))
        params = dict(
            hidden_layer_sizes=HIDDEN_LAYER_CHOICES[hidden_key],
            alpha=trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            learning_rate_init=trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
            batch_size=trial.suggest_categorical("batch_size", [128, 256, 512]),
        )
        fold_scores = []
        for train_idx, val_idx in folds:
            _pipe, bacc = _fit_fold(params, X, y, train_idx, val_idx)
            fold_scores.append(bacc)
        return float(np.mean(fold_scores))

    return objective


def run() -> tuple[optuna.Study, str, str]:
    n_threads = setup_threads(N_THREADS)
    X, x_version, x_hash = load_verified("features_X.parquet")
    y, y_version, _ = load_verified("targets_y.parquet")
    assert x_version == y_version
    X = X.set_index("Datetime").sort_index()
    y = y.set_index("Datetime").sort_index()
    folds, test_idx = walk_forward_splits(X.index)
    validate_splits(folds, test_idx)

    Path("studies").mkdir(exist_ok=True)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        load_if_exists=True,
        direction="maximize",
        sampler=TPESampler(seed=42),
    )
    n_done = len([t for t in study.trials if t.state.is_finished()])
    remaining = max(0, N_TRIALS - n_done)
    logger.info("Study %s: %d/%d trials already done, running %d more", STUDY_NAME, n_done, N_TRIALS, remaining)

    init_experiment()
    import mlflow
    with mlflow.start_run(run_name="train_mlp_optuna"):
        log_standard_params(x_version, x_hash, n_threads, {"n_folds": len(folds), "embargo_hours": 240, "test_frac": 0.15})
        if remaining > 0:
            study.optimize(make_objective(X, y, folds), n_trials=remaining, show_progress_bar=True)
        mlflow.log_metric("best_balanced_accuracy", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

    return study, x_version, x_hash


if __name__ == "__main__":
    study, x_version, x_hash = run()

    Path("results").mkdir(exist_ok=True)
    trials_df = study.trials_dataframe()
    trials_df.to_csv("results/mlp_v1.csv", index=False)
    print(f"\nWrote results/mlp_v1.csv ({len(trials_df)} trials)")
    print(f"Best value (mean balanced_accuracy across 5 folds): {study.best_value:.4f}")
    print(f"Best params: {study.best_params}")

    print("\nReminder: commit the study DB and results:")
    print('  git add studies/mlp_v1.db results/mlp_v1.csv && git commit -m "..."')
