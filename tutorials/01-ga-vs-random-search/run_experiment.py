"""
Run the comparison: GASearchCV vs RandomizedSearchCV vs baseline.

This script is what produced the numbers in
tutorials/01-ga-vs-random-search/README.md. Keep it deterministic so the
README stays accurate.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import loguniform, randint, uniform
from xgboost import XGBClassifier

from sklearn_genetic import GASearchCV
from sklearn_genetic.space import Continuous, Integer

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

OUT = Path(__file__).resolve().parent / "results.json"


def build_data():
    X, y = make_classification(
        n_samples=1500,
        n_features=20,
        n_informative=8,
        n_redundant=4,
        n_clusters_per_class=2,
        class_sep=0.7,
        flip_y=0.06,
        random_state=RANDOM_STATE,
    )
    return train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
    )


def make_estimator():
    return XGBClassifier(
        tree_method="hist",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


PARAM_GRID = {
    "n_estimators":     Integer(50, 350),
    "max_depth":        Integer(2, 10),
    "min_child_weight": Integer(1, 12),
    "subsample":        Continuous(0.5, 1.0),
    "colsample_bytree": Continuous(0.4, 1.0),
    "learning_rate":    Continuous(0.01, 0.3, distribution="log-uniform"),
    "gamma":            Continuous(1e-4, 1.0, distribution="log-uniform"),
}

SCIKIT_DIST = {
    "n_estimators":     randint(50, 351),
    "max_depth":        randint(2, 11),
    "min_child_weight": randint(1, 13),
    "subsample":        uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.4, 0.6),
    "learning_rate":    loguniform(0.01, 0.3),
    "gamma":            loguniform(1e-4, 1.0),
}


def evaluate(name, est, X_test, y_test):
    proba = est.predict_proba(X_test)[:, 1]
    pred = est.predict(X_test)
    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "params": _params_of(est),
    }


def _params_of(est):
    """Extract the chosen hyperparameters for reporting."""
    clf = est
    if hasattr(clf, "best_params_"):
        return {k: (int(v) if isinstance(v, (np.integer,)) else
                    round(float(v), 6) if hasattr(v, "item") else v)
                for k, v in clf.best_params_.items()}
    return {}


def main():
    X_train, X_test, y_train, y_test = build_data()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    results = {"dataset": {"train": list(X_train.shape), "test": list(X_test.shape)}}

    # Baseline
    base = make_estimator().fit(X_train, y_train)
    base_metrics = evaluate("baseline", base, X_test, y_test)
    results["baseline"] = base_metrics

    # RandomizedSearchCV — 40 candidates
    t0 = time.perf_counter()
    rs = RandomizedSearchCV(
        make_estimator(),
        param_distributions=SCIKIT_DIST,
        n_iter=40,
        cv=cv,
        scoring="accuracy",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=0,
        refit=True,
    )
    rs.fit(X_train, y_train)
    rs_metrics = evaluate("random", rs, X_test, y_test)
    rs_metrics["seconds"] = round(time.perf_counter() - t0, 1)
    rs_metrics["best_params_"] = _params_of(rs)
    results["randomized"] = rs_metrics

    # GASearchCV — population 20, 10 generations (= 40 evaluations × 3 folds)
    t0 = time.perf_counter()
    ga = GASearchCV(
        estimator=make_estimator(),
        cv=cv,
        scoring="accuracy",
        param_grid=PARAM_GRID,
        population_size=20,
        generations=10,
        tournament_size=3,
        elitism=True,
        n_jobs=1,
        verbose=False,
        random_state=RANDOM_STATE,
    )
    ga.fit(X_train, y_train)
    ga_metrics = evaluate("ga", ga, X_test, y_test)
    ga_metrics["seconds"] = round(time.perf_counter() - t0, 1)
    ga_metrics["best_params_"] = _params_of(ga)
    results["genetic"] = ga_metrics

    # Pretty summary
    print("\n== Test-set metrics ==")
    for key in ("baseline", "randomized", "genetic"):
        m = results[key]
        print(f"{m['name']:<10}  acc={m['accuracy']:.4f}  "
              f"bal_acc={m['balanced_accuracy']:.4f}  "
              f"roc_auc={m['roc_auc']:.4f}  "
              f"{'time=' + str(m.get('seconds', 0)) + 's' if 'seconds' in m else ''}")

    OUT.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
