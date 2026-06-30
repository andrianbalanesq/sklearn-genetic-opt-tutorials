"""Build tutorials/01-ga-vs-random-search/01_ga_vs_random_search.ipynb from
the README's code blocks, so the notebook and the README stay aligned.
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
from nbformat.v4 import (
    new_code_cell,
    new_markdown_cell,
    new_notebook,
    new_output,
)

HERE = Path(__file__).resolve().parent

# Each entry: (kind, source) where kind is 'md' or 'code'.
SECTIONS: list[tuple[str, str]] = [
    ("md", """# GASearchCV vs RandomizedSearchCV: when evolutionary search pays off

A short, reproducible comparison on noisy synthetic data showing what
evolutionary search buys you over random search at the same compute budget —
and when it's not worth it.

Companion to the [README.md](README.md) in this folder. The cells below
reproduce the numbers in the README from scratch."""),

    ("md", """## Prerequisites

```bash
pip install "scikit-learn>=1.5" "sklearn-genetic-opt>=0.13" xgboost scipy
```"""),

    ("md", """## The dataset"""),

    ("code", """import warnings

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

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
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=RANDOM_STATE
)
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
print(f"train={X_train.shape}  test={X_test.shape}")"""),

    ("md", """## The shared search space"""),

    ("code", """from sklearn_genetic.space import Continuous, Integer

PARAM_GRID = {
    "n_estimators":     Integer(50, 350),
    "max_depth":        Integer(2, 10),
    "min_child_weight": Integer(1, 12),
    "subsample":        Continuous(0.5, 1.0),
    "colsample_bytree": Continuous(0.4, 1.0),
    "learning_rate":    Continuous(0.01, 0.3, distribution="log-uniform"),
    "gamma":            Continuous(1e-4, 1.0, distribution="log-uniform"),
}"""),

    ("md", """## Baseline: XGBoost with defaults"""),

    ("code", """from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

base = XGBClassifier(
    tree_method="hist", eval_metric="logloss",
    random_state=RANDOM_STATE, n_jobs=1,
).fit(X_train, y_train)

def metrics(est, name):
    proba = est.predict_proba(X_test)[:, 1]
    pred  = est.predict(X_test)
    return {
        "name": name,
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    }

print(metrics(base, "baseline"))"""),

    ("md", """## Random search baseline"""),

    ("code", """from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV

SK_DIST = {
    "n_estimators":     randint(50, 351),
    "max_depth":        randint(2, 11),
    "min_child_weight": randint(1, 13),
    "subsample":        uniform(0.5, 0.5),
    "colsample_bytree": uniform(0.4, 0.6),
    "learning_rate":    loguniform(0.01, 0.3),
    "gamma":            loguniform(1e-4, 1.0),
}

rs = RandomizedSearchCV(
    XGBClassifier(tree_method="hist", eval_metric="logloss",
                  random_state=RANDOM_STATE, n_jobs=1),
    param_distributions=SK_DIST,
    n_iter=40, cv=cv, scoring="accuracy",
    random_state=RANDOM_STATE, n_jobs=1, refit=True,
).fit(X_train, y_train)

print(metrics(rs, "randomized"))"""),

    ("md", """## Genetic search"""),

    ("code", """from sklearn_genetic import GASearchCV

ga = GASearchCV(
    estimator=XGBClassifier(tree_method="hist", eval_metric="logloss",
                            random_state=RANDOM_STATE, n_jobs=1),
    cv=cv,
    scoring="accuracy",
    param_grid=PARAM_GRID,
    population_size=20,
    generations=10,
    tournament_size=3,
    elitism=True,
    n_jobs=1,
    random_state=RANDOM_STATE,
).fit(X_train, y_train)

print(metrics(ga, "ga"))"""),

    ("md", """## Head-to-head"""),

    ("code", """import pandas as pd

rows = [
    metrics(base, "XGBoost defaults"),
    metrics(rs,   "RandomizedSearchCV (40)"),
    metrics(ga,   "GASearchCV (pop 20, gen 10)"),
]
df = pd.DataFrame(rows).set_index("name")
df"""),
]


def build():
    nb = new_notebook()
    cells = []
    for kind, src in SECTIONS:
        if kind == "md":
            cells.append(new_markdown_cell(src))
        else:
            cells.append(new_code_cell(src))
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.13",
            "mimetype": "text/x-python",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "pygments_lexer": "ipython3",
            "nbconvert_exporter": "python",
            "file_extension": ".py",
        },
    }

    out = HERE / "01_ga_vs_random_search.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    build()
