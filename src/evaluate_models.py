"""Supervised ML hyperparameter tuning and binary classification benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression, SGDRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ClassificationMetrics:
    """Binary classification metrics summary."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    best_c: float


def tune_logistic_regression(random_state: int = 42) -> ClassificationMetrics:
    """Run GridSearchCV on LogisticRegression over the Breast Cancer dataset."""
    data = load_breast_cancer()
    x_train, x_test, y_train, y_test = train_test_split(
        data.data, data.target, test_size=0.2, random_state=random_state, stratify=data.target
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    grid = GridSearchCV(
        pipe,
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        cv=5,
        scoring="roc_auc",
    )
    grid.fit(x_train, y_train)
    best_model = grid.best_estimator_
    preds = best_model.predict(x_test)
    probs = best_model.predict_proba(x_test)[:, 1]

    return ClassificationMetrics(
        accuracy=float(accuracy_score(y_test, preds)),
        precision=float(precision_score(y_test, preds)),
        recall=float(recall_score(y_test, preds)),
        f1=float(f1_score(y_test, preds)),
        roc_auc=float(roc_auc_score(y_test, probs)),
        best_c=float(grid.best_params_["clf__C"]),
    )


def compare_sgd_learning_rates(
    learning_rates: tuple[float, ...] = (0.0005, 0.01, 0.05),
    random_state: int = 42,
) -> dict[float, float]:
    """Compare RMSE across learning rates for SGDRegressor on synthetic linear data."""
    import numpy as np

    rng = np.random.default_rng(random_state)
    x = rng.uniform(0.0, 10.0, size=(300, 2))
    y = 3.5 * x[:, 0] - 1.2 * x[:, 1] + rng.normal(0.0, 0.5, size=300)
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=random_state)

    results: dict[float, float] = {}
    for eta in learning_rates:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", SGDRegressor(eta0=eta, learning_rate="constant", max_iter=1000, random_state=random_state)),
            ]
        )
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)
        results[eta] = float(root_mean_squared_error(y_test, preds))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Supervised ML hyperparameter benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    clf_metrics = tune_logistic_regression(random_state=args.seed)
    print(
        f"LogisticRegression (best C={clf_metrics.best_c}): "
        f"acc={clf_metrics.accuracy:.4f} | f1={clf_metrics.f1:.4f} | roc_auc={clf_metrics.roc_auc:.4f}"
    )
    sgd_results = compare_sgd_learning_rates(random_state=args.seed)
    for eta, rmse in sgd_results.items():
        print(f"SGDRegressor (eta0={eta}): RMSE={rmse:.4f}")


if __name__ == "__main__":
    main()
