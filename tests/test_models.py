"""Unit tests for supervised ML hyperparameter tuning."""

from src.evaluate_models import compare_sgd_learning_rates, tune_logistic_regression


def test_tune_logistic_regression_high_auc() -> None:
    metrics = tune_logistic_regression(random_state=42)
    assert metrics.roc_auc >= 0.95
    assert metrics.f1 >= 0.90


def test_compare_sgd_learning_rates_converges() -> None:
    results = compare_sgd_learning_rates(learning_rates=(0.001, 0.01), random_state=42)
    assert len(results) == 2
    assert all(rmse < 1.5 for rmse in results.values())
