# ML Baselines Results

Results copied from `outputs/runs/ml_baselines_20261226T203631Z/` (run on branch `final`, commit `e2176ecb47ce98973b881ae70dc30b91507cc1cf`).

- **Models:** Logistic Regression (`max_iter=1000`, `class_weight="balanced"`, `seed=42`) and Random Forest (`n_estimators=100`, `class_weight="balanced"`, `seed=42`).
- **Dataset split:** `train_final_indices.pkl` (`1,245,087` rows) and `test_indices.pkl` (`389,090` rows), `88` features, `15` classes.
- **Note on convergence:** **Logistic Regression did not converge at `max_iter=1000`** (`ConvergenceWarning: lbfgs failed to converge (status=1): STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT.`). Random Forest completed without convergence warnings.

## Files
- `metrics.json`
- `logistic_regression_classification_report.txt`
- `logistic_regression_confusion_matrix.png`
- `random_forest_classification_report.txt`
- `random_forest_confusion_matrix.png`
