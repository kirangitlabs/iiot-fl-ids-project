---
name: evaluation-explain
description: Use for model evaluation and SHAP explainability.
---
- Report macro-F1, per-class precision and recall, confusion matrix and false positive rate. Do not rely on accuracy.
- Treat near-perfect scores as a reason to check leakage.
- Use the test set only for final evaluation.
- Run SHAP on a small background sample and save plots under reports/.
