---
description: Audit the repository and report what is built
agent: build
---
Audit this repository. Do not change source code. Only write files under docs/.
Skip datasets, model weights, logs, caches and virtual environments (list names and sizes only).
For each stage (data loading, preprocessing, model, centralized training, federated training, evaluation, SHAP, dashboard, tests) mark: Working, Partial, Broken or Missing, with file paths as evidence.
Mark something Working only if you ran it successfully. Otherwise say "not verified".
Check for data leakage, a real FedProx proximal term in client training, hardcoded paths, missing dependencies and exposed secrets.
Write docs/AUDIT.md (findings by severity), docs/STATUS.md (short table and next step) and docs/ARCHITECTURE.md.
