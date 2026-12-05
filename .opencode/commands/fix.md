---
description: Fix problems until the project runs
agent: build
---
Read docs/STATUS.md and docs/AUDIT.md. First list a short fix plan.
Then fix blockers one at a time, in this order: environment and requirements, imports and paths, data pipeline, training, federated run, evaluation, dashboard.
After each fix, run a command that proves it. Use a small data sample for quick runs.
Ask before deleting files, changing the dataset or replacing the model design.
Update docs/STATUS.md. $ARGUMENTS
