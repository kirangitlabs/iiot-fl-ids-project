---
name: model-training
description: Use for baselines and centralized CNN-GRU training.
---
- Train a simple baseline (e.g. Random Forest) and a centralized CNN-GRU.
- Use seeds, early stopping and a saved config.
- Tune on validation data only.
- Record parameter count, model size, training time and inference latency to support the "lightweight" claim.
- Save the model together with its preprocessing objects.
