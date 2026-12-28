# 6-Model v2 Comparison (66 Leak-Fixed Features)

All metrics are read directly from saved files under `outputs/results_v2/` (no retraining).
Evaluated on the same 389,090 held-out test rows.

| Model | Method | Class Weights | Accuracy | Macro F1 | False Alarm Rate (FPR) | Detection Rate (TPR) | Missed Attack Rate (FNR) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest v2 | Tree ensemble (centralized) | `balanced` | 0.9805 | 0.9311 | 0.000032 | 0.991957 | 0.008043 |
| Logistic Regression v2 | Linear (centralized) | `sqrt_balanced_cap_10.0` | 0.8495 | 0.4795 | 0.050296 | 0.749324 | 0.250676 |
| CNN-1D v2 | Deep learning (centralized) | `sqrt_balanced_cap_10.0` | 0.6371 | 0.3350 | 0.314649 | 0.949169 | 0.050831 |
| GRU-only v2 | Deep learning (centralized) | `sqrt_balanced_cap_10.0` | 0.9156 | 0.6380 | 0.016897 | 0.953282 | 0.046718 |
| Centralized CNN-GRU v2 | Hybrid DL (centralized) | `sqrt_balanced_cap_10.0` | 0.9321 | 0.7433 | 0.005748 | 0.953309 | 0.046691 |
| Federated CNN-GRU v2 (FedAvg 4c×20r) | Hybrid DL (simulated FedAvg) | `sqrt_balanced_cap_10.0` | 0.9108 | 0.6343 | 0.025664 | 0.955590 | 0.044410 |

**Methodological notes:**
- **Random Forest v2** is a centralized tree ensemble trained with scikit-learn `balanced` class weights.
- **Centralized CNN-GRU v2** is trained centrally with full-batch visibility per epoch using `sqrt_balanced_cap_10.0` class weights (best epoch selected by validation macro F1).
- **Federated CNN-GRU v2** uses simulated sequential FedAvg (`mu=0.0`, 4 IID clients, 20 rounds, 1 local epoch, fresh model/optimizer per client per round) with `sqrt_balanced_cap_10.0` class weights (best round selected by validation macro F1).
- **Logistic Regression v2**, **CNN-1D v2**, and **GRU-only v2** all use `sqrt_balanced_cap_10.0` class weights.
