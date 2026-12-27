# Federated CNN-GRU Results — FedAvg (4 clients × 10 rounds × 1 epoch)

Results copied from `outputs/runs/fedavg_4c_10r_1e/` (no model weights committed).

## Settings
- **Algorithm:** FedAvg (`proximal_mu = 0.0`)
- **Architecture:** `cnn_gru` (`35,471` parameters)
- **Clients / rounds / local epochs:** `4` IID clients (`min_available/fit/evaluate = 4`), `10` rounds, `1` local epoch
- **Execution:** `ray_num_cpus = 2`, `client_num_cpus = 2` (Ray initialized with 4 CPUs, up to 2 concurrent client actors)
- **Batch size / class weights / seed:** `batch_size = 128`, balanced class weights (`use_class_weights = true`), `seed = 42`
- **Data split:** `train_final_indices.pkl` (`1,245,087` rows), `validation_indices.pkl` (`311,272` rows), `test_indices.pkl` (`389,090` rows), `88` features, `15` classes
- **Training time:** `6101.13s` (~101.7 min); zero errors, zero Ray actor failures

## Comparison with Saved 2-Client FedAvg Run (`outputs/results/`)

| Metric | Old FedAvg (2c × 5r) | New FedAvg (4c × 10r) | Centralized CNN-GRU |
|---|---:|---:|---:|
| **Accuracy** | 0.8861 | 0.8834 | 0.9564 |
| **Macro F1** | 0.5261 | 0.5172 | 0.8075 |
| **Weighted F1** | 0.8829 | 0.8779 | 0.9540 |
| **Macro Recall** | 0.6073 | 0.5842 | 0.8333 |
| **Loss** | 0.2291 | 0.2113 | 0.0995 |
| **Training Time (s)** | 4757.61 | 6101.13 | 898.11 |

## Weak Classes (4c × 10r Recall)
- `Ransomware`: `0.0000` (support `1,938`; dropped from `0.5320` in 2c × 5r)
- `DDoS_ICMP`: `0.0015` (support `13,588`; dropped from `0.3259` in 2c × 5r)
- `SQL_injection`: `0.0063` (support `10,165`; was `0.0000` in 2c × 5r)
- `Port_Scanning`: `0.1319` (support `3,995`; dropped from `0.3437` in 2c × 5r)
- `XSS`: `0.4064` (support `3,014`; improved from `0.0484` in 2c × 5r)
- `Password`: `0.4249` (support `9,987`; improved from `0.0464` in 2c × 5r)

## Files
- `metrics.json`
- `classification_report.txt`
- `confusion_matrix.csv`
- `confusion_matrix.png`
- `federated_history.csv`
- `run_manifest.json`
