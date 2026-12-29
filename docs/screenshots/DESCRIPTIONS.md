# Dashboard Screenshots

Screenshots captured from the current `final` branch (66 features, simulated FedAvg 4 clients × 20 rounds, `sqrt` class weights capped at 10).

| File | Page | What it shows |
| --- | --- | --- |
| `01_project_overview.png` | Project Overview | Project title, concise description and privacy scope, dataset summary (1,945,449 rows, 1,556,359 train, 389,090 test, 66 features, 15 classes), class mapping expander, and class distribution chart. |
| `02_dataset_model_explorer.png` | Dataset & Model Explorer | Processed dataset preview (`1,945,449 × 67` including label), sample selector, and single-sample inspection. |
| `03_fl_vs_centralized.png` | FL vs. Centralized | 6-model comparison table (with Random Forest false alarm rate formatted as `0.0032%`) and test accuracy / macro F1 comparison chart. |
| `04_live_prediction.png` | Live Prediction | 46 required raw columns, 66 model features, 15 classes, Centralized CNN-GRU selected (with Federated CNN-GRU selectable), uploaded `data/demo_mixed_classes_v2.csv`, and prediction summary (34 rows: 8 Normal, 26 Attack). |
| `05_explainability.png` | Explainability | Single-prediction SHAP view for test split position 0 (`DDoS_UDP`, confidence `1.0000`) using the persisted `(100, 66, 1)` background array. |
