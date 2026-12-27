# Dashboard Screenshot Descriptions

> **Honest Note on Saved Federated Results:** The saved federated model evaluated in these screenshots used **FedAvg** with **2 clients** and **5 rounds** (`federated_history.csv`), and it is **weaker** than the centralized CNN-GRU baseline across accuracy (`0.8861` vs `0.9564`), macro F1 (`0.5261` vs `0.8075`), and loss (`0.2291` vs `0.0995`), while taking longer to train (`4757.61 s` vs `898.11 s`). Any report text claiming federated learning matches or outperforms centralized learning—or describing the saved model as FedProx—would contradict these saved results.

---

## 1. Project Overview

### `01_overview_part1.png`
- **Figure title:** Figure 1a — SecureNet-IIoT Project Overview and Dataset Summary
- **What it shows:** Displays the main dashboard header, sidebar navigation across the 5 tabs, and the Project Overview introduction with headline dataset statistics. It summarizes the Edge-IIoTset benchmark split and feature/class counts used by both models.
- **Key numbers:** `15` classes, `88` features, `1,556,359` training samples, `389,090` test samples, `1,945,449` total samples.
- **Viva question:** *Why does the test set contain 389,090 samples?*
  - **Answer:** It is a fixed 20% hold-out split of the 1,945,449 total Edge-IIoTset rows (`389,090 / 1,945,449 ≈ 0.20`), saved in `test_indices.pkl` so centralized and federated models are evaluated on identical unseen data.

### `01_overview_part2.png`
- **Figure title:** Figure 1b — Class Mapping Expander and Start of Class Distribution
- **What it shows:** Shows the lower portion of the Overview header including the expandable class-mapping table and the top section of the class distribution bar chart. This maps integer class IDs (`0`–`14`) to human-readable IIoT attack names.
- **Key numbers:** `15` total classes (`0` through `14`); `1,945,449` total samples across all classes.
- **Viva question:** *Why is it important to save `class_mapping.json` alongside the trained models?*
  - **Answer:** It guarantees that integer predictions (`0`–`14`) map consistently to the same attack labels during evaluation, inference, and SHAP explanation.

### `01_overview_part3.png`
- **Figure title:** Figure 1c — Edge-IIoTset Class Distribution Chart
- **What it shows:** Displays the horizontal bar chart of sample counts per attack category in Edge-IIoTset. It visually highlights severe class imbalance between high-volume classes (e.g., Normal/DDoS) and minority attack classes.
- **Key numbers:** `15` attack/normal categories; `1,945,449` total rows.
- **Viva question:** *How does class imbalance affect evaluation metric selection?*
  - **Answer:** Overall accuracy is dominated by majority classes, so macro F1, macro precision, and macro recall are reported alongside accuracy to expose performance on rare attacks.

### `01_overview_part4.png`
- **Figure title:** Figure 1d — Federated Learning System Architecture Diagram
- **What it shows:** Shows the lower section of the Overview page containing the federated learning architecture diagram. It illustrates how local IIoT clients train on private data and exchange model updates with a central aggregation server without sharing raw traffic.
- **Key numbers:** Saved federated run used `2` clients and `5` communication rounds (`outputs/results/federated_history.csv`).
- **Viva question:** *What privacy benefit does this architecture provide over centralized training?*
  - **Answer:** Raw network-flow records stay on each client device; only model weight updates are sent to the server for aggregation.

---

## 2. Dataset & Model Explorer

### `02_dataset_explorer_part1.png`
- **Figure title:** Figure 2a — Dataset Preview and Shape Summary
- **What it shows:** Shows the top of the Dataset & Model Explorer tab with dataset dimension metrics and a preview table of processed rows. It lets users inspect the preprocessed features entering the models.
- **Key numbers:** `1,945,449` rows, `89` columns (`88` features + label), `15` classes.
- **Viva question:** *Why are there 89 columns when the model only uses 88 features?*
  - **Answer:** One column is the target `label`; the remaining 88 are the encoded and normalized input features.

### `02_dataset_explorer_part2.png`
- **Figure title:** Figure 2b — Feature List and Test Row Prediction
- **What it shows:** Shows the feature-list expander and the interactive test-split row selector with the model's prediction summary for row `0`. It displays the predicted class, true label, and prediction confidence.
- **Key numbers:** Test row index `0`; predicted class `DDoS_UDP`; true class `DDoS_UDP`; confidence `0.5072`.
- **Viva question:** *Why is a confidence of 0.5072 still considered a correct prediction?*
  - **Answer:** With 15 classes, `DDoS_UDP` has the highest predicted probability (`argmax`) and matches the ground-truth label, even though the model distributes remaining probability across other classes.

### `02_dataset_explorer_part3.png`
- **Figure title:** Figure 2c — Per-Class Prediction Probability Chart and Table
- **What it shows:** Displays the Vega bar chart of predicted probabilities across all 15 classes for test row `0`, followed by the probability table. Note: the long label `Vulnerability_scanner` is slightly truncated on the x-axis as `Vulnerability_sca...`.
- **Key numbers:** Top class `DDoS_UDP` with probability `0.5072` across `15` classes.
- **Viva question:** *How can we tell if a prediction is uncertain or borderline?*
  - **Answer:** When the top probability is close to the second-highest probability in the bar chart or table, the prediction has low margin and higher uncertainty.

---

## 3. FL vs. Centralized

### `03_fl_vs_centralized_part1.png`
- **Figure title:** Figure 3a — Centralized vs. Federated Metrics Comparison Table
- **What it shows:** Shows the top comparison table contrasting the saved Centralized CNN-GRU model against the saved Federated model (FedAvg, 2 clients, 5 rounds). Note: at 1280px viewport width, the rightmost column `Inference_Time_Seconds` is clipped (`Inference_T...`) and requires horizontal scrolling.
- **Key numbers (`outputs/results/comparison_table.csv`):**
  - **Centralized:** Accuracy `0.9564`, Macro Precision `0.8358`, Macro Recall `0.8333`, Macro F1 `0.8075`, Weighted F1 `0.9540`, Loss `0.0995`, Training Time `898.11 s`, Inference Time `41.78 s`, Latency `0.1074 ms/sample`, Model Size `0.4456 MB`.
  - **Federated (FedAvg, 2 clients, 5 rounds):** Accuracy `0.8861`, Macro Precision `0.5866`, Macro Recall `0.6073`, Macro F1 `0.5261`, Weighted F1 `0.8829`, Loss `0.2291`, Training Time `4757.61 s`, Inference Time `38.53 s`, Latency `0.0990 ms/sample`, Model Size `0.1675 MB`.
- **Viva question:** *Why is the saved federated model weaker than the centralized model?*
  - **Answer:** It was only trained with FedAvg across 2 clients for 5 communication rounds, which is insufficient to converge on minority attack classes (macro F1 `0.5261` vs `0.8075`).

### `03_fl_vs_centralized_part2.png`
- **Figure title:** Figure 3b — Model Size Comparison Table
- **What it shows:** Displays the compact model-size table comparing disk size and parameter count for Centralized and Federated models. Both share the exact same CNN-GRU architecture.
- **Key numbers (`outputs/results/model_size_comparison.csv`):**
  - Centralized: `0.4456 MB` (`0.4455718994140625 MB`), `35,471` parameters.
  - Federated: `0.1675 MB` (`0.16747283935546875 MB`), `35,471` parameters.
- **Viva question:** *Why do both models have the same 35,471 parameters but different file sizes on disk?*
  - **Answer:** The centralized `.h5` checkpoint stores optimizer state alongside weights, whereas the saved federated weights file stores only the model weights without optimizer state.

### `03_fl_vs_centralized_part3.png`
- **Figure title:** Figure 3c — Federated Convergence Plot Across 5 Rounds
- **What it shows:** Displays the round-by-round convergence line chart for the saved federated training run. It shows loss spiking at round 3 before dropping in rounds 4 and 5 as accuracy rises.
- **Key numbers (`outputs/results/federated_history.csv`):**
  - Round 1: centralized acc `0.7199`, loss `0.7582`
  - Round 2: centralized acc `0.7199`, loss `0.7550`
  - Round 3: centralized acc `0.7196`, loss `1.3388` (spike)
  - Round 4: centralized acc `0.8138`, loss `0.2917`
  - Round 5: centralized acc `0.8861`, loss `0.2291`
- **Viva question:** *What does the loss spike at round 3 suggest about federated training?*
  - **Answer:** Weight averaging (FedAvg) across non-identical client updates can temporarily destabilize convergence early in training before recovering in later rounds.

### `03_fl_vs_centralized_part4.png`
- **Figure title:** Figure 3d — Side-by-Side Confusion Matrices (Centralized vs. Federated)
- **What it shows:** Shows the 15×15 confusion matrices for both the Centralized and Federated models side by side. Note: individual cell counts are very small at this page width and hard to read without opening fullscreen.
- **Key numbers:** `15 × 15` classes evaluated on `389,090` test samples; Centralized accuracy `0.9564` vs Federated `0.8861`.
- **Viva question:** *What should a strong confusion matrix look like?*
  - **Answer:** High values concentrated along the main diagonal with minimal off-diagonal misclassifications, especially on minority attack rows.

### `03_fl_vs_centralized_part5.png`
- **Figure title:** Figure 3e — Lower Portion of Side-by-Side Confusion Matrices
- **What it shows:** Continuation scroll capture of the lower portion of the FL vs. Centralized confusion matrix section. No errors or missing files are shown.
- **Key numbers:** Same `15 × 15` matrices over `389,090` test samples.
- **Viva question:** *Why are two confusion matrices compared side by side instead of only accuracy?*
  - **Answer:** Side-by-side matrices reveal exactly which attack categories are confused or missed by the federated model compared to the centralized baseline.

---

## 4. Explainability

### `04_explainability_part1.png`
- **Figure title:** Figure 4a — Local SHAP Explanation Header (Test Row #0)
- **What it shows:** Shows the top of the Explainability tab displaying the selected test-split row (`#0`, `DDoS_UDP`) and the controls for inspecting local feature attributions.
- **Key numbers:** Test row `#0`, true/predicted class `DDoS_UDP`.
- **Viva question:** *What is the difference between local and global explainability?*
  - **Answer:** Local explainability explains a single prediction (one network flow), while global explainability summarizes which features matter most across many predictions overall.

### `04_explainability_part2.png`
- **Figure title:** Figure 4b — Top 20 Contributing Features Bar Chart
- **What it shows:** Displays the Vega bar chart of the top 20 features contributing to the prediction for test row `#0`. Note: several long x-axis feature names are truncated with `...` (e.g., `http.request.met...`, `mqtt.conack.flag...`).
- **Key numbers:** Top `20` of `88` total features shown.
- **Viva question:** *How should a positive vs. negative SHAP value be interpreted for one flow?*
  - **Answer:** A positive SHAP value pushes the model toward predicting that class; a negative value pushes the prediction away from that class.

### `04_explainability_part3.png`
- **Figure title:** Figure 4c — Global SHAP Summary Plot (Upper Section)
- **What it shows:** Displays the global SHAP summary plot summarizing average feature importance across sampled rows for the model. This makes it possible to verify whether the IDS relies on meaningful network-protocol features.
- **Key numbers:** `15` classes, `88` input features.
- **Viva question:** *Why do we check global SHAP plots in an intrusion detection system?*
  - **Answer:** To verify the model relies on genuine network/protocol behavior rather than spurious artifacts or leaked identifier columns.

### `04_explainability_part4.png`
- **Figure title:** Figure 4d — Global SHAP Summary Plot (Middle/Lower Section)
- **What it shows:** Scroll capture showing the middle/lower portion of the global SHAP summary plot with stacked class contributions. No Streamlit errors are visible.
- **Key numbers:** `15` classes.
- **Viva question:** *Why is SHAP computation slower for a CNN-GRU than for a linear model?*
  - **Answer:** Deep sequence models require repeated forward passes (e.g., KernelSHAP/GradientSHAP perturbations) across background samples for every class.

### `04_explainability_part5.png`
- **Figure title:** Figure 4e — Global SHAP Summary Plot (Bottom / Axis Title)
- **What it shows:** Bottom scroll capture of the global SHAP summary plot. Note: the x-axis title clips at the right edge as `mean(|SHAP value|) (average impact on model output magn`.
- **Key numbers:** Metric shown on x-axis is `mean(|SHAP value|)`.
- **Viva question:** *How would you fix the clipped x-axis title before putting this chart in a thesis?*
  - **Answer:** Regenerate the plot with slightly smaller font size or extra right margin / `bbox_inches="tight"`, or crop/resize cleanly in the report.

---

## 5. Live Prediction

### `05_live_prediction_uploader.png`
- **Figure title:** Figure 5 — Live Prediction CSV Upload Interface (Pre-Upload)
- **What it shows:** Displays the Live Prediction tab before uploading a CSV file. It shows the expected raw column count, the resulting model feature count, the class count, an expandable list of the 48 required input columns, and the CSV upload widget.
- **Key numbers:** `48` required input columns, `88` model features (after encoding), `15` output classes.
- **Viva question:** *Why does the CSV uploader expect 48 raw columns when the model takes 88 features?*
  - **Answer:** Categorical columns are one-hot encoded during preprocessing inside the inference pipeline, expanding 48 raw input columns into the 88 numeric features expected by the CNN-GRU.

### `05_live_prediction_results.png`
- **Figure title:** Figure 5b — Live Prediction Summary After Uploading `demo_mixed_classes.csv`
- **What it shows:** Shows the Live Prediction tab immediately after uploading `data/demo_mixed_classes.csv`. It displays the summary cards for uploaded rows, predicted rows, Normal count, Attack count, and a notice that 1 extra column (`Attack_type`) was ignored because it is not a model input.
- **Key numbers:** `34` rows uploaded, `34` rows predicted, `0` invalid rows, `5` Normal, `29` Attack, `1` non-model column ignored (`20` exact matches when compared with ground truth `Attack_type`).
- **Viva question:** *Why was 1 column from `demo_mixed_classes.csv` ignored during inference?*
  - **Answer:** `Attack_type` is the ground-truth label column; ignoring it prevents data leakage and ensures the model predicts only from the 48 raw network-feature columns.

### `05_live_prediction_results_part2.png`
- **Figure title:** Figure 5c — Live Prediction Results Table and Class Distribution
- **What it shows:** Displays the predictions table and predicted class distribution chart for the 34 uploaded network flows, along with the CSV download button. Users can inspect each row's predicted class, confidence, and Normal/Attack status.
- **Key numbers:** `34` rows predicted (`5` Normal, `29` Attack); `20/34` exact matches against `Attack_type`.
- **Viva question:** *How can an analyst use this table in a real IIoT security operations workflow?*
  - **Answer:** They can filter or download flagged Attack rows, prioritize high-confidence alerts, and select any individual row below to inspect its SHAP explanation.

### `05_live_prediction_shap.png`
- **Figure title:** Figure 5d — Live Prediction Local SHAP Explanation (Row 1)
- **What it shows:** Displays the automatic per-row SHAP explanation section at the bottom of the Live Prediction tab for row `1` (`Normal`, confidence `1.0000`). It shows signed SHAP contributions toward the predicted class, the strongest single factor summary, and a CSV download button for the explanation.
- **Key numbers:** Selected row `1`, predicted class `Normal`, confidence `1.0000`, status `Normal`, default `15` features shown (slider range `10`–`20`), strongest factor `mqtt.topic_0` (value `1.0000`).
- **Viva question:** *What does a positive signed SHAP value for `mqtt.topic_0` mean here?*
  - **Answer:** It means having `mqtt.topic_0 = 1.0000` pushed the CNN-GRU model's output probability strongly toward predicting `Normal` for row `1`.

### `05_live_prediction_shap_attack.png`
- **Figure title:** Figure 5e — Live Prediction Local SHAP Explanation for Attack Row 6 (`MITM`)
- **What it shows:** Displays the local SHAP explanation on the Live Prediction tab for row `6`, which is correctly predicted as the attack class `MITM`. Signed SHAP values show which network features pushed the federated CNN-GRU model toward or away from predicting `MITM`.
- **Key numbers:** Selected row `6`, true/predicted attack class `MITM`, confidence `0.9994` (`0.999411940574646`), status `Attack`; confirmed `20/34` exact matches from the live dashboard's downloaded predictions CSV (`0` invalid rows).
- **Viva question:** *Why is explaining a correctly predicted attack row like `MITM` useful alongside a `Normal` row?*
  - **Answer:** It verifies that the model flags malicious traffic based on meaningful attack-related features rather than coincidental artifacts, giving analysts confidence in the alert.

---

## 6. FL vs. Centralized — All Model Results (Updated)

### `03_fl_vs_centralized_all_models.png`
- **Figure title:** Figure 3f — All Model Results Table (7 Models)
- **What it shows:** Shows the new **All model results** section added to the FL vs. Centralized tab, displaying all 7 evaluated models in one table loaded dynamically from `outputs/results/`, with a caption noting that Live Prediction uses the 2-client model, GRU-only failed to learn, and CNN-1D underfit.
- **Key numbers:** `7` models compared on `389,090` test rows (Random Forest best at `0.9887` accuracy / `0.9567` macro F1).

### `03_all_models_accuracy.png`
- **Figure title:** Figure 3g — Test Accuracy Comparison Graph (All 7 Models)
- **What it shows:** Shows the embedded accuracy bar chart rendered in the dashboard from `outputs/results/comparison/accuracy_comparison.png`.
- **Key numbers:** Random Forest `0.9887`, Centralized CNN-GRU `0.9564`, Logistic Regression `0.9333`, FedAvg 2c×5r `0.8861`, FedAvg 4c×10r `0.8834`, GRU-only `0.7444`, CNN-1D `0.3906`.

### `03_all_models_macro_f1.png`
- **Figure title:** Figure 3h — Macro F1 Comparison Graph (All 7 Models)
- **What it shows:** Shows the embedded macro F1 bar chart rendered in the dashboard from `outputs/results/comparison/macro_f1_comparison.png`.
- **Key numbers:** Random Forest `0.9567`, Centralized CNN-GRU `0.8075`, Logistic Regression `0.6879`, FedAvg 2c×5r `0.5261`, FedAvg 4c×10r `0.5172`, CNN-1D `0.2370`, GRU-only `0.0776`.

### `03_all_models_recall_heatmap.png`
- **Figure title:** Figure 3i — Per-Class Recall Heatmap (All 7 Models)
- **What it shows:** Shows the embedded 15×7 per-class recall heatmap rendered in the dashboard from `outputs/results/comparison/per_class_recall_heatmap.png`.
- **Key numbers:** `15` attack/normal classes across `7` models on `389,090` test rows.
