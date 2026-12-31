"""Compute global mean |SHAP| values per feature per class for Centralized CNN-GRU (66f).

Modeled on ``experiments/plot_global_shap_v2.py`` using the exact same model,
persisted ``shap_background.npy`` array, and 100-row held-out test sample
(``seed=42``). Saves a tidy CSV (``feature,class,mean_abs_shap``) to:
  outputs/results_v2/shap_plots/shap_summary_values.csv

This script runs offline only; the Streamlit dashboard never recomputes global
SHAP values at runtime.
"""

import json
import os
import pickle
import sys

import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.utils.model_io import load_saved_model


def main() -> None:
    cfg = load_config("configs/config.yaml")
    model_path = os.path.join(
        PROJECT_ROOT,
        "outputs",
        "results_v2",
        "centralized_sqrt",
        "centralized_cnn_gru_sqrt_best_v2.h5",
    )
    artifacts_dir = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")
    processed_path = os.path.join(
        PROJECT_ROOT, "data", "processed_v2", "edge_iiotset_processed_66f.parquet"
    )
    out_dir = os.path.join(PROJECT_ROOT, "outputs", "results_v2", "shap_plots")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, "shap_summary_values.csv")

    with open(os.path.join(artifacts_dir, "feature_names.pkl"), "rb") as fh:
        feature_names = list(pickle.load(fh))

    assert len(feature_names) == 66, f"Expected 66 features, got {len(feature_names)}"
    removed = [
        f
        for f in feature_names
        if f.startswith("http.referer") or f.startswith("http.request.version")
    ]
    assert not removed, f"Removed features unexpectedly present: {removed}"

    with open(os.path.join(artifacts_dir, "class_mapping.json"), "r", encoding="utf-8") as fh:
        raw_mapping = json.load(fh)
    class_names = [raw_mapping[str(i)] for i in range(len(raw_mapping))]

    bg = np.load(os.path.join(artifacts_dir, "shap_background.npy"))
    assert bg.shape == (100, 66, 1), f"Unexpected background shape: {bg.shape}"

    with open(os.path.join(artifacts_dir, "test_indices.pkl"), "rb") as fh:
        test_idx = np.asarray(pickle.load(fh))

    rng = np.random.default_rng(int(cfg.get("seed", 42)))
    sample_size = int(cfg.get("explainability", {}).get("sample_size", 100))
    chosen = rng.choice(test_idx, size=sample_size, replace=False)

    df = read_processed(processed_path)
    X_sample_2d = df.iloc[chosen][feature_names].to_numpy(dtype=np.float32)
    X_sample_3d = X_sample_2d[:, :, np.newaxis]

    cfg["paths"]["processed_data_dir"] = os.path.join("data", "processed_v2")
    cfg["paths"]["processed_data_file"] = "edge_iiotset_processed_66f.parquet"
    cfg["paths"]["artifacts_dir"] = os.path.join("outputs", "artifacts_v2")
    cfg["paths"]["results_dir"] = os.path.join("outputs", "results_v2")
    cfg["paths"]["shap_plots_dir"] = os.path.join("outputs", "results_v2", "shap_plots")
    model = load_saved_model(model_path, cfg)
    explainer = shap.GradientExplainer(model, bg)
    shap_values = explainer.shap_values(X_sample_3d)

    if isinstance(shap_values, list):
        sv_list_2d = [np.squeeze(np.asarray(sv), axis=-1) for sv in shap_values]
    else:
        sv_arr = np.asarray(shap_values)
        sv_list_2d = [
            np.squeeze(sv_arr[:, :, :, c], axis=-1) for c in range(sv_arr.shape[-1])
        ]

    assert len(sv_list_2d) == len(class_names), (
        f"Expected {len(class_names)} class SHAP arrays, got {len(sv_list_2d)}"
    )

    rows = []
    for class_idx, class_name in enumerate(class_names):
        per_feature_mean = np.mean(np.abs(sv_list_2d[class_idx]), axis=0)
        for feat_idx, feat_name in enumerate(feature_names):
            rows.append(
                {
                    "feature": feat_name,
                    "class": class_name,
                    "mean_abs_shap": float(per_feature_mean[feat_idx]),
                }
            )

    out_df = pd.DataFrame(rows, columns=["feature", "class", "mean_abs_shap"])
    out_df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(out_df)} rows: {len(feature_names)} features x {len(class_names)} classes)")


if __name__ == "__main__":
    main()
