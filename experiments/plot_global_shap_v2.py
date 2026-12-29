"""Regenerate global SHAP summary and bar plots using Centralized CNN-GRU and 66-feature data.

Saves:
  - outputs/results_v2/shap_plots/shap_summary_plot.png
  - outputs/results_v2/shap_plots/shap_bar_plot.png
"""

import os
import pickle
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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

    with open(os.path.join(artifacts_dir, "feature_names.pkl"), "rb") as fh:
        feature_names = list(pickle.load(fh))

    assert len(feature_names) == 66, f"Expected 66 features, got {len(feature_names)}"
    removed = [
        f
        for f in feature_names
        if f.startswith("http.referer") or f.startswith("http.request.version")
    ]
    assert not removed, f"Removed features unexpectedly present: {removed}"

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

    # Normalise list-of-arrays (one per class) to 2D for plotting
    if isinstance(shap_values, list):
        sv_list_2d = [np.squeeze(np.asarray(sv), axis=-1) for sv in shap_values]
    else:
        sv_arr = np.asarray(shap_values)
        sv_list_2d = [
            np.squeeze(sv_arr[:, :, :, c], axis=-1) for c in range(sv_arr.shape[-1])
        ]

    # 1. Global summary plot (multi-class stacked bar of mean |SHAP| per class)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        sv_list_2d,
        X_sample_2d,
        feature_names=feature_names,
        plot_type="bar",
        show=False,
        max_display=20,
    )
    plt.title("Global SHAP Feature Importance (Top 20)")
    plt.tight_layout()
    summary_out = os.path.join(out_dir, "shap_summary_plot.png")
    plt.savefig(summary_out, dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Mean |SHAP| bar plot across all classes
    mean_abs = np.mean([np.mean(np.abs(sv), axis=0) for sv in sv_list_2d], axis=0)
    top_idx = np.argsort(mean_abs)[-20:]
    plt.figure(figsize=(10, 7))
    plt.barh(
        [feature_names[i] for i in top_idx],
        mean_abs[top_idx],
        color="#1f77b4",
    )
    plt.xlabel("Mean |SHAP value| across classes")
    plt.title("Global Mean |SHAP| Importance (Top 20)")
    plt.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    bar_out = os.path.join(out_dir, "shap_bar_plot.png")
    plt.savefig(bar_out, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved {summary_out}")
    print(f"Saved {bar_out}")
    print("Verified 66 features; no removed HTTP payload features present.")


if __name__ == "__main__":
    main()
