"""Build the 66-feature leak-fixed parquet and matching artifacts in new paths.

Does NOT overwrite any existing data, models, or results.
Outputs:
  - data/processed_v2/edge_iiotset_processed_66f.parquet
  - outputs/artifacts_v2/
      feature_names.pkl
      categorical_encoder.pkl
      scaler.pkl
      label_encoder.pkl
      class_mapping.json
      train_indices.pkl
      train_final_indices.pkl
      validation_indices.pkl
      test_indices.pkl
      shap_background.npy

Limitation:
  Because the raw Edge-IIoTset CSV is not present on this machine, this script
  rebuilds the 66-feature dataset and categorical encoder from the existing
  88-feature processed parquet and fitted artifacts. Numeric MinMaxScaler
  parameters are reused as-is, and exact row counts/splits are preserved.
  When the raw CSV is available, a full run of
  ``src/preprocessing/encode_normalize.py`` with ``configs/config.yaml`` will
  reproduce the same schema natively from scratch.
"""

import json
import os
import pickle
import shutil
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.preprocessing.encode_normalize import apply_categorical_transformer


SRC_PARQUET = os.path.join(PROJECT_ROOT, "data", "processed", "edge_iiotset_processed.parquet")
SRC_ARTIFACTS = os.path.join(PROJECT_ROOT, "outputs", "artifacts")

DST_PARQUET_DIR = os.path.join(PROJECT_ROOT, "data", "processed_v2")
DST_PARQUET = os.path.join(DST_PARQUET_DIR, "edge_iiotset_processed_66f.parquet")
DST_ARTIFACTS = os.path.join(PROJECT_ROOT, "outputs", "artifacts_v2")

EXCLUDED_CAT_PREFIXES = ("http.referer", "http.request.version")


def _load_pkl(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def _save_pkl(obj, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def main() -> None:
    os.makedirs(DST_PARQUET_DIR, exist_ok=True)
    os.makedirs(DST_ARTIFACTS, exist_ok=True)

    print("Loading existing processed parquet and artifacts...")
    df = pd.read_parquet(SRC_PARQUET)
    old_features = list(_load_pkl(os.path.join(SRC_ARTIFACTS, "feature_names.pkl")))
    old_cat_bundle = _load_pkl(os.path.join(SRC_ARTIFACTS, "categorical_encoder.pkl"))
    old_scaler = _load_pkl(os.path.join(SRC_ARTIFACTS, "scaler.pkl"))
    label_encoder = _load_pkl(os.path.join(SRC_ARTIFACTS, "label_encoder.pkl"))
    old_shap_bg = np.load(os.path.join(SRC_ARTIFACTS, "shap_background.npy"))

    # 1. Build 66-feature DataFrame from existing processed parquet
    new_df = df.copy()
    merged_pairs = []
    for col in list(new_df.columns):
        if col.endswith("_0.0") and col in old_features:
            base = col[:-2]
            if base in new_df.columns:
                new_df[base] = np.maximum(new_df[base].to_numpy(), new_df[col].to_numpy())
                merged_pairs.append((col, base))
            new_df.drop(columns=[col], inplace=True)

    dropped_http = [
        c for c in list(new_df.columns)
        if c.startswith("http.referer_") or c.startswith("http.request.version_")
    ]
    new_df.drop(columns=dropped_http, inplace=True)

    new_features = [c for c in old_features if c in new_df.columns]
    assert len(new_features) == 66, f"Expected 66 features, got {len(new_features)}"
    assert len(new_df) == len(df), "Row count changed!"

    # Keep exact column order: [66 features..., label]
    out_cols = new_features + [c for c in new_df.columns if c not in new_features]
    new_df = new_df[out_cols]
    new_df.to_parquet(DST_PARQUET, index=False)
    print(f"Saved {DST_PARQUET} ({len(new_df):,} rows x {len(new_features)} features)")

    # 2. Rebuild categorical_encoder.pkl (excluding http.referer / http.request.version,
    #    and merging '0.0' into '0' inside each remaining one-hot column).
    new_onehot_cols = [
        c for c in old_cat_bundle["onehot_columns"]
        if c not in EXCLUDED_CAT_PREFIXES
    ]
    new_freq_cols = [
        c for c in old_cat_bundle["frequency_columns"]
        if c not in EXCLUDED_CAT_PREFIXES
    ]
    new_freq_maps = {
        c: old_cat_bundle["frequency_maps"][c]
        for c in new_freq_cols
    }

    old_ohe = old_cat_bundle["onehot_encoder"]
    new_categories = []
    for col in new_onehot_cols:
        idx = old_cat_bundle["onehot_columns"].index(col)
        cats = [str(v).strip() for v in old_ohe.categories_[idx]]
        deduped = sorted({"0" if v in ("0.0", "-0.0") else v for v in cats})
        new_categories.append(deduped)

    new_ohe = OneHotEncoder(
        categories=new_categories,
        handle_unknown="ignore",
        sparse_output=False,
        dtype=np.float32,
    )
    # Fit on a tiny dummy frame so scikit-learn marks internal attributes fitted.
    dummy = pd.DataFrame({col: [cats[0]] for col, cats in zip(new_onehot_cols, new_categories)})
    new_ohe.fit(dummy)
    new_ohe_names = list(new_ohe.get_feature_names_out(new_onehot_cols))

    new_cat_bundle = {
        "onehot_columns": new_onehot_cols,
        "onehot_encoder": new_ohe,
        "onehot_feature_names": new_ohe_names,
        "frequency_columns": new_freq_cols,
        "frequency_maps": new_freq_maps,
    }

    # 3. Save matching artifacts in DST_ARTIFACTS
    _save_pkl(new_features, os.path.join(DST_ARTIFACTS, "feature_names.pkl"))
    _save_pkl(new_cat_bundle, os.path.join(DST_ARTIFACTS, "categorical_encoder.pkl"))
    _save_pkl(old_scaler, os.path.join(DST_ARTIFACTS, "scaler.pkl"))

    for fname in (
        "label_encoder.pkl",
        "class_mapping.json",
        "train_indices.pkl",
        "train_final_indices.pkl",
        "validation_indices.pkl",
        "test_indices.pkl",
    ):
        shutil.copy2(os.path.join(SRC_ARTIFACTS, fname), os.path.join(DST_ARTIFACTS, fname))

    # Build matching SHAP background (same row count as old shap_background.npy)
    train_final_idx = np.asarray(_load_pkl(os.path.join(SRC_ARTIFACTS, "train_final_indices.pkl")))
    rng = np.random.default_rng(42)
    bg_rows = old_shap_bg.shape[0]
    chosen = rng.choice(train_final_idx, size=bg_rows, replace=False)
    shap_bg = new_df.iloc[chosen][new_features].to_numpy(dtype=np.float32)[:, :, np.newaxis]
    np.save(os.path.join(DST_ARTIFACTS, "shap_background.npy"), shap_bg)
    print(f"Saved artifacts to {DST_ARTIFACTS} | shap_background shape={shap_bg.shape}")

    # 4. Verify ALL 66 columns for single-column Normal vs Attack separation
    is_attack = (new_df["label"].to_numpy() != "Normal").astype(int)
    perfect_cols = []
    high_auc_cols = []
    for col in new_features:
        vals = new_df[col].to_numpy(dtype=np.float64)
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        # Check ROC-AUC (works for both binary and continuous columns)
        auc = roc_auc_score(is_attack, vals)
        auc_sym = max(auc, 1.0 - auc)
        if auc_sym >= 0.9999:
            perfect_cols.append((col, float(auc_sym)))
        elif auc_sym >= 0.95:
            high_auc_cols.append((col, float(auc_sym)))

    print(f"\nSingle-column Normal vs Attack check across ALL {len(new_features)} columns:")
    print(f"  Perfect/near-perfect (sym ROC-AUC >= 0.9999): {len(perfect_cols)} -> {perfect_cols}")
    print(f"  High (0.95 <= sym ROC-AUC < 0.9999): {len(high_auc_cols)} -> {sorted(high_auc_cols, key=lambda x: -x[1])}")

    # 5. Verify demo CSV transforms to exact 66 features
    demo_path = os.path.join(PROJECT_ROOT, "data", "demo_mixed_classes.csv")
    demo_df = pd.read_csv(demo_path, low_memory=False)
    demo_enc = apply_categorical_transformer(demo_df, new_cat_bundle)
    missing = [c for c in new_features if c not in demo_enc.columns]
    assert not missing, f"Demo CSV missing features: {missing}"
    demo_X = demo_enc[new_features]
    print(f"\nDemo CSV transform check: {len(demo_df)} rows -> shape={demo_X.shape} (66 features OK)")


if __name__ == "__main__":
    main()
