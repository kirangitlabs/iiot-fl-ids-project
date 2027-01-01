"""Shared constants, cached loaders, and helpers for the SecureNet-IIoT dashboard.

Every tab view under ``dashboard/views/`` imports its cached loaders and shared
helpers from this module. Like ``dashboard/app.py``, this module is strictly
read-only against ``outputs/`` and ``data/``.
"""

import io
import json
import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st

from src.inference.predict import (
    InvalidInputError,
    load_inference_artifacts,
    load_inference_model,
    predict_dataframe,
)
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.utils.config_loader import load_config
from src.utils.dataio import read_processed


#: Hard ceiling on an uploaded CSV, so a pathological file cannot exhaust the
#: dashboard process's memory before validation runs.
MAX_UPLOAD_BYTES = 500 * 1024 * 1024


# ---------------------------------------------------------------------------
# Cached loaders — every path is built from config["paths"] via os.path.join
# ---------------------------------------------------------------------------

DEFAULT_V2_MODEL_LABEL = "Federated CNN-GRU (FedAvg 4c×20r)"
DEFAULT_V2_MODEL_PATH = os.path.join(
    "outputs",
    "results_v2",
    "federated_20r_sqrt",
    "federated_cnn_gru_sqrt_best_v2.h5",
)


@st.cache_resource
def _load_config() -> dict:
    """Load the project configuration once per session with v2 path overrides.

    Returns:
        dict: The fully merged configuration pointing at v2 artifacts/results.
    """
    cfg = load_config("configs/config.yaml")
    cfg["paths"]["processed_data_dir"] = os.path.join("data", "processed_v2")
    cfg["paths"]["processed_data_file"] = "edge_iiotset_processed_66f.parquet"
    cfg["paths"]["artifacts_dir"] = os.path.join("outputs", "artifacts_v2")
    cfg["paths"]["results_dir"] = os.path.join("outputs", "results_v2")
    return cfg


@st.cache_resource
def _load_model(model_path: str):
    """Load a trained Keras model through the shared checkpoint loader.

    The dashboard is read-only, so the model is loaded without compilation.
    The shared loader handles checkpoints written by a newer Keras than the
    pinned environment and refuses to return a partially restored model, which
    keeps every tab on the same verified weights.

    A missing checkpoint is reported by ``load_inference_model`` itself, with
    the "run the experiment first" message this cache would otherwise hide.
    """
    return load_inference_model(_load_config(), model_path)


@st.cache_resource
def _load_background(background_path: str) -> np.ndarray:
    """Load the persisted SHAP background array, cached across reruns.

    Args:
        background_path: Path to ``outputs/artifacts/shap_background.npy``.

    Returns:
        numpy.ndarray: The background array, shape
            ``(background_size, num_features, 1)``.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not os.path.exists(background_path):
        raise FileNotFoundError(background_path)

    # Loaded, never re-sampled (SDS §18 / §22).
    return np.load(background_path)


@st.cache_resource
def _build_explainer(model_path: str, background_path: str):
    """Build a GradientExplainer from the persisted background array.

    Args:
        model_path: Path to the federated global model.
        background_path: Path to ``outputs/artifacts/shap_background.npy``.

    Returns:
        shap.GradientExplainer: Explainer over the persisted background.

    Raises:
        FileNotFoundError: If either input file is missing.
    """
    import shap

    model = _load_model(model_path)
    background = _load_background(background_path)
    return shap.GradientExplainer(model, background)


def _read_pickle_artifact(artifacts_dir: str, filename: str):
    """Read one pickled artifact from ``outputs/artifacts/``.

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        filename: Artifact filename, e.g. ``"feature_names.pkl"``.

    Returns:
        object: The unpickled artifact.

    Raises:
        FileNotFoundError: If the artifact does not exist.
    """
    path = os.path.join(artifacts_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _read_json_artifact(artifacts_dir: str, filename: str) -> dict:
    """Read one JSON artifact from ``outputs/artifacts/``.

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        filename: Artifact filename, e.g. ``"class_mapping.json"``.

    Returns:
        dict: The parsed JSON object.

    Raises:
        FileNotFoundError: If the artifact does not exist.
    """
    path = os.path.join(artifacts_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


@st.cache_data
def _load_artifacts(artifacts_dir: str) -> tuple:
    """Load the preprocessing artifacts needed by more than one tab.

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.

    Returns:
        tuple: ``(test_indices, feature_columns, label_encoder,
            class_mapping)``.

    Raises:
        FileNotFoundError: If any artifact is missing.
    """
    test_indices = _read_pickle_artifact(artifacts_dir, "test_indices.pkl")
    feature_columns = _read_pickle_artifact(artifacts_dir, "feature_names.pkl")
    label_encoder = _read_pickle_artifact(artifacts_dir, "label_encoder.pkl")
    class_mapping = _read_json_artifact(artifacts_dir, "class_mapping.json")

    return test_indices, feature_columns, label_encoder, class_mapping


@st.cache_data
def _load_split_sizes(artifacts_dir: str) -> tuple:
    """Load the train/test split sizes for the Overview tab's statistics.

    Purpose:
        Only the lengths are needed, so the index arrays are read, measured and
        released rather than kept in the cache (they total ~1.9M int64 values).

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.

    Returns:
        tuple: ``(num_training_samples, num_test_samples)``.

    Raises:
        FileNotFoundError: If either index artifact is missing.
    """
    train_indices = _read_pickle_artifact(artifacts_dir, "train_indices.pkl")
    test_indices = _read_pickle_artifact(artifacts_dir, "test_indices.pkl")
    return len(train_indices), len(test_indices)


@st.cache_data
def _scaler_is_available(artifacts_dir: str) -> bool:
    """Report whether the fitted scaler artifact exists on disk.

    Purpose:
        The processed dataset on disk is *already* scaled by
        ``run_preprocessing_pipeline`` using this exact scaler, so re-applying
        it in the dashboard would double-scale every feature and corrupt the
        prediction. The artifact is therefore only ever reported as present —
        never used to transform anything here.

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.

    Returns:
        bool: True when ``scaler.pkl`` exists.
    """
    return os.path.exists(os.path.join(artifacts_dir, "scaler.pkl"))


def _processed_frame_signature(processed_path: str) -> int:
    """Return a cache-invalidation key for a processed dataset file.

    Purpose:
        The frame cache must notice when ``run_preprocessing.py`` rewrites the
        file. The path alone does not change, so the file's modification time
        in nanoseconds is used as the key component alongside it.

    Args:
        processed_path: Path to the processed dataset file.

    Returns:
        int: ``os.stat(...).st_mtime_ns``, or ``0`` when the file is missing
            (the loader raises the actionable error itself).
    """
    try:
        return os.stat(processed_path).st_mtime_ns
    except OSError:
        return 0


@st.cache_resource
def _load_processed_frame(processed_path: str, signature: int) -> pd.DataFrame:
    """Read the processed dataset once and share it process-wide.

    Purpose:
        The processed frame is ~1.9M rows x 89 columns (~810 MB). Every
        consumer here — the dataset preview and the single-row selection used
        by the Explorer and Explainability tabs — reads from this one cached
        frame, so changing the selected row position no longer re-reads and
        re-allocates the whole Parquet file.

        ``st.cache_resource`` is shared across sessions and lives for the
        server's lifetime, so the process holds the frame until it exits.
        ``signature`` is part of the cache key: re-running preprocessing
        changes the file's mtime and therefore forces a fresh read.

        The returned frame is treated as strictly read-only by every caller;
        no tab mutates it.

    Args:
        processed_path: Path to the processed dataset file.
        signature: Modification time from :func:`_processed_frame_signature`.
            Used only as part of the cache key.

    Returns:
        pandas.DataFrame: The full processed dataset.

    Raises:
        FileNotFoundError: If the processed dataset does not exist.
    """
    if not os.path.exists(processed_path):
        raise FileNotFoundError(
            f"Processed dataset not found at: '{processed_path}'. "
            f"Run experiments/run_preprocessing.py first."
        )

    # read_processed owns format dispatch (Parquet or CSV) for the whole
    # project — the dashboard never opens data/processed/ directly.
    return read_processed(processed_path)


@st.cache_data
def _load_class_distribution(
    processed_path: str,
    signature: int,
    label_column: str = "label",
) -> pd.Series:
    """Load per-class sample counts by reading only the label column.

    Keyed on ``(processed_path, signature, label_column)`` so rewriting the
    dataset invalidates the cache without triggering a full ~1.9M-row,
    66-feature load on the Project Overview tab.
    """
    if not os.path.exists(processed_path):
        raise FileNotFoundError(
            f"Processed dataset not found at: '{processed_path}'."
        )

    if processed_path.lower().endswith(".parquet"):
        df_label = pd.read_parquet(processed_path, columns=[label_column])
    else:
        df_label = pd.read_csv(processed_path, usecols=[label_column])

    if label_column not in df_label.columns:
        raise KeyError(
            f"Label column '{label_column}' not found in '{processed_path}'."
        )

    return df_label[label_column].astype(str).value_counts().sort_values(ascending=True)


@st.cache_data
def _load_dataset_preview(
    processed_path: str,
    signature: int,
    num_rows: int = 50,
    stratified: bool = True,
) -> tuple:
    """Load a bounded preview of the processed dataset plus its shape.

    When ``stratified=True`` and a ``label`` column exists, rows are sampled
    deterministically across every class and interleaved round-robin so the
    preview shows multiple attack types instead of only leading ``Normal`` rows.

    Args:
        processed_path: Path to the processed dataset file.
        signature: Modification time from :func:`_processed_frame_signature`,
            so a rewritten dataset invalidates this cache too.
        num_rows: Total number of preview rows to return (default: 50).
        stratified: If True, sample across all classes in ``label``.

    Returns:
        tuple: ``(preview_dataframe, num_total_rows, num_total_columns)``.

    Raises:
        FileNotFoundError: If the processed dataset does not exist.
    """
    df = _load_processed_frame(processed_path, signature)
    num_total_rows, num_total_columns = df.shape

    if stratified and "label" in df.columns and num_rows > 0 and num_total_rows > 0:
        grouped = df.groupby("label", sort=True, observed=True)
        n_classes = len(grouped)
        base_per_class = max(1, num_rows // max(1, n_classes))
        # Take up to (base_per_class + 1) deterministic rows per class, then
        # interleave round-robin so consecutive rows show different labels.
        per_class_frames = []
        for _, grp in grouped:
            take = min(len(grp), base_per_class + 1)
            per_class_frames.append(grp.sample(n=take, random_state=42))

        selected_indices = []
        round_idx = 0
        while len(selected_indices) < min(num_rows, num_total_rows):
            added_any = False
            for grp_frame in per_class_frames:
                if round_idx < len(grp_frame):
                    selected_indices.append(grp_frame.index[round_idx])
                    added_any = True
                    if len(selected_indices) >= min(num_rows, num_total_rows):
                        break
            if not added_any:
                break
            round_idx += 1

        preview = df.loc[selected_indices].copy()
    else:
        preview = df.head(num_rows).copy()

    return preview, int(num_total_rows), int(num_total_columns)


def _prepare_test_row(
    processed_path: str,
    artifacts_dir: str,
    row_position: int,
    signature: int = None,
) -> tuple:
    """Prepare one processed test row exactly as the inference path does.

    Purpose:
        The single row-access convention used by both the Dataset & Model
        Explorer and the Explainability tab. ``row_position`` is a **position
        within the held-out test split**, not a raw DataFrame index: it is
        translated through ``test_indices.pkl`` before the row is read. This
        is what guarantees that position 1000 explains the test split's 1000th
        row rather than a truncated slice's last row.

        The row is converted by ``prepare_model_ready_data`` — the project's
        single tensor-preparation function (SDS §14.2) — so the dashboard's
        input is byte-identical to what evaluation feeds the model.

    Args:
        processed_path: Path to the processed dataset file.
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        row_position: Position within the test split, not a raw DataFrame index.
        signature: Optional precomputed modification-time key. When omitted,
            the file is stat'ed here.

    Returns:
        tuple: ``(X_sample, true_class_name, raw_row)`` where ``X_sample`` has
            shape ``(1, num_features, 1)`` and ``raw_row`` is indexed by the
            processed DataFrame's own index for the selected row.

    Raises:
        FileNotFoundError: If the processed dataset or any artifact is missing.
        IndexError: If ``row_position`` is outside the test split.
    """
    test_indices, feature_columns, label_encoder, class_mapping = (
        _load_artifacts(artifacts_dir)
    )

    test_indices = np.asarray(test_indices)
    row_position = int(row_position)
    if row_position < 0 or row_position >= len(test_indices):
        raise IndexError(
            f"Test row position {row_position} is outside the test split "
            f"(0..{len(test_indices) - 1})."
        )

    if not os.path.exists(processed_path):
        raise FileNotFoundError(processed_path)

    selected_index = np.asarray([test_indices[row_position]])
    # Shared, process-wide frame: selecting a different position never
    # re-reads the 1.9M-row Parquet file, and a rewritten dataset invalidates
    # the cache through its modification-time signature.
    df = _load_processed_frame(
        processed_path,
        (
            _processed_frame_signature(processed_path)
            if signature is None
            else signature
        ),
    )
    raw_row = df.loc[selected_index, feature_columns + ["label"]].copy()

    # Imported, never reimplemented (SDS §14.2 / §20).
    X_sample, _ = prepare_model_ready_data(
        df,
        selected_index,
        feature_columns,
        label_encoder,
        len(class_mapping),
    )
    true_class_name = str(df.loc[selected_index[0], "label"])

    return X_sample, true_class_name, raw_row


def _load_single_sample(
    processed_path: str,
    artifacts_dir: str,
    row_position: int,
) -> tuple:
    """Cached wrapper over :func:`_prepare_test_row`.

    Caching on ``(processed_path, signature, artifacts_dir, row_position)``
    means the Explorer and Explainability tabs receive the *same* prepared
    tensor for the same selected position, while a rewritten processed dataset
    (new mtime) invalidates the entry. The frame itself is shared
    process-wide by :func:`_load_processed_frame`.

    Args:
        processed_path: Path to the processed dataset file.
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        row_position: Position within the test split.

    Returns:
        tuple: ``(X_sample, true_class_name, raw_row)``.
    """
    return _load_single_sample_cached(
        processed_path,
        _processed_frame_signature(processed_path),
        artifacts_dir,
        int(row_position),
    )


@st.cache_data(max_entries=16)
def _load_single_sample_cached(
    processed_path: str,
    signature: int,
    artifacts_dir: str,
    row_position: int,
) -> tuple:
    """Cached implementation of :func:`_load_single_sample`.

    ``signature`` is part of the cache key only; the row itself is always
    prepared by ``_prepare_test_row``.
    """
    return _prepare_test_row(
        processed_path, artifacts_dir, row_position, signature
    )


def _reverse_class_mapping(class_mapping: dict) -> dict:
    """Return ``class_mapping`` keyed by ``int`` rather than JSON strings.

    Args:
        class_mapping: The persisted ``class_mapping.json`` contents.

    Returns:
        dict: ``{int(index): class_name}``.
    """
    return {int(key): value for key, value in class_mapping.items()}


def _score_single_sample(
    model,
    X_sample: np.ndarray,
    class_mapping: dict,
) -> tuple:
    """Score one prepared sample and name the predicted class.

    Purpose:
        The single scoring convention shared by the Explorer and
        Explainability tabs, so a change to class-mapping handling cannot drift
        between them (SDS §14.2 / §20).

    Args:
        model: The loaded CNN-GRU.
        X_sample: Prepared tensor of shape ``(1, num_features, 1)``.
        class_mapping: The persisted ``class_mapping.json`` contents.

    Returns:
        tuple: ``(predicted_index, predicted_class_name, probabilities)`` where
            ``probabilities`` has shape ``(num_classes,)``.
    """
    probabilities = model.predict(X_sample, verbose=0)[0]
    predicted_index = int(np.argmax(probabilities))
    reverse_mapping = _reverse_class_mapping(class_mapping)
    return predicted_index, reverse_mapping[predicted_index], probabilities


@st.cache_resource
def _load_inference_bundle(artifacts_dir: str) -> dict:
    """Load the fitted encoders/scaler/class map used by the prediction tab.

    Purpose:
        Cached wrapper over ``load_inference_artifacts`` so the pickles are
        read once per process rather than once per upload. ``artifacts_dir`` is
        the cache key, which is why it is passed explicitly rather than read
        from the config inside the function.

    Args:
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.

    Returns:
        dict: The bundle described in ``src.inference.predict``.

    Raises:
        FileNotFoundError: If any required artifact is missing.
    """
    config = _load_config()
    # Honour the cache key rather than silently loading from whatever
    # artifacts directory the config currently names.
    config = {
        **config,
        "paths": {**config["paths"], "artifacts_dir": artifacts_dir},
    }
    return load_inference_artifacts(config)


@st.cache_data(show_spinner=False, max_entries=8)
def _parse_uploaded_csv(file_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded CSV bytes once, enforcing upload size and format checks."""
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise InvalidInputError(
            f"The uploaded file is {len(file_bytes) / (1024 * 1024):.1f} MB, "
            f"which exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit. "
            f"Split it into smaller files."
        )

    try:
        return pd.read_csv(io.BytesIO(file_bytes), low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError(
            "The uploaded CSV file is empty (no columns or rows found)."
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc


@st.cache_data(show_spinner=False, max_entries=8)
def _predict_uploaded_file(
    file_bytes: bytes,
    artifacts_dir: str,
    model_path: str,
    mapping_json: str = "",
) -> tuple:
    """Predict an uploaded CSV once, cached on bytes, model_path, and mapping."""
    artifacts = _load_inference_bundle(artifacts_dir)
    model = _load_model(model_path)
    frame = _parse_uploaded_csv(file_bytes)
    column_mapping = json.loads(mapping_json) if mapping_json else None

    return predict_dataframe(
        frame,
        model,
        artifacts,
        return_features=True,
        use_adapter=True,
        column_mapping=column_mapping,
    )
