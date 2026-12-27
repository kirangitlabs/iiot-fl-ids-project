"""Streamlit dashboard for the IIoT Federated IDS project.

Implements SDS Section 18's four-tab specification, plus a fifth,
user-facing tab: **Live Prediction**, which runs an uploaded network-traffic
CSV through the persisted preprocessing artifacts and the persisted federated
global model. That tab is read-only in exactly the same sense as the other
four — it loads fitted encoders, it never fits them, and it never trains.

**Read-only enforcement (SDS Section 18, absolute rule).** This module never
calls ``train_centralized_model``, ``run_federated_simulation``,
``partition_iid``, ``run_preprocessing_pipeline`` or
``generate_shap_explanations``. It reads exclusively from ``outputs/`` and
``data/processed/``, and calls only the two read-only utilities Section 11
permits: ``prepare_model_ready_data`` and ``explain_single_prediction``.

**Per-tab isolation.** Every tab loads its own artifacts inside its own
``try``/``except`` and reports a missing artifact with ``st.error``. Deleting
one artifact degrades exactly one tab; the other four still render
(SDS Section 21 Milestone 10 tests precisely this).

**Background sampling is never performed here.** Tab 4's
``shap.GradientExplainer`` is always constructed from the persisted
``outputs/artifacts/shap_background.npy`` written by
``experiments/run_explainability.py`` (SDS Sections 14.10, 18 and 22).

Usage:
    streamlit run dashboard/app.py
"""

import json
import os
import pickle
import sys

# Ensure project root is on the path regardless of invocation style
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import streamlit as st

from src.utils.config_loader import load_config
from src.utils.dataio import read_processed
from src.preprocessing.encode_normalize import prepare_model_ready_data
from src.explainability.shap_utils import (
    explain_single_prediction,
    get_top_feature_contributions,
)
from src.inference.predict import (
    InvalidInputError,
    get_expected_input_columns,
    load_inference_artifacts,
    load_inference_model,
    predict_dataframe,
    resolve_federated_model_path,
)
from src.utils.model_io import CheckpointLoadError


#: Hard ceiling on an uploaded CSV, so a pathological file cannot exhaust the
#: dashboard process's memory before validation runs.
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


# ---------------------------------------------------------------------------
# Cached loaders — every path is built from config["paths"] via os.path.join
# ---------------------------------------------------------------------------

@st.cache_resource
def _load_config() -> dict:
    """Load the project configuration once per session.

    Returns:
        dict: The fully merged configuration.
    """
    return load_config("configs/config.yaml")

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
def _load_dataset_preview(
    processed_path: str,
    signature: int,
    num_rows: int = 20,
) -> tuple:
    """Load a bounded preview of the processed dataset plus its shape.

    Purpose:
        The preview shows a handful of rows; the frame itself comes from the
        process-wide :func:`_load_processed_frame`, so displaying the shape
        does not cost an extra full read.

    Args:
        processed_path: Path to the processed dataset file.
        signature: Modification time from :func:`_processed_frame_signature`,
            so a rewritten dataset invalidates this cache too.
        num_rows: Number of leading rows to display.

    Returns:
        tuple: ``(preview_dataframe, num_total_rows, num_total_columns)``.

    Raises:
        FileNotFoundError: If the processed dataset does not exist.
    """
    df = _load_processed_frame(processed_path, signature)
    preview = df.head(num_rows).copy()
    num_total_rows, num_total_columns = df.shape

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


# ---------------------------------------------------------------------------
# Tabs — each renders independently and reports its own missing artifacts
# ---------------------------------------------------------------------------

_PROJECT_DESCRIPTION = (
    "A simulation-only Industrial IoT intrusion detection system. A single "
    "CNN-GRU architecture is trained two ways — federated (Flower + Ray actors "
    "holding an IID partition; saved model trained with FedAvg, code also "
    "supports FedProx via proximal_mu) and centralized on "
    "the full training split — so the two training paradigms can be compared "
    "side by side on identical held-out data. Predictions are explained with "
    "SHAP. This demonstrates simulated federated learning and data locality: "
    "the server-side driver loads the full processed dataset before "
    "partitioning it, and differential privacy, secure aggregation, and "
    "encrypted model updates are not implemented, so no formal privacy "
    "guarantee is established. This dashboard is strictly read-only: it "
    "displays artifacts produced by the experiment scripts and never trains, "
    "partitions, or reprocesses anything."
)


def render_overview_tab(config: dict) -> None:
    """Render Tab 1: project overview and dataset statistics.

    Purpose:
        Display the project title and description, the dataset statistics
        (name, classes, features, train/test sample counts) read from the
        persisted preprocessing artifacts, and the two saved figures: the class
        distribution plot and the federated architecture diagram.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Project Overview")

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        results_dir = config["paths"]["results_dir"]
        models_dir = config["paths"]["models_dir"]

        st.subheader(config["dashboard"]["title"])
        st.write(_PROJECT_DESCRIPTION)

        _, feature_columns, _, class_mapping = _load_artifacts(artifacts_dir)
        num_training_samples, num_test_samples = _load_split_sizes(
            artifacts_dir
        )

        st.subheader("Project statistics")

        top_row = st.columns(3)
        top_row[0].metric("Dataset", config["dataset"]["name"])
        # num_classes is always len(class_mapping) — never hardcoded (§6/§22).
        top_row[1].metric("Classes", len(class_mapping))
        top_row[2].metric("Features", len(feature_columns))

        bottom_row = st.columns(3)
        bottom_row[0].metric("Training samples", f"{num_training_samples:,}")
        bottom_row[1].metric("Test samples", f"{num_test_samples:,}")
        bottom_row[2].metric(
            "Total samples",
            f"{num_training_samples + num_test_samples:,}",
        )

        with st.expander("Class mapping"):
            st.json(class_mapping)

        st.subheader("Class distribution")
        distribution_path = os.path.join(results_dir, "class_distribution.png")
        if os.path.exists(distribution_path):
            st.image(
                distribution_path,
                caption="Sample count per attack category",
            )
        else:
            # A missing figure degrades this section only — the statistics
            # above stay visible rather than the whole tab going dark.
            st.warning(
                "class_distribution.png not found. "
                "Run experiments/run_preprocessing.py to generate it."
            )

        st.subheader("Federated architecture")
        federated_architecture_path = os.path.join(
            models_dir, "federated_architecture.png"
        )
        if os.path.exists(federated_architecture_path):
            st.image(
                federated_architecture_path,
                caption="CNN-GRU architecture (federated global model)",
            )
        else:
            st.warning(
                "federated_architecture.png not found. "
                "Run experiments/run_federated.py to generate it."
            )

    except FileNotFoundError:
        st.error(
            "Preprocessing artifacts not found. "
            "Run experiments/run_preprocessing.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Overview tab could not render: {exc}")


def render_explorer_tab(config: dict) -> None:
    """Render Tab 2: dataset preview and per-sample federated prediction.

    Purpose:
        Show the processed dataset's preview, shape, feature list and class
        count, then let the user select one held-out test row, prepare it
        through ``prepare_model_ready_data`` exactly as inference does, and run
        it through the saved federated global model. No retraining occurs.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Dataset & Model Explorer")

    try:
        models_dir = config["paths"]["models_dir"]
        artifacts_dir = config["paths"]["artifacts_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        test_indices, feature_columns, _, class_mapping = _load_artifacts(
            artifacts_dir
        )
        preview, num_total_rows, num_total_columns = _load_dataset_preview(
            processed_path, _processed_frame_signature(processed_path)
        )

        st.subheader("Dataset preview")
        st.dataframe(preview, use_container_width=True)

        shape_row = st.columns(3)
        shape_row[0].metric("Rows", f"{num_total_rows:,}")
        shape_row[1].metric("Columns", num_total_columns)
        shape_row[2].metric("Classes", len(class_mapping))
        st.caption(
            f"Processed dataset shape: "
            f"({num_total_rows:,}, {num_total_columns})"
        )

        with st.expander(f"Feature list ({len(feature_columns)} features)"):
            st.dataframe(
                pd.DataFrame(
                    {"feature": feature_columns},
                    index=range(1, len(feature_columns) + 1),
                ),
                use_container_width=True,
            )

        if not _scaler_is_available(artifacts_dir):
            # Reported, not applied: the processed dataset on disk is already
            # scaled with this artifact, so transforming again would corrupt
            # the sample before it reaches the model.
            st.warning(
                "scaler.pkl not found in outputs/artifacts/. The processed "
                "dataset is already scaled, so predictions below are "
                "unaffected."
            )

        st.subheader("Sample selector")
        num_test_samples = int(len(np.asarray(test_indices)))
        st.caption(
            f"Rows are drawn from the held-out test split "
            f"({num_test_samples:,} rows)."
        )

        # Shared across tabs via session_state so Tab 4 explains the sample
        # selected here (SDS §18, Tab 4).
        selected_position = st.number_input(
            "Test split row position",
            min_value=0,
            max_value=num_test_samples - 1,
            value=int(st.session_state.get("sample_index", 0)),
            step=1,
        )
        selected_position = int(selected_position)
        st.session_state["sample_index"] = selected_position

        model_path = resolve_federated_model_path(config, models_dir)
        model = _load_model(model_path)

        # Prepared through the project's single tensor-preparation function,
        # so this input matches the evaluation pipeline's exactly.
        X_sample, true_class_name, raw_row = _load_single_sample(
            processed_path, artifacts_dir, selected_position
        )

        # Shared scoring helper: same convention as the Explainability tab.
        predicted_index, predicted_class_name, probabilities = (
            _score_single_sample(model, X_sample, class_mapping)
        )

        # Reverse lookup with keys cast to int (SDS §18, Tab 2).
        reverse_mapping = _reverse_class_mapping(class_mapping)

        st.subheader("Prediction")
        prediction_row = st.columns(3)
        prediction_row[0].metric("Predicted class", predicted_class_name)
        prediction_row[1].metric("True class", true_class_name)
        prediction_row[2].metric(
            "Confidence",
            f"{float(probabilities[predicted_index]):.4f}",
        )

        st.subheader("Prediction probabilities")
        probability_frame = pd.DataFrame(
            {"probability": probabilities},
            index=[
                reverse_mapping[index] for index in range(len(probabilities))
            ],
        )
        st.bar_chart(probability_frame, horizontal=True)
        st.dataframe(
            probability_frame.sort_values("probability", ascending=False),
            use_container_width=True,
        )

        with st.expander("Selected row (processed feature values)"):
            st.dataframe(raw_row.T, use_container_width=True)

    except FileNotFoundError:
        st.error(
            "Trained model or test data not found. "
            "Run experiments/run_federated.py and "
            "experiments/run_preprocessing.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Dataset & Model Explorer tab could not render: {exc}")


def render_comparison_tab(config: dict) -> None:
    """Render Tab 3: federated vs centralized comparison artifacts.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("FL vs. Centralized")

    try:
        results_dir = config["paths"]["results_dir"]

        comparison_path = os.path.join(results_dir, "comparison_table.csv")
        size_path = os.path.join(results_dir, "model_size_comparison.csv")
        convergence_path = os.path.join(results_dir, "convergence_plot.png")
        centralized_cm = os.path.join(
            results_dir, "centralized_confusion_matrix.png"
        )
        federated_cm = os.path.join(
            results_dir, "federated_confusion_matrix.png"
        )

        if os.path.exists(comparison_path):
            st.subheader("Comparison table")
            st.dataframe(pd.read_csv(comparison_path))
        else:
            st.warning(f"Missing comparison table: {comparison_path}")

        if os.path.exists(size_path):
            st.subheader("Model size comparison")
            st.dataframe(pd.read_csv(size_path))
        else:
            st.warning(f"Missing model size comparison: {size_path}")

        if os.path.exists(convergence_path):
            st.subheader("Convergence")
            st.image(convergence_path)
        else:
            st.warning(f"Missing convergence plot: {convergence_path}")

        st.subheader("Confusion matrices")
        left, right = st.columns(2)
        if os.path.exists(centralized_cm):
            left.image(centralized_cm, caption="Centralized")
        else:
            left.warning(f"Missing centralized confusion matrix: {centralized_cm}")
        if os.path.exists(federated_cm):
            right.image(federated_cm, caption="Federated")
        else:
            right.warning(f"Missing federated confusion matrix: {federated_cm}")

        st.subheader("All model results")
        comp_df = pd.read_csv(comparison_path).set_index("Model")
        ml_path = os.path.join(results_dir, "baselines", "metrics.json")
        cnn1d_path = os.path.join(results_dir, "baselines", "dl", "cnn1d_metrics.json")
        gru_path = os.path.join(results_dir, "baselines", "dl", "gru_only_metrics.json")
        if all(os.path.exists(p) for p in (ml_path, cnn1d_path, gru_path)):
            with open(ml_path, "r", encoding="utf-8") as fh:
                ml_metrics = json.load(fh)["metrics"]
            with open(cnn1d_path, "r", encoding="utf-8") as fh:
                cnn1d_metrics = json.load(fh)
            with open(gru_path, "r", encoding="utf-8") as fh:
                gru_metrics = json.load(fh)

            all_rows = [
                {
                    "Model": "Random Forest (100 trees)",
                    "Accuracy": ml_metrics["random_forest"]["accuracy"],
                    "Macro F1": ml_metrics["random_forest"]["f1_macro"],
                    "Weighted F1": ml_metrics["random_forest"]["f1_weighted"],
                    "Macro Recall": ml_metrics["random_forest"]["recall_macro"],
                    "Loss": ml_metrics["random_forest"]["loss"],
                    "Train Time (s)": ml_metrics["random_forest"]["train_time_sec"],
                },
                {
                    "Model": "Centralized CNN-GRU",
                    "Accuracy": comp_df.loc["Centralized", "Accuracy"],
                    "Macro F1": comp_df.loc["Centralized", "F1_Macro"],
                    "Weighted F1": comp_df.loc["Centralized", "F1_Weighted"],
                    "Macro Recall": comp_df.loc["Centralized", "Recall_Macro"],
                    "Loss": comp_df.loc["Centralized", "Loss"],
                    "Train Time (s)": comp_df.loc["Centralized", "Training_Time_Seconds"],
                },
                {
                    "Model": "Logistic Regression",
                    "Accuracy": ml_metrics["logistic_regression"]["accuracy"],
                    "Macro F1": ml_metrics["logistic_regression"]["f1_macro"],
                    "Weighted F1": ml_metrics["logistic_regression"]["f1_weighted"],
                    "Macro Recall": ml_metrics["logistic_regression"]["recall_macro"],
                    "Loss": ml_metrics["logistic_regression"]["loss"],
                    "Train Time (s)": ml_metrics["logistic_regression"]["train_time_sec"],
                },
                {
                    "Model": "FedAvg CNN-GRU (2c x 5r)",
                    "Accuracy": comp_df.loc["Federated", "Accuracy"],
                    "Macro F1": comp_df.loc["Federated", "F1_Macro"],
                    "Weighted F1": comp_df.loc["Federated", "F1_Weighted"],
                    "Macro Recall": comp_df.loc["Federated", "Recall_Macro"],
                    "Loss": comp_df.loc["Federated", "Loss"],
                    "Train Time (s)": comp_df.loc["Federated", "Training_Time_Seconds"],
                },
                {
                    "Model": "GRU-only",
                    "Accuracy": gru_metrics["accuracy"],
                    "Macro F1": gru_metrics["f1_macro"],
                    "Weighted F1": gru_metrics["f1_weighted"],
                    "Macro Recall": gru_metrics["recall_macro"],
                    "Loss": gru_metrics["loss"],
                    "Train Time (s)": gru_metrics["train_time_sec"],
                },
                {
                    "Model": "CNN-1D",
                    "Accuracy": cnn1d_metrics["accuracy"],
                    "Macro F1": cnn1d_metrics["f1_macro"],
                    "Weighted F1": cnn1d_metrics["f1_weighted"],
                    "Macro Recall": cnn1d_metrics["recall_macro"],
                    "Loss": cnn1d_metrics["loss"],
                    "Train Time (s)": cnn1d_metrics["train_time_sec"],
                },
            ]
            st.dataframe(pd.DataFrame(all_rows), use_container_width=True)
            st.caption(
                "Note: Live Prediction uses the 2-client FedAvg model "
                "(federated_global_model_keras215_v2.h5). GRU-only failed to learn "
                "(predicted only Normal and DDoS_HTTP), and CNN-1D underfit."
            )

        comp_img_dir = os.path.join(results_dir, "comparison")
        for img_name, caption in (
            ("accuracy_comparison.png", "Test Accuracy — All 6 Models"),
            ("macro_f1_comparison.png", "Macro F1 — All 6 Models"),
            ("per_class_recall_heatmap.png", "Per-Class Recall Heatmap — All 6 Models"),
        ):
            img_path = os.path.join(comp_img_dir, img_name)
            if os.path.exists(img_path):
                st.image(img_path, caption=caption, use_column_width=True)

    except FileNotFoundError:
        st.error(
            "Comparison results not found. "
            "Run experiments/run_evaluation.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Comparison tab could not render: {exc}")


def render_explainability_tab(config: dict) -> None:
    """Render Tab 4: SHAP explanation for the selected sample.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Explainability")

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        models_dir = config["paths"]["models_dir"]
        shap_plots_dir = config["paths"]["shap_plots_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        model_path = resolve_federated_model_path(config, models_dir)
        background_path = os.path.join(artifacts_dir, "shap_background.npy")

        # Always built from the persisted background array — the dashboard
        # never re-samples a background set (SDS §14.10 / §18 / §22).
        explainer = _build_explainer(model_path, background_path)
        model = _load_model(model_path)

        test_indices, feature_columns, _, class_mapping = _load_artifacts(
            artifacts_dir
        )
        num_test_samples = int(len(np.asarray(test_indices)))

        # The selector on Tab 2 writes a position within the full test split.
        # It is resolved through test_indices.pkl by _load_single_sample, so
        # position 1000 is the 1000th held-out row — never clamped to the last
        # row of a truncated 500-sample tensor.
        sample_index = int(st.session_state.get("sample_index", 0))
        if sample_index < 0 or sample_index >= num_test_samples:
            raise IndexError(
                f"Test row position {sample_index} is outside the test split "
                f"(0..{num_test_samples - 1})."
            )

        # The exact same prepared tensor Tab 2 scored: same helper, same
        # arguments, cached on the position.
        X_sample, true_class_name, raw_row = _load_single_sample(
            processed_path, artifacts_dir, sample_index
        )

        # Shared scoring helper: same convention as the Explorer tab.
        predicted_index, predicted_class_name, probabilities = (
            _score_single_sample(model, X_sample, class_mapping)
        )

        processed_row_index = int(raw_row.index[0])
        st.caption(
            f"Explaining test split position #{sample_index} "
            f"(processed row index {processed_row_index:,}) — the sample "
            f"selected on the Dataset & Model Explorer tab."
        )

        detail_row = st.columns(4)
        detail_row[0].metric("Test split position", f"{sample_index:,}")
        detail_row[1].metric("Predicted class", predicted_class_name)
        detail_row[2].metric("True class", true_class_name)
        detail_row[3].metric(
            "Confidence", f"{float(probabilities[predicted_index]):.4f}"
        )

        shap_values = explain_single_prediction(model, explainer, X_sample)

        # Mean absolute contribution across classes for this one sample.
        contributions = np.mean(
            [np.abs(np.asarray(sv)[0]) for sv in shap_values], axis=0
        )
        top_n = min(20, len(contributions))
        order = np.argsort(contributions)[::-1][:top_n]

        st.subheader(f"Top {top_n} contributing features for this prediction")
        st.bar_chart(
            pd.DataFrame(
                {"mean |SHAP value|": contributions[order]},
                index=[feature_columns[i] for i in order],
            ),
            horizontal=True,
        )

        summary_path = os.path.join(shap_plots_dir, "shap_summary_plot.png")
        st.subheader("Global explanation")
        if os.path.exists(summary_path):
            st.image(summary_path, caption="SHAP summary plot", use_column_width=True)
        else:
            st.warning(
                f"Global SHAP summary plot not found at '{summary_path}'. "
                "Run experiments/run_explainability.py to generate it."
            )

    except CheckpointLoadError as exc:
        st.error(f"Model checkpoint could not be loaded: {exc}")
    except FileNotFoundError as exc:
        # A missing model is a different remedy from missing SHAP artifacts;
        # the loader's model messages name the training script to run.
        if "model" in str(exc).lower():
            st.error(str(exc))
        else:
            st.error(
                "SHAP artifacts not found. "
                "Run experiments/run_explainability.py first."
            )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Explainability tab could not render: {exc}")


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
def _predict_uploaded_file(
    file_bytes: bytes,
    artifacts_dir: str,
    model_path: str,
) -> tuple:
    """Predict an uploaded CSV once, cached on the file's own bytes.

    Purpose:
        Selecting a row to explain triggers a Streamlit rerun, which would
        otherwise re-predict the entire uploaded file on every click. Keying
        the cache on the raw bytes means re-uploading the same file is free and
        uploading a different one is correctly recomputed.

        The prepared tensor is returned alongside the results so the SHAP step
        explains *the exact array the model scored*, rather than recomputing a
        second one that could silently differ.

    Args:
        file_bytes: The uploaded file's raw content, used as the cache key.
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        model_path: Path to the persisted federated global model.

    Returns:
        tuple: ``(results, report, X)`` from ``predict_dataframe``.

    Raises:
        InvalidInputError: If the upload cannot be mapped onto the model input.
        FileNotFoundError: If the model or any artifact is missing.
    """
    import io

    if len(file_bytes) > MAX_UPLOAD_BYTES:
        raise InvalidInputError(
            f"The uploaded file is {len(file_bytes) / (1024 * 1024):.1f} MB, "
            f"which exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit. "
            f"Split it into smaller files."
        )

    artifacts = _load_inference_bundle(artifacts_dir)
    model = _load_model(model_path)
    try:
        frame = pd.read_csv(io.BytesIO(file_bytes), low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError(
            "The uploaded CSV file is empty (no columns or rows found)."
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc

    # The same entry point the non-cached path used — no second prediction
    # implementation.
    return predict_dataframe(frame, model, artifacts, return_features=True)


def _render_live_prediction_explanation(
    config: dict,
    results: pd.DataFrame,
    X_uploaded: np.ndarray,
    artifacts: dict,
) -> None:
    """Render "Why did the model make this prediction?" for one uploaded row.

    Purpose:
        Explain a single prediction from the uploaded file using SHAP. The
        explainer is built from the persisted
        ``outputs/artifacts/shap_background.npy`` via the same cached
        ``_build_explainer`` helper Tab 4 uses, so the background distribution
        is never re-sampled and the two tabs explain against an identical
        reference (SDS §14.10 / §18 / §22).

        Contributions are shown for the **predicted class**, signed: positive
        values are the evidence that pushed the model toward the class it
        chose, negative values are evidence against it. A mean-across-classes
        magnitude would answer a different question and would discard the sign
        that makes the chart readable.

        Missing SHAP artifacts degrade this section alone — the predictions and
        the download button above stay usable.

    Args:
        config: The project configuration.
        results: The per-row prediction table from ``predict_dataframe``.
        X_uploaded: The prepared tensor the model scored, row-aligned with
            ``results``.
        artifacts: The inference bundle, supplying feature order and classes.

    Returns:
        None
    """
    st.divider()
    st.subheader("Why did the model make this prediction?")

    background_path = os.path.join(
        config["paths"]["artifacts_dir"], "shap_background.npy"
    )
    model_path = resolve_federated_model_path(config)

    if not os.path.exists(background_path):
        st.warning(
            "SHAP background not found at "
            f"'{background_path}'. Run experiments/run_explainability.py to "
            "generate it — predictions above are unaffected."
        )
        return

    row_options = results["row"].tolist()
    selected_row = st.selectbox(
        "Select a predicted row to explain",
        options=row_options,
        index=0,
        key="live_prediction_explain_row",
        help="Row numbers match the uploaded CSV's data lines.",
    )

    # Positional lookup: results is row-aligned with X_uploaded, so the
    # position in the table is the position in the tensor.
    position = int(results.index[results["row"] == selected_row][0])
    sample = X_uploaded[position: position + 1]

    predicted_class = str(results.loc[position, "predicted_class"])
    confidence = float(results.loc[position, "confidence"])
    status = str(results.loc[position, "status"])
    predicted_class_index = artifacts["class_names"].index(predicted_class)

    detail_row = st.columns(4)
    detail_row[0].metric("Row", int(selected_row))
    detail_row[1].metric("Predicted class", predicted_class)
    detail_row[2].metric("Confidence", f"{confidence:.4f}")
    detail_row[3].metric("Status", status)

    top_n = st.slider(
        "Number of features to show",
        min_value=10,
        max_value=20,
        value=15,
        key="live_prediction_top_n",
    )

    try:
        with st.spinner("Computing SHAP explanation..."):
            # Cached across reruns and built from the persisted background —
            # never re-sampled here.
            explainer = _build_explainer(model_path, background_path)
            model = _load_model(model_path)

            # The project's existing single-sample SHAP entry point.
            shap_values = explain_single_prediction(model, explainer, sample)

        contributions = get_top_feature_contributions(
            shap_values,
            sample,
            artifacts["feature_columns"],
            predicted_class_index,
            top_n=top_n,
        )
    except FileNotFoundError:
        st.warning(
            "SHAP artifacts not found. "
            "Run experiments/run_explainability.py first."
        )
        return
    except CheckpointLoadError as exc:
        st.warning(f"Model checkpoint could not be loaded: {exc}")
        return
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.warning(f"SHAP explanation could not be computed: {exc}")
        return

    contribution_frame = pd.DataFrame(contributions)

    st.caption(
        f"Signed SHAP contributions toward **{predicted_class}**. Positive "
        f"values pushed the model toward this class; negative values pushed "
        f"against it."
    )

    # Ascending so the largest magnitude lands at the top of a horizontal bar.
    chart_frame = contribution_frame.set_index("feature")[
        ["shap_value"]
    ].iloc[::-1]
    st.bar_chart(chart_frame, horizontal=True)

    st.dataframe(
        contribution_frame[
            ["feature", "feature_value", "shap_value", "direction"]
        ].style.format(
            {"feature_value": "{:.4f}", "shap_value": "{:+.6f}"}
        ),
        use_container_width=True,
    )

    strongest = contribution_frame.iloc[0]
    st.info(
        f"The strongest single factor was **{strongest['feature']}** "
        f"(value {strongest['feature_value']:.4f}), which "
        f"{strongest['direction']} the model's confidence in "
        f"**{predicted_class}**."
    )

    st.download_button(
        "Download this explanation as CSV",
        data=contribution_frame.to_csv(index=False).encode("utf-8"),
        file_name=f"explanation_row_{int(selected_row)}.csv",
        mime="text/csv",
    )


def render_live_prediction_tab(config: dict) -> None:
    """Render Tab 5: batch prediction on a user-uploaded traffic CSV.

    Purpose:
        The project's user-facing inference workflow. An uploaded CSV is
        validated against the expected input structure, transformed by the
        *already fitted* encoders and scaler, and classified by the persisted
        federated global model. Per-row class, confidence and Normal/Attack
        status are displayed and offered as a CSV download.

        Nothing here trains, fits, or writes to ``outputs/``: the encoders come
        from ``outputs/artifacts/`` and the weights from the persisted
        federated global model, exactly as the other tabs' do.

        The tab also explains one selected prediction with SHAP, using the
        persisted background array — see
        :func:`_render_live_prediction_explanation`.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Live Prediction")

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        models_dir = config["paths"]["models_dir"]

        artifacts = _load_inference_bundle(artifacts_dir)
        expected_columns = get_expected_input_columns(artifacts)

        st.write(
            "Upload a network-traffic CSV in the raw Edge-IIoTset column "
            "format. Each row is passed through the project's existing "
            "preprocessing artifacts and the federated global CNN-GRU model."
        )

        summary_row = st.columns(3)
        summary_row[0].metric("Required columns", len(expected_columns))
        summary_row[1].metric("Model features", len(artifacts["feature_columns"]))
        summary_row[2].metric("Classes", artifacts["num_classes"])

        with st.expander(f"Expected input columns ({len(expected_columns)})"):
            st.caption(
                "Any additional columns — including `Attack_type` and "
                "`Attack_label` — are ignored, not rejected."
            )
            st.dataframe(
                pd.DataFrame(
                    {"column": expected_columns},
                    index=range(1, len(expected_columns) + 1),
                ),
                use_container_width=True,
            )

        def _on_live_upload_change() -> None:
            if st.session_state.get("live_prediction_upload") is None:
                st.session_state.pop("live_prediction_state", None)

        uploaded_file = st.file_uploader(
            "Network traffic CSV",
            type=["csv"],
            key="live_prediction_upload",
            on_change=_on_live_upload_change,
        )

        if uploaded_file is not None:
            model_path = resolve_federated_model_path(config, models_dir)
            # Cached on the uploaded bytes, so choosing a row to explain re-runs
            # the SHAP step only — not the prediction over the whole file.
            with st.spinner("Predicting uploaded rows..."):
                results, report, X_uploaded = _predict_uploaded_file(
                    uploaded_file.getvalue(), artifacts_dir, model_path
                )
            st.session_state["live_prediction_state"] = {
                "file_name": uploaded_file.name,
                "results": results,
                "report": report,
                "X_uploaded": X_uploaded,
            }
        elif "live_prediction_state" in st.session_state:
            saved = st.session_state["live_prediction_state"]
            results = saved["results"]
            report = saved["report"]
            X_uploaded = saved["X_uploaded"]
            st.caption(f"Showing last uploaded file: `{saved['file_name']}`")
        else:
            st.info("Upload a CSV file to generate predictions.")
            return

        st.subheader("Summary")
        attack_count = int((results["status"] == "Attack").sum())
        normal_count = int((results["status"] == "Normal").sum())

        metrics_row = st.columns(4)
        metrics_row[0].metric("Rows uploaded", f"{report['num_input_rows']:,}")
        metrics_row[1].metric("Rows predicted", f"{report['num_predicted_rows']:,}")
        metrics_row[2].metric("Normal", f"{normal_count:,}")
        metrics_row[3].metric("Attack", f"{attack_count:,}")

        if report["invalid_row_numbers"]:
            skipped = report["invalid_row_numbers"]
            preview = ", ".join(str(number) for number in skipped[:10])
            suffix = "" if len(skipped) <= 10 else ", ..."
            st.warning(
                f"{len(skipped)} row(s) were skipped because a required "
                f"numeric value was missing or unparseable. Row number(s): "
                f"{preview}{suffix}"
            )

        if report["ignored_columns"]:
            st.caption(
                f"{len(report['ignored_columns'])} uploaded column(s) were not "
                f"model inputs and were ignored."
            )

        st.subheader("Predictions")
        st.dataframe(
            results.style.format({"confidence": "{:.4f}"}),
            use_container_width=True,
        )

        st.subheader("Predicted class distribution")
        st.bar_chart(results["predicted_class"].value_counts())

        st.download_button(
            "Download predictions as CSV",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

        _render_live_prediction_explanation(
            config, results, X_uploaded, artifacts
        )

    except InvalidInputError as exc:
        # The uploader's own mistake, phrased for the uploader.
        st.error(str(exc))
    except CheckpointLoadError as exc:
        st.error(f"Model checkpoint could not be loaded: {exc}")
    except FileNotFoundError as exc:
        if "model" in str(exc).lower():
            st.error(str(exc))
        else:
            st.error(
                "Preprocessing artifacts not found. "
                "Run experiments/run_preprocessing.py first."
            )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Live Prediction tab could not render: {exc}")


def main() -> None:
    """Render the dashboard's five tabs."""

    # MUST be the first Streamlit command
    st.set_page_config(
        page_title="IIoT Federated IDS Dashboard",
        layout="wide",
    )

    # Load configuration AFTER set_page_config()
    config = _load_config()

    st.title(config["dashboard"]["title"])

    section = st.sidebar.radio(
        "Navigation",
        [
            "Project Overview",
            "Dataset & Model Explorer",
            "FL vs. Centralized",
            "Explainability",
            "Live Prediction",
        ],
        key="active_section",
    )

    if section == "Project Overview":
        render_overview_tab(config)
    elif section == "Dataset & Model Explorer":
        render_explorer_tab(config)
    elif section == "FL vs. Centralized":
        render_comparison_tab(config)
    elif section == "Explainability":
        render_explainability_tab(config)
    elif section == "Live Prediction":
        render_live_prediction_tab(config)


if __name__ == "__main__":
    main()
