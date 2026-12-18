"""Streamlit dashboard for the IIoT Federated IDS project.

Implements SDS Section 18's four-tab specification.

**Read-only enforcement (SDS Section 18, absolute rule).** This module never
calls ``train_centralized_model``, ``run_federated_simulation``,
``partition_iid``, ``run_preprocessing_pipeline`` or
``generate_shap_explanations``. It reads exclusively from ``outputs/`` and
``data/processed/``, and calls only the two read-only utilities Section 11
permits: ``prepare_model_ready_data`` and ``explain_single_prediction``.

**Per-tab isolation.** Every tab loads its own artifacts inside its own
``try``/``except`` and reports a missing artifact with ``st.error``. Deleting
one artifact degrades exactly one tab; the other three still render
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
from src.explainability.shap_utils import explain_single_prediction
from src.models.registry import DISPLAY_NAMES, RESULT_NAMES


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
    """Load a trained Keras model, cached across reruns.

    Args:
        model_path: Path to the ``.h5`` model file.

    Returns:
        tensorflow.keras.Model: The loaded model.

    Raises:
        FileNotFoundError: If ``model_path`` does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    # Imported lazily so a missing-model tab fails with st.error rather than
    # paying TensorFlow's import cost on every dashboard launch.
    import tensorflow

    return tensorflow.keras.models.load_model(model_path)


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
    def _load_pickle(filename: str):
        path = os.path.join(artifacts_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as handle:
            return pickle.load(handle)

    test_indices = _load_pickle("test_indices.pkl")
    feature_columns = _load_pickle("feature_names.pkl")
    label_encoder = _load_pickle("label_encoder.pkl")

    class_mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
    if not os.path.exists(class_mapping_path):
        raise FileNotFoundError(class_mapping_path)
    with open(class_mapping_path, "r", encoding="utf-8") as handle:
        class_mapping = json.load(handle)

    return test_indices, feature_columns, label_encoder, class_mapping


@st.cache_data
def _load_test_tensors(
    processed_path: str,
    artifacts_dir: str,
    sample_limit: int = 500,
) -> tuple:
    """Build the test tensors used by Tabs 2 and 4.

    Purpose:
        Prepare a bounded slice of the test split for interactive browsing.
        The full test split is ~443k rows; the dashboard only ever displays one
        row at a time, so materialising all of it would cost hundreds of
        megabytes for no visible benefit.

    Args:
        processed_path: Path to the processed dataset file.
        artifacts_dir: ``config["paths"]["artifacts_dir"]``.
        sample_limit: Maximum number of test rows exposed in the selector.

    Returns:
        tuple: ``(X_test, y_test, class_mapping, feature_columns)``.

    Raises:
        FileNotFoundError: If the processed data or any artifact is missing.
    """
    if not os.path.exists(processed_path):
        raise FileNotFoundError(processed_path)

    test_indices, feature_columns, label_encoder, class_mapping = (
        _load_artifacts(artifacts_dir)
    )

    limited_indices = np.asarray(test_indices)[:sample_limit]
    df = read_processed(processed_path)

    # The sole tensor-preparation path (SDS §14.2) — the reshape/one-hot logic
    # is never reimplemented in the dashboard.
    X_test, y_test = prepare_model_ready_data(
        df,
        limited_indices,
        feature_columns,
        label_encoder,
        len(class_mapping),
    )
    del df

    return X_test, y_test, class_mapping, feature_columns


# ---------------------------------------------------------------------------
# Tabs — each renders independently and reports its own missing artifacts
# ---------------------------------------------------------------------------

def render_overview_tab(config: dict) -> None:
    """Render Tab 1: dataset overview and class distribution.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Overview")

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        results_dir = config["paths"]["results_dir"]

        _, feature_columns, _, class_mapping = _load_artifacts(artifacts_dir)

        col_a, col_b = st.columns(2)
        col_a.metric("Features", len(feature_columns))
        # num_classes is always len(class_mapping) — never hardcoded (§6/§22).
        col_b.metric("Classes", len(class_mapping))

        distribution_path = os.path.join(results_dir, "class_distribution.png")
        if os.path.exists(distribution_path):
            st.image(distribution_path, caption="Class distribution")
        else:
            st.error(
                "Preprocessing artifacts not found. "
                "Run experiments/run_preprocessing.py first."
            )

        with st.expander("Class mapping"):
            st.json(class_mapping)

    except FileNotFoundError:
        st.error(
            "Preprocessing artifacts not found. "
            "Run experiments/run_preprocessing.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Overview tab could not render: {exc}")


def render_predictions_tab(config: dict) -> None:
    """Render Tab 2: per-sample prediction against the federated model.

    Args:
        config: The project configuration.

    Returns:
        None
    """
    st.header("Predictions")

    try:
        models_dir = config["paths"]["models_dir"]
        artifacts_dir = config["paths"]["artifacts_dir"]
        processed_path = os.path.join(
            config["paths"]["processed_data_dir"],
            config["paths"]["processed_data_file"],
        )

        model_path = os.path.join(models_dir, "federated_global_model.h5")
        model = _load_model(model_path)
        X_test, y_test, class_mapping, _ = _load_test_tensors(
            processed_path, artifacts_dir
        )

        # Shared across tabs via session_state so Tab 4 explains the sample
        # selected here (SDS §18, Tab 4).
        sample_index = st.slider(
            "Test sample index",
            min_value=0,
            max_value=len(X_test) - 1,
            value=int(st.session_state.get("sample_index", 0)),
        )
        st.session_state["sample_index"] = sample_index

        sample = X_test[sample_index: sample_index + 1]
        probabilities = model.predict(sample, verbose=0)[0]
        predicted_index = int(np.argmax(probabilities))
        true_index = int(np.argmax(y_test[sample_index]))

        # Reverse lookup with keys cast to int (SDS §18, Tab 2).
        reverse_mapping = {int(k): v for k, v in class_mapping.items()}

        col_a, col_b = st.columns(2)
        col_a.metric("Predicted class", reverse_mapping[predicted_index])
        col_b.metric("True class", reverse_mapping[true_index])
        st.metric("Confidence", f"{float(probabilities[predicted_index]):.4f}")

        st.bar_chart(
            pd.DataFrame(
                {"probability": probabilities},
                index=[reverse_mapping[i] for i in range(len(probabilities))],
            )
        )

    except FileNotFoundError:
        st.error(
            "Trained model or test data not found. "
            "Run experiments/run_federated.py and "
            "experiments/run_preprocessing.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Predictions tab could not render: {exc}")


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

        required = [
            comparison_path,
            size_path,
            convergence_path,
            centralized_cm,
            federated_cm,
        ]
        missing = [path for path in required if not os.path.exists(path)]
        if missing:
            raise FileNotFoundError(missing[0])

        st.subheader("Comparison table")
        st.dataframe(pd.read_csv(comparison_path))

        st.subheader("Model size comparison")
        st.dataframe(pd.read_csv(size_path))

        st.subheader("Convergence")
        st.image(convergence_path)

        st.subheader("Confusion matrices")
        left, right = st.columns(2)
        left.image(centralized_cm, caption="Centralized")
        right.image(federated_cm, caption="Federated")

        # SecureNet-IIoT extension: gap chart (federated minus centralized).
        comparison_dir = config.get("experiment", {}).get("comparison_dir")
        gap_path = (
            os.path.join(comparison_dir, "gap_federated_vs_centralized.png")
            if comparison_dir else None
        )
        if gap_path and os.path.exists(gap_path):
            st.subheader("Gap: federated minus centralized CNN-GRU")
            st.image(gap_path, caption="What keeping data private costs")

    except FileNotFoundError:
        st.error(
            "Comparison results not found. "
            "Run experiments/run_evaluation.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Comparison tab could not render: {exc}")


@st.cache_resource
def _load_predictor(model_name: str, model_path: str, num_classes: int):
    """Load a saved run model as a read-only predictor (cached)."""
    from src.models.registry import load_predictor

    return load_predictor(model_name, model_path, num_classes)


def render_model_comparison_tab(config: dict) -> None:
    """Render the Model comparison tab from saved comparison artifacts."""
    st.header("Model comparison")

    try:
        comparison_dir = config["experiment"]["comparison_dir"]
        table_path = os.path.join(comparison_dir, "comparison_table.csv")
        if not os.path.exists(table_path):
            raise FileNotFoundError(table_path)

        st.subheader("Metrics table — best value in each column highlighted")
        html_path = os.path.join(comparison_dir, "comparison_table.html")
        if os.path.exists(html_path):
            with open(html_path, "r", encoding="utf-8") as handle:
                st.markdown(handle.read(), unsafe_allow_html=True)
        st.dataframe(pd.read_csv(table_path))

        figures = [
            ("grouped_metrics_bar.png", "Grouped bar chart — all metrics"),
            ("training_time_bar.png", "Training time"),
            ("gap_federated_vs_centralized.png",
             "Gap: federated minus centralized CNN-GRU"),
        ]
        for filename, caption in figures:
            path = os.path.join(comparison_dir, filename)
            if os.path.exists(path):
                st.subheader(caption)
                st.image(path)

    except FileNotFoundError:
        st.error(
            "Comparison results not found. "
            "Run experiments/compare_models.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Model comparison tab could not render: {exc}")


def render_per_class_tab(config: dict) -> None:
    """Render the Per-class view tab from one saved run folder."""
    st.header("Per-class view")

    try:
        runs_dir = config["experiment"]["runs_dir"]
        from src.evaluation.compare_models import discover_runs

        seed = int(config["experiment"].get("main_seed", config["seed"]))
        runs = discover_runs(runs_dir, seed=seed)
        if not runs:
            runs = discover_runs(runs_dir)
        if not runs:
            raise FileNotFoundError(runs_dir)

        available = [name for name in RESULT_NAMES if name in runs]
        selected = st.selectbox(
            "Result",
            available,
            format_func=lambda name: DISPLAY_NAMES[name],
        )
        run = runs[selected]
        metrics = run["metrics"]
        class_names = list(metrics["class_names"])
        per_class = metrics["per_class_f1"]

        st.subheader(f"Per-class F1 — {DISPLAY_NAMES[selected]}")
        st.bar_chart(
            pd.DataFrame(
                {"F1": [per_class.get(name, 0.0) for name in class_names]},
                index=class_names,
            )
        )

        predictions_path = os.path.join(run["dir"], "predictions.csv")
        if os.path.exists(predictions_path):
            import matplotlib.pyplot as plt
            from sklearn.metrics import confusion_matrix

            predictions = pd.read_csv(
                predictions_path, usecols=["y_true", "y_pred"]
            )
            labels = list(range(len(class_names)))
            matrix = confusion_matrix(
                predictions["y_true"], predictions["y_pred"], labels=labels
            )
            row_sums = matrix.sum(axis=1, keepdims=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                normalised = np.divide(
                    matrix, row_sums,
                    out=np.zeros_like(matrix, dtype=float),
                    where=row_sums != 0,
                )
            size = max(5.0, len(class_names) * 0.6)
            fig, ax = plt.subplots(figsize=(size, size))
            ax.imshow(normalised, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_xticks(labels)
            ax.set_yticks(labels)
            ax.set_xticklabels(class_names, rotation=90, fontsize=8)
            ax.set_yticklabels(class_names, fontsize=8)
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("True label")
            ax.set_title("Confusion matrix (row-normalised)")
            plt.tight_layout()
            st.subheader("Confusion matrix (normalised)")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("predictions.csv is missing for this run.")

    except FileNotFoundError:
        st.error(
            "No run folders found. Run experiments/run_experiment.py for at "
            "least one model first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Per-class view tab could not render: {exc}")


def _prepare_upload_frame(
    frame: pd.DataFrame,
    artifacts_dir: str,
    feature_columns: list,
) -> pd.DataFrame:
    """Validate uploaded columns and apply the saved encoders and scaler."""
    missing = [c for c in feature_columns if c not in frame.columns]
    extra = [c for c in frame.columns if c not in feature_columns]
    if missing or extra:
        raise ValueError(
            f"Column mismatch. Missing: {missing or 'none'}. "
            f"Unexpected: {extra or 'none'}."
        )
    frame = frame.reindex(columns=feature_columns).copy()

    # Frequency-encoded columns carry raw category values in an upload.
    with open(
        os.path.join(artifacts_dir, "categorical_encoder.pkl"), "rb"
    ) as handle:
        transformer = pickle.load(handle)
    for column in transformer.get("frequency_columns", []):
        if column in frame.columns and not pd.api.types.is_numeric_dtype(
            frame[column]
        ):
            mapping = transformer["frequency_maps"][column]
            frame[column] = (
                frame[column].astype(str).map(mapping).fillna(0.0).astype(np.float32)
            )

    # Scale the originally numeric columns with the saved scaler.
    if os.path.exists(os.path.join(artifacts_dir, "scaler.pkl")):
        with open(os.path.join(artifacts_dir, "scaler.pkl"), "rb") as handle:
            scaler = pickle.load(handle)
        scaler_columns = [
            c for c in getattr(scaler, "feature_names_in_", []) if c in frame.columns
        ]
        if scaler_columns:
            frame[scaler_columns] = scaler.transform(
                frame[scaler_columns]
            ).astype(np.float32)
    return frame


def render_upload_tab(config: dict) -> None:
    """Render the Upload CSV tab: predict with any trained comparison model."""
    st.header("Upload CSV")
    st.caption(
        "The CSV must contain exactly the saved feature columns. Numeric "
        "columns go through the saved scaler; frequency-encoded columns go "
        "through the saved encoder."
    )

    try:
        artifacts_dir = config["paths"]["artifacts_dir"]
        runs_dir = config["experiment"]["runs_dir"]

        with open(
            os.path.join(artifacts_dir, "feature_names.pkl"), "rb"
        ) as handle:
            feature_columns = pickle.load(handle)
        with open(
            os.path.join(artifacts_dir, "class_mapping.json"), "r",
            encoding="utf-8",
        ) as handle:
            class_mapping = json.load(handle)
    except Exception as exc:
        st.error(
            "Preprocessing artifacts not found. "
            f"Run experiments/run_preprocessing.py first. ({exc})"
        )
        return

    model_name = st.selectbox(
        "Model",
        RESULT_NAMES,
        format_func=lambda name: DISPLAY_NAMES[name],
    )
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV with the saved feature columns to score it.")
        return

    try:
        from src.evaluation.compare_models import discover_runs

        frame = pd.read_csv(uploaded)
        prepared = _prepare_upload_frame(frame, artifacts_dir, feature_columns)

        runs = discover_runs(runs_dir)
        run = runs.get(model_name)
        if run is None:
            st.error(
                f"{DISPLAY_NAMES[model_name]} is not run yet. "
                "Train it first, then upload again."
            )
            return

        model_file = run["metrics"].get("model_file", "model.h5")
        model_path = os.path.join(run["dir"], model_file)
        predictor = _load_predictor(
            model_name, model_path, len(class_mapping)
        )

        X = prepared.to_numpy(dtype=np.float32).reshape(
            -1, len(feature_columns), 1
        )
        probabilities = predictor.predict_proba(X)
        predicted_indices = np.argmax(probabilities, axis=1)
        confidence = probabilities.max(axis=1)
        reverse_mapping = {int(k): v for k, v in class_mapping.items()}
        predicted_labels = [
            reverse_mapping[int(i)] for i in predicted_indices
        ]

        st.subheader("Predicted class counts")
        st.bar_chart(pd.Series(predicted_labels).value_counts())

        st.subheader("Predictions")
        result_frame = frame.copy()
        result_frame["predicted_label"] = predicted_labels
        result_frame["confidence"] = confidence
        st.dataframe(result_frame.head(200))
        st.caption(
            f"{len(frame)} row(s) scored with {DISPLAY_NAMES[model_name]}. "
            "Confidence is the highest class probability."
        )
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Upload tab could not process the file: {exc}")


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

        model_path = os.path.join(models_dir, "federated_global_model.h5")
        background_path = os.path.join(artifacts_dir, "shap_background.npy")

        # Always built from the persisted background array — the dashboard
        # never re-samples a background set (SDS §14.10 / §18 / §22).
        explainer = _build_explainer(model_path, background_path)
        model = _load_model(model_path)

        X_test, _, _, feature_columns = _load_test_tensors(
            processed_path, artifacts_dir
        )

        sample_index = int(st.session_state.get("sample_index", 0))
        sample_index = min(sample_index, len(X_test) - 1)
        st.caption(
            f"Explaining test sample #{sample_index} "
            f"(selected on the Predictions tab)."
        )

        sample = X_test[sample_index: sample_index + 1]
        shap_values = explain_single_prediction(model, explainer, sample)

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
            )
        )

        summary_path = os.path.join(shap_plots_dir, "shap_summary_plot.png")
        if os.path.exists(summary_path):
            st.subheader("Global explanation")
            st.image(summary_path, caption="SHAP summary plot")
        else:
            raise FileNotFoundError(summary_path)

    except FileNotFoundError:
        st.error(
            "SHAP artifacts not found. "
            "Run experiments/run_explainability.py first."
        )
    except Exception as exc:  # pragma: no cover - defensive UI guard
        st.error(f"Explainability tab could not render: {exc}")


def main() -> None:
    """Render the four-tab dashboard.

    Returns:
        None
    """
    # set_page_config must be the first Streamlit command in the script.
    config = load_config("configs/config.yaml")
    st.set_page_config(
        page_title=config["dashboard"]["title"],
        layout="wide",
    )
    st.title(config["dashboard"]["title"])

    (
        overview,
        predictions,
        comparison,
        explainability,
        model_comparison,
        per_class,
        upload_csv,
    ) = st.tabs(
        [
            "Overview",
            "Predictions",
            "FL vs. Centralized",
            "Explainability",
            "Model comparison",
            "Per-class view",
            "Upload CSV",
        ]
    )

    # Each tab is rendered independently; a failure inside one is caught by
    # that tab's own handler and never prevents the others from rendering.
    with overview:
        render_overview_tab(config)

    with predictions:
        render_predictions_tab(config)

    with comparison:
        render_comparison_tab(config)

    with explainability:
        render_explainability_tab(config)

    with model_comparison:
        render_model_comparison_tab(config)

    with per_class:
        render_per_class_tab(config)

    with upload_csv:
        render_upload_tab(config)


if __name__ == "__main__":
    main()
