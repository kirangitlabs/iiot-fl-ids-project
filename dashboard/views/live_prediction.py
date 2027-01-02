"""Live Prediction view (sidebar section 4): batch prediction on a user-uploaded traffic CSV."""

import hashlib
import html
import io
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.analyst_chat import render_analyst_chat
from dashboard.shared import (
    DEFAULT_V2_MODEL_LABEL,
    DEFAULT_V2_MODEL_PATH,
    MAX_UPLOAD_BYTES,
    _build_explainer,
    _load_inference_bundle,
    _load_model,
    _parse_uploaded_csv,
    _predict_uploaded_file,
)
from dashboard.styles import (
    ERR_BG,
    ERR_BORDER,
    OK_BG,
    OK_BORDER,
    SURFACE_WHITE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    WARN_BG,
    WARN_BORDER,
    render_empty_state,
    render_model_bar,
    render_section_card,
    render_step_indicator,
)
from src.explainability.shap_utils import (
    explain_single_prediction,
    get_top_feature_contributions,
)
from src.inference.chunked import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_SHAP_SAMPLE_LIMIT,
    predict_csv_chunked,
)
from src.inference.predict import (
    InvalidInputError,
    format_incident_report_markdown,
    get_expected_input_columns,
    incident_report_to_csv_df,
    suggest_column_mappings,
)
from src.utils.model_io import CheckpointLoadError

LARGE_FILE_THRESHOLD_BYTES = 10 * 1024 * 1024
PREVIEW_NROWS = 5_000
DISPLAY_MAX_ROWS = 5_000


def _compute_stream_signature(uploaded_file) -> str:
    """Compute a SHA-256 signature by streaming 1 MB chunks without full copy."""
    digest = hashlib.sha256()
    uploaded_file.seek(0)
    while True:
        chunk = uploaded_file.read(1024 * 1024)
        if not chunk:
            break
        digest.update(chunk)
    uploaded_file.seek(0)
    return digest.hexdigest()


def _read_preview_csv(uploaded_file, nrows: int = PREVIEW_NROWS) -> pd.DataFrame:
    """Read a bounded leading slice of an uploaded CSV for mapping review."""
    uploaded_file.seek(0)
    try:
        frame = pd.read_csv(uploaded_file, nrows=nrows, low_memory=False)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError(
            "The uploaded CSV file is empty (no columns or rows found)."
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc
    finally:
        uploaded_file.seek(0)
    return frame


def _render_match_banner(
    match_level: str,
    num_matched: int,
    num_expected: int,
    detail: str,
) -> None:
    """Render a flat status banner distinguishing Full, Partial, and Blocked matches."""
    if match_level == "Full":
        bg, border, badge = OK_BG, OK_BORDER, "FULL MATCH"
    elif match_level == "Blocked":
        bg, border, badge = ERR_BG, ERR_BORDER, "BLOCKED"
    else:
        bg, border, badge = WARN_BG, WARN_BORDER, f"{match_level.upper()} MATCH"

    ratio_text = f"{num_matched} / {num_expected} required columns matched"
    st.markdown(
        f'<div style="background-color:{bg};border:1px solid {border};'
        f'border-left:4px solid {border};border-radius:6px;'
        f'padding:0.75rem 0.95rem;margin:0.5rem 0 0.85rem 0;">'
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;'
        f'gap:0.6rem;margin-bottom:0.25rem;">'
        f'<span style="background-color:{border};color:{SURFACE_WHITE};'
        f'font-size:0.7rem;font-weight:700;letter-spacing:0.05em;'
        f'padding:0.18rem 0.5rem;border-radius:4px;">{html.escape(badge)}</span>'
        f'<span style="color:{TEXT_PRIMARY};font-size:0.86rem;font-weight:600;'
        f'font-variant-numeric:tabular-nums;">{html.escape(ratio_text)}</span>'
        f"</div>"
        f'<div style="color:{TEXT_MUTED};font-size:0.84rem;line-height:1.45;">'
        f"{html.escape(detail)}"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_live_prediction_explanation(
    config: dict,
    results: pd.DataFrame,
    X_uploaded: np.ndarray,
    artifacts: dict,
    shap_row_numbers: list = None,
    shap_truncated: bool = False,
    model_path: str = DEFAULT_V2_MODEL_PATH,
    model_label: str = DEFAULT_V2_MODEL_LABEL,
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
            ``results`` (or with ``shap_row_numbers`` when bounded).
        artifacts: The inference bundle, supplying feature order and classes.
        shap_row_numbers: Optional list of 1-based row numbers corresponding to
            ``X_uploaded`` when only a bounded sample was kept for SHAP.
        shap_truncated: True when only a leading sample of rows is available
            for SHAP explanations.
        model_path: Path to the model checkpoint used for predictions.
        model_label: Human-readable name of the model used for predictions.

    Returns:
        None
    """
    st.divider()
    render_step_indicator(
        4,
        "SHAP explanation for a selected row",
        "Inspect signed feature contributions pushing toward or against the model's predicted class.",
        status="active",
    )
    render_model_bar(model_label)

    background_path = os.path.join(
        config["paths"]["artifacts_dir"], "shap_background.npy"
    )

    if not os.path.exists(background_path):
        st.warning(
            "SHAP background not found at "
            f"'{background_path}'. Run experiments/run_explainability.py to "
            "generate it — predictions above are unaffected."
        )
        return

    if shap_row_numbers is not None and len(shap_row_numbers) > 0:
        row_options = list(shap_row_numbers)
    else:
        row_options = results["row"].tolist()

    if not row_options or X_uploaded is None or len(X_uploaded) == 0:
        render_empty_state(
            "No rows available for SHAP explanation",
            "No feature vectors were retained for explanation. Predictions above remain available.",
        )
        return

    if shap_truncated:
        st.caption(
            f"Large upload: SHAP explanations are available for a bounded "
            f"sample of the first {len(row_options):,} predicted rows to keep "
            "memory usage safe."
        )

    with st.container(border=True):
        ctrl_row, ctrl_top = st.columns([2, 1])
        with ctrl_row:
            selected_row = st.selectbox(
                "Select a predicted row to explain",
                options=row_options,
                index=0,
                key="live_prediction_explain_row",
                help="Row numbers match the uploaded CSV's data lines.",
            )
        with ctrl_top:
            top_n = st.slider(
                "Number of features to show",
                min_value=10,
                max_value=20,
                value=15,
                key="live_prediction_top_n",
            )

    if shap_row_numbers is not None and len(shap_row_numbers) > 0:
        tensor_pos = int(shap_row_numbers.index(selected_row))
        table_pos = int(results.index[results["row"] == selected_row][0])
    else:
        # Positional lookup: results is row-aligned with X_uploaded.
        tensor_pos = int(results.index[results["row"] == selected_row][0])
        table_pos = tensor_pos
    sample = X_uploaded[tensor_pos: tensor_pos + 1]

    predicted_class = str(results.loc[table_pos, "predicted_class"])
    confidence = float(results.loc[table_pos, "confidence"])
    status = str(results.loc[table_pos, "status"])
    predicted_class_index = artifacts["class_names"].index(predicted_class)

    detail_row = st.columns(4)
    detail_row[0].metric("Row", int(selected_row))
    detail_row[1].metric("Predicted class", predicted_class)
    detail_row[2].metric("Confidence", f"{confidence:.4f}")
    detail_row[3].metric("Status", status)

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
    strongest = contribution_frame.iloc[0]

    render_section_card(
        "Strongest contributing factor",
        f"{strongest['feature']} (value {strongest['feature_value']:.4f}) "
        f"{strongest['direction']} the model's confidence in {predicted_class} "
        f"(SHAP {strongest['shap_value']:+.6f}).",
        subtitle=f"Row {int(selected_row)} | Predicted class: {predicted_class}",
    )

    with st.container(border=True):
        st.markdown(f"**Signed SHAP contributions toward `{predicted_class}`**")
        st.caption(
            "Positive values pushed the model toward this class; "
            "negative values pushed against it."
        )
        # Ascending so the largest magnitude lands at the top of a horizontal bar.
        chart_frame = contribution_frame.set_index("feature")[
            ["shap_value"]
        ].iloc[::-1]
        st.bar_chart(chart_frame, horizontal=True)

    with st.expander("Feature contribution table", expanded=True):
        st.dataframe(
            contribution_frame[
                ["feature", "feature_value", "shap_value", "direction"]
            ].style.format(
                {"feature_value": "{:.4f}", "shap_value": "{:+.6f}"}
            ),
            use_container_width=True,
            hide_index=True,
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
            "Upload any network-traffic CSV. Matching columns (and common "
            "aliases) are passed through the project's preprocessing artifacts "
            "and the selected model; missing required columns default to `0`, "
            "and extra/new columns are ignored and listed below."
        )
        render_section_card(
            "Read-only passive detection workflow",
            "The model detects, code summarises, and the AI only explains. Nothing blocks traffic.",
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
            st.code(
                "\n".join(
                    f"{i}. {col}" for i, col in enumerate(expected_columns, start=1)
                ),
                language="text",
            )

        model_options = {
            DEFAULT_V2_MODEL_LABEL: DEFAULT_V2_MODEL_PATH,
            "Centralized CNN-GRU": os.path.join(
                "outputs", "results_v2", "centralized_sqrt", "centralized_cnn_gru_sqrt_best_v2.h5"
            ),
        }

        def _on_live_upload_change() -> None:
            if st.session_state.get("live_prediction_upload") is None:
                st.session_state.pop("live_prediction_state", None)
                st.session_state.pop("live_mapping_file_sig", None)
                st.session_state.pop("live_mapping_choices", None)

        with st.container(border=True):
            upload_col, model_col = st.columns([3, 2])
            with upload_col:
                uploaded_file = st.file_uploader(
                    "Network traffic CSV",
                    type=["csv"],
                    key="live_prediction_upload",
                    on_change=_on_live_upload_change,
                )
            with model_col:
                selected_model_label = st.selectbox(
                    "Prediction model",
                    list(model_options.keys()),
                    index=0,
                    key="live_prediction_model",
                )
                st.caption(
                    f"Max file size: {MAX_UPLOAD_BYTES // (1024 * 1024)} MB. "
                    f"Files over {LARGE_FILE_THRESHOLD_BYTES // (1024 * 1024)} MB "
                    f"use chunked streaming ({DEFAULT_CHUNK_SIZE:,} rows/chunk)."
                )
        model_path = model_options[selected_model_label]

        results = None
        report = None
        X_uploaded = None
        active_model_label = selected_model_label
        active_model_path = model_path

        if uploaded_file is not None:
            file_size = getattr(uploaded_file, "size", None)
            if file_size is None:
                uploaded_file.seek(0, io.SEEK_END)
                file_size = uploaded_file.tell()
                uploaded_file.seek(0)
            if file_size > MAX_UPLOAD_BYTES:
                raise InvalidInputError(
                    f"The uploaded file is {file_size / (1024 * 1024):.1f} MB, "
                    f"which exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit. "
                    f"Split it into smaller files."
                )

            is_large_upload = file_size > LARGE_FILE_THRESHOLD_BYTES
            if is_large_upload:
                file_sig = _compute_stream_signature(uploaded_file)
                preview_df = _read_preview_csv(uploaded_file, nrows=PREVIEW_NROWS)
                file_bytes = None
                st.caption(
                    f"Large CSV detected ({file_size / (1024 * 1024):.1f} MB): "
                    f"column review uses the first {len(preview_df):,} row(s), and "
                    f"prediction runs in memory-safe chunks of "
                    f"{DEFAULT_CHUNK_SIZE:,} rows."
                )
            else:
                file_bytes = uploaded_file.getvalue()
                file_sig = hashlib.sha256(file_bytes).hexdigest()
                preview_df = _parse_uploaded_csv(file_bytes)
            suggestion = suggest_column_mappings(preview_df, artifacts)

            # Initialize editable mappings once per uploaded file.
            if st.session_state.get("live_mapping_file_sig") != file_sig:
                st.session_state["live_mapping_file_sig"] = file_sig
                st.session_state["live_mapping_choices"] = dict(
                    suggestion["mappings"]
                )
                st.session_state.pop("live_prediction_state", None)

            step1_status = (
                "done"
                if st.session_state.get("live_prediction_state") is not None
                else "active"
            )
            render_step_indicator(
                1,
                "Review column mappings",
                "Verify suggested mappings or choose (ignore) before scoring. Two source columns cannot map to the same target. Label columns (Attack_type, Attack_label) and completely empty columns are excluded automatically.",
                status=step1_status,
            )

            if suggestion["protected_columns"] or suggestion.get("display_only_columns"):
                excl_left, excl_right = st.columns(2)
                if suggestion["protected_columns"]:
                    excl_left.info(
                        "Label column(s) kept out of model inputs: "
                        + ", ".join(f"`{c}`" for c in suggestion["protected_columns"])
                    )
                if suggestion.get("display_only_columns"):
                    excl_right.info(
                        "Display-only column(s) kept for Incident Report (never passed to model): "
                        + ", ".join(f"`{c}`" for c in suggestion["display_only_columns"])
                    )
            if suggestion["empty_columns"]:
                st.caption(
                    "Completely empty column(s) excluded from matching: "
                    + ", ".join(f"`{c}`" for c in suggestion["empty_columns"])
                )

            target_options = ["(ignore)"] + list(expected_columns)
            saved_choices = dict(st.session_state.get("live_mapping_choices", {}))
            mappable_cols = [
                c
                for c in preview_df.columns
                if c not in set(suggestion["protected_columns"])
                and c not in set(suggestion.get("display_only_columns", []))
                and c not in set(suggestion["empty_columns"])
            ]

            edited_mapping = {}
            with st.expander(
                f"Edit suggested mappings ({len(saved_choices)} mapped)",
                expanded=bool(
                    suggestion["risky_mappings"] or suggestion["protocol_warnings"]
                ),
            ):
                hdr_src, hdr_dst = st.columns([2, 3])
                hdr_src.caption("SOURCE COLUMN")
                hdr_dst.caption("TARGET MODEL COLUMN")
                for src in mappable_cols:
                    default_target = saved_choices.get(src, "(ignore)")
                    default_idx = (
                        target_options.index(default_target)
                        if default_target in target_options
                        else 0
                    )
                    col_src, col_dst = st.columns([2, 3])
                    col_src.markdown(f"`{src}`")
                    choice = col_dst.selectbox(
                        f"Map {src}",
                        target_options,
                        index=default_idx,
                        key=f"map_{file_sig[:8]}_{src}",
                        label_visibility="collapsed",
                    )
                    if choice != "(ignore)":
                        edited_mapping[src] = choice

            # Persist latest edited mapping.
            st.session_state["live_mapping_choices"] = dict(edited_mapping)

            # Check for duplicate targets in real time.
            seen_targets = {}
            duplicate_msgs = []
            for src, dst in edited_mapping.items():
                if dst in seen_targets:
                    duplicate_msgs.append(
                        f"`{seen_targets[dst]}` and `{src}` are both mapped to `{dst}`"
                    )
                else:
                    seen_targets[dst] = src

            if duplicate_msgs:
                st.error(
                    "Duplicate target mapping(s) not allowed: "
                    + "; ".join(duplicate_msgs)
                )

            # Show risky mapping & protocol hints inside the review step.
            active_aliases = {
                s: d for s, d in edited_mapping.items() if s != d
            }
            for item in suggestion["risky_mappings"]:
                if (
                    item["source"] in edited_mapping
                    and edited_mapping[item["source"]] == item["target"]
                ):
                    st.warning(f"Risky mapping: {item['reason']}")
            for msg in suggestion["protocol_warnings"]:
                st.warning(f"Protocol check: {msg}")

            mapping_json = json.dumps(edited_mapping, sort_keys=True)
            run_sig = (file_sig, model_path, mapping_json)

            # Clear stale results if file, model, or mapping changed.
            existing_state = st.session_state.get("live_prediction_state")
            if existing_state is not None and existing_state.get("run_sig") != run_sig:
                st.session_state.pop("live_prediction_state", None)
                existing_state = None

            run_clicked = st.button(
                f"Run Prediction ({selected_model_label})",
                type="primary",
                disabled=bool(duplicate_msgs),
            )

            if run_clicked:
                if is_large_upload:
                    status_placeholder = st.empty()

                    def _on_progress(rows_done: int, chunk_num: int) -> None:
                        status_placeholder.info(
                            f"Processed {rows_done:,} rows ({chunk_num} chunk(s))..."
                        )

                    with st.spinner(
                        f"Streaming and predicting with {selected_model_label}..."
                    ):
                        model = _load_model(model_path)
                        results, report, X_uploaded = predict_csv_chunked(
                            uploaded_file,
                            model,
                            artifacts,
                            chunk_size=DEFAULT_CHUNK_SIZE,
                            column_mapping=edited_mapping,
                            return_features=True,
                            max_shap_rows=DEFAULT_SHAP_SAMPLE_LIMIT,
                            progress_callback=_on_progress,
                        )
                    status_placeholder.empty()
                else:
                    with st.spinner(
                        f"Checking schema and predicting with {selected_model_label}..."
                    ):
                        results, report, X_uploaded = _predict_uploaded_file(
                            file_bytes,
                            artifacts_dir,
                            model_path,
                            mapping_json=mapping_json,
                        )
                st.session_state["live_prediction_state"] = {
                    "run_sig": run_sig,
                    "file_name": uploaded_file.name,
                    "model_label": selected_model_label,
                    "model_path": model_path,
                    "results": results,
                    "report": report,
                    "X_uploaded": X_uploaded,
                }
            elif existing_state is not None:
                results = existing_state["results"]
                report = existing_state["report"]
                X_uploaded = existing_state["X_uploaded"]
                active_model_label = existing_state.get(
                    "model_label", selected_model_label
                )
                active_model_path = existing_state.get("model_path", model_path)
            else:
                render_empty_state(
                    "Ready to run predictions",
                    "Review the column mappings above and click Run Prediction to generate compatibility checks, predictions, incident summaries, and SHAP explanations.",
                )
                return

        elif "live_prediction_state" in st.session_state:
            saved = st.session_state["live_prediction_state"]
            results = saved["results"]
            report = saved["report"]
            X_uploaded = saved["X_uploaded"]
            active_model_label = saved.get("model_label", DEFAULT_V2_MODEL_LABEL)
            active_model_path = saved.get("model_path", DEFAULT_V2_MODEL_PATH)
            st.caption(
                f"Showing last run: `{saved['file_name']}` "
                f"(model: {active_model_label})"
            )
        else:
            render_empty_state(
                "No traffic CSV uploaded",
                "Upload a CSV file above to review column mappings, verify schema compatibility, run predictions, and inspect SHAP explanations.",
            )
            return

        schema_report = report.get("schema_report")
        if schema_report is not None:
            st.divider()
            render_step_indicator(
                2,
                "Column compatibility & data checks",
                "Schema match level, data quality warnings, and matched/missing/extra column breakdown.",
                status="active" if report.get("blocked") else "done",
            )
            match_level = schema_report.get("match_level", "Unknown")
            if match_level == "Full":
                match_detail = (
                    "All required columns matched. Note: matching all columns "
                    "does not guarantee that predictions are correct."
                )
            elif match_level == "Blocked":
                match_detail = (
                    report.get("blocked_reason")
                    or "Below 50% required columns matched."
                )
            else:
                match_detail = "Missing required columns were filled with 0."
            _render_match_banner(
                match_level,
                schema_report["num_matched"],
                schema_report["num_expected"],
                match_detail,
            )

            compat_row = st.columns(3)
            compat_row[0].metric(
                "Matched (Used)",
                f"{schema_report['num_matched']} / {schema_report['num_expected']}",
            )
            compat_row[1].metric(
                "Missing (Filled with 0)",
                f"{schema_report['num_missing']}",
            )
            compat_row[2].metric(
                "New / Extra (Ignored)",
                f"{schema_report['num_extra']}",
            )

            for item in schema_report.get("risky_mappings", []):
                st.warning(f"Risky mapping: {item['reason']}")
            for msg in schema_report.get("protocol_warnings", []):
                st.warning(f"Protocol mismatch: {msg}")
            for ow in schema_report.get("out_of_range_warnings", []):
                pct = ow["out_of_range_ratio"] * 100.0
                st.warning(
                    f"Range warning for `{ow['column']}`: "
                    f"{ow['out_of_range_count']:,} / {ow['total_finite']:,} "
                    f"({pct:.1f}%) value(s) fall far outside training range "
                    f"[{ow['train_min']:.4g}, {ow['train_max']:.4g}] "
                    f"(seen [{ow['min_seen']:.4g}, {ow['max_seen']:.4g}])."
                )

            if schema_report.get("empty_columns_excluded"):
                st.caption(
                    "Completely empty column(s) excluded from matched: "
                    + ", ".join(
                        f"`{c}`" for c in schema_report["empty_columns_excluded"]
                    )
                )

            bad_per_col = schema_report.get("bad_values_per_column", {})
            if bad_per_col:
                with st.expander(
                    f"Bad-value counts per column ({sum(bad_per_col.values()):,} bad cells)"
                ):
                    st.code(
                        "\n".join(
                            f"{col}: {cnt:,}" for col, cnt in bad_per_col.items()
                        ),
                        language="text",
                    )

            if report.get("invalid_row_numbers"):
                skipped = report["invalid_row_numbers"]
                preview = ", ".join(str(number) for number in skipped[:20])
                suffix = "" if len(skipped) <= 20 else ", ..."
                st.warning(
                    f"{len(skipped):,} row(s) skipped (>50% of matched numeric "
                    f"values were blank, infinite, or non-numeric). "
                    f"Original row number(s): {preview}{suffix}"
                )

            if schema_report.get("num_sanitized_cells", 0) > 0:
                st.caption(
                    f"{schema_report['num_rows_with_sanitized_values']:,} predicted "
                    f"row(s) had {schema_report['num_sanitized_cells']:,} bad numeric "
                    "value(s) replaced with 0."
                )

            with st.expander("Column Details"):
                mapped_aliases = schema_report.get("mapped_aliases", {})
                inverse_aliases = {dst: src for src, dst in mapped_aliases.items()}
                matched_lines = [
                    f"{inverse_aliases[col]} -> {col}"
                    if col in inverse_aliases
                    else col
                    for col in schema_report["matched"]
                ]
                missing_lines = list(schema_report["missing_filled"])
                extra_lines = list(schema_report["extra_ignored"])

                col_used, col_missing, col_extra = st.columns(3)
                with col_used:
                    st.markdown(f"**Used for prediction ({len(matched_lines)})**")
                    st.code(
                        "\n".join(matched_lines) if matched_lines else "(none)",
                        language="text",
                    )
                with col_missing:
                    st.markdown(
                        f"**Missing — defaulted to 0 ({len(missing_lines)})**"
                    )
                    st.code(
                        "\n".join(missing_lines) if missing_lines else "(none)",
                        language="text",
                    )
                with col_extra:
                    st.markdown(
                        f"**New / Unsupported — ignored ({len(extra_lines)})**"
                    )
                    st.code(
                        "\n".join(extra_lines) if extra_lines else "(none)",
                        language="text",
                    )

        # If blocked (low match or no valid rows), stop cleanly after showing report.
        if report.get("blocked"):
            if report.get("status") == "no_valid_rows":
                st.error(report.get("blocked_reason") or "No valid rows remained.")
            return

        st.divider()
        render_step_indicator(
            3,
            "Summary, predictions & incident report",
            "Aggregate counts, per-row classifications, class distribution, and predicted attack summary.",
            status="done",
        )
        render_model_bar(active_model_label)
        attack_count = int((results["status"] == "Attack").sum())
        normal_count = int((results["status"] == "Normal").sum())

        metrics_row = st.columns(4)
        metrics_row[0].metric("Rows uploaded", f"{report['num_input_rows']:,}")
        metrics_row[1].metric("Rows predicted", f"{report['num_predicted_rows']:,}")
        metrics_row[2].metric("Normal", f"{normal_count:,}")
        metrics_row[3].metric("Attack", f"{attack_count:,}")

        evaluation = report.get("evaluation")
        if evaluation is not None:
            with st.container(border=True):
                st.subheader("Real accuracy (from `Attack_type` — never passed to model)")
                st.caption(
                    f"Rows skipped for bad data: {evaluation['num_skipped_bad_rows']:,} | "
                    f"Predicted rows with unknown/blank labels: "
                    f"{evaluation['num_unknown_label_rows']:,} | "
                    f"Rows evaluated: {evaluation['num_evaluated_rows']:,}"
                )
                if evaluation["present_true_labels"]:
                    st.write(
                        "**True classes present in file:** "
                        + ", ".join(f"`{c}`" for c in evaluation["present_true_labels"])
                    )
                if evaluation["unknown_labels"]:
                    st.warning(
                        "Unknown label name(s) reported (not guessed): "
                        + ", ".join(f"`{u}`" for u in evaluation["unknown_labels"])
                    )
                if evaluation["num_evaluated_rows"] > 0:
                    eval_cols = st.columns(2)
                    eval_cols[0].metric(
                        "Accuracy", f"{evaluation['accuracy'] * 100:.2f}%"
                    )
                    eval_cols[1].metric(
                        "Macro F1 (true classes present)",
                        f"{evaluation['macro_f1']:.4f}",
                    )
                    if evaluation["confusion_matrix"] is not None:
                        with st.expander("Confusion matrix (rows=true, cols=predicted)"):
                            st.table(evaluation["confusion_matrix"])

        if schema_report is None and report["ignored_columns"]:
            st.caption(
                f"{len(report['ignored_columns'])} uploaded column(s) were not "
                f"model inputs and were ignored."
            )

        st.subheader("Predictions")
        if len(results) > DISPLAY_MAX_ROWS:
            st.caption(
                f"Showing the first {DISPLAY_MAX_ROWS:,} of {len(results):,} rows in the table. "
                "Class distribution, incident report, and downloads include all rows."
            )
        st.dataframe(
            results.head(DISPLAY_MAX_ROWS).style.format({"confidence": "{:.4f}"}),
            use_container_width=True,
            hide_index=True,
        )

        with st.container(border=True):
            st.markdown("**Predicted class distribution**")
            st.bar_chart(results["predicted_class"].value_counts())

        st.download_button(
            "Download predictions as CSV",
            data=results.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
        )

        incident_report = report.get("incident_report")
        if incident_report is not None:
            st.divider()
            st.subheader("Incident Report (Predicted Attacks)")
            render_model_bar(active_model_label)
            if incident_report.get("unreliable"):
                st.warning(
                    "This incident report is marked **unreliable** because the "
                    "uploaded file had a **partial** column match (missing "
                    "columns were filled with `0`)."
                )
            st.caption(
                "Source IP and target IP are display-only values from the "
                "uploaded file (never passed to the model). A source IP is "
                "not confirmed as an attacker."
            )

            entries = incident_report.get("entries", [])
            if not entries:
                render_empty_state(
                    "No predicted attacks detected",
                    "No predicted attacks were found in the predicted rows.",
                )
            else:
                table_rows = [
                    {
                        "Predicted attack": e["predicted_attack"],
                        "Severity": e["severity"],
                        "Row count": e["row_count"],
                        "Share": f"{e['share_of_attacks'] * 100:.1f}%",
                        "Avg confidence": f"{e['avg_confidence']:.4f}",
                        "Top source IPs": e["top_source_ips"],
                        "Top target IPs": e["top_target_ips"],
                        "First seen": e["first_seen"],
                        "Last seen": e["last_seen"],
                    }
                    for e in entries
                ]
                st.dataframe(
                    pd.DataFrame(table_rows),
                    use_container_width=True,
                    hide_index=True,
                )

                st.markdown("**Attack guidance & precautions**")
                for e in entries:
                    with st.expander(
                        f"{e['predicted_attack']}  |  Severity: {e['severity']}  |  "
                        f"{e['row_count']} row(s)"
                    ):
                        if e["precautions"]:
                            info_col, prec_col = st.columns([2, 3])
                            with info_col:
                                st.markdown("**Meaning**")
                                st.write(e["meaning"])
                            with prec_col:
                                st.markdown("**Precautions**")
                                for p in e["precautions"]:
                                    st.markdown(f"- {p}")
                        else:
                            st.markdown("**Meaning**")
                            st.write(e["meaning"])

                dl_md, dl_csv = st.columns(2)
                dl_md.download_button(
                    "Download Incident Report (Markdown)",
                    data=format_incident_report_markdown(
                        incident_report, model_name=active_model_label
                    ).encode("utf-8"),
                    file_name="incident_report.md",
                    mime="text/markdown",
                )
                dl_csv.download_button(
                    "Download Incident Report (CSV)",
                    data=incident_report_to_csv_df(
                        incident_report, model_name=active_model_label
                    )
                    .to_csv(index=False)
                    .encode("utf-8"),
                    file_name="incident_report.csv",
                    mime="text/csv",
                )

            st.divider()
            render_analyst_chat(incident_report, schema_report=schema_report)

        _render_live_prediction_explanation(
            config,
            results,
            X_uploaded,
            artifacts,
            shap_row_numbers=report.get("shap_sample_row_numbers"),
            shap_truncated=bool(report.get("shap_sample_truncated", False)),
            model_path=active_model_path,
            model_label=active_model_label,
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
