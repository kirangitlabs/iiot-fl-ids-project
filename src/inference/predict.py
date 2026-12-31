"""User-facing batch inference for the IIoT Federated IDS project.

This module implements the read-only path

    user CSV -> existing preprocessing artifacts -> federated global CNN-GRU
             -> predicted class + confidence + Normal/Attack status

It is deliberately thin. Every fitted object it uses was produced by
``run_preprocessing_pipeline`` and persisted to ``outputs/artifacts/``, and the
model is the persisted federated global model. Nothing here fits, trains,
re-samples, or writes to ``outputs/`` or ``data/``.

Three rules this module exists to honour
----------------------------------------

1. **No second preprocessing pipeline (SDS §14.2).** The categorical encoding
   is applied by ``apply_categorical_transformer`` — the same function
   ``run_preprocessing_pipeline`` calls — using the same persisted bundle. The
   scaling is applied by the same persisted ``MinMaxScaler`` instance. The
   tensor reshape is done by ``prepare_model_features``, which is also what
   ``prepare_model_ready_data`` calls. There is no encoding, scaling or
   reshaping logic written out again here.

2. **Feature order comes from ``feature_names.pkl``, never from the upload.**
   The final frame is reindexed onto the persisted feature order before it
   reaches the model, so a user's column ordering is irrelevant and a silently
   transposed feature vector is impossible.

3. **The class mapping is loaded, never hardcoded.** ``num_classes`` is
   ``len(class_mapping)`` and the Normal/Attack split is decided by comparing
   the predicted class name against ``config["dataset"]["normal_class_value"]``.

Expected upload format
----------------------
A CSV in the *raw* Edge-IIoTset column format — the same columns the raw
capture has, minus nothing in particular. Only the columns the fitted encoders
actually consume are required (see :func:`get_expected_input_columns`); the
identifier columns dropped by ``config["dataset"]["drop_columns"]``, and the
``Attack_type`` / ``Attack_label`` columns if the user leaves them in, are
ignored rather than rejected.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd

from src.preprocessing.encode_normalize import (
    apply_categorical_transformer,
    prepare_model_features,
)
from src.utils.model_io import load_saved_model


#: The compatibility re-save of the federated global model, produced for the
#: pinned Keras 2.15 runtime. It is the preferred checkpoint for every
#: user-facing prediction. Declared once here so the dashboard, the
#: explainability script and the evaluation package cannot drift onto
#: different weights.
FEDERATED_GLOBAL_MODEL_FILENAME = "federated_global_model_keras215_v2.h5"

#: The original training output written by ``run_federated.py``. Used as a
#: fallback when the compatibility re-save is absent, so a from-scratch run is
#: usable without a separate re-save step.
FEDERATED_TRAINING_OUTPUT_FILENAME = "federated_global_model.h5"


def resolve_federated_model_path(
    config: dict,
    models_dir: str = None,
) -> str:
    """Return the federated checkpoint the user-facing path should load.

    Purpose:
        ``run_federated.py`` writes ``federated_global_model.h5``, while the
        shipped installation also contains a Keras-2.15 re-save. Prefer the
        re-save, but fall back to the training output so a fresh run does not
        leave the dashboard pointing at a file that was never produced.

    Args:
        config: The fully merged configuration from ``load_config``.
        models_dir: Optional override for ``config["paths"]["models_dir"]``.

    Returns:
        str: The first existing checkpoint path, preferred name first.

    Raises:
        FileNotFoundError: If neither checkpoint exists.
    """
    if models_dir is None:
        models_dir = config["paths"]["models_dir"]

    for name in (
        FEDERATED_GLOBAL_MODEL_FILENAME,
        FEDERATED_TRAINING_OUTPUT_FILENAME,
    ):
        candidate = os.path.join(models_dir, name)
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        f"No federated global model found in '{models_dir}' (looked for "
        f"'{FEDERATED_GLOBAL_MODEL_FILENAME}' and "
        f"'{FEDERATED_TRAINING_OUTPUT_FILENAME}'). Run "
        f"experiments/run_federated.py first."
    )


class InvalidInputError(ValueError):
    """Raised when an uploaded CSV cannot be mapped onto the model's inputs.

    Carries a message written for the person who uploaded the file, since it is
    surfaced directly in the dashboard rather than in a stack trace.
    """


def load_inference_model(config: dict, model_path: str = None):
    """Load the persisted federated model used by the user-facing path.

    Purpose:
        Route inference through the same checkpoint loader as evaluation and
        SHAP, so every read-only consumer handles the mixed Keras checkpoint
        generations identically. Native Keras loading is still attempted first;
        the compatibility path only rebuilds the configured architecture when
        the file was written by a newer Keras than the pinned environment.

    Args:
        config: The fully merged configuration from ``load_config``.
        model_path: Optional explicit checkpoint path. Defaults to
            :func:`resolve_federated_model_path`, which prefers
            ``FEDERATED_GLOBAL_MODEL_FILENAME`` and falls back to the
            training output ``FEDERATED_TRAINING_OUTPUT_FILENAME``.

    Returns:
        tensorflow.keras.Model: The inference model with all trained tensors
            restored. The rebuild fallback returns a compiled model; callers
            that need ``evaluate``/``fit`` compile it themselves.

    Raises:
        FileNotFoundError: If no federated checkpoint exists.
        src.utils.model_io.CheckpointLoadError: If the checkpoint cannot be
            loaded faithfully.
    """
    if model_path is None:
        model_path = resolve_federated_model_path(config)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Federated global model not found: '{model_path}'. Run "
            f"experiments/run_federated.py first."
        )

    return load_saved_model(model_path, config)


def load_inference_artifacts(config: dict) -> dict:
    """Load every persisted artifact the prediction path needs.

    Purpose:
        Read the fitted encoders, the scaler, the feature order and the class
        mapping that ``run_preprocessing_pipeline`` already wrote. Nothing is
        fitted or regenerated here — a missing artifact is an error, never a
        trigger to recompute.

    Args:
        config: The fully merged configuration from ``load_config``.

    Returns:
        dict: The inference bundle, with keys ``feature_columns``,
            ``categorical_encoder``, ``scaler``, ``class_mapping``,
            ``class_names``, ``num_classes``, ``numeric_columns`` and
            ``normal_class_value``.

    Raises:
        FileNotFoundError: If any required artifact is absent from
            ``config["paths"]["artifacts_dir"]``.
    """
    artifacts_dir = config["paths"]["artifacts_dir"]

    def _read_pickle(filename: str):
        path = os.path.join(artifacts_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        with open(path, "rb") as handle:
            return pickle.load(handle)

    feature_columns = _read_pickle("feature_names.pkl")
    categorical_encoder = _read_pickle("categorical_encoder.pkl")
    scaler = _read_pickle("scaler.pkl")

    class_mapping_path = os.path.join(artifacts_dir, "class_mapping.json")
    if not os.path.exists(class_mapping_path):
        raise FileNotFoundError(class_mapping_path)
    with open(class_mapping_path, "r", encoding="utf-8") as handle:
        class_mapping = json.load(handle)

    num_classes = len(class_mapping)
    class_names = [class_mapping[str(i)] for i in range(num_classes)]

    # The columns the scaler was fit on are the columns it must be handed back,
    # in that same order. sklearn records them when it is fit on a DataFrame;
    # the fallback derives the same set from the persisted feature order for
    # scalers fit on a bare array.
    recorded = getattr(scaler, "feature_names_in_", None)
    if recorded is not None:
        numeric_columns = list(recorded)
    else:
        generated = set(categorical_encoder["onehot_feature_names"])
        frequency = set(categorical_encoder["frequency_columns"])
        numeric_columns = [
            column
            for column in feature_columns
            if column not in generated and column not in frequency
        ]

    return {
        "feature_columns": list(feature_columns),
        "categorical_encoder": categorical_encoder,
        "scaler": scaler,
        "class_mapping": class_mapping,
        "class_names": class_names,
        "num_classes": num_classes,
        "numeric_columns": numeric_columns,
        "normal_class_value": config["dataset"]["normal_class_value"],
    }


def get_expected_input_columns(artifacts: dict) -> list:
    """Return the raw column names an uploaded CSV must provide.

    Purpose:
        Define the upload contract from the fitted artifacts rather than from a
        hardcoded schema list, so it can never fall out of step with what the
        encoders actually consume. The set is the scaler's numeric columns plus
        the source columns of the categorical encoders — i.e. exactly the raw
        columns that survive ``drop_columns`` and feed the 88 model features.

    Args:
        artifacts: The bundle from :func:`load_inference_artifacts`.

    Returns:
        list[str]: Required raw column names, numeric columns first, then the
            one-hot sources, then the frequency-encoded sources.
    """
    categorical_encoder = artifacts["categorical_encoder"]
    return (
        list(artifacts["numeric_columns"])
        + list(categorical_encoder["onehot_columns"])
        + list(categorical_encoder["frequency_columns"])
    )


def validate_uploaded_dataframe(df: pd.DataFrame, artifacts: dict) -> tuple:
    """Check an uploaded frame against the expected input structure.

    Purpose:
        Reject an unusable file with a message the uploader can act on, and
        separate merely-unusable *rows* from an unusable *file*. A missing
        column is fatal for the whole upload; a row whose numeric cell cannot
        be parsed is dropped and reported, so one malformed line does not cost
        the user the other ten thousand predictions.

    Args:
        df: The DataFrame parsed from the uploaded CSV.
        artifacts: The bundle from :func:`load_inference_artifacts`.

    Returns:
        tuple: ``(valid_frame, report)``. ``valid_frame`` contains only the
            required columns, only the parseable rows, with numeric columns
            coerced to float and a ``RangeIndex``. ``report`` carries
            ``row_numbers`` (1-based line numbers in the uploaded CSV, aligned
            with ``valid_frame``), ``num_input_rows``, ``num_valid_rows``,
            ``invalid_row_numbers`` and ``ignored_columns``.

    Raises:
        InvalidInputError: If the frame has no rows, or if any required column
            is absent, or if every row fails numeric parsing.
    """
    if df is None or len(df) == 0:
        raise InvalidInputError("The uploaded CSV contains no data rows.")

    required_columns = get_expected_input_columns(artifacts)
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f", and {len(missing) - 10} more"
        raise InvalidInputError(
            f"The uploaded CSV is missing {len(missing)} required column(s) "
            f"out of {len(required_columns)}: {preview}{suffix}. The file must "
            f"use the raw Edge-IIoTset column names."
        )

    ignored_columns = [
        column for column in df.columns if column not in set(required_columns)
    ]

    working = df.loc[:, required_columns].copy()

    # 1-based line numbers as the user sees them in a spreadsheet, captured
    # before any row is dropped so the reported numbers still point at the
    # original file.
    row_numbers = np.arange(1, len(working) + 1)

    numeric_columns = list(artifacts["numeric_columns"])
    if numeric_columns:
        # errors="coerce" turns an unparseable cell into NaN instead of raising,
        # which is what lets a single bad row be isolated and reported rather
        # than aborting the whole upload.
        working[numeric_columns] = working[numeric_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        # Reject both NaN (missing/unparseable) and inf/-inf values.
        valid_mask = np.isfinite(
            working[numeric_columns].to_numpy(dtype=float)
        ).all(axis=1)
    else:
        valid_mask = np.ones(len(working), dtype=bool)

    invalid_row_numbers = row_numbers[~valid_mask].tolist()

    if not valid_mask.any():
        raise InvalidInputError(
            f"None of the {len(working)} uploaded row(s) could be parsed: every "
            f"row has a missing or non-numeric value in at least one required "
            f"numeric column."
        )

    valid_frame = working.loc[valid_mask].reset_index(drop=True)

    report = {
        "row_numbers": row_numbers[valid_mask],
        "num_input_rows": int(len(working)),
        "num_valid_rows": int(len(valid_frame)),
        "invalid_row_numbers": invalid_row_numbers,
        "ignored_columns": ignored_columns,
    }

    return valid_frame, report


#: Common column-name aliases from external packet-level IoT/IIoT datasets
#: (e.g., MQTTset, MQTT-IoT-IDS2020) mapped to canonical Edge-IIoTset names.
DEFAULT_COLUMN_ALIASES = {
    "arp_opcode": "arp.opcode",
    "arp_hw_size": "arp.hw.size",
    "icmp_checksum": "icmp.checksum",
    "icmp_seq_le": "icmp.seq_le",
    "icmp_transmit_timestamp": "icmp.transmit_timestamp",
    "icmp_unused": "icmp.unused",
    "http_content_length": "http.content_length",
    "http_request_method": "http.request.method",
    "http_response": "http.response",
    "http_tls_port": "http.tls_port",
    "tcp_ack": "tcp.ack",
    "tcp_ack_raw": "tcp.ack_raw",
    "tcp_checksum": "tcp.checksum",
    "tcp_connection_fin": "tcp.connection.fin",
    "tcp_connection_rst": "tcp.connection.rst",
    "tcp_connection_syn": "tcp.connection.syn",
    "tcp_connection_synack": "tcp.connection.synack",
    "tcp_dstport": "tcp.dstport",
    "tcp_dport": "tcp.dstport",
    "dst_port": "tcp.dstport",
    "dport": "tcp.dstport",
    "tcp_flags": "tcp.flags",
    "tcp_flags_ack": "tcp.flags.ack",
    "tcp_len": "tcp.len",
    "tcp_seq": "tcp.seq",
    "udp_port": "udp.port",
    "udp_dstport": "udp.port",
    "udp_stream": "udp.stream",
    "udp_time_delta": "udp.time_delta",
    "dns_qry_name": "dns.qry.name",
    "dns_qry_qu": "dns.qry.qu",
    "dns_qry_type": "dns.qry.type",
    "dns_retransmission": "dns.retransmission",
    "dns_retransmit_request": "dns.retransmit_request",
    "dns_retransmit_request_in": "dns.retransmit_request_in",
    "mqtt_conack_flags": "mqtt.conack.flags",
    "mqtt_conflag_cleansess": "mqtt.conflag.cleansess",
    "mqtt_conflags": "mqtt.conflags",
    "mqtt_hdrflags": "mqtt.hdrflags",
    "mqtt_len": "mqtt.len",
    "mqtt_messagelength": "mqtt.len",
    "mqtt_msg_decoded_as": "mqtt.msg_decoded_as",
    "mqtt_msgtype": "mqtt.msgtype",
    "mqtt_messagetype": "mqtt.msgtype",
    "mqtt_proto_len": "mqtt.proto_len",
    "mqtt_protolen": "mqtt.proto_len",
    "mqtt_protoname": "mqtt.protoname",
    "mqtt_topic": "mqtt.topic",
    "mqtt_topic_len": "mqtt.topic_len",
    "mqtt_topiclength": "mqtt.topic_len",
    "mqtt_ver": "mqtt.ver",
    "mbtcp_len": "mbtcp.len",
    "mbtcp_trans_id": "mbtcp.trans_id",
    "mbtcp_unit_id": "mbtcp.unit_id",
}


def adapt_dataframe_for_inference(
    df: pd.DataFrame,
    artifacts: dict,
    aliases: dict = None,
    low_match_threshold: float = 0.5,
) -> tuple:
    """Adapt an arbitrary uploaded DataFrame onto the model's expected schema.

    Purpose:
        Allow external or partial CSV files to run through the frozen model
        without crashing on missing, renamed, or extra columns, while returning
        a transparent 3-category schema report (matched / missing_filled /
        extra_ignored).

    Behavior:
        1. Exact matches (and whitespace-trimmed exact matches) take priority.
        2. Remaining required columns are matched case-insensitively or via
           ``DEFAULT_COLUMN_ALIASES`` (merged with optional caller ``aliases``).
        3. Missing numeric columns are filled with ``0.0`` and missing
           categorical columns with ``"0"`` (never medians).
        4. Unparseable numeric values, ``NaN``, ``+inf``, and ``-inf`` are
           sanitized to ``0.0`` so preprocessing and scaling never raise.
        5. Extra/new columns not mapped to any required column are ignored and
           listed in ``schema_report["extra_ignored"]``.

    Args:
        df: The DataFrame parsed from an uploaded CSV.
        artifacts: The bundle from :func:`load_inference_artifacts`.
        aliases: Optional dict mapping lowercase source column names to
            canonical required column names, overriding defaults.
        low_match_threshold: Threshold below which
            ``schema_report["low_match_warning"]`` is set to ``True``.

    Returns:
        tuple: ``(adapted_frame, report)`` where ``adapted_frame`` has all
            required columns in canonical order and ``report`` includes both
            standard validation keys and ``schema_report``.

    Raises:
        InvalidInputError: If ``df`` is ``None`` or has zero rows.
    """
    if df is None or len(df) == 0:
        raise InvalidInputError("The uploaded CSV contains no data rows.")

    required_columns = get_expected_input_columns(artifacts)
    required_set = set(required_columns)
    numeric_columns = list(artifacts["numeric_columns"])
    numeric_set = set(numeric_columns)

    alias_map = dict(DEFAULT_COLUMN_ALIASES)
    if aliases:
        for src, dst in aliases.items():
            alias_map[str(src).strip().lower()] = str(dst)

    # Index uploaded columns while preserving original names.
    source_cols = list(df.columns)
    used_source_cols = set()
    canonical_to_source = {}
    mapped_aliases = {}

    # Pass 1: exact matches.
    for col in source_cols:
        if col in required_set and col not in canonical_to_source:
            canonical_to_source[col] = col
            used_source_cols.add(col)

    # Pass 2: trimmed exact matches.
    for col in source_cols:
        if col in used_source_cols:
            continue
        trimmed = str(col).strip()
        if trimmed in required_set and trimmed not in canonical_to_source:
            canonical_to_source[trimmed] = col
            used_source_cols.add(col)
            mapped_aliases[col] = trimmed

    # Pass 3: case-insensitive canonical matches.
    lower_required = {c.lower(): c for c in required_columns}
    for col in source_cols:
        if col in used_source_cols:
            continue
        norm = str(col).strip().lower()
        target = lower_required.get(norm)
        if target and target not in canonical_to_source:
            canonical_to_source[target] = col
            used_source_cols.add(col)
            mapped_aliases[col] = target

    # Pass 4: alias map matches.
    for col in source_cols:
        if col in used_source_cols:
            continue
        norm = str(col).strip().lower()
        target = alias_map.get(norm)
        if target in required_set and target not in canonical_to_source:
            canonical_to_source[target] = col
            used_source_cols.add(col)
            mapped_aliases[col] = target

    matched = [c for c in required_columns if c in canonical_to_source]
    missing_filled = [c for c in required_columns if c not in canonical_to_source]
    extra_ignored = [c for c in source_cols if c not in used_source_cols]

    adapted_data = {}
    num_sanitized_cells = 0

    for col in required_columns:
        if col in canonical_to_source:
            series = df[canonical_to_source[col]]
            if col in numeric_set:
                coerced = pd.to_numeric(series, errors="coerce")
                arr = coerced.to_numpy(dtype=float)
                bad_mask = ~np.isfinite(arr)
                num_sanitized_cells += int(bad_mask.sum())
                if bad_mask.any():
                    arr = np.where(bad_mask, 0.0, arr)
                adapted_data[col] = arr
            else:
                adapted_data[col] = series.fillna("0").astype(str).to_numpy()
        else:
            if col in numeric_set:
                adapted_data[col] = np.zeros(len(df), dtype=float)
            else:
                adapted_data[col] = np.full(len(df), "0", dtype=object)

    adapted_frame = pd.DataFrame(adapted_data, columns=required_columns)
    row_numbers = np.arange(1, len(adapted_frame) + 1)

    num_expected = len(required_columns)
    num_matched = len(matched)
    match_ratio = (num_matched / num_expected) if num_expected > 0 else 0.0

    schema_report = {
        "matched": matched,
        "mapped_aliases": mapped_aliases,
        "missing_filled": missing_filled,
        "extra_ignored": extra_ignored,
        "num_expected": num_expected,
        "num_matched": num_matched,
        "num_missing": len(missing_filled),
        "num_extra": len(extra_ignored),
        "match_ratio": float(match_ratio),
        "low_match_warning": bool(match_ratio < low_match_threshold),
        "num_sanitized_cells": int(num_sanitized_cells),
    }

    report = {
        "row_numbers": row_numbers,
        "num_input_rows": int(len(df)),
        "num_valid_rows": int(len(adapted_frame)),
        "invalid_row_numbers": [],
        "ignored_columns": extra_ignored,
        "schema_report": schema_report,
    }

    return adapted_frame, report


def prepare_uploaded_features(df: pd.DataFrame, artifacts: dict) -> np.ndarray:
    """Turn a validated upload into the model's input tensor.

    Purpose:
        Run the validated rows through the *already fitted* encoders and
        scaler, then through the project's single reshape function. This is the
        step that guarantees a user's row is transformed byte-identically to a
        training row: same encoder objects, same scaler object, same feature
        order, same reshape.

    Args:
        df: The validated frame from :func:`validate_uploaded_dataframe`.
        artifacts: The bundle from :func:`load_inference_artifacts`.

    Returns:
        numpy.ndarray: Shape ``(len(df), num_features, 1)``, ready for
            ``model.predict``.

    Raises:
        InvalidInputError: If the transformed frame does not produce every
            column named in ``feature_names.pkl``.
    """
    feature_columns = artifacts["feature_columns"]

    # Same function run_preprocessing_pipeline uses, same persisted bundle.
    # Unseen categories encode as an all-zero indicator block, exactly as they
    # do for a test-split row (handle_unknown="ignore").
    encoded = apply_categorical_transformer(df, artifacts["categorical_encoder"])

    numeric_columns = list(artifacts["numeric_columns"])
    if numeric_columns:
        # The persisted scaler, applied — never re-fit. Values outside the
        # training range land outside [0, 1] and are deliberately not clipped,
        # because that is what the evaluation path does too.
        encoded[numeric_columns] = artifacts["scaler"].transform(
            encoded[numeric_columns]
        ).astype(np.float32)

    missing = [
        column for column in feature_columns if column not in encoded.columns
    ]
    if missing:
        raise InvalidInputError(
            f"After preprocessing, {len(missing)} model feature(s) could not be "
            f"produced from the uploaded file (for example: "
            f"{', '.join(missing[:5])}). The upload does not match the "
            f"structure this model was trained on."
        )

    # Reindexed onto the persisted order before the reshape, so the upload's own
    # column order can never reach the model.
    ordered = encoded.loc[:, feature_columns]

    # The project's single reshape (SDS §14.2) — not reimplemented here.
    return prepare_model_features(
        ordered, np.arange(len(ordered)), feature_columns
    )


def predict_dataframe(
    df: pd.DataFrame,
    model,
    artifacts: dict,
    return_features: bool = False,
    use_adapter: bool = False,
    aliases: dict = None,
    low_match_threshold: float = 0.5,
) -> tuple:
    """Predict an attack class for every valid row of an uploaded CSV.

    Purpose:
        The single entry point the dashboard calls. Validates (or adapts when
        ``use_adapter=True``), preprocesses, predicts, and formats the per-row
        result table.

    Args:
        df: The DataFrame parsed from the uploaded CSV.
        model: The loaded federated global Keras model.
        artifacts: The bundle from :func:`load_inference_artifacts`.
        return_features: When ``True``, also return the prepared input tensor.
            The SHAP explanation must run against *the very array the model
            scored*, not against a second, separately-recomputed one — if the
            two ever differed, the explanation would be describing a different
            input than the prediction it claims to explain. Returning the
            tensor is what makes that class of bug impossible rather than
            merely unlikely. Defaults to ``False`` so existing callers keep
            their two-value unpacking.
        use_adapter: When ``True``, route the DataFrame through
            :func:`adapt_dataframe_for_inference` instead of strict
            :func:`validate_uploaded_dataframe`, so missing, aliased, or extra
            columns and dirty numeric cells do not abort inference. Defaults to
            ``False`` to preserve strict validation for existing callers.
        aliases: Optional column-alias overrides passed to
            :func:`adapt_dataframe_for_inference`.
        low_match_threshold: Passed to :func:`adapt_dataframe_for_inference`.

    Returns:
        tuple: ``(results, report)``, or ``(results, report, X)`` when
            ``return_features`` is ``True``. ``results`` is a DataFrame with
            columns ``row`` (1-based line number in the uploaded CSV),
            ``predicted_class``, ``confidence`` and ``status``
            (``"Normal"``/``"Attack"``). ``report`` is the validation report,
            extended with ``num_predicted_rows`` and the model input shape.
            ``X`` has shape ``(num_predicted_rows, num_features, 1)`` and is
            row-aligned with ``results``.

    Raises:
        InvalidInputError: If the upload cannot be mapped onto the model input.
    """
    if use_adapter:
        valid_frame, report = adapt_dataframe_for_inference(
            df,
            artifacts,
            aliases=aliases,
            low_match_threshold=low_match_threshold,
        )
    else:
        valid_frame, report = validate_uploaded_dataframe(df, artifacts)
    X = prepare_uploaded_features(valid_frame, artifacts)

    probabilities = model.predict(X, verbose=0)

    predicted_indices = np.argmax(probabilities, axis=1)
    confidences = probabilities[np.arange(len(probabilities)), predicted_indices]

    class_names = artifacts["class_names"]
    predicted_classes = [class_names[int(index)] for index in predicted_indices]

    normal_class_value = artifacts["normal_class_value"]
    statuses = [
        "Normal" if name == normal_class_value else "Attack"
        for name in predicted_classes
    ]

    results = pd.DataFrame(
        {
            "row": report["row_numbers"],
            "predicted_class": predicted_classes,
            "confidence": confidences.astype(float),
            "status": statuses,
        }
    )

    report = dict(report)
    report["num_predicted_rows"] = int(len(results))
    report["model_input_shape"] = tuple(int(dim) for dim in X.shape)

    if return_features:
        return results, report, X

    return results, report
