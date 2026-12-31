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

import ipaddress
import json
import os
import pickle
import re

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


#: Source column names that must never be mapped as model input features.
PROTECTED_LABEL_COLUMNS = {"attack_type", "attack_label"}

#: Display-only IP/ARP/timestamp columns kept for Incident Report only — never
#: passed to the model.
PROTECTED_DISPLAY_COLUMNS = {
    "ip.src_host",
    "ip.dst_host",
    "arp.src.proto_ipv4",
    "arp.dst.proto_ipv4",
    "frame.time",
}

UNAVAILABLE_TEXT = "Not available in this file"
DEFAULT_ATTACK_GUIDANCE_PATH = os.path.join("configs", "attack_guidance.json")

#: Generic alias names whose protocol is ambiguous (flagged as risky mappings).
RISKY_GENERIC_ALIASES = {
    "dst_port",
    "dport",
    "dest_port",
    "destination_port",
    "port",
}

#: Candidate column names that may indicate transport protocol in external CSVs.
PROTOCOL_COLUMN_CANDIDATES = (
    "proto",
    "protocol",
    "ip.proto",
    "transport",
    "l4_proto",
)


def _is_column_empty(series: pd.Series) -> bool:
    """Return True if every cell in ``series`` is NaN, None, or whitespace."""
    if len(series) == 0:
        return True
    non_null = series.dropna()
    if len(non_null) == 0:
        return True
    return bool(non_null.astype(str).str.strip().eq("").all())


def _is_udp_present(df: pd.DataFrame) -> bool:
    """Return True if a protocol column in ``df`` contains UDP traffic."""
    for col in df.columns:
        norm = str(col).strip().lower()
        if norm in PROTOCOL_COLUMN_CANDIDATES:
            vals = df[col].dropna().astype(str).str.strip().str.lower()
            if vals.eq("udp").any() or vals.eq("17").any() or vals.eq("17.0").any():
                return True
    return False


def _inspect_mapping_risks(
    df: pd.DataFrame,
    mappings: dict,
    alias_mappings: dict,
) -> tuple:
    """Identify risky column mappings and UDP-to-TCP protocol mismatches."""
    risky_mappings = []
    protocol_warnings = []
    udp_in_file = _is_udp_present(df)

    for src, dst in mappings.items():
        src_norm = str(src).strip().lower()
        dst_norm = str(dst).strip().lower()

        if src in alias_mappings and src_norm in RISKY_GENERIC_ALIASES and dst_norm.startswith("tcp."):
            risky_mappings.append(
                {
                    "source": src,
                    "target": dst,
                    "reason": (
                        f"'{src}' does not specify protocol (could be UDP or TCP), "
                        f"but is mapped to '{dst}'."
                    ),
                }
            )
            if udp_in_file:
                protocol_warnings.append(
                    f"UDP traffic detected in a protocol column, but '{src}' is "
                    f"mapped to TCP column '{dst}'."
                )

        if "udp" in src_norm and dst_norm.startswith("tcp."):
            risky_mappings.append(
                {
                    "source": src,
                    "target": dst,
                    "reason": (
                        f"UDP source column '{src}' is mapped to TCP column '{dst}'."
                    ),
                }
            )
            protocol_warnings.append(
                f"UDP column '{src}' is mapped to TCP column '{dst}' — "
                "protocol mismatch."
            )
        elif "tcp" in src_norm and dst_norm.startswith("udp."):
            risky_mappings.append(
                {
                    "source": src,
                    "target": dst,
                    "reason": (
                        f"TCP source column '{src}' is mapped to UDP column '{dst}'."
                    ),
                }
            )
            protocol_warnings.append(
                f"TCP column '{src}' is mapped to UDP column '{dst}' — "
                "protocol mismatch."
            )

    return risky_mappings, protocol_warnings


def suggest_column_mappings(
    df: pd.DataFrame,
    artifacts: dict,
    aliases: dict = None,
) -> dict:
    """Suggest unique source-to-target column mappings for an uploaded CSV.

    Completely empty columns and protected label columns (``Attack_type``,
    ``Attack_label``) are never suggested as model inputs.
    """
    required_columns = get_expected_input_columns(artifacts)
    required_set = set(required_columns)

    alias_map = dict(DEFAULT_COLUMN_ALIASES)
    if aliases:
        for src, dst in aliases.items():
            alias_map[str(src).strip().lower()] = str(dst)

    source_cols = list(df.columns)
    empty_columns = [c for c in source_cols if _is_column_empty(df[c])]
    empty_set = set(empty_columns)
    protected_columns = [
        c for c in source_cols if str(c).strip().lower() in PROTECTED_LABEL_COLUMNS
    ]
    protected_set = set(protected_columns)
    display_only_columns = [
        c for c in source_cols if str(c).strip().lower() in PROTECTED_DISPLAY_COLUMNS
    ]
    display_only_set = set(display_only_columns)

    used_source_cols = set()
    used_targets = set()
    mappings = {}
    alias_mappings = {}

    def _can_use(col: str, target: str) -> bool:
        return (
            col not in used_source_cols
            and col not in empty_set
            and col not in protected_set
            and col not in display_only_set
            and target in required_set
            and target not in used_targets
        )

    # Pass 1: exact matches.
    for col in source_cols:
        if _can_use(col, col):
            mappings[col] = col
            used_source_cols.add(col)
            used_targets.add(col)

    # Pass 2: trimmed exact matches.
    for col in source_cols:
        trimmed = str(col).strip()
        if _can_use(col, trimmed):
            mappings[col] = trimmed
            alias_mappings[col] = trimmed
            used_source_cols.add(col)
            used_targets.add(trimmed)

    # Pass 3: case-insensitive canonical matches.
    lower_required = {c.lower(): c for c in required_columns}
    for col in source_cols:
        norm = str(col).strip().lower()
        target = lower_required.get(norm)
        if target and _can_use(col, target):
            mappings[col] = target
            alias_mappings[col] = target
            used_source_cols.add(col)
            used_targets.add(target)

    # Pass 4: alias map matches.
    for col in source_cols:
        norm = str(col).strip().lower()
        target = alias_map.get(norm)
        if target and _can_use(col, target):
            mappings[col] = target
            alias_mappings[col] = target
            used_source_cols.add(col)
            used_targets.add(target)

    risky_mappings, protocol_warnings = _inspect_mapping_risks(
        df, mappings, alias_mappings
    )
    extra_columns = [c for c in source_cols if c not in used_source_cols]

    return {
        "mappings": mappings,
        "alias_mappings": alias_mappings,
        "risky_mappings": risky_mappings,
        "protocol_warnings": protocol_warnings,
        "empty_columns": empty_columns,
        "protected_columns": protected_columns,
        "display_only_columns": display_only_columns,
        "extra_columns": extra_columns,
    }


def _check_scaler_ranges(
    numeric_values_by_col: dict,
    matched_numeric_cols: list,
    artifacts: dict,
    margin_ratio: float = 0.5,
) -> list:
    """Warn when finite values in matched numeric columns fall far outside scaler training range."""
    scaler = artifacts.get("scaler")
    if scaler is None:
        return []
    data_min = getattr(scaler, "data_min_", None)
    data_max = getattr(scaler, "data_max_", None)
    if data_min is None or data_max is None:
        return []

    scaler_cols = list(getattr(scaler, "feature_names_in_", artifacts["numeric_columns"]))
    bounds = {
        col: (float(mn), float(mx))
        for col, mn, mx in zip(scaler_cols, data_min, data_max)
    }

    warnings = []
    for col in matched_numeric_cols:
        if col not in bounds or col not in numeric_values_by_col:
            continue
        arr = numeric_values_by_col[col]
        finite = arr[np.isfinite(arr)]
        if len(finite) == 0:
            continue
        train_min, train_max = bounds[col]
        train_range = train_max - train_min
        if train_range > 0:
            low = train_min - margin_ratio * train_range
            high = train_max + margin_ratio * train_range
            out_mask = (finite < low) | (finite > high)
        else:
            out_mask = finite != train_min

        out_count = int(out_mask.sum())
        if out_count > 0:
            warnings.append(
                {
                    "column": col,
                    "out_of_range_count": out_count,
                    "total_finite": int(len(finite)),
                    "out_of_range_ratio": float(out_count / len(finite)),
                    "min_seen": float(finite.min()),
                    "max_seen": float(finite.max()),
                    "train_min": train_min,
                    "train_max": train_max,
                }
            )
    return warnings


def evaluate_predictions_against_labels(
    df: pd.DataFrame,
    results: pd.DataFrame,
    row_numbers: np.ndarray,
    artifacts: dict,
    num_skipped_bad_rows: int = 0,
) -> dict:
    """Evaluate predicted rows against ``Attack_type`` if present in ``df``.

    Only trims leading/trailing whitespace on label names (no fuzzy guessing).
    Macro F1 is computed strictly over the true known labels present in the
    evaluated rows.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    label_col = None
    for col in df.columns:
        if str(col).strip().lower() == "attack_type":
            label_col = col
            break
    if label_col is None:
        return None

    class_names_set = set(artifacts["class_names"])
    idx = np.asarray(row_numbers, dtype=int) - 1
    raw_labels = df.iloc[idx][label_col]

    # Trim extra spaces only.
    trimmed_labels = [
        "" if pd.isna(v) else str(v).strip() for v in raw_labels.tolist()
    ]
    pred_labels = results["predicted_class"].tolist()

    known_true = []
    known_pred = []
    unknown_labels = []
    num_unknown_rows = 0

    for y_t, y_p in zip(trimmed_labels, pred_labels):
        if y_t in class_names_set:
            known_true.append(y_t)
            known_pred.append(y_p)
        else:
            num_unknown_rows += 1
            if y_t:
                unknown_labels.append(y_t)
            else:
                unknown_labels.append("<blank>")

    present_true_labels = sorted(set(known_true))
    unknown_unique = sorted(set(unknown_labels))

    if len(known_true) == 0:
        return {
            "label_column": label_col,
            "present_true_labels": [],
            "unknown_labels": unknown_unique,
            "num_unknown_label_rows": int(num_unknown_rows),
            "num_skipped_bad_rows": int(num_skipped_bad_rows),
            "num_evaluated_rows": 0,
            "accuracy": None,
            "macro_f1": None,
            "confusion_matrix": None,
        }

    acc = float(accuracy_score(known_true, known_pred))
    macro_f1 = float(
        f1_score(
            known_true,
            known_pred,
            labels=present_true_labels,
            average="macro",
            zero_division=0,
        )
    )
    matrix_labels = sorted(set(known_true) | set(known_pred))
    cm = confusion_matrix(known_true, known_pred, labels=matrix_labels)
    cm_df = pd.DataFrame(cm, index=matrix_labels, columns=matrix_labels)

    return {
        "label_column": label_col,
        "present_true_labels": present_true_labels,
        "unknown_labels": unknown_unique,
        "num_unknown_label_rows": int(num_unknown_rows),
        "num_skipped_bad_rows": int(num_skipped_bad_rows),
        "num_evaluated_rows": int(len(known_true)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm_df,
    }


def adapt_dataframe_for_inference(
    df: pd.DataFrame,
    artifacts: dict,
    aliases: dict = None,
    low_match_threshold: float = 0.5,
    column_mapping: dict = None,
) -> tuple:
    """Adapt an arbitrary uploaded DataFrame onto the model's expected schema.

    Match levels:
        - ``100%`` matched: ``"Full"`` (all columns matched; not a guarantee
          that predictions are correct).
        - ``50%-99%`` matched: ``"Partial, predictions unreliable"``.
        - ``< 50%`` matched: ``"Blocked"`` — do not run prediction; return the
          column report and reason.

    Completely empty columns are excluded from ``matched``.
    Rows where more than half of the matched numeric values are blank, infinite,
    or non-numeric are skipped. If no valid rows remain, returns status
    ``"no_valid_rows"`` without raising so the caller still displays the report
    and bad-value counts.

    Args:
        df: The DataFrame parsed from an uploaded CSV.
        artifacts: The bundle from :func:`load_inference_artifacts`.
        aliases: Optional dict mapping lowercase source column names to
            canonical required column names, overriding defaults.
        low_match_threshold: Threshold below which prediction is blocked
            (default ``0.5``).
        column_mapping: Optional user-edited dict ``{source_col: target_col}``.

    Returns:
        tuple: ``(adapted_frame, report)``.
    """
    if df is None or len(df) == 0:
        raise InvalidInputError("The uploaded CSV contains no data rows.")

    required_columns = get_expected_input_columns(artifacts)
    required_set = set(required_columns)
    numeric_columns = list(artifacts["numeric_columns"])
    numeric_set = set(numeric_columns)
    source_cols = list(df.columns)
    empty_columns = [c for c in source_cols if _is_column_empty(df[c])]
    empty_set = set(empty_columns)

    if column_mapping is None:
        suggestion = suggest_column_mappings(df, artifacts, aliases=aliases)
        active_mapping = dict(suggestion["mappings"])
        alias_mappings = dict(suggestion["alias_mappings"])
        risky_mappings = list(suggestion["risky_mappings"])
        protocol_warnings = list(suggestion["protocol_warnings"])
    else:
        # Validate user-edited mapping: never allow duplicate targets or label cols.
        seen_targets = {}
        active_mapping = {}
        alias_mappings = {}
        for src, dst in column_mapping.items():
            if not dst:
                continue
            if src not in df.columns:
                continue
            if str(src).strip().lower() in PROTECTED_LABEL_COLUMNS:
                raise InvalidInputError(
                    f"Label column '{src}' cannot be mapped as a model input feature."
                )
            if str(src).strip().lower() in PROTECTED_DISPLAY_COLUMNS:
                raise InvalidInputError(
                    f"Display-only column '{src}' cannot be mapped as a model input feature."
                )
            if dst not in required_set:
                raise InvalidInputError(
                    f"Unknown target column '{dst}' in mapping for '{src}'."
                )
            if dst in seen_targets:
                raise InvalidInputError(
                    f"Two source columns ('{seen_targets[dst]}' and '{src}') "
                    f"cannot be mapped to the same target column '{dst}'."
                )
            seen_targets[dst] = src
            if src in empty_set:
                continue
            active_mapping[src] = dst
            if src != dst:
                alias_mappings[src] = dst

        risky_mappings, protocol_warnings = _inspect_mapping_risks(
            df, active_mapping, alias_mappings
        )

    canonical_to_source = {dst: src for src, dst in active_mapping.items()}
    used_source_cols = set(active_mapping.keys())
    empty_columns_excluded = [
        c for c in empty_columns if c in required_set or (
            column_mapping is not None and c in column_mapping and column_mapping[c]
        )
    ]

    matched = [c for c in required_columns if c in canonical_to_source]
    missing_filled = [c for c in required_columns if c not in canonical_to_source]
    extra_ignored = [c for c in source_cols if c not in used_source_cols]
    matched_numeric_cols = [c for c in matched if c in numeric_set]

    num_expected = len(required_columns)
    num_matched = len(matched)
    match_ratio = (num_matched / num_expected) if num_expected > 0 else 0.0

    if num_expected > 0 and num_matched == num_expected:
        match_level = "Full"
        status = "ok"
        blocked = False
        blocked_reason = None
    elif match_ratio >= low_match_threshold:
        match_level = "Partial, predictions unreliable"
        status = "ok"
        blocked = False
        blocked_reason = None
    else:
        match_level = "Blocked"
        status = "blocked_low_match"
        blocked = True
        blocked_reason = (
            f"Only {num_matched} of {num_expected} ({match_ratio * 100:.0f}%) "
            f"required columns matched (minimum "
            f"{low_match_threshold * 100:.0f}% required to predict)."
        )

    # Coerce matched numeric columns and count bad values per column/row.
    raw_numeric_arrays = {}
    bad_values_per_column = {}
    bad_matrix_cols = []
    for col in matched_numeric_cols:
        series = df[canonical_to_source[col]]
        coerced = pd.to_numeric(series, errors="coerce")
        arr = coerced.to_numpy(dtype=float)
        bad_mask = ~np.isfinite(arr)
        raw_numeric_arrays[col] = arr
        bad_values_per_column[col] = int(bad_mask.sum())
        bad_matrix_cols.append(bad_mask)

    row_numbers_all = np.arange(1, len(df) + 1)
    if bad_matrix_cols:
        bad_matrix = np.column_stack(bad_matrix_cols)
        bad_fraction_per_row = bad_matrix.sum(axis=1) / len(bad_matrix_cols)
        # Skip rows where strictly more than half of matched numeric values are bad.
        valid_mask = bad_fraction_per_row <= 0.5
    else:
        bad_matrix = None
        valid_mask = np.ones(len(df), dtype=bool)

    invalid_row_numbers = row_numbers_all[~valid_mask].tolist()
    kept_row_numbers = row_numbers_all[valid_mask]

    if not blocked and not valid_mask.any():
        status = "no_valid_rows"
        blocked = True
        blocked_reason = (
            f"No valid rows remained: all {len(df)} row(s) had more than half "
            f"of their matched numeric values blank, infinite, or non-numeric."
        )

    # Range checks on finite values in valid rows (read-only against scaler bounds).
    kept_numeric_for_range = {
        col: arr[valid_mask] for col, arr in raw_numeric_arrays.items()
    }
    out_of_range_warnings = _check_scaler_ranges(
        kept_numeric_for_range, matched_numeric_cols, artifacts
    )

    num_sanitized_cells = 0
    num_rows_with_sanitized_values = 0
    if blocked:
        adapted_frame = pd.DataFrame(columns=required_columns)
        kept_row_numbers = np.array([], dtype=int)
    else:
        adapted_data = {}
        row_sanitized_any = np.zeros(int(valid_mask.sum()), dtype=bool)
        for col in required_columns:
            if col in canonical_to_source:
                if col in numeric_set:
                    arr = raw_numeric_arrays[col][valid_mask]
                    bad_mask = ~np.isfinite(arr)
                    num_sanitized_cells += int(bad_mask.sum())
                    row_sanitized_any |= bad_mask
                    if bad_mask.any():
                        arr = np.where(bad_mask, 0.0, arr)
                    adapted_data[col] = arr
                else:
                    series = df[canonical_to_source[col]].iloc[valid_mask]
                    adapted_data[col] = (
                        series.fillna("0").astype(str).to_numpy()
                    )
            else:
                if col in numeric_set:
                    adapted_data[col] = np.zeros(int(valid_mask.sum()), dtype=float)
                else:
                    adapted_data[col] = np.full(
                        int(valid_mask.sum()), "0", dtype=object
                    )
        num_rows_with_sanitized_values = int(row_sanitized_any.sum())
        adapted_frame = pd.DataFrame(adapted_data, columns=required_columns)

    schema_report = {
        "status": status,
        "blocked": blocked,
        "blocked_reason": blocked_reason,
        "match_level": match_level,
        "matched": matched,
        "mapped_aliases": alias_mappings,
        "active_mapping": active_mapping,
        "missing_filled": missing_filled,
        "extra_ignored": extra_ignored,
        "empty_columns_excluded": empty_columns_excluded,
        "risky_mappings": risky_mappings,
        "protocol_warnings": protocol_warnings,
        "out_of_range_warnings": out_of_range_warnings,
        "bad_values_per_column": {
            k: v for k, v in bad_values_per_column.items() if v > 0
        },
        "num_expected": num_expected,
        "num_matched": num_matched,
        "num_missing": len(missing_filled),
        "num_extra": len(extra_ignored),
        "match_ratio": float(match_ratio),
        "low_match_warning": bool(match_ratio < low_match_threshold),
        "num_sanitized_cells": int(num_sanitized_cells),
        "num_rows_with_sanitized_values": int(num_rows_with_sanitized_values),
    }

    report = {
        "status": status,
        "blocked": blocked,
        "blocked_reason": blocked_reason,
        "row_numbers": kept_row_numbers,
        "num_input_rows": int(len(df)),
        "num_valid_rows": int(len(adapted_frame)),
        "invalid_row_numbers": invalid_row_numbers,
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
    column_mapping: dict = None,
) -> tuple:
    """Predict an attack class for every valid row of an uploaded CSV.

    When ``use_adapter=False`` (default), strict validation is preserved
    unchanged. When ``use_adapter=True``, the DataFrame is adapted through
    :func:`adapt_dataframe_for_inference`; if blocked (low match or no valid
    rows), ``model.predict`` is not called and the report is still returned.
    """
    if use_adapter:
        valid_frame, report = adapt_dataframe_for_inference(
            df,
            artifacts,
            aliases=aliases,
            low_match_threshold=low_match_threshold,
            column_mapping=column_mapping,
        )
        if report["blocked"]:
            empty_results = pd.DataFrame(
                columns=["row", "predicted_class", "confidence", "status"]
            )
            report = dict(report)
            report["num_predicted_rows"] = 0
            report["model_input_shape"] = (
                0,
                len(artifacts["feature_columns"]),
                1,
            )
            report["evaluation"] = None
            if return_features:
                empty_X = np.empty(
                    (0, len(artifacts["feature_columns"]), 1), dtype=np.float32
                )
                return empty_results, report, empty_X
            return empty_results, report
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

    if use_adapter:
        report["evaluation"] = evaluate_predictions_against_labels(
            df,
            results,
            report["row_numbers"],
            artifacts,
            num_skipped_bad_rows=len(report["invalid_row_numbers"]),
        )
        metadata_df = extract_display_metadata(df, report["row_numbers"])
        report["incident_report"] = build_incident_report(
            results,
            metadata_df,
            report["schema_report"],
            guidance_map=load_attack_guidance(),
        )

    if return_features:
        return results, report, X

    return results, report


# ---------------------------------------------------------------------------
# Display-only Incident Report helpers (no AI/API calls; read-only)
# ---------------------------------------------------------------------------

_YEAR_TIME_RE = re.compile(
    r"^(\d{4})\s+(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?$"
)
_TIME_ONLY_RE = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2})(?:\.(\d+))?$")


def _parse_valid_ip(value) -> str:
    """Return canonical IP string if valid and non-unspecified, else None."""
    if value is None or pd.isna(value):
        return None
    s = str(value).strip()
    if not s or s.lower() in {"0", "0.0", "nan", "none", "null"}:
        return None
    try:
        ip_obj = ipaddress.ip_address(s)
    except ValueError:
        return None
    if ip_obj.is_unspecified:
        return None
    return str(ip_obj)


def _parse_frame_time_value(value):
    """Parse a frame.time cell without inventing a missing date.

    Returns ``(kind, sort_key, display_text)`` where ``kind`` is one of:
      - ``"full"``: full calendar date and time
      - ``"no_full_date"``: time-only or year+time (no month/day); never invents a date
      - ``None``: unreadable/missing
    """
    if value is None or pd.isna(value):
        return None, None, None
    raw = str(value).strip()
    if not raw or raw.lower() in {"0", "0.0", "nan", "none", "null"}:
        return None, None, None

    # Edge-IIoTset-style "2021 11:44:10.081753000" (year + time, no month/day).
    m_yt = _YEAR_TIME_RE.match(raw)
    if m_yt:
        yr, hh, mm, ss, sub = m_yt.groups()
        hh_i, mm_i, ss_i = int(hh), int(mm), int(ss)
        if 0 <= hh_i < 24 and 0 <= mm_i < 60 and 0 <= ss_i < 60:
            sub_f = float(f"0.{sub}") if sub else 0.0
            return (
                "no_full_date",
                (int(yr), hh_i, mm_i, ss_i, sub_f),
                f"No full date ({raw})",
            )
        return None, None, None

    # Time-only "11:44:10.081753" (no date at all — never invent today's date).
    m_t = _TIME_ONLY_RE.match(raw)
    if m_t:
        hh, mm, ss, sub = m_t.groups()
        hh_i, mm_i, ss_i = int(hh), int(mm), int(ss)
        if 0 <= hh_i < 24 and 0 <= mm_i < 60 and 0 <= ss_i < 60:
            sub_f = float(f"0.{sub}") if sub else 0.0
            return (
                "no_full_date",
                (0, hh_i, mm_i, ss_i, sub_f),
                f"No full date (time only: {raw})",
            )
        return None, None, None

    # Full date + time (require at least a 4-digit year and a month/day separator
    # or month name so pandas does not invent a date for bare numbers).
    has_date_hint = bool(
        re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", raw)
        or re.search(r"\d{1,2}[-/]\d{1,2}[-/]\d{4}", raw)
        or re.search(
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b",
            raw,
            re.IGNORECASE,
        )
    )
    if not has_date_hint:
        return None, None, None

    try:
        ts = pd.to_datetime(raw, errors="raise")
        if pd.isna(ts):
            return None, None, None
        return "full", ts.value, ts.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OverflowError):
        return None, None, None


def load_attack_guidance(path: str = None) -> dict:
    """Load severity, meaning, and precautions for all 14 attack types."""
    target = path or DEFAULT_ATTACK_GUIDANCE_PATH
    if not os.path.exists(target):
        return {}
    with open(target, "r", encoding="utf-8") as fh:
        return json.load(fh)


def extract_display_metadata(
    df: pd.DataFrame,
    row_numbers: np.ndarray,
) -> pd.DataFrame:
    """Extract display-only source IP, target IP, and frame.time aligned by row number."""
    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    idx = np.asarray(row_numbers, dtype=int) - 1

    def _get_col(name: str):
        col = col_lookup.get(name)
        return df.iloc[idx][col].tolist() if col is not None else [None] * len(idx)

    ip_src = _get_col("ip.src_host")
    arp_src = _get_col("arp.src.proto_ipv4")
    ip_dst = _get_col("ip.dst_host")
    arp_dst = _get_col("arp.dst.proto_ipv4")
    raw_times = _get_col("frame.time")

    source_ips = [
        _parse_valid_ip(a) or _parse_valid_ip(b) for a, b in zip(ip_src, arp_src)
    ]
    target_ips = [
        _parse_valid_ip(a) or _parse_valid_ip(b) for a, b in zip(ip_dst, arp_dst)
    ]

    return pd.DataFrame(
        {
            "row": np.asarray(row_numbers, dtype=int),
            "source_ip": source_ips,
            "target_ip": target_ips,
            "frame_time_raw": raw_times,
        }
    )


def _format_top_ips(values: list, limit: int = 5) -> str:
    clean = [v for v in values if v is not None]
    if not clean:
        return UNAVAILABLE_TEXT
    counts = pd.Series(clean).value_counts().head(limit)
    return ", ".join(f"{ip} ({int(cnt)})" for ip, cnt in counts.items())


def _summarize_times(raw_values: list) -> tuple:
    parsed_full = []
    parsed_partial = []
    for v in raw_values:
        kind, key, text = _parse_frame_time_value(v)
        if kind == "full":
            parsed_full.append((key, text))
        elif kind == "no_full_date":
            parsed_partial.append((key, text))

    if parsed_full:
        parsed_full.sort(key=lambda item: item[0])
        return parsed_full[0][1], parsed_full[-1][1]
    if parsed_partial:
        parsed_partial.sort(key=lambda item: item[0])
        return parsed_partial[0][1], parsed_partial[-1][1]
    return UNAVAILABLE_TEXT, UNAVAILABLE_TEXT


def build_incident_report(
    results: pd.DataFrame,
    metadata_df: pd.DataFrame,
    schema_report: dict,
    guidance_map: dict = None,
) -> dict:
    """Build a structured Incident Report for predicted attacks only.

    Calls them "predicted attacks", "source IP", and "target IP" (never
    calling a source IP "the attacker").
    """
    guidance = guidance_map if guidance_map is not None else {}
    match_level = str((schema_report or {}).get("match_level", "Unknown"))
    unreliable = match_level.startswith("Partial")

    total_predicted = int(len(results))
    if total_predicted == 0 or "status" not in results.columns:
        return {
            "unreliable": unreliable,
            "match_level": match_level,
            "total_predicted_rows": 0,
            "total_predicted_attacks": 0,
            "entries": [],
        }

    merged = results.merge(metadata_df, on="row", how="left")
    attacks = merged[merged["status"] == "Attack"].copy()
    total_attacks = int(len(attacks))

    entries = []
    if total_attacks > 0:
        for attack_type, grp in attacks.groupby("predicted_class", sort=True):
            count = int(len(grp))
            share_attacks = float(count / total_attacks)
            share_all = float(count / total_predicted)
            avg_conf = float(grp["confidence"].astype(float).mean())
            top_src = _format_top_ips(grp["source_ip"].tolist())
            top_dst = _format_top_ips(grp["target_ip"].tolist())
            first_seen, last_seen = _summarize_times(grp["frame_time_raw"].tolist())

            info = guidance.get(attack_type, {})
            entries.append(
                {
                    "predicted_attack": str(attack_type),
                    "severity": str(info.get("severity", "Unknown")),
                    "row_count": count,
                    "share_of_attacks": share_attacks,
                    "share_of_all_rows": share_all,
                    "avg_confidence": avg_conf,
                    "top_source_ips": top_src,
                    "top_target_ips": top_dst,
                    "first_seen": first_seen,
                    "last_seen": last_seen,
                    "meaning": str(info.get("meaning", UNAVAILABLE_TEXT)),
                    "precautions": list(info.get("precautions", [])),
                }
            )
        entries.sort(key=lambda e: (-e["row_count"], e["predicted_attack"]))

    return {
        "unreliable": unreliable,
        "match_level": match_level,
        "total_predicted_rows": total_predicted,
        "total_predicted_attacks": total_attacks,
        "entries": entries,
    }


def incident_report_to_csv_df(
    incident_report: dict, model_name: str = None
) -> pd.DataFrame:
    """Convert an incident report dict into a flat DataFrame for CSV download."""
    rows = []
    effective_model = model_name or incident_report.get("model_name")
    status_note = (
        "Unreliable (partial column match)"
        if incident_report.get("unreliable")
        else "Match level: " + str(incident_report.get("match_level", "Unknown"))
    )
    for e in incident_report.get("entries", []):
        row = {
            "predicted_attack": e["predicted_attack"],
            "severity": e["severity"],
            "row_count": e["row_count"],
            "share_of_predicted_attacks_pct": round(
                e["share_of_attacks"] * 100.0, 2
            ),
            "avg_confidence": round(e["avg_confidence"], 4),
            "top_source_ips": e["top_source_ips"],
            "top_target_ips": e["top_target_ips"],
            "first_seen": e["first_seen"],
            "last_seen": e["last_seen"],
            "meaning": e["meaning"],
            "precautions": " | ".join(e["precautions"]),
            "report_reliability": status_note,
        }
        if effective_model:
            row["model_name"] = str(effective_model)
        rows.append(row)
    return pd.DataFrame(rows)


def format_incident_report_markdown(
    incident_report: dict, model_name: str = None
) -> str:
    """Render an incident report dict as clean Markdown for download."""
    effective_model = model_name or incident_report.get("model_name")
    lines = [
        "# Incident Report (Predicted Attacks)",
        "",
    ]
    if effective_model:
        lines.append(f"- **Model:** {effective_model}")
    lines.extend(
        [
            f"- **Match level:** {incident_report.get('match_level', 'Unknown')}",
            f"- **Total predicted rows:** {incident_report.get('total_predicted_rows', 0):,}",
            f"- **Total predicted attacks:** {incident_report.get('total_predicted_attacks', 0):,}",
        ]
    )
    if incident_report.get("unreliable"):
        lines.extend(
            [
                "",
                "> **Warning:** This report is marked **unreliable** because the uploaded file had a **partial** column match (missing columns were filled with `0`).",
            ]
        )

    entries = incident_report.get("entries", [])
    if not entries:
        lines.extend(["", "No predicted attacks were found in the predicted rows."])
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "",
            "| Predicted attack | Severity | Rows | Share | Avg confidence | Top source IPs | Top target IPs | First seen | Last seen |",
            "| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for e in entries:
        lines.append(
            f"| {e['predicted_attack']} | {e['severity']} | {e['row_count']:,} | "
            f"{e['share_of_attacks'] * 100:.1f}% | {e['avg_confidence']:.4f} | "
            f"{e['top_source_ips']} | {e['top_target_ips']} | "
            f"{e['first_seen']} | {e['last_seen']} |"
        )

    lines.append("")
    for e in entries:
        lines.extend(
            [
                f"## {e['predicted_attack']} ({e['severity']})",
                f"- **Meaning:** {e['meaning']}",
                "- **Precautions:**",
            ]
        )
        for p in e["precautions"]:
            lines.append(f"  - {p}")
        lines.append("")

    return "\n".join(lines)

