"""Memory-safe chunked CSV inference pipeline for large uploads (up to 500 MB).

Processes a CSV file or binary/text stream in bounded row chunks via
``pd.read_csv(..., chunksize=chunk_size, low_memory=False)`` so the full raw
DataFrame and full feature tensor never need to reside in RAM at once.

Matches ``src.inference.predict.predict_dataframe(..., use_adapter=True)`` for:
- Schema match level (``Full``, ``Partial, predictions unreliable``, ``Blocked``)
- Empty-column exclusion (auto-verified across the whole file via a narrow
  ``usecols`` pass only when a column is empty in the first chunk)
- Original 1-based row numbers across all chunks
- Bad-row skipping (strictly ``>50%`` bad matched numeric cells)
- ``num_sanitized_cells``, ``num_rows_with_sanitized_values``,
  ``bad_values_per_column``, and ``out_of_range_warnings``
- Real accuracy evaluation against ``Attack_type`` (trimmed only; macro F1
  over true known classes present; confusion matrix; unknown labels)
- Aggregated ``Incident Report`` across all chunks (exact row counts, average
  confidence, top source/target IPs, true first/last seen across all chunks)

Memory note:
    Raw chunk DataFrames and full ``X`` tensors are released after each chunk.
    Only the compact per-row prediction table (4 columns) and, when
    ``return_features=True``, a bounded leading sample of ``X`` (controlled by
    ``max_shap_rows``) are retained for SHAP explanations.
"""

from collections import Counter
import inspect
import os
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from src.inference.predict import (
    DEFAULT_COLUMN_ALIASES,
    PROTECTED_DISPLAY_COLUMNS,
    PROTECTED_LABEL_COLUMNS,
    UNAVAILABLE_TEXT,
    InvalidInputError,
    _inspect_mapping_risks,
    _is_column_empty,
    _parse_frame_time_value,
    extract_display_metadata,
    get_expected_input_columns,
    load_attack_guidance,
    prepare_uploaded_features,
    suggest_column_mappings,
)

DEFAULT_CHUNK_SIZE = 50_000
DEFAULT_SHAP_SAMPLE_LIMIT = 500
MAX_UPLOAD_BYTES = 500 * 1024 * 1024

CsvSource = Union[str, os.PathLike, object]


def _is_path(source: CsvSource) -> bool:
    return isinstance(source, (str, os.PathLike))


def _rewind(source: CsvSource) -> bool:
    """Seek a file-like source back to position 0 if supported."""
    if _is_path(source):
        return True
    seek = getattr(source, "seek", None)
    if callable(seek):
        try:
            seek(0)
            return True
        except (OSError, ValueError):
            return False
    return False


def _open_csv_chunks(source: CsvSource, chunk_size: int, usecols=None):
    """Create a ``pd.read_csv`` chunk iterator with consistent error mapping."""
    if _is_path(source):
        if not os.path.exists(source):
            raise FileNotFoundError(str(source))
    else:
        _rewind(source)

    kwargs = {"chunksize": int(chunk_size), "low_memory": False}
    if usecols is not None:
        kwargs["usecols"] = usecols

    try:
        return pd.read_csv(source, **kwargs)
    except pd.errors.EmptyDataError as exc:
        raise InvalidInputError(
            "The uploaded CSV file is empty (no columns or rows found)."
        ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc


def _verify_empty_columns_full_file(
    source: CsvSource,
    candidate_empty: list,
    chunk_size: int,
) -> list:
    """Confirm which columns empty in chunk 1 remain empty across the full file.

    Only reads the candidate columns (via ``usecols``) and stops early as soon
    as every candidate has been observed with at least one non-empty cell.
    """
    remaining = set(candidate_empty)
    if not remaining:
        return []

    reader = _open_csv_chunks(source, chunk_size, usecols=list(remaining))
    try:
        for chunk in reader:
            found_non_empty = [
                col for col in remaining if not _is_column_empty(chunk[col])
            ]
            for col in found_non_empty:
                remaining.discard(col)
            if not remaining:
                break
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            close()

    return [col for col in candidate_empty if col in remaining]


def _resolve_mapping_for_chunked(
    first_chunk: pd.DataFrame,
    source_cols: list,
    empty_columns: list,
    artifacts: dict,
    aliases: Optional[dict],
    column_mapping: Optional[dict],
) -> tuple:
    """Resolve active column mapping using the same rules as predict.py."""
    required_columns = get_expected_input_columns(artifacts)
    required_set = set(required_columns)
    empty_set = set(empty_columns)

    if column_mapping is None:
        alias_map = dict(DEFAULT_COLUMN_ALIASES)
        if aliases:
            for src, dst in aliases.items():
                alias_map[str(src).strip().lower()] = str(dst)

        protected_set = {
            c for c in source_cols if str(c).strip().lower() in PROTECTED_LABEL_COLUMNS
        }
        display_only_set = {
            c for c in source_cols if str(c).strip().lower() in PROTECTED_DISPLAY_COLUMNS
        }

        used_source_cols = set()
        used_targets = set()
        active_mapping = {}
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
                active_mapping[col] = col
                used_source_cols.add(col)
                used_targets.add(col)

        # Pass 2: trimmed exact matches.
        for col in source_cols:
            trimmed = str(col).strip()
            if _can_use(col, trimmed):
                active_mapping[col] = trimmed
                alias_mappings[col] = trimmed
                used_source_cols.add(col)
                used_targets.add(trimmed)

        # Pass 3: case-insensitive canonical matches.
        lower_required = {c.lower(): c for c in required_columns}
        for col in source_cols:
            norm = str(col).strip().lower()
            target = lower_required.get(norm)
            if target and _can_use(col, target):
                active_mapping[col] = target
                alias_mappings[col] = target
                used_source_cols.add(col)
                used_targets.add(target)

        # Pass 4: alias map matches.
        for col in source_cols:
            norm = str(col).strip().lower()
            target = alias_map.get(norm)
            if target and _can_use(col, target):
                active_mapping[col] = target
                alias_mappings[col] = target
                used_source_cols.add(col)
                used_targets.add(target)
    else:
        seen_targets = {}
        active_mapping = {}
        alias_mappings = {}
        col_set = set(source_cols)
        for src, dst in column_mapping.items():
            if not dst:
                continue
            if src not in col_set:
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
        first_chunk, active_mapping, alias_mappings
    )
    return active_mapping, alias_mappings, risky_mappings, protocol_warnings


def _get_scaler_bounds(artifacts: dict) -> dict:
    scaler = artifacts.get("scaler")
    if scaler is None:
        return {}
    data_min = getattr(scaler, "data_min_", None)
    data_max = getattr(scaler, "data_max_", None)
    if data_min is None or data_max is None:
        return {}
    scaler_cols = list(getattr(scaler, "feature_names_in_", artifacts["numeric_columns"]))
    return {
        col: (float(mn), float(mx))
        for col, mn, mx in zip(scaler_cols, data_min, data_max)
    }


def _build_out_of_range_warnings(
    matched_numeric_cols: list,
    scaler_bounds: dict,
    range_stats: dict,
) -> list:
    warnings = []
    for col in matched_numeric_cols:
        stats = range_stats.get(col)
        if not stats or stats["total_finite"] == 0 or stats["out_of_range_count"] == 0:
            continue
        train_min, train_max = scaler_bounds[col]
        warnings.append(
            {
                "column": col,
                "out_of_range_count": int(stats["out_of_range_count"]),
                "total_finite": int(stats["total_finite"]),
                "out_of_range_ratio": float(
                    stats["out_of_range_count"] / stats["total_finite"]
                ),
                "min_seen": float(stats["min_seen"]),
                "max_seen": float(stats["max_seen"]),
                "train_min": train_min,
                "train_max": train_max,
            }
        )
    return warnings


def _finalize_evaluation(
    label_col: Optional[str],
    pair_counts: Counter,
    unknown_counts: Counter,
    num_skipped_bad_rows: int,
) -> Optional[dict]:
    """Build the exact evaluation dict from aggregated label/prediction counts."""
    if label_col is None:
        return None

    total_known = int(sum(pair_counts.values()))
    num_unknown_rows = int(sum(unknown_counts.values()))
    unknown_unique = sorted(unknown_counts.keys())

    if total_known == 0:
        return {
            "label_column": label_col,
            "present_true_labels": [],
            "unknown_labels": unknown_unique,
            "num_unknown_label_rows": num_unknown_rows,
            "num_skipped_bad_rows": int(num_skipped_bad_rows),
            "num_evaluated_rows": 0,
            "accuracy": None,
            "macro_f1": None,
            "confusion_matrix": None,
        }

    present_true_labels = sorted({yt for yt, _ in pair_counts})
    pred_labels_set = {yp for _, yp in pair_counts}
    matrix_labels = sorted(set(present_true_labels) | pred_labels_set)
    label_to_idx = {lbl: i for i, lbl in enumerate(matrix_labels)}

    cm = np.zeros((len(matrix_labels), len(matrix_labels)), dtype=np.int64)
    for (yt, yp), cnt in pair_counts.items():
        cm[label_to_idx[yt], label_to_idx[yp]] += int(cnt)

    correct = int(np.trace(cm))
    acc = float(correct / total_known)

    # Macro F1 strictly over present_true_labels (matching sklearn zero_division=0).
    f1s = []
    for lbl in present_true_labels:
        idx = label_to_idx[lbl]
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum()) - tp
        fn = int(cm[idx, :].sum()) - tp
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(sum(f1s) / len(f1s)) if f1s else 0.0

    cm_df = pd.DataFrame(cm, index=matrix_labels, columns=matrix_labels)
    return {
        "label_column": label_col,
        "present_true_labels": present_true_labels,
        "unknown_labels": unknown_unique,
        "num_unknown_label_rows": num_unknown_rows,
        "num_skipped_bad_rows": int(num_skipped_bad_rows),
        "num_evaluated_rows": total_known,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "confusion_matrix": cm_df,
    }


def _update_incident_accum(
    accum: dict,
    chunk_results: pd.DataFrame,
    chunk_df: pd.DataFrame,
    chunk_row_numbers: np.ndarray,
) -> None:
    """Aggregate predicted-attack metadata from one chunk without retaining raw rows."""
    attack_mask = (chunk_results["status"] == "Attack").to_numpy()
    if not attack_mask.any():
        return

    attack_rows = chunk_results.loc[attack_mask]
    attack_row_numbers = chunk_row_numbers[attack_mask]
    # Convert global 1-based row numbers to chunk-local 1-based indices.
    chunk_base = int(chunk_row_numbers[0]) - 1
    # extract_display_metadata indexes df.iloc[row_numbers - 1], so adjust by chunk start.
    # Instead of shifting all rows, map only the attack rows within this chunk.
    local_attack_rows = attack_row_numbers - (
        int(chunk_df.attrs.get("_chunk_offset", 0))
    )
    metadata_df = extract_display_metadata(chunk_df, local_attack_rows)

    pred_classes = attack_rows["predicted_class"].tolist()
    confs = attack_rows["confidence"].to_numpy(dtype=float)
    src_ips = metadata_df["source_ip"].tolist()
    dst_ips = metadata_df["target_ip"].tolist()
    raw_times = metadata_df["frame_time_raw"].tolist()

    for cls_name, conf, src_ip, dst_ip, raw_time in zip(
        pred_classes, confs, src_ips, dst_ips, raw_times
    ):
        entry = accum.get(cls_name)
        if entry is None:
            entry = {
                "count": 0,
                "conf_sum": 0.0,
                "src_ip_counts": Counter(),
                "dst_ip_counts": Counter(),
                "min_full": None,
                "max_full": None,
                "min_partial": None,
                "max_partial": None,
            }
            accum[cls_name] = entry

        entry["count"] += 1
        entry["conf_sum"] += float(conf)
        if src_ip is not None:
            entry["src_ip_counts"][src_ip] += 1
        if dst_ip is not None:
            entry["dst_ip_counts"][dst_ip] += 1

        kind, key, text = _parse_frame_time_value(raw_time)
        if kind == "full":
            if entry["min_full"] is None or key < entry["min_full"][0]:
                entry["min_full"] = (key, text)
            if entry["max_full"] is None or key > entry["max_full"][0]:
                entry["max_full"] = (key, text)
        elif kind == "no_full_date":
            if entry["min_partial"] is None or key < entry["min_partial"][0]:
                entry["min_partial"] = (key, text)
            if entry["max_partial"] is None or key > entry["max_partial"][0]:
                entry["max_partial"] = (key, text)


def _format_counter_top_ips(counter: Counter, limit: int = 5) -> str:
    if not counter:
        return UNAVAILABLE_TEXT
    return ", ".join(f"{ip} ({int(cnt)})" for ip, cnt in counter.most_common(limit))


def _finalize_incident_report(
    accum: dict,
    total_predicted: int,
    schema_report: dict,
    guidance_map: Optional[dict] = None,
) -> dict:
    guidance = guidance_map if guidance_map is not None else {}
    match_level = str((schema_report or {}).get("match_level", "Unknown"))
    unreliable = match_level.startswith("Partial")

    total_attacks = int(sum(entry["count"] for entry in accum.values()))
    if total_predicted == 0 or total_attacks == 0:
        return {
            "unreliable": unreliable,
            "match_level": match_level,
            "total_predicted_rows": int(total_predicted),
            "total_predicted_attacks": total_attacks,
            "entries": [],
        }

    entries = []
    for attack_type, entry in accum.items():
        count = int(entry["count"])
        if entry["min_full"] is not None:
            first_seen = entry["min_full"][1]
            last_seen = entry["max_full"][1]
        elif entry["min_partial"] is not None:
            first_seen = entry["min_partial"][1]
            last_seen = entry["max_partial"][1]
        else:
            first_seen, last_seen = UNAVAILABLE_TEXT, UNAVAILABLE_TEXT

        info = guidance.get(attack_type, {})
        entries.append(
            {
                "predicted_attack": str(attack_type),
                "severity": str(info.get("severity", "Unknown")),
                "row_count": count,
                "share_of_attacks": float(count / total_attacks),
                "share_of_all_rows": float(count / total_predicted),
                "avg_confidence": float(entry["conf_sum"] / count),
                "top_source_ips": _format_counter_top_ips(entry["src_ip_counts"]),
                "top_target_ips": _format_counter_top_ips(entry["dst_ip_counts"]),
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
        "total_predicted_rows": int(total_predicted),
        "total_predicted_attacks": total_attacks,
        "entries": entries,
    }


def predict_csv_chunked(
    csv_source: CsvSource,
    model,
    artifacts: dict,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    aliases: Optional[dict] = None,
    low_match_threshold: float = 0.5,
    column_mapping: Optional[dict] = None,
    return_features: bool = False,
    max_shap_rows: Optional[int] = DEFAULT_SHAP_SAMPLE_LIMIT,
    empty_column_check: str = "auto",
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> tuple:
    """Run memory-safe chunked CSV inference with full adapter & reporting parity.

    Args:
        csv_source: File path (``str``/``Path``) or readable binary/text stream.
        model: Loaded Keras model exposing ``predict(X, verbose=0)``.
        artifacts: Bundle from ``load_inference_artifacts``.
        chunk_size: Number of CSV rows to read and score per chunk.
        aliases: Optional alias overrides for column matching.
        low_match_threshold: Minimum matched ratio (default ``0.5``).
        column_mapping: Optional user-edited ``{source_col: target_col}`` dict.
        return_features: If True, also return a tensor ``X_sample`` containing
            up to ``max_shap_rows`` prepared rows for SHAP explanation.
        max_shap_rows: Hard cap on rows retained in ``X_sample`` when
            ``return_features=True``. Pass ``None`` only for small files/tests.
        empty_column_check: ``"auto"`` (default — verifies candidate empty
            columns across the entire file only when chunk 1 has an empty
            column), ``"full_file"``, or ``"first_chunk"``.
        progress_callback: Optional ``cb(rows_processed, num_chunks)`` invoked
            after each chunk completes.

    Returns:
        ``(results, report)`` or ``(results, report, X_sample)`` when
        ``return_features=True``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    num_features = len(artifacts["feature_columns"])
    required_columns = get_expected_input_columns(artifacts)
    required_set = set(required_columns)
    numeric_columns = list(artifacts["numeric_columns"])
    numeric_set = set(numeric_columns)
    class_names = artifacts["class_names"]
    class_names_set = set(class_names)
    normal_class_value = artifacts["normal_class_value"]
    try:
        _predict_sig = inspect.signature(model.predict)
        _predict_accepts_batch_size = "batch_size" in _predict_sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in _predict_sig.parameters.values()
        )
    except (TypeError, ValueError):
        _predict_accepts_batch_size = False

    # Peek at the first chunk to inspect headers and empty columns.
    reader = _open_csv_chunks(csv_source, chunk_size)
    try:
        try:
            first_chunk = next(reader)
        except StopIteration as exc:
            raise InvalidInputError(
                "The uploaded CSV contains no data rows."
            ) from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        close = getattr(reader, "close", None)
        if callable(close):
            close()
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc

    if len(first_chunk) == 0:
        close = getattr(reader, "close", None)
        if callable(close):
            close()
        raise InvalidInputError("The uploaded CSV contains no data rows.")

    source_cols = list(first_chunk.columns)
    candidate_empty = [c for c in source_cols if _is_column_empty(first_chunk[c])]
    actual_empty_check = "first_chunk"

    if candidate_empty and empty_column_check in {"auto", "full_file"}:
        # Close the current iterator only if we need to rewind a stream.
        if _is_path(csv_source):
            empty_columns = _verify_empty_columns_full_file(
                csv_source, candidate_empty, chunk_size
            )
            actual_empty_check = "full_file"
        else:
            close = getattr(reader, "close", None)
            if callable(close):
                close()
            if _rewind(csv_source):
                empty_columns = _verify_empty_columns_full_file(
                    csv_source, candidate_empty, chunk_size
                )
                actual_empty_check = "full_file"
                reader = _open_csv_chunks(csv_source, chunk_size)
                first_chunk = next(reader)
            else:
                empty_columns = candidate_empty
                actual_empty_check = "first_chunk"
                # Re-opening isn't possible on a non-seekable stream.
                reader = iter(())
    else:
        empty_columns = candidate_empty
        if not candidate_empty:
            actual_empty_check = "full_file"

    active_mapping, alias_mappings, risky_mappings, protocol_warnings = (
        _resolve_mapping_for_chunked(
            first_chunk,
            source_cols,
            empty_columns,
            artifacts,
            aliases=aliases,
            column_mapping=column_mapping,
        )
    )

    canonical_to_source = {dst: src for src, dst in active_mapping.items()}
    used_source_cols = set(active_mapping.keys())
    empty_columns_excluded = [
        c
        for c in empty_columns
        if c in required_set
        or (column_mapping is not None and c in column_mapping and column_mapping[c])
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

    # Identify label column for evaluation (trimmed case-insensitive match).
    label_col = None
    for col in source_cols:
        if str(col).strip().lower() == "attack_type":
            label_col = col
            break

    # Accumulators across all chunks (compact / bounded).
    scaler_bounds = _get_scaler_bounds(artifacts)
    margin_ratio = 0.5
    range_stats = {
        col: {
            "total_finite": 0,
            "out_of_range_count": 0,
            "min_seen": None,
            "max_seen": None,
        }
        for col in matched_numeric_cols
        if col in scaler_bounds
    }
    bad_values_per_column = {col: 0 for col in matched_numeric_cols}
    invalid_row_numbers = []
    num_sanitized_cells = 0
    num_rows_with_sanitized_values = 0
    total_input_rows = 0
    total_predicted_rows = 0
    row_offset = 0
    chunk_index = 0

    result_chunks = []
    pair_counts: Counter = Counter()
    unknown_counts: Counter = Counter()
    incident_accum: dict = {}

    shap_X_chunks = []
    shap_row_numbers = []
    shap_collected = 0
    shap_truncated = False

    def _finish_blocked(final_status: str, reason: str, empty_cols_excl: list):
        schema_report = {
            "status": final_status,
            "blocked": True,
            "blocked_reason": reason,
            "match_level": match_level,
            "matched": matched,
            "mapped_aliases": alias_mappings,
            "active_mapping": active_mapping,
            "missing_filled": missing_filled,
            "extra_ignored": extra_ignored,
            "empty_columns_excluded": empty_cols_excl,
            "empty_column_check": actual_empty_check,
            "risky_mappings": risky_mappings,
            "protocol_warnings": protocol_warnings,
            "out_of_range_warnings": _build_out_of_range_warnings(
                matched_numeric_cols, scaler_bounds, range_stats
            ),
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
        empty_results = pd.DataFrame(
            columns=["row", "predicted_class", "confidence", "status"]
        )
        rep = {
            "status": final_status,
            "blocked": True,
            "blocked_reason": reason,
            "row_numbers": np.array([], dtype=int),
            "num_input_rows": int(total_input_rows),
            "num_valid_rows": 0,
            "num_predicted_rows": 0,
            "invalid_row_numbers": invalid_row_numbers,
            "ignored_columns": extra_ignored,
            "schema_report": schema_report,
            "model_input_shape": (0, num_features, 1),
            "evaluation": None,
            "chunk_size": int(chunk_size),
            "num_chunks": int(chunk_index),
            "shap_sample_row_numbers": [],
            "shap_sample_truncated": False,
        }
        if return_features:
            empty_X = np.empty((0, num_features, 1), dtype=np.float32)
            return empty_results, rep, empty_X
        return empty_results, rep

    # If blocked due to low column match, count remaining rows without scoring.
    if blocked:
        total_input_rows = int(len(first_chunk))
        chunk_index = 1
        for extra_chunk in reader:
            total_input_rows += int(len(extra_chunk))
            chunk_index += 1
        close = getattr(reader, "close", None)
        if callable(close):
            close()
        return _finish_blocked(status, blocked_reason, empty_columns_excluded)

    seen_protocol_warnings = set(protocol_warnings)

    def _process_chunk(chunk_df: pd.DataFrame):
        nonlocal num_sanitized_cells, num_rows_with_sanitized_values
        nonlocal total_input_rows, total_predicted_rows, row_offset, chunk_index
        nonlocal shap_collected, shap_truncated

        n_rows = len(chunk_df)
        if n_rows == 0:
            return

        chunk_index += 1
        chunk_start = row_offset
        row_numbers_chunk = np.arange(chunk_start + 1, chunk_start + n_rows + 1)
        row_offset += n_rows
        total_input_rows += n_rows

        # Merge protocol warnings if later chunks reveal UDP traffic.
        if chunk_index > 1:
            _, chunk_proto_warnings = _inspect_mapping_risks(
                chunk_df, active_mapping, alias_mappings
            )
            for msg in chunk_proto_warnings:
                if msg not in seen_protocol_warnings:
                    seen_protocol_warnings.add(msg)
                    protocol_warnings.append(msg)

        # Coerce matched numeric columns and compute bad-row mask.
        raw_numeric_arrays = {}
        bad_matrix_cols = []
        for col in matched_numeric_cols:
            series = chunk_df[canonical_to_source[col]]
            coerced = pd.to_numeric(series, errors="coerce")
            arr = coerced.to_numpy(dtype=float)
            bad_mask = ~np.isfinite(arr)
            raw_numeric_arrays[col] = arr
            bad_values_per_column[col] += int(bad_mask.sum())
            bad_matrix_cols.append(bad_mask)

        if bad_matrix_cols:
            bad_matrix = np.column_stack(bad_matrix_cols)
            bad_fraction_per_row = bad_matrix.sum(axis=1) / len(bad_matrix_cols)
            valid_mask = bad_fraction_per_row <= 0.5
        else:
            valid_mask = np.ones(n_rows, dtype=bool)

        if not valid_mask.all():
            invalid_row_numbers.extend(row_numbers_chunk[~valid_mask].tolist())

        n_valid = int(valid_mask.sum())
        if n_valid == 0:
            if progress_callback is not None:
                progress_callback(total_input_rows, chunk_index)
            return

        kept_row_numbers = row_numbers_chunk[valid_mask]

        # Update scaler range statistics across valid rows only.
        for col, stats in range_stats.items():
            arr_kept = raw_numeric_arrays[col][valid_mask]
            finite = arr_kept[np.isfinite(arr_kept)]
            if len(finite) == 0:
                continue
            train_min, train_max = scaler_bounds[col]
            train_range = train_max - train_min
            if train_range > 0:
                low = train_min - margin_ratio * train_range
                high = train_max + margin_ratio * train_range
                out_count = int(((finite < low) | (finite > high)).sum())
            else:
                out_count = int((finite != train_min).sum())
            stats["total_finite"] += int(len(finite))
            stats["out_of_range_count"] += out_count
            cmin = float(finite.min())
            cmax = float(finite.max())
            if stats["min_seen"] is None or cmin < stats["min_seen"]:
                stats["min_seen"] = cmin
            if stats["max_seen"] is None or cmax > stats["max_seen"]:
                stats["max_seen"] = cmax

        # Build adapted frame for this chunk.
        adapted_data = {}
        row_sanitized_any = np.zeros(n_valid, dtype=bool)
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
                    series = chunk_df[canonical_to_source[col]].iloc[valid_mask]
                    adapted_data[col] = series.fillna("0").astype(str).to_numpy()
            else:
                if col in numeric_set:
                    adapted_data[col] = np.zeros(n_valid, dtype=float)
                else:
                    adapted_data[col] = np.full(n_valid, "0", dtype=object)

        num_rows_with_sanitized_values += int(row_sanitized_any.sum())
        adapted_frame = pd.DataFrame(adapted_data, columns=required_columns)

        X_chunk = prepare_uploaded_features(adapted_frame, artifacts)
        del adapted_frame, adapted_data, raw_numeric_arrays

        if _predict_accepts_batch_size:
            probabilities = model.predict(X_chunk, batch_size=1024, verbose=0)
        else:
            probabilities = model.predict(X_chunk, verbose=0)
        predicted_indices = np.argmax(probabilities, axis=1)
        confidences = probabilities[np.arange(len(probabilities)), predicted_indices]
        predicted_classes = [class_names[int(idx)] for idx in predicted_indices]
        statuses = [
            "Normal" if name == normal_class_value else "Attack"
            for name in predicted_classes
        ]

        chunk_results = pd.DataFrame(
            {
                "row": kept_row_numbers,
                "predicted_class": predicted_classes,
                "confidence": confidences.astype(float),
                "status": statuses,
            }
        )
        result_chunks.append(chunk_results)
        total_predicted_rows += n_valid

        # Incremental evaluation against Attack_type.
        if label_col is not None:
            raw_labels = chunk_df[label_col].iloc[valid_mask].tolist()
            for v, y_p in zip(raw_labels, predicted_classes):
                y_t = "" if pd.isna(v) else str(v).strip()
                if y_t in class_names_set:
                    pair_counts[(y_t, y_p)] += 1
                else:
                    unknown_counts[y_t if y_t else "<blank>"] += 1

        # Incremental Incident Report aggregation.
        chunk_df.attrs["_chunk_offset"] = chunk_start
        _update_incident_accum(incident_accum, chunk_results, chunk_df, kept_row_numbers)

        # Retain at most max_shap_rows feature vectors for SHAP.
        if return_features:
            if max_shap_rows is None:
                shap_X_chunks.append(X_chunk)
                shap_row_numbers.extend(kept_row_numbers.tolist())
                shap_collected += n_valid
            elif shap_collected < max_shap_rows:
                take = min(n_valid, max_shap_rows - shap_collected)
                shap_X_chunks.append(X_chunk[:take].copy())
                shap_row_numbers.extend(kept_row_numbers[:take].tolist())
                shap_collected += take
                if take < n_valid:
                    shap_truncated = True
            else:
                shap_truncated = True

        del X_chunk, probabilities

        if progress_callback is not None:
            progress_callback(total_input_rows, chunk_index)

    try:
        _process_chunk(first_chunk)
        del first_chunk
        for chunk in reader:
            _process_chunk(chunk)
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise InvalidInputError(
            f"The uploaded file could not be parsed as a UTF-8 CSV: {exc}"
        ) from exc
    finally:
        close = getattr(reader, "close", None)
        if callable(close):
            close()

    if total_predicted_rows == 0:
        reason = (
            f"No valid rows remained: all {total_input_rows} row(s) had more than half "
            f"of their matched numeric values blank, infinite, or non-numeric."
        )
        return _finish_blocked("no_valid_rows", reason, empty_columns_excluded)

    results = pd.concat(result_chunks, ignore_index=True)
    kept_all_rows = results["row"].to_numpy(dtype=int)

    out_of_range_warnings = _build_out_of_range_warnings(
        matched_numeric_cols, scaler_bounds, range_stats
    )

    schema_report = {
        "status": status,
        "blocked": False,
        "blocked_reason": None,
        "match_level": match_level,
        "matched": matched,
        "mapped_aliases": alias_mappings,
        "active_mapping": active_mapping,
        "missing_filled": missing_filled,
        "extra_ignored": extra_ignored,
        "empty_columns_excluded": empty_columns_excluded,
        "empty_column_check": actual_empty_check,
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

    evaluation = _finalize_evaluation(
        label_col, pair_counts, unknown_counts, len(invalid_row_numbers)
    )
    incident_report = _finalize_incident_report(
        incident_accum,
        total_predicted_rows,
        schema_report,
        guidance_map=load_attack_guidance(),
    )

    report = {
        "status": status,
        "blocked": False,
        "blocked_reason": None,
        "row_numbers": kept_all_rows,
        "num_input_rows": int(total_input_rows),
        "num_valid_rows": int(total_predicted_rows),
        "num_predicted_rows": int(total_predicted_rows),
        "invalid_row_numbers": invalid_row_numbers,
        "ignored_columns": extra_ignored,
        "schema_report": schema_report,
        "model_input_shape": (int(total_predicted_rows), num_features, 1),
        "evaluation": evaluation,
        "incident_report": incident_report,
        "chunk_size": int(chunk_size),
        "num_chunks": int(chunk_index),
        "shap_sample_row_numbers": shap_row_numbers,
        "shap_sample_truncated": bool(shap_truncated),
    }

    if return_features:
        if shap_X_chunks:
            X_sample = np.concatenate(shap_X_chunks, axis=0)
        else:
            X_sample = np.empty((0, num_features, 1), dtype=np.float32)
        return results, report, X_sample

    return results, report
