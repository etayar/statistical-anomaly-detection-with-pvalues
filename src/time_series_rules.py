from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_nab_series(csv_path: Path) -> pd.DataFrame:
    """
    Load a NAB time-series CSV file.

    Expected columns:
        timestamp, value
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find time-series file: {csv_path}")

    df = pd.read_csv(csv_path)

    required_columns = {"timestamp", "value"}
    missing = required_columns - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns in {csv_path}: {missing}")

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

    df = df.dropna(subset=["timestamp", "value"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    return df


def load_nab_labels(labels_path: Path, series_key: str) -> list[pd.Timestamp]:
    """
    Load anomaly timestamps from NAB combined_labels.json.

    Example series_key:
        realKnownCause/nyc_taxi.csv
    """
    if not labels_path.exists():
        raise FileNotFoundError(f"Could not find NAB labels file: {labels_path}")

    with labels_path.open("r", encoding="utf-8") as f:
        labels = json.load(f)

    if series_key not in labels:
        available_keys = list(labels.keys())[:10]
        raise KeyError(
            f"Could not find key '{series_key}' in labels file. "
            f"Example available keys: {available_keys}"
        )

    anomaly_timestamps = [pd.to_datetime(ts) for ts in labels[series_key]]
    return anomaly_timestamps


def add_anomaly_label_column(
    df: pd.DataFrame,
    anomaly_timestamps: list[pd.Timestamp],
    tolerance: str = "30min",
) -> pd.DataFrame:
    """
    Add binary anomaly labels.

    NAB labels are timestamp events, not always exact row-level labels.
    Therefore, we mark a row as anomalous if it is within +/- tolerance
    around any labeled anomaly timestamp.
    """
    result = df.copy()
    result["is_labeled_anomaly"] = 0

    tolerance_delta = pd.Timedelta(tolerance)

    for anomaly_ts in anomaly_timestamps:
        mask = (
            (result["timestamp"] >= anomaly_ts - tolerance_delta)
            & (result["timestamp"] <= anomaly_ts + tolerance_delta)
        )
        result.loc[mask, "is_labeled_anomaly"] = 1

    return result


def add_rolling_zscore_columns(
    df: pd.DataFrame,
    window: int = 48,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    Add rolling mean/std/z-score anomaly columns.

    Important:
    The rolling statistics are shifted by 1 step so that the current point
    is scored only against previous observations.

    This avoids look-ahead leakage.
    """
    if min_periods is None:
        min_periods = max(5, window // 4)

    result = df.copy()

    rolling_mean = (
        result["value"]
        .rolling(window=window, min_periods=min_periods)
        .mean()
        .shift(1)
    )

    rolling_std = (
        result["value"]
        .rolling(window=window, min_periods=min_periods)
        .std(ddof=0)
        .shift(1)
    )

    result["rolling_mean"] = rolling_mean
    result["rolling_std"] = rolling_std

    result["rolling_zscore"] = (
        (result["value"] - result["rolling_mean"]) / result["rolling_std"]
    )

    result["rolling_abs_zscore"] = result["rolling_zscore"].abs()

    result["rolling_abs_zscore"] = result["rolling_abs_zscore"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return result


def add_rolling_mad_columns(
    df: pd.DataFrame,
    window: int = 48,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """
    Add robust rolling median/MAD z-score columns.

    MAD = median absolute deviation.

    Robust z-score approximation:
        robust_z = 0.6745 * (x - median) / MAD

    The rolling median and MAD are shifted by 1 step to avoid look-ahead leakage.
    """
    if min_periods is None:
        min_periods = max(5, window // 4)

    result = df.copy()

    rolling_median = (
        result["value"]
        .rolling(window=window, min_periods=min_periods)
        .median()
        .shift(1)
    )

    abs_deviation = (result["value"] - rolling_median).abs()

    rolling_mad = (
        abs_deviation
        .rolling(window=window, min_periods=min_periods)
        .median()
        .shift(1)
    )

    result["rolling_median"] = rolling_median
    result["rolling_mad"] = rolling_mad

    result["rolling_robust_zscore"] = (
        0.6745 * (result["value"] - result["rolling_median"]) / result["rolling_mad"]
    )

    result["rolling_abs_robust_zscore"] = result["rolling_robust_zscore"].abs()

    result["rolling_abs_robust_zscore"] = result["rolling_abs_robust_zscore"].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return result


def evaluate_anomaly_flags(
    df: pd.DataFrame,
    flag_col: str,
    label_col: str = "is_labeled_anomaly",
) -> dict[str, float]:
    """
    Evaluate binary anomaly flags against binary labels.
    """
    y_true = df[label_col].fillna(0).astype(int)
    y_pred = df[flag_col].fillna(0).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    flagged_count = int(y_pred.sum())
    total_count = int(len(df))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    flagged_rate = flagged_count / total_count if total_count > 0 else 0.0

    return {
        "total_count": total_count,
        "flagged_count": flagged_count,
        "flagged_rate": flagged_rate,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def threshold_analysis(
    df: pd.DataFrame,
    score_col: str,
    thresholds: list[float],
    label_col: str = "is_labeled_anomaly",
) -> pd.DataFrame:
    """
    Evaluate anomaly detection performance across thresholds.
    """
    rows = []

    for threshold in thresholds:
        temp = df.copy()
        flag_col = f"{score_col}_flag"

        temp[flag_col] = (temp[score_col] > threshold).astype(int)

        metrics = evaluate_anomaly_flags(
            temp,
            flag_col=flag_col,
            label_col=label_col,
        )

        metrics["score_col"] = score_col
        metrics["threshold"] = threshold

        rows.append(metrics)

    result = pd.DataFrame(rows)

    ordered_columns = [
        "score_col",
        "threshold",
        "total_count",
        "flagged_count",
        "flagged_rate",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1",
    ]

    return result[ordered_columns]

def add_seasonal_difference_columns(
    df: pd.DataFrame,
    daily_lag: int = 48,
    weekly_lag: int = 336,
) -> pd.DataFrame:
    """
    Add simple seasonal difference anomaly scores.

    For NAB nyc_taxi.csv:
        48 rows  = 1 day because data is sampled every 30 minutes
        336 rows = 1 week

    These scores compare the current value to the same half-hour
    yesterday and the same half-hour one week ago.
    """
    result = df.copy()

    result["daily_lag_value"] = result["value"].shift(daily_lag)
    result["weekly_lag_value"] = result["value"].shift(weekly_lag)

    result["daily_diff"] = result["value"] - result["daily_lag_value"]
    result["weekly_diff"] = result["value"] - result["weekly_lag_value"]

    result["abs_daily_diff"] = result["daily_diff"].abs()
    result["abs_weekly_diff"] = result["weekly_diff"].abs()

    return result
