import numpy as np
import pandas as pd


def compute_z_scores(series: pd.Series) -> pd.Series:
    """
    Compute standard z-scores for a numeric pandas Series.

    z = (x - mean) / std

    Parameters
    ----------
    series : pd.Series
        Numeric feature values.

    Returns
    -------
    pd.Series
        Z-score for each value.
    """
    mean = series.mean()
    std = series.std(ddof=0)

    if std == 0:
        raise ValueError("Standard deviation is zero. Cannot compute z-scores.")

    return (series - mean) / std


def add_zscore_anomaly_columns(
    df: pd.DataFrame,
    feature_col: str,
    threshold: float = 3.0,
    log_transform: bool = False,
) -> pd.DataFrame:
    """
    Add z-score anomaly detection columns to a dataframe.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    feature_col : str
        Name of the numeric feature column.
    threshold : float
        Absolute z-score threshold for anomaly flagging.
    log_transform : bool
        Whether to apply log1p before computing z-scores.

    Returns
    -------
    pd.DataFrame
        Copy of dataframe with anomaly score columns.
    """
    result = df.copy()

    if feature_col not in result.columns:
        raise KeyError(f"Column '{feature_col}' was not found in dataframe.")

    working_col = feature_col

    if log_transform:
        if (result[feature_col] < 0).any():
            raise ValueError("log1p transform requires non-negative values.")

        working_col = f"log1p_{feature_col}"
        result[working_col] = np.log1p(result[feature_col])

    z_col = f"{working_col}_zscore"
    score_col = f"{working_col}_abs_zscore"
    anomaly_col = f"{working_col}_is_anomaly"

    result[z_col] = compute_z_scores(result[working_col])
    result[score_col] = result[z_col].abs()
    result[anomaly_col] = result[score_col] > threshold

    return result


def evaluate_anomaly_flags(
    y_true: pd.Series,
    y_pred: pd.Series,
) -> dict:
    """
    Evaluate binary anomaly flags against binary ground-truth labels.

    Parameters
    ----------
    y_true : pd.Series
        Ground-truth labels, where 1 means fraud/anomaly.
    y_pred : pd.Series
        Predicted anomaly flags, boolean or 0/1.

    Returns
    -------
    dict
        Classification metrics.
    """
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "flagged_count": int(y_pred.sum()),
        "flagged_rate": float(y_pred.mean()),
    }


def threshold_analysis(
    df: pd.DataFrame,
    score_col: str,
    label_col: str,
    thresholds: list[float],
) -> pd.DataFrame:
    """
    Evaluate anomaly detection over multiple score thresholds.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe containing anomaly score and labels.
    score_col : str
        Column containing anomaly score, usually absolute z-score.
    label_col : str
        Ground-truth label column.
    thresholds : list[float]
        Thresholds to test.

    Returns
    -------
    pd.DataFrame
        Metrics table, one row per threshold.
    """
    rows = []

    for threshold in thresholds:
        y_pred = df[score_col] > threshold
        metrics = evaluate_anomaly_flags(df[label_col], y_pred)
        metrics["threshold"] = threshold
        rows.append(metrics)

    return pd.DataFrame(rows)


def empirical_p_values(
    reference_values: pd.Series,
    query_values: pd.Series,
    tail: str = "two-sided",
) -> pd.Series:
    """
    Compute empirical p-values for query values using a reference distribution.

    Parameters
    ----------
    reference_values : pd.Series
        Historical/reference values used to define the empirical distribution.
    query_values : pd.Series
        Values for which p-values are computed.
    tail : str
        One of {"upper", "lower", "two-sided"}.

    Returns
    -------
    pd.Series
        Empirical p-value for each query value.
    """
    if tail not in {"upper", "lower", "two-sided"}:
        raise ValueError("tail must be one of {'upper', 'lower', 'two-sided'}.")

    reference = reference_values.dropna().to_numpy()
    query = query_values.to_numpy()

    if len(reference) == 0:
        raise ValueError("reference_values must contain at least one non-null value.")

    sorted_ref = np.sort(reference)
    n = len(sorted_ref)

    if tail == "upper":
        # fraction of reference values >= query value
        counts_ge = n - np.searchsorted(sorted_ref, query, side="left")
        p_values = counts_ge / n

    elif tail == "lower":
        # fraction of reference values <= query value
        counts_le = np.searchsorted(sorted_ref, query, side="right")
        p_values = counts_le / n

    else:
        # two-sided empirical p-value
        counts_le = np.searchsorted(sorted_ref, query, side="right")
        counts_ge = n - np.searchsorted(sorted_ref, query, side="left")

        p_low = counts_le / n
        p_high = counts_ge / n

        p_values = 2 * np.minimum(p_low, p_high)
        p_values = np.minimum(p_values, 1.0)

    return pd.Series(p_values, index=query_values.index)


def add_empirical_pvalue_columns(
    df: pd.DataFrame,
    feature_cols: list[str],
    tails: dict[str, str] | None = None,
) -> pd.DataFrame:
    """
    Add empirical p-value columns for multiple features.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe.
    feature_cols : list[str]
        Feature columns for empirical p-value calculation.
    tails : dict[str, str] | None
        Optional mapping from feature name to tail type.
        If not provided, all features use "two-sided".

    Returns
    -------
    pd.DataFrame
        Copy of dataframe with empirical p-value columns.
    """
    result = df.copy()
    tails = tails or {}

    for col in feature_cols:
        if col not in result.columns:
            raise KeyError(f"Column '{col}' was not found in dataframe.")

        tail = tails.get(col, "two-sided")
        p_col = f"{col}_empirical_pvalue"

        result[p_col] = empirical_p_values(
            reference_values=result[col],
            query_values=result[col],
            tail=tail,
        )

    pvalue_cols = [f"{col}_empirical_pvalue" for col in feature_cols]

    result["min_empirical_pvalue"] = result[pvalue_cols].min(axis=1)

    num_features = len(pvalue_cols)

    result["bonferroni_empirical_pvalue"] = (
            result["min_empirical_pvalue"] * num_features
    ).clip(upper=1.0)

    result["empirical_anomaly_score"] = -np.log10(
        result["min_empirical_pvalue"].clip(lower=1e-12)
    )

    result["bonferroni_empirical_anomaly_score"] = -np.log10(
        result["bonferroni_empirical_pvalue"].clip(lower=1e-12)
    )

    result["most_anomalous_feature"] = result[pvalue_cols].idxmin(axis=1)
    result["most_anomalous_feature"] = result["most_anomalous_feature"].str.replace(
        "_empirical_pvalue",
        "",
        regex=False,
    )

    return result