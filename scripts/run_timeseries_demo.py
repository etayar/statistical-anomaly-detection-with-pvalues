from pathlib import Path
import sys
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from src.time_series_rules import (
    add_anomaly_label_column,
    add_rolling_mad_columns,
    add_rolling_zscore_columns,
    add_seasonal_difference_columns,
    load_nab_labels,
    load_nab_series,
    threshold_analysis,
)


SERIES_PATH = REPO_ROOT / "data" / "raw" / "NAB" / "data" / "realKnownCause" / "nyc_taxi.csv"
LABELS_PATH = REPO_ROOT / "data" / "raw" / "NAB" / "labels" / "combined_labels.json"

REPORTS_DIR = REPO_ROOT / "reports"
SERIES_KEY = "realKnownCause/nyc_taxi.csv"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading NAB series from: {SERIES_PATH}")
    df = load_nab_series(SERIES_PATH)

    print(f"Loading NAB labels from: {LABELS_PATH}")
    anomaly_timestamps = load_nab_labels(
        labels_path=LABELS_PATH,
        series_key=SERIES_KEY,
    )

    print("\nDataset shape:")
    print(df.shape)

    print("\nDate range:")
    print(df["timestamp"].min(), "to", df["timestamp"].max())

    print("\nNumber of labeled anomaly timestamps:")
    print(len(anomaly_timestamps))

    print("\nLabeled anomaly timestamps:")
    for ts in anomaly_timestamps:
        print(ts)

    df = add_anomaly_label_column(
        df,
        anomaly_timestamps=anomaly_timestamps,
        tolerance="30min",
    )

    print("\nRow-level anomaly label distribution:")
    print(df["is_labeled_anomaly"].value_counts().sort_index())

    # For nyc_taxi.csv, data is commonly sampled every 30 minutes.
    # A window of 48 points roughly represents one day.
    window = 48

    df = add_rolling_zscore_columns(
        df,
        window=window,
    )

    df = add_rolling_mad_columns(
        df,
        window=window,
    )

    df = add_seasonal_difference_columns(df)

    thresholds = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
    seasonal_diff_thresholds = [
        1000,
        2000,
        3000,
        4000,
        5000,
        7500,
        10000,
        15000,
    ]

    zscore_results = threshold_analysis(
        df=df,
        score_col="rolling_abs_zscore",
        thresholds=thresholds,
    )

    robust_results = threshold_analysis(
        df=df,
        score_col="rolling_abs_robust_zscore",
        thresholds=thresholds,
    )

    daily_diff_results = threshold_analysis(
        df=df,
        score_col="abs_daily_diff",
        thresholds=seasonal_diff_thresholds,
    )

    weekly_diff_results = threshold_analysis(
        df=df,
        score_col="abs_weekly_diff",
        thresholds=seasonal_diff_thresholds,
    )

    combined_results = pd.concat(
        [
            zscore_results,
            robust_results,
            daily_diff_results,
            weekly_diff_results,
        ],
        ignore_index=True,
    )

    scored_path = REPORTS_DIR / "nab_nyc_taxi_scored.csv"
    threshold_path = REPORTS_DIR / "nab_nyc_taxi_threshold_analysis.csv"
    top_anomalies_path = REPORTS_DIR / "nab_nyc_taxi_top_anomalies.csv"

    df.to_csv(scored_path, index=False)
    combined_results.to_csv(threshold_path, index=False)

    top_anomalies = (
        df.sort_values("rolling_abs_robust_zscore", ascending=False)
        .head(30)
        [
            [
                "timestamp",
                "value",
                "is_labeled_anomaly",
                "rolling_abs_zscore",
                "rolling_abs_robust_zscore",
            ]
        ]
    )

    top_anomalies.to_csv(top_anomalies_path, index=False)

    print("\nThreshold analysis:")
    print(combined_results.to_string(index=False))

    print("\nTop anomalies by robust rolling z-score:")
    print(top_anomalies.to_string(index=False))

    print("\nSaved reports:")
    print(scored_path)
    print(threshold_path)
    print(top_anomalies_path)


if __name__ == "__main__":
    main()
