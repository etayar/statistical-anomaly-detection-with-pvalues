from pathlib import Path
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from src.pvalue_utils import (
    add_zscore_anomaly_columns,
    threshold_analysis,
)


DATA_PATH = REPO_ROOT / "data" / "raw" / "creditcard.csv"
REPORTS_DIR = REPO_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. "
            "Make sure creditcard.csv is placed under data/raw/."
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    required_columns = {"Amount", "Class"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")

    print("\nClass distribution:")
    print(df["Class"].value_counts())

    print("\nAmount summary:")
    print(df["Amount"].describe())

    # Raw Amount z-score
    df_z = add_zscore_anomaly_columns(
        df=df,
        feature_col="Amount",
        threshold=3.0,
        log_transform=False,
    )

    thresholds = [0.2, 0.5, 1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 7.5, 10.0]

    raw_results = threshold_analysis(
        df=df_z,
        score_col="Amount_abs_zscore",
        label_col="Class",
        thresholds=thresholds,
    )

    print("\nThreshold analysis using raw Amount z-score:")
    print(
        raw_results[
            [
                "threshold",
                "flagged_count",
                "flagged_rate",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
            ]
        ].to_string(index=False)
    )

    # Log-transformed Amount z-score
    df_log_z = add_zscore_anomaly_columns(
        df=df,
        feature_col="Amount",
        threshold=3.0,
        log_transform=True,
    )

    log_results = threshold_analysis(
        df=df_log_z,
        score_col="log1p_Amount_abs_zscore",
        label_col="Class",
        thresholds=thresholds,
    )

    print("\nThreshold analysis using log1p(Amount) z-score:")
    print(
        log_results[
            [
                "threshold",
                "flagged_count",
                "flagged_rate",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
            ]
        ].to_string(index=False)
    )

    output_raw = REPORTS_DIR / "zscore_raw_amount_threshold_analysis.csv"
    output_log = REPORTS_DIR / "zscore_log_amount_threshold_analysis.csv"

    raw_results.to_csv(output_raw, index=False)
    log_results.to_csv(output_log, index=False)

    print(f"\nSaved raw Amount threshold analysis to: {output_raw}")
    print(f"Saved log Amount threshold analysis to: {output_log}")


if __name__ == "__main__":
    main()