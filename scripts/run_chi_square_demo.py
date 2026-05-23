from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from src.chi_square_utils import add_mahalanobis_chi_square_columns
from src.pvalue_utils import threshold_analysis


REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = REPO_ROOT / "data" / "raw" / "creditcard.csv"
REPORTS_DIR = REPO_ROOT / "reports"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading data from: {DATA_PATH}")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. "
            "Make sure creditcard.csv is placed under data/raw/."
        )

    df = pd.read_csv(DATA_PATH)

    print("\nDataset shape:")
    print(df.shape)

    required_columns = {"Amount", "Class"}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise KeyError(f"Missing required columns: {missing_columns}")

    print("\nClass distribution:")
    print(df["Class"].value_counts())

    df["log1p_Amount"] = np.log1p(df["Amount"])

    feature_cols = [f"V{i}" for i in range(1, 29)] + ["log1p_Amount"]

    print("\nFeatures used for Mahalanobis scoring:")
    print(feature_cols)

    reference_df = df[df["Class"] == 0].copy()

    print("\nReference set:")
    print(f"Using normal transactions only: {reference_df.shape[0]} rows")

    print("\nComputing Mahalanobis / chi-square scores...")
    df_scored = add_mahalanobis_chi_square_columns(
        df=df,
        feature_cols=feature_cols,
        reference_df=reference_df,
    )

    print("\nMahalanobis D² summary:")
    print(df_scored["mahalanobis_d2"].describe())

    print("\nChi-square anomaly score summary:")
    print(df_scored["mahalanobis_chi2_score"].describe())

    chi2_score_thresholds = [1.0, 1.3, 2.0, 2.5, 3.0, 4.0, 5.0, 10.0]

    chi2_score_results = threshold_analysis(
        df=df_scored,
        score_col="mahalanobis_chi2_score",
        label_col="Class",
        thresholds=chi2_score_thresholds,
    )

    print("\nThreshold analysis using Mahalanobis chi-square anomaly score:")
    print(
        chi2_score_results[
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

    d2_thresholds = [
        30.0,
        40.0,
        50.0,
        60.0,
        75.0,
        100.0,
        150.0,
        200.0,
    ]

    d2_results = threshold_analysis(
        df=df_scored,
        score_col="mahalanobis_d2",
        label_col="Class",
        thresholds=d2_thresholds,
    )

    print("\nThreshold analysis using raw Mahalanobis D²:")
    print(
        d2_results[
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

    print("\nTop 20 most anomalous transactions by Mahalanobis chi-square score:")
    top_anomalies = df_scored.sort_values(
        "mahalanobis_chi2_score",
        ascending=False,
    ).head(20)

    print(
        top_anomalies[
            [
                "Amount",
                "Class",
                "mahalanobis_d2",
                "mahalanobis_chi2_pvalue",
                "mahalanobis_chi2_score",
            ]
        ].to_string(index=False)
    )

    output_scored_sample = REPORTS_DIR / "mahalanobis_scored_sample.csv"
    output_chi2_results = REPORTS_DIR / "mahalanobis_chi2_threshold_analysis.csv"
    output_d2_results = REPORTS_DIR / "mahalanobis_d2_threshold_analysis.csv"
    output_top = REPORTS_DIR / "mahalanobis_top_anomalies.csv"

    df_scored.head(1000).to_csv(output_scored_sample, index=False)
    chi2_score_results.to_csv(output_chi2_results, index=False)
    d2_results.to_csv(output_d2_results, index=False)
    top_anomalies.to_csv(output_top, index=False)

    print(f"\nSaved scored sample to: {output_scored_sample}")
    print(f"Saved chi-square threshold analysis to: {output_chi2_results}")
    print(f"Saved D² threshold analysis to: {output_d2_results}")
    print(f"Saved top anomalies to: {output_top}")


if __name__ == "__main__":
    main()