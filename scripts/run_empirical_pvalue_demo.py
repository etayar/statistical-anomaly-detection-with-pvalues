from pathlib import Path
import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(REPO_ROOT))

from src.pvalue_utils import (
    add_empirical_pvalue_columns,
    threshold_analysis,
)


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

    feature_cols = ["Amount"] + [f"V{i}" for i in range(1, 29)]

    tails = {
        "Amount": "upper",
    }

    print("\nComputing empirical p-values...")
    df_p = add_empirical_pvalue_columns(
        df=df,
        feature_cols=feature_cols,
        tails=tails,
    )

    thresholds = [0.5, 1.0, 1.3, 2.0, 2.5, 3.0, 4.0, 5.0]

    results = threshold_analysis(
        df=df_p,
        score_col="empirical_anomaly_score",
        label_col="Class",
        thresholds=thresholds,
    )

    bonferroni_results = threshold_analysis(
        df=df_p,
        score_col="bonferroni_empirical_anomaly_score",
        label_col="Class",
        thresholds=thresholds,
    )

    print("\nThreshold analysis using empirical anomaly score:")
    print(
        results[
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

    print("\nThreshold analysis using Bonferroni-corrected empirical anomaly score:")
    print(
        bonferroni_results[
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

    print("\nTop 20 most anomalous transactions:")
    top_anomalies = df_p.sort_values(
        "empirical_anomaly_score",
        ascending=False,
    ).head(20)

    print(
        top_anomalies[
            [
                "Amount",
                "Class",
                "min_empirical_pvalue",
                "bonferroni_empirical_pvalue",
                "empirical_anomaly_score",
                "bonferroni_empirical_anomaly_score",
                "most_anomalous_feature",
            ]
        ].to_string(index=False)
    )

    output_results = REPORTS_DIR / "empirical_pvalue_threshold_analysis.csv"
    output_bonferroni_results = REPORTS_DIR / "bonferroni_empirical_pvalue_threshold_analysis.csv"
    output_top = REPORTS_DIR / "empirical_pvalue_top_anomalies.csv"

    results.to_csv(output_results, index=False)
    bonferroni_results.to_csv(output_bonferroni_results, index=False)
    top_anomalies.to_csv(output_top, index=False)

    print(f"\nSaved threshold analysis to: {output_results}")
    print(f"Saved Bonferroni threshold analysis to: {output_bonferroni_results}")
    print(f"Saved top anomalies to: {output_top}")


if __name__ == "__main__":
    main()