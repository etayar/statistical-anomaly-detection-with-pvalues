import numpy as np
import pandas as pd
from scipy.stats import chi2


def fit_mahalanobis_reference(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.Series, np.ndarray]:
    """
    Estimate the mean vector and inverse covariance matrix
    for Mahalanobis distance.

    Parameters
    ----------
    df : pd.DataFrame
        Reference dataframe, usually normal transactions only.
    feature_cols : list[str]
        Numeric feature columns used for the multivariate anomaly score.

    Returns
    -------
    tuple[pd.Series, np.ndarray]
        Mean vector and pseudo-inverse covariance matrix.
    """
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing feature columns: {missing_cols}")

    X = df[feature_cols].copy()

    if X.isnull().any().any():
        raise ValueError("Input features contain missing values.")

    mean_vector = X.mean(axis=0)
    covariance_matrix = np.cov(X.to_numpy(), rowvar=False)

    inverse_covariance_matrix = np.linalg.pinv(covariance_matrix)

    return mean_vector, inverse_covariance_matrix


def compute_mahalanobis_d2(
    df: pd.DataFrame,
    feature_cols: list[str],
    mean_vector: pd.Series,
    inverse_covariance_matrix: np.ndarray,
) -> pd.Series:
    """
    Compute squared Mahalanobis distance for each row.

    D² = (x - μ)^T Σ⁻¹ (x - μ)

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe to score.
    feature_cols : list[str]
        Numeric feature columns.
    mean_vector : pd.Series
        Reference mean vector.
    inverse_covariance_matrix : np.ndarray
        Pseudo-inverse covariance matrix.

    Returns
    -------
    pd.Series
        Squared Mahalanobis distance for each row.
    """
    missing_cols = set(feature_cols) - set(df.columns)
    if missing_cols:
        raise KeyError(f"Missing feature columns: {missing_cols}")

    X = df[feature_cols].copy()

    if X.isnull().any().any():
        raise ValueError("Input features contain missing values.")

    centered = X.to_numpy() - mean_vector.to_numpy()

    d2_values = np.einsum(
        "ij,jk,ik->i",
        centered,
        inverse_covariance_matrix,
        centered,
    )

    return pd.Series(d2_values, index=df.index)


def add_mahalanobis_chi_square_columns(
    df: pd.DataFrame,
    feature_cols: list[str],
    reference_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add Mahalanobis distance and chi-square anomaly score columns.

    The reference dataframe is used to estimate the normal mean vector
    and covariance matrix. Usually this should contain only normal
    transactions.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataframe to score.
    feature_cols : list[str]
        Numeric features used for scoring.
    reference_df : pd.DataFrame
        Reference dataframe used to estimate normal behavior.

    Returns
    -------
    pd.DataFrame
        Copy of dataframe with Mahalanobis / chi-square columns.
    """
    result = df.copy()

    mean_vector, inverse_covariance_matrix = fit_mahalanobis_reference(
        df=reference_df,
        feature_cols=feature_cols,
    )

    d2 = compute_mahalanobis_d2(
        df=result,
        feature_cols=feature_cols,
        mean_vector=mean_vector,
        inverse_covariance_matrix=inverse_covariance_matrix,
    )

    degrees_of_freedom = len(feature_cols)

    result["mahalanobis_d2"] = d2

    result["mahalanobis_chi2_pvalue"] = chi2.sf(
        result["mahalanobis_d2"],
        df=degrees_of_freedom,
    )

    result["mahalanobis_chi2_score"] = -np.log10(
        result["mahalanobis_chi2_pvalue"].clip(lower=1e-300)
    )

    return result