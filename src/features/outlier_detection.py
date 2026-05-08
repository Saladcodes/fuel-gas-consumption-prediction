from scipy.stats import skew
from tabulate import tabulate
import numpy as np
import statsmodels.api as sm


def detect_distribution(df, exclude_columns=None, threshold=0.5):
    if exclude_columns is None:
        exclude_columns = []

    skewness_table = []

    for col in df.columns:
        if col not in exclude_columns and df[col].dtype in ['int64', 'float64']:
            val = skew(df[col].dropna())

            if abs(val) > threshold:
                dist = "Right-skewed" if val > 0 else "Left-skewed"
            else:
                dist = "Approximately normal"

            skewness_table.append([col, val, dist])

    print(tabulate(skewness_table, headers=["Column", "Skewness", "Distribution"]))

def modified_zscore(data):
    """
    Compute Modified Z-score for robust outlier detection.
    """
    median_val = np.median(data, axis=0)
    mad = sm.robust.mad(data, axis=0)

    mad[mad == 0] = 1e-12  # avoid division by zero

    modified_z_scores = 0.6745 * (data - median_val) / mad
    return np.abs(modified_z_scores)


def detect_outliers_per_column(data, threshold=3):
    """
    Detect number of outliers per column.
    """
    mz_scores = modified_zscore(data)
    outliers = mz_scores > threshold
    total_outliers_per_column = np.sum(outliers, axis=0)

    return total_outliers_per_column


def print_outlier_summary(df, threshold=3):
    """
    Print outlier count for each column.
    """
    counts = detect_outliers_per_column(df.values, threshold)

    for i, col in enumerate(df.columns):
        print(f"Outliers in {col}: {counts[i]}")

    print(f"\nTotal outliers: {np.sum(counts)}")

