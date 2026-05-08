import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os


def split_features_target(df):
    target = "Total fuel gas consumption (Target)"

    if target not in df.columns:
        raise ValueError(f"{target} not found in dataframe!")

    X = df.drop(columns=[target])
    y = df[target]

    return X, y


def scale_features(X):
    """
    Standardizing features.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler


def apply_pca(X_scaled, n_components=15):
    """
    Applying PCA and return transformed dataset.
    """
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    df_pca = pd.DataFrame(
        X_pca,
        columns=[f'PCA_Component_{i+1}' for i in range(n_components)]
    )

    return df_pca, pca


def combine_with_target(df_pca, y):
    """
    Combine PCA features with target variable safely.
    """

    # Ensure target keeps correct name
    y = y.reset_index(drop=True)
    y.name = "Total fuel gas consumption (Target)"

    df_final = pd.concat([df_pca, y], axis=1)

    return df_final

def save_final_dataset(df, path="data/processed/final_dataset.csv"):
    """
    Saving final processed dataset.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved final dataset to: {path}")