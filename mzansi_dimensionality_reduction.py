import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
import umap


class MzansiDimensionReducer:
    def __init__(self, X_scaled):
        self.X = np.asarray(X_scaled, dtype=float)

    def extract_principal_components(self, variance_threshold=0.95):
        """Fit PCA and find the smallest component count meeting the threshold."""
        if not 0 <= variance_threshold <= 1:
            raise ValueError("variance_threshold must be between 0 and 1.")

        pca_model = PCA()
        pca_model.fit(self.X)
        cumulative_variance = np.cumsum(pca_model.explained_variance_ratio_)
        optimal_n_components = int(
            np.searchsorted(cumulative_variance, variance_threshold, side="left") + 1
        )
        return pca_model, optimal_n_components

    def verify_orthogonality(self, pca_model):
        """Check that the fitted principal-component vectors are orthonormal."""
        # sklearn stores principal components as rows; transpose to make them columns.
        eigenvectors = pca_model.components_.T
        gram_matrix = eigenvectors.T @ eigenvectors
        return bool(np.allclose(gram_matrix, np.eye(gram_matrix.shape[0])))

    def project_to_manifold(self, n_components=2, n_neighbors=15):
        """Fit UMAP and return a low-dimensional embedding of the scaled data."""
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            random_state=42,
        )
        return reducer.fit_transform(self.X)

    def generate_scree_data(self, pca_model):
        """Return individual explained-variance ratios for a Scree plot."""
        return pca_model.explained_variance_ratio_


def load_scaled_numeric_data(csv_path):
    """Load numeric CSV columns, mean-impute blanks, and standardize each feature."""
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file))

    if len(rows) < 2:
        raise ValueError(f"{csv_path} must contain a header and at least one data row.")

    headers, records = rows[0], rows[1:]
    if any(len(row) != len(headers) for row in records):
        raise ValueError(f"{csv_path} contains rows with inconsistent column counts.")

    numeric_columns = []
    for column_index, header in enumerate(headers):
        values = []
        is_numeric = True
        for row in records:
            value = row[column_index].strip()
            if not value:
                values.append(np.nan)
                continue
            try:
                number = float(value)
            except ValueError:
                is_numeric = False
                break
            if not np.isfinite(number):
                is_numeric = False
                break
            values.append(number)
        if is_numeric and not np.isnan(values).all():
            numeric_columns.append((header, values))

    if not numeric_columns:
        raise ValueError(f"{csv_path} does not contain any numeric feature columns.")

    data = np.asarray([values for _, values in numeric_columns], dtype=float).T
    means = np.nanmean(data, axis=0)
    missing_rows, missing_columns = np.where(np.isnan(data))
    data[missing_rows, missing_columns] = means[missing_columns]

    if data.shape[0] < 2:
        raise ValueError("At least two customer records are required.")

    standard_deviations = data.std(axis=0)
    standard_deviations[standard_deviations == 0] = 1.0
    return (data - data.mean(axis=0)) / standard_deviations


def main():
    parser = argparse.ArgumentParser(
        description="Run PCA analysis and create a 2D UMAP customer embedding."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("mzansi_customers.csv"),
        help="Customer CSV (defaults to mzansi_customers.csv beside this script).",
    )
    args = parser.parse_args()

    if not args.csv_path.is_file():
        raise FileNotFoundError(f"Customer dataset not found: {args.csv_path}")

    reducer = MzansiDimensionReducer(load_scaled_numeric_data(args.csv_path))
    pca_model, optimal_n_components = reducer.extract_principal_components()
    orthogonal = reducer.verify_orthogonality(pca_model)
    scree_data = reducer.generate_scree_data(pca_model)
    embedding = reducer.project_to_manifold()

    print(f"Components needed for 95% variance: {optimal_n_components}")
    print(f"Principal components are orthonormal: {orthogonal}")
    print(f"Scree data points: {len(scree_data)}")
    print(f"UMAP embedding shape: {embedding.shape}")


if __name__ == "__main__":
    main()
