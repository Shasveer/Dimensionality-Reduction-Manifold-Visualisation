# Dimensionality-Reduction-Manifold-Visualisation

This milestone applies PCA and UMAP to customer usage data for dimensionality
reduction and visualization.

## Dataset

The repository includes `mzansi_customers.csv`, sourced from the
[Phase 1 data-generation and preprocessing repository](https://github.com/Shasveer/Phase-1-Data-Generation-Preprocessing-Distance-Geometry).
The script selects numeric columns, imputes blank numeric values with their
column means, and standardizes the features. Non-numeric columns, such as the
customer ID, are excluded.

## Run

Install the dependencies and execute the pipeline from the repository root:

```bash
pip install -r requirements.txt
python mzansi_dimensionality_reduction.py
```

To use another CSV, pass its path as the first argument:

```bash
python mzansi_dimensionality_reduction.py /path/to/customers.csv
```

The script fits PCA, reports the number of components required to explain at
least 95% of the variance, verifies component orthogonality, and prints the
Scree data count and 2D UMAP embedding shape.