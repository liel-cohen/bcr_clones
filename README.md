# BCR Clones

A Python package for B-cell receptor (BCR) clone assignment and analysis.

## Features

- Clone assignment using hierarchical clustering with customizable linkage methods and thresholds
- Support for both single-chain (heavy/light) and paired-chain repertoires
- **Optional:** HILARy-based clone assignment for advanced probabilistic clustering
- Visualization tools:
  - Clone size distributions
  - Clustering comparison (Sankey diagrams, confusion matrices)
  - Clone-label correspondence analysis

## Installation

### Dependencies

The package requires Python 3.6+ and the following packages:
- pandas >= 1.0.0
- numpy >= 1.18.0
- scipy >= 1.4.0
- matplotlib >= 3.1.0
- seaborn >= 0.10.0
- plotly >= 4.14.0

### Installing from Source

1. Get into the repository folder:
    ```bash
    cd bcr_clones
    ```

2. Choose an installation method:

    a. **Basic Installation** (without HILARy):
    ```bash
    pip install -e .
    ```
    This installs the package with core functionality. Use this if you don't need HILARy-based clustering.

    b. **Full Installation** (with HILARy):
    ```bash
    pip install -e ".[hilary]"
    ```
    This includes the optional HILARy package for advanced probabilistic clone assignment.

    c. **All Optional Dependencies**:
    ```bash
    pip install -e ".[all]"
    ```
    Installs all optional dependencies (currently includes hilary).

    d. **Development Mode** (with requirements.txt):
    ```bash
    pip install -e .
    pip install -r requirements.txt
    ```
    Use this if you plan to modify the package code.

All methods install the package in "editable" mode (-e flag), meaning any changes to the source code will be reflected immediately without reinstalling.

### Optional Features

#### HILARy Integration

The package includes optional support for [HILARy](https://github.com/statbiophys/HILARy) (Hierarchical Inference of Lineage in Adaptive Repertoires), a probabilistic method for BCR clone assignment. To use HILARy features:

1. Install with HILARy support: `pip install -e ".[hilary]"` or `pip install hilary`
2. Use the `assign_clones_hilary()` function

If you try to use HILARy functions without installing the package, you'll get a helpful error message with installation instructions.

## Quick Start

```python
import bcr_clones

# Assign clones using complete linkage
df = bcr_clones.assign_clones(
    df,
    heavy_v_gene_col='v_gene_heavy',
    heavy_j_gene_col='j_gene_heavy',
    heavy_cdr3_col='cdr3_aa_heavy',
    identity_threshold=0.90,
    linkage_method='complete'
)

# Analyze V-J gene combinations
gene_combos = bcr_clones.analyze_vj_combinations(
    df,
    heavy_v_gene_col='v_gene_heavy',
    heavy_j_gene_col='j_gene_heavy',
    print_results=True
)

# Plot clone distributions
bcr_clones.plot_clone_distributions(
    df,
    heavy_clone_col='heavy_clone_id',
    figsize=(11, 4)
)
```

## Documentation

For detailed documentation and examples, see the bcr_clones_example_notebook_format.ipynb notebook (or bcr_clones_example.py script) in the repository.

## License

This project is licensed under the MIT License - see the LICENSE file for details. 