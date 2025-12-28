"""BCR clone assignment and analysis package."""

from .core.clustering import (
    assign_clones,
    assign_clones_by_donor
)

# Try to import HILARy functions - only available if hilary is installed
try:
    from .core.clustering_hilary import (
        assign_clones_hilary,
        assign_clones_hilary_by_donor
    )
    _HILARY_AVAILABLE = True
except ImportError:
    _HILARY_AVAILABLE = False
    # Create stub functions that raise helpful error messages
    def assign_clones_hilary(*args, **kwargs):
        raise ImportError(
            "The 'hilary' package is required to use assign_clones_hilary. "
            "Install it with: pip install bcr_clones[hilary] or pip install hilary"
        )
    
    def assign_clones_hilary_by_donor(*args, **kwargs):
        raise ImportError(
            "The 'hilary' package is required to use assign_clones_hilary_by_donor. "
            "Install it with: pip install bcr_clones[hilary] or pip install hilary"
        )

from .analysis.clone_plots import (
    plot_clone_distributions,
    plot_clone_distributions_by_vj
)
from .analysis.comparison_plots import (
    plot_confusion_matrix_top_combinations,
    plot_sankey_compare_clusts,
    plot_sankey_cluster_labels,
    plot_top_n_clones_labels
)
from .analysis.vj_analysis import (
    analyze_vj_combinations
)
from .analysis.check_clones import (
    check_clone_consistency_for_column,
    check_clones_genes_cdr3_hamming
)

__version__ = "0.1.0"

__all__ = [
    'assign_clones',
    'assign_clones_by_donor',
    'analyze_vj_combinations',
    'plot_clone_distributions',
    'plot_clone_distributions_by_vj',
    'plot_confusion_matrix_top_combinations',
    'plot_sankey_compare_clusts',
    'plot_sankey_cluster_labels',
    'plot_top_n_clones_labels',
    'assign_clones_hilary',
    'assign_clones_hilary_by_donor',
    'check_clone_consistency_for_column',
    'check_clones_genes_cdr3_hamming'
] 