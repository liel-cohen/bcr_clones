import pytest
import pandas as pd
import numpy as np

# Check if hilary is available
try:
    from hilary.apriori import Apriori
    HILARY_AVAILABLE = True
except ImportError:
    HILARY_AVAILABLE = False

# Import the function regardless (it exists even if hilary isn't installed)
from bcr_clones.core.clustering_hilary import assign_clones_hilary

# Skip all tests in this module if hilary is not available
pytestmark = pytest.mark.skipif(not HILARY_AVAILABLE, reason="hilary package not installed")


def create_mock_data(n_rows: int = 100) -> pd.DataFrame:
    """Create a mock dataframe with all required columns for HILARy clustering."""
    np.random.seed(42)
    
    # Generate mock sequences
    def generate_random_sequence(length):
        return ''.join(np.random.choice(['A', 'C', 'G', 'T'], size=length))
    
    # Generate mock V and J gene calls
    v_genes = ['IGHV1-1*01', 'IGHV1-2*01', 'IGHV1-3*01']
    j_genes = ['IGHJ1*01', 'IGHJ2*01', 'IGHJ3*01']
    
    # Create mock data
    data = {
        # Heavy chain columns
        'heavy_v_call': np.random.choice(v_genes, size=n_rows),
        'heavy_j_call': np.random.choice(j_genes, size=n_rows),
        'heavy_junction': [generate_random_sequence(30) for _ in range(n_rows)],
        'heavy_v_sequence_alignment': [generate_random_sequence(100) for _ in range(n_rows)],
        'heavy_j_sequence_alignment': [generate_random_sequence(50) for _ in range(n_rows)],
        'heavy_v_germline_alignment': [generate_random_sequence(100) for _ in range(n_rows)],
        'heavy_j_germline_alignment': [generate_random_sequence(50) for _ in range(n_rows)],
        
        # Light chain columns
        'light_v_call': np.random.choice(v_genes, size=n_rows),
        'light_j_call': np.random.choice(j_genes, size=n_rows),
        'light_junction': [generate_random_sequence(30) for _ in range(n_rows)],
        'light_v_sequence_alignment': [generate_random_sequence(100) for _ in range(n_rows)],
        'light_j_sequence_alignment': [generate_random_sequence(50) for _ in range(n_rows)],
        'light_v_germline_alignment': [generate_random_sequence(100) for _ in range(n_rows)],
        'light_j_germline_alignment': [generate_random_sequence(50) for _ in range(n_rows)],
    }
    
    return pd.DataFrame(data)


def test_run_hilary_clustering_heavy_only():
    """Test HILARy clustering with heavy chain only."""
    # Create mock data
    df = create_mock_data(n_rows=50)
    
    # Run clustering
    result = assign_clones_hilary(
        df=df,
        # Heavy chain columns
        heavy_v_call_col='heavy_v_call',
        heavy_j_call_col='heavy_j_call',
        heavy_junction_col='heavy_junction',
        heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
        heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
        heavy_v_germline_alignment_col='heavy_v_germline_alignment',
        heavy_j_germline_alignment_col='heavy_j_germline_alignment',
        # Use CDR3 method for faster testing
        hilary_model='cdr3-method',
        silent=True
    )
    
    # Check that the result has the expected columns
    assert 'clone_id_hilary' in result.columns
    
    # Check that all sequences got a clone ID
    assert result['clone_id_hilary'].notna().all()
    
    # Check that we have at least one clone
    assert result['clone_id_hilary'].nunique() > 0


def test_run_hilary_clustering_paired():
    """Test HILARy clustering with paired heavy and light chains."""
    # Create mock data
    df = create_mock_data(n_rows=50)
    
    # Run clustering
    result = assign_clones_hilary(
        df=df,
        # Heavy chain columns
        heavy_v_call_col='heavy_v_call',
        heavy_j_call_col='heavy_j_call',
        heavy_junction_col='heavy_junction',
        heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
        heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
        heavy_v_germline_alignment_col='heavy_v_germline_alignment',
        heavy_j_germline_alignment_col='heavy_j_germline_alignment',
        # Light chain columns
        light_v_call_col='light_v_call',
        light_j_call_col='light_j_call',
        light_junction_col='light_junction',
        light_v_sequence_alignment_col='light_v_sequence_alignment',
        light_j_sequence_alignment_col='light_j_sequence_alignment',
        light_v_germline_alignment_col='light_v_germline_alignment',
        light_j_germline_alignment_col='light_j_germline_alignment',
        # Use CDR3 method for faster testing
        hilary_model='full-method',
        silent=True
    )
    
    # Check that the result has the expected columns
    assert 'clone_id_hilary' in result.columns
    
    # Check that all sequences got a clone ID
    assert result['clone_id_hilary'].notna().all()
    
    # Check that we have at least one clone
    assert result['clone_id_hilary'].nunique() > 0


def test_run_hilary_clustering_missing_columns():
    """Test that appropriate errors are raised when required columns are missing."""
    # Create mock data
    df = create_mock_data(n_rows=10)
    
    # Test missing heavy chain column
    with pytest.raises(ValueError, match="Missing required heavy chain columns"):
        assign_clones_hilary(
            df=df.drop(columns=['heavy_v_call']),
            heavy_v_call_col='heavy_v_call',
            heavy_j_call_col='heavy_j_call',
            heavy_junction_col='heavy_junction',
            heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
            heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
            heavy_v_germline_alignment_col='heavy_v_germline_alignment',
            heavy_j_germline_alignment_col='heavy_j_germline_alignment',
            silent=True
        )
    
    # Test missing light chain column when some are provided
    with pytest.raises(ValueError, match="If any light chain column is provided, all must be provided"):
        assign_clones_hilary(
            df=df,
            heavy_v_call_col='heavy_v_call',
            heavy_j_call_col='heavy_j_call',
            heavy_junction_col='heavy_junction',
            heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
            heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
            heavy_v_germline_alignment_col='heavy_v_germline_alignment',
            heavy_j_germline_alignment_col='heavy_j_germline_alignment',
            # Provide only some light chain columns
            light_v_call_col='light_v_call',
            light_j_call_col='light_j_call',
            light_junction_col='light_junction',
            silent=True
        )


def test_run_hilary_clustering_empty_values():
    """Test that appropriate errors are raised when columns contain empty values."""
    # Create mock data
    df = create_mock_data(n_rows=10)
    
    # Add empty values to a column
    df.loc[0, 'heavy_v_call'] = ''
    
    # Test empty values in heavy chain column
    with pytest.raises(ValueError, match="Empty values found in heavy chain columns"):
        assign_clones_hilary(
            df=df,
            heavy_v_call_col='heavy_v_call',
            heavy_j_call_col='heavy_j_call',
            heavy_junction_col='heavy_junction',
            heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
            heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
            heavy_v_germline_alignment_col='heavy_v_germline_alignment',
            heavy_j_germline_alignment_col='heavy_j_germline_alignment',
            silent=True
        )


def test_run_hilary_clustering_invalid_model():
    """Test that appropriate error is raised when invalid model is specified."""
    # Create mock data
    df = create_mock_data(n_rows=10)
    
    # Test invalid model
    with pytest.raises(ValueError, match="Invalid hilary_model"):
        assign_clones_hilary(
            df=df,
            heavy_v_call_col='heavy_v_call',
            heavy_j_call_col='heavy_j_call',
            heavy_junction_col='heavy_junction',
            heavy_v_sequence_alignment_col='heavy_v_sequence_alignment',
            heavy_j_sequence_alignment_col='heavy_j_sequence_alignment',
            heavy_v_germline_alignment_col='heavy_v_germline_alignment',
            heavy_j_germline_alignment_col='heavy_j_germline_alignment',
            hilary_model='invalid-model',
            silent=True
        ) 