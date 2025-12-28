"""Tests for core functionality."""

import pytest
import pandas as pd
import numpy as np

from bcr_clones.core.hamming import (
    hamming_identity_fraction,
    get_condensed_hamming_distmat_pdist
)
from bcr_clones.core.clustering import (
    hierarchical_linkage_clonotypes,
    assign_clones
)

def test_hamming_identity_fraction():
    """Test hamming identity fraction calculation."""
    # Test identical sequences
    assert hamming_identity_fraction("ABCD", "ABCD") == 1.0
    
    # Test completely different sequences
    assert hamming_identity_fraction("AAAA", "BBBB") == 0.0
    
    # Test partially matching sequences
    assert hamming_identity_fraction("ABCD", "ABCE") == 0.75
    
    # Test different length sequences
    with pytest.raises(ValueError):
        hamming_identity_fraction("ABC", "ABCD")

def test_get_condensed_hamming_distmat():
    """Test hamming distance matrix calculation."""
    seqs = pd.Series(["AAA", "AAB", "ABC"])
    dist_mat = get_condensed_hamming_distmat_pdist(seqs)
    
    # Expected distances:
    # AAA vs AAB: 1/3
    # AAA vs ABC: 2/3
    # AAB vs ABC: 2/3
    expected = np.array([1/3, 2/3, 2/3])
    np.testing.assert_array_almost_equal(dist_mat, expected)

def test_hierarchical_linkage_clonotypes():
    """Test clone assignment with hierarchical clustering."""
    # Create test data
    df = pd.DataFrame({
        'v_gene': ['V1', 'V1', 'V1', 'V2'],
        'j_gene': ['J1', 'J1', 'J1', 'J2'],
        'cdr3': ['ABCD', 'ABCE', 'WXYZ', 'DEFG']
    })
    
    # Test with complete linkage
    result = hierarchical_linkage_clonotypes(
        df,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        identity_threshold=0.75,
        linkage_method='complete'
    )
    
    # First two sequences should be in same clone (75% identical)
    # Third sequence should be in different clone (different CDR3)
    # Fourth sequence should be in different clone (different V-J)
    assert result.loc[0, 'clone_id'] == result.loc[1, 'clone_id']
    assert result.loc[0, 'clone_id'] != result.loc[2, 'clone_id']
    assert result.loc[0, 'clone_id'] != result.loc[3, 'clone_id']

def test_assign_clones():
    """Test paired chain clone assignment."""
    # Create test data
    df = pd.DataFrame({
        'v_gene_h': ['VH1', 'VH1', 'VH2'],
        'j_gene_h': ['JH1', 'JH1', 'JH2'],
        'cdr3_h': ['ABCD', 'ABCE', 'DEFG'],
        'v_gene_l': ['VL1', 'VL1', 'VL2'],
        'j_gene_l': ['JL1', 'JL1', 'JL2'],
        'cdr3_l': ['WXYZ', 'WXYZ', 'UVWX']
    })
    
    # Test paired chain assignment
    result = assign_clones(
        df,
        heavy_v_gene_col='v_gene_h',
        heavy_j_gene_col='j_gene_h',
        heavy_cdr3_col='cdr3_h',
        light_v_gene_col='v_gene_l',
        light_j_gene_col='j_gene_l',
        light_cdr3_col='cdr3_l',
        identity_threshold=0.75
    )
    
    # First two sequences should be in same heavy chain clone
    assert result.loc[0, 'heavy_clone_id'] == result.loc[1, 'heavy_clone_id']
    
    # First two sequences should be in same light chain clone
    assert result.loc[0, 'light_clone_id'] == result.loc[1, 'light_clone_id']
    
    # First two sequences should be in same paired clone
    assert result.loc[0, 'paired_clone_id'] == result.loc[1, 'paired_clone_id']
    
    # Third sequence should be in different clones
    assert result.loc[0, 'paired_clone_id'] != result.loc[2, 'paired_clone_id'] 