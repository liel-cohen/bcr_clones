"""Tests for analysis functionality."""

import pytest
import pandas as pd
import numpy as np
from bcr_clones.analysis.check_clones import check_clones_genes_cdr3_hamming


def test_check_clones_genes_cdr3_hamming():
    """Test clone checking functionality."""
    # Create test data with various issues
    df = pd.DataFrame({
        'v_gene': ['V1', 'V1', 'V1', 'V1', 'V2', 'V1', 'V1'],
        'j_gene': ['J1', 'J1', 'J2', 'J3', 'J2', 'J1', 'J1'],
        'cdr3': ['ABCD', 'ABCE', 'ABCD', 'ABCD', 'WXYZ', 'ABCD', 'ABCF'],
        'clone_id': ['C1', 'C1', 'C2', 'C2', 'C3', 'C4', 'C4']
    })
    
    # Test with default threshold (0.90)
    problems = check_clones_genes_cdr3_hamming(
        df,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        clone_col='clone_id'
    )
    
    # Convert problems to a more easily testable format
    problem_dict = {}
    for p in problems:
        clone_id = p['clone_id']
        if clone_id not in problem_dict:
            problem_dict[clone_id] = []
        problem_dict[clone_id].append(p['issue'])
    
    # C1 should have low_cdr3_identity (ABCD vs ABCE = 0.75)
    assert 'C1' in problem_dict
    assert 'low_cdr3_identity' in problem_dict['C1']
    
    # C2 should have multiple_j_genes
    assert 'C2' in problem_dict
    assert 'multiple_j_genes' in problem_dict['C2']
    
    # C4 should have low_cdr3_identity (ABCD vs ABCF = 0.75)
    assert 'C4' in problem_dict
    assert 'low_cdr3_identity' in problem_dict['C4']
    
    # C3 should have no issues
    assert 'C3' not in problem_dict
    
    # Test with lower threshold (0.70)
    problems_lower_threshold = check_clones_genes_cdr3_hamming(
        df,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        clone_col='clone_id',
        identity_threshold=0.70
    )
    
    # With lower threshold, C1 and C4 should not have low_cdr3_identity issues
    problem_dict_lower = {}
    for p in problems_lower_threshold:
        clone_id = p['clone_id']
        if clone_id not in problem_dict_lower:
            problem_dict_lower[clone_id] = []
        problem_dict_lower[clone_id].append(p['issue'])
    
    assert 'C1' not in problem_dict_lower
    assert 'C4' not in problem_dict_lower
    assert 'C2' in problem_dict_lower  # Still has multiple_j_genes issue


def test_check_clones_genes_cdr3_hamming_edge_cases():
    """Test edge cases for clone checking."""
    # Test empty DataFrame
    df_empty = pd.DataFrame(columns=['v_gene', 'j_gene', 'cdr3', 'clone_id'])
    problems = check_clones_genes_cdr3_hamming(
        df_empty,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        clone_col='clone_id'
    )
    assert len(problems) == 0
    
    # Test single sequence per clone
    df_single = pd.DataFrame({
        'v_gene': ['V1', 'V2'],
        'j_gene': ['J1', 'J2'],
        'cdr3': ['ABCD', 'WXYZ'],
        'clone_id': ['C1', 'C2']
    })
    problems = check_clones_genes_cdr3_hamming(
        df_single,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        clone_col='clone_id'
    )
    assert len(problems) == 0
    
    # Test with Unknown clone
    df_unknown = pd.DataFrame({
        'v_gene': ['V1', 'V1', 'V1'],
        'j_gene': ['J1', 'J1', 'J1'],
        'cdr3': ['ABCD', 'ABCE', 'ABCF'],
        'clone_id': ['Unknown', 'C1', 'C1']
    })
    problems = check_clones_genes_cdr3_hamming(
        df_unknown,
        v_gene_col='v_gene',
        j_gene_col='j_gene',
        cdr3_col='cdr3',
        clone_col='clone_id'
    )
    # Should only check C1, not Unknown
    # C1 has ABCE and ABCF which are 75% identical, below the 90% threshold
    assert len(problems) == 1
    assert problems[0]['clone_id'] == 'C1' 