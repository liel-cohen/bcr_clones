import pandas as pd
import numpy as np
from typing import List, Dict
from ..core.hamming import hamming_identity_fraction


def check_clones_genes_cdr3_hamming(
    df: pd.DataFrame,
    v_gene_col: str,
    j_gene_col: str,
    cdr3_col: str,
    clone_col: str,
    identity_threshold: float = 0.90,
    print_top_n: int = 5
) -> List[dict]:
    """
    Check the validity of clone assignments by verifying CDR3 sequence similarity within clones.
    
    This function performs several checks on each clone:
    1. Verifies that all sequences in a clone have the same V gene
    2. Verifies that all sequences in a clone have the same J gene
    3. Verifies that all sequences in a clone have the same CDR3 length
    4. Checks if all CDR3 sequences within a clone have at least the specified identity threshold
    
    Args:
        df: DataFrame containing the BCR data
        v_gene_col: Name of the column containing V gene assignments
        j_gene_col: Name of the column containing J gene assignments
        cdr3_col: Name of the column containing CDR3 sequences
        clone_col: Name of the column containing clone IDs
        identity_threshold: Minimum CDR3 sequence identity threshold (default: 0.90)
        print_top_n: Number of problematic clones to show in summary (default: 5)
        
    Returns:
        List of dictionaries containing information about problematic clones
    """
    problematic_clones = []
    clone_groups = df.groupby(clone_col)
    
    # Track lowest identity per clone
    lowest_identities: Dict[str, float] = {}
    
    # Track clone sizes
    clone_sizes: Dict[str, int] = {}
    
    # Track issues by type
    issue_counts = {
        'multiple_v_genes': 0,
        'multiple_j_genes': 0,
        'multiple_cdr3_lengths': 0,
        'low_cdr3_identity': 0
    }
    
    # Track clones with issues
    clones_with_issues = set()
    
    for clone_id, group in clone_groups:
        if clone_id == 'Unknown':
            continue

        # Track clone size
        clone_sizes[clone_id] = len(group)

        v_genes = group[v_gene_col].unique()
        j_genes = group[j_gene_col].unique()
        cdr3_lengths = group[cdr3_col].str.len().unique()

        # Check if all v genes and j genes are identical within the clone
        if len(v_genes) > 1:
            problematic_clones.append({
                'clone_id': clone_id,
                'issue': 'multiple_v_genes',
                'values': v_genes.tolist()
            })
            issue_counts['multiple_v_genes'] += 1
            clones_with_issues.add(clone_id)
            
        if len(j_genes) > 1:
            problematic_clones.append({
                'clone_id': clone_id,
                'issue': 'multiple_j_genes',
                'values': j_genes.tolist()
            })
            issue_counts['multiple_j_genes'] += 1
            clones_with_issues.add(clone_id)
            
        if len(cdr3_lengths) > 1:
            problematic_clones.append({
                'clone_id': clone_id,
                'issue': 'multiple_cdr3_lengths',
                'values': cdr3_lengths.tolist()
            })
            issue_counts['multiple_cdr3_lengths'] += 1
            clones_with_issues.add(clone_id)

        # Check if all CDR3 sequences have at least the specified identity threshold
        cdr3_seqs = group[cdr3_col].tolist()
        n = len(cdr3_seqs)
        clone_min_identity = 1.0  # Initialize with perfect identity
        min_identity_pair = None  # Track the pair with lowest identity
        
        for i in range(n):
            for j in range(i + 1, n):
                ident = hamming_identity_fraction(cdr3_seqs[i], cdr3_seqs[j])
                if ident < clone_min_identity:
                    clone_min_identity = ident
                    min_identity_pair = (cdr3_seqs[i], cdr3_seqs[j])
        
        lowest_identities[clone_id] = clone_min_identity
        
        # Only add low identity issue if it's below threshold
        if clone_min_identity < identity_threshold and min_identity_pair is not None:
            problematic_clones.append({
                'clone_id': clone_id,
                'issue': 'low_cdr3_identity',
                'identity': clone_min_identity,
                'seq1': min_identity_pair[0],
                'seq2': min_identity_pair[1]
            })
            issue_counts['low_cdr3_identity'] += 1
            clones_with_issues.add(clone_id)
    
    # Print summary
    print("\nClone Check Summary:")
    print("-" * 50)
    
    # Print issue counts
    print("\nIssues found:")
    for issue, count in issue_counts.items():
        print(f"- {issue}: {count} clones")
    
    # Print top problematic clones by size
    print(f"\nTop {print_top_n} largest problematic clones:")
    problematic_by_size = [(clone_id, size) for clone_id, size in clone_sizes.items() 
                          if clone_id in clones_with_issues]
    for clone_id, size in sorted(problematic_by_size, key=lambda x: x[1], reverse=True)[:print_top_n]:
        issues = [p['issue'] for p in problematic_clones if p['clone_id'] == clone_id]
        print(f"- Clone {clone_id} (size: {size}): {', '.join(issues)}")
    
    # Print top lowest CDR3 clones by size
    print(f"\nTop {print_top_n} lowest CDR3 clones by size:")
    low_identity_clones = [(clone_id, size) for clone_id, size in clone_sizes.items() 
                          if clone_id in lowest_identities and lowest_identities[clone_id] < identity_threshold]
    for clone_id, size in sorted(low_identity_clones, key=lambda x: x[1], reverse=True)[:print_top_n]:
        identity = lowest_identities[clone_id]
        print(f"- Clone {clone_id} (size: {size}): {identity:.3f}")
    
    # Print top lowest CDR3 identities
    print(f"\nTop {print_top_n} lowest CDR3 identities:")
    sorted_identities = sorted(lowest_identities.items(), key=lambda x: x[1])
    for clone_id, identity in sorted_identities[:print_top_n]:
        if identity < identity_threshold:
            size = clone_sizes[clone_id]
            print(f"- Clone {clone_id} (size: {size}): {identity:.3f}")
    
    print("\nTotal clones checked:", len(clone_groups))
    print("Clones with issues:", len(clones_with_issues))
    print("-" * 50)
    
    return problematic_clones


def check_clone_consistency_for_column(
    df: pd.DataFrame,
    clone_col: str,
    column: str,
    print_n: 5,
    print_cols: List[str] = None
):
    """
    Checks if within each clone, all rows have the same value in the specified column.
    Prints a summary of consistency for the column.
    
    Args:
        df: DataFrame containing the data
        clone_col: Name of the column containing clone IDs (default: 'clone_id')
        column: Name of the column to check for consistency
        print_n: Number of inconsistent clones to show in summary, or 'all' (default: 5)
        print_cols: List of columns to print unique values for inconsistent clones (default: None)

    Returns:
        Dictionary that contains the inconsistent clones and the unique values in the column for the clone
    """
    clone_consistency = {}
    
    for clone_id, group in df.groupby(clone_col):
        if clone_id == 'Unknown':
            continue
            
        unique_values = group[column].unique()
        is_consistent = len(unique_values) == 1

        if is_consistent is False:
            clone_consistency[clone_id] = unique_values
    
    # Count and report inconsistent clones
    inconsistent_clones = list(clone_consistency.keys())
    
    if len(inconsistent_clones) == 0:
        print(f"\nAll clones are consistent in column {column}")
    else:
        print(f"\nFound {len(inconsistent_clones)} out of {df[clone_col].nunique()} inconsistent clones in column {column}")
        
        if print_n == 'all':
            print_n = len(inconsistent_clones)
        
        if print_n > 0:
            print(f"\n{min(print_n, len(inconsistent_clones))} out of {len(inconsistent_clones)} inconsistent clones and their value counts:")
        
            # Sort inconsistent clones by size
            clone_sizes = {clone_id: len(df[df[clone_col] == clone_id]) for clone_id in inconsistent_clones}
            sorted_clones = sorted(inconsistent_clones, key=lambda x: clone_sizes[x], reverse=True)
            
            for clone_id in sorted_clones[:print_n]:  # Show first n examples
                value_counts = df[df[clone_col] == clone_id][column].value_counts()
                print(f"\n------ Clone {clone_id} (size: {clone_sizes[clone_id]}):")
                for value, count in value_counts.items():
                    print(f"  - {value:<15}: {count}")
                if print_cols is not None:
                    print(f"\n  Unique column values:")
                    for col in print_cols:
                        counts = df[df[clone_col] == clone_id][col].value_counts()
                        print(f"  * {col}: {', '.join([f'{val} ({counts[val]})' for val in counts.index])}")
            
            if len(inconsistent_clones) > print_n:
                print(f"\n... and {len(inconsistent_clones) - print_n} more")
    
    return clone_consistency
