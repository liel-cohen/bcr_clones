"""Core clustering functionality for BCR clone assignment."""

import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from typing import Optional, Tuple, List
import warnings

from .hamming import get_condensed_hamming_distmat_pdist


def remap_cluster_ids_by_size(
    df,
    cluster_col,
    output_col=None,
    ignore_value="Unknown",
    prefix="Clone_",
    make_string_ids=True,
):
    """
    Remap cluster IDs in a DataFrame based on descending cluster size.
    
    Parameters:
        df (pd.DataFrame): The input DataFrame.
        cluster_col (str): Column name containing original cluster IDs.
        output_col (str): Column name to store remapped IDs. If None, overwrites cluster_col.
        ignore_value (Any): Value to exclude from remapping (e.g., 'Unknown' or np.nan).
        prefix (str): Prefix for new IDs (used only if make_string_ids=True).
        make_string_ids (bool): If True, creates string IDs with prefix. If False, uses numeric IDs.
    
    Returns:
        pd.DataFrame: A new DataFrame with remapped cluster IDs.
    """
    df = df.copy()

    # Create a backup column to store original cluster IDs
    backup_col = f'{cluster_col}_remap_backup'
    df[backup_col] = df[cluster_col].copy()

    if output_col is None:
        output_col = cluster_col

    # Create a mask for valid values once
    if pd.isna(ignore_value):
        valid_mask = ~df[cluster_col].isna()
    else:
        valid_mask = df[cluster_col] != ignore_value

    # Skip remapping if all values are ignore_value
    if not valid_mask.any():
        warnings.warn(f'All values in column "{cluster_col}" are {ignore_value}. No remapping performed.')
        return df

    # Get valid clusters and their sizes in one operation
    valid_clusters = df.loc[valid_mask, cluster_col]
    cluster_sizes = valid_clusters.value_counts()

    # Create mapping from old → new
    if make_string_ids:
        mapping = {
            old: f"{prefix}{i}" for i, old in enumerate(cluster_sizes.index, 1)
        }
    else:
        mapping = {
            old: i for i, old in enumerate(cluster_sizes.index, 1)
        }

    # Apply the mapping efficiently
    # Initialize output column with appropriate dtype to avoid FutureWarning
    if make_string_ids:
        df[output_col] = df[cluster_col].astype('object')
    else:
        df[output_col] = df[cluster_col].copy()
    
    df.loc[valid_mask, output_col] = df.loc[valid_mask, cluster_col].map(mapping)

    # Check 1: All remapped values in new col are in the remapped dict values, and vice versa
    expected_values = set(mapping.values())
    actual_values = df.loc[valid_mask, output_col]
    assert actual_values.isin(expected_values).all(), f"Error: Some cluster IDs were not remapped correctly. Found unexpected values: {actual_values[~actual_values.isin(expected_values)].unique()}"
    assert expected_values.issubset(set(actual_values)), f"Error: Some expected cluster IDs are missing. Missing values: {expected_values - set(actual_values)}"

    # Check 2: One-to-one mapping between old and new (excluding ignore_value)
    id_pairs = df.loc[df[backup_col] != ignore_value, [backup_col, output_col]].drop_duplicates()
    counts = id_pairs[backup_col].value_counts()
    assert counts.eq(1).all(), "Error: Some original IDs map to multiple new IDs. This should not happen!"
    counts = id_pairs[output_col].value_counts()
    assert counts.eq(1).all(), "Error: Some new IDs map to multiple original IDs. This should not happen!"

    # Cleanup: remove backup column
    df.drop(columns=backup_col, inplace=True)

    return df


def hierarchical_linkage_clonotypes(
    df: pd.DataFrame,
    v_gene_col: str = 'v_gene',
    j_gene_col: str = 'j_gene',
    cdr3_col: str = 'cdr3',
    identity_threshold: float = 0.90,
    linkage_method: str = 'single',
    new_clone_col_name: str = 'clone_id',
    clone_id_prefix: str = 'Clone_',
    verbose: bool = False,
    verbose_unknown: bool = True
) -> pd.DataFrame:
    """
    Performs single/complete/average linkage hierarchical clustering of BCR sequences using Hamming distance.
    First, groups rows by the same (V gene, J gene[optional], CDR3 length).
    Then, within each group clusters the rows by CDR3 sequence similarity at the specified identity threshold.
    Returns a new DataFrame with a column of clone IDs (named by new_clone_col_name).
    Rows with missing values (NaN or empty strings) in genes or CDR3 are assigned a clone ID of 'Unknown'.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain columns for V gene, J gene, and CDR3.
    v_gene_col : str
        Column name for V gene.
    j_gene_col : str, optional
        Column name for J gene. Optional, if not provided, only V gene will be used for grouping.
    cdr3_col : str
        Column name for CDR3 sequence.
    identity_threshold : float
        Fraction identity required to be in the same cluster
        (distance cutoff = 1 - identity_threshold). Default is 0.90.
    linkage_method : str
        Linkage method to use for hierarchical clustering ('single', 'complete', or 'average'). Default is 'single'.
    new_clone_col_name : str
        Name of the new column to store the clone ID. Default is 'clone_id'.
    clone_id_prefix : str
        Prefix for the clone IDs. Default is 'Clone_'.
    verbose : bool
        Whether to print verbose progress output. Default is False.
    verbose_unknown : bool
        Whether to print sequences that were assigned 'Unknown' clone ID (due to missing values). Default is True.
    Returns
    -------
    pd.DataFrame
        Copy of the original DataFrame with a new column named new_clone_col_name.

    """
    if cdr3_col is None:
        raise ValueError("CDR3 column must be provided")
    if v_gene_col is None:
        raise ValueError("v_gene_col column must be provided")
    
    distance_threshold = 1.0 - identity_threshold

    df = df.copy()  # so we don't mutate the original
    df[new_clone_col_name] = np.nan
    
    # get the columns that are not None
    all_cols = [col for col in [v_gene_col, j_gene_col, cdr3_col] if col is not None]
    gene_cols = [col for col in [v_gene_col, j_gene_col] if col is not None]

    # Check for missing values (NaN or empty strings) and assign 'Unknown' clone ID
    missing_mask = (
        df[all_cols].isna().any(axis=1) |  # Check for NaN
        df[all_cols].eq('').any(axis=1)    # Check for empty strings
    )
    if missing_mask.any():
        if verbose_unknown:
            n_missing = missing_mask.sum()
            print(f"Found {n_missing} rows with missing values (NaN or empty strings) in columns {all_cols}.\nAssigning them clone ID 'Unknown'.")
        df.loc[missing_mask, new_clone_col_name] = 'Unknown'

    # Filter out 'Unknown' sequences before processing (keep only empty)
    df_to_process = df[df[new_clone_col_name].isna()].copy()
    if len(df_to_process) == 0:
        return df

    # Sort the DataFrame for reproducible assignment of clone IDs
    df_to_process.sort_values(by=all_cols, inplace=True)

    # We'll keep incrementing clone_id across subgroups
    global_clone_id = 0

    # Group by (V gene, J gene [optionally], length of CDR3)
    df_to_process[cdr3_col + '_length'] = df_to_process[cdr3_col].str.len()
    group_cols = gene_cols + [cdr3_col + '_length']
    grouped = df_to_process.groupby(group_cols, as_index=False, group_keys=True)

    # Create a dictionary to track progress by genes combination
    gene_progress = {}
    current_genes = None
    current_genes_count = 0

    # Iterate over each group
    for _, group_indices in grouped.groups.items():
        # Extract this subgroup
        df_subset = df_to_process.loc[group_indices].copy()

        # Get gene combination for progress tracking
        v_gene = df_subset[v_gene_col].iloc[0]

        if j_gene_col is None:
            genes_key = v_gene
        else:
            j_gene = df_subset[j_gene_col].iloc[0]
            genes_key = (v_gene, j_gene)

        # Update progress tracking
        if verbose:
            if genes_key != current_genes:
                # Print progress for previous gene combination if it exists (since it is now finished)
                if current_genes is not None:
                    sequences_processed = sum(gene_progress.values())
                    print(f'Finished processing Gene combination: {current_genes} | {current_genes_count} sequences | Total processed so far: {sequences_processed}')
                
                # Start tracking new V-J combination
                current_genes = genes_key
                current_genes_count = 0
                if genes_key not in gene_progress:
                    gene_progress[genes_key] = 0
            
            current_genes_count += len(group_indices)
            gene_progress[genes_key] += len(group_indices)

        # If there's only one sequence in this subgroup, just assign a new clone ID
        if len(df_subset) == 1:
            global_clone_id += 1
            df.loc[df_subset.index, new_clone_col_name] = global_clone_id
            
        else:
            condensed_dist = get_condensed_hamming_distmat_pdist(df_subset[cdr3_col])

            # Perform linkage hierarchical clustering
            Z = linkage(condensed_dist, method=linkage_method)

            # cut the dendrogram at the specified identity threshold, group the sequences into clusters
            cluster_labels = fcluster(Z, t=distance_threshold, criterion='distance')

            # Map these local cluster labels to global clone IDs
            cluster_offset = global_clone_id
            new_clone_ids = cluster_labels + cluster_offset
            df.loc[df_subset.index, new_clone_col_name] = new_clone_ids

            # Update global_clone_id by the number of clusters assigned in this group
            global_clone_id += cluster_labels.max()

    # Print progress for the last gene combination
    if verbose and current_genes is not None:
        sequences_processed = sum(gene_progress.values())
        print(f'Finished processing gene/s: {current_genes} | {current_genes_count} sequences | Total processed so far: {sequences_processed}')

    # Convert numeric clone IDs to int, but keep 'Unknown' as string
    df[new_clone_col_name] = df[new_clone_col_name].apply(lambda x: int(x) if pd.notna(x) and x != 'Unknown' else x)

    # Final verification: check for unexpected NaNs in the clone ID column
    unassigned_mask = df[new_clone_col_name].isna()
    if unassigned_mask.any():
        n_unassigned = unassigned_mask.sum()
        problem_rows = df.loc[unassigned_mask, [v_gene_col, j_gene_col, cdr3_col]]
        raise RuntimeError(
            f"{n_unassigned} rows were not assigned a clone ID unexpectedly. "
            f"Example unassigned rows:\n{problem_rows.head(10)}"
        )

    df = remap_cluster_ids_by_size(
                        df,
                        cluster_col=new_clone_col_name,
                        output_col=new_clone_col_name,
                        ignore_value="Unknown",
                        prefix=clone_id_prefix,
                        make_string_ids=True,
                    )

    return df


def assign_clones(
    df: pd.DataFrame,
    heavy_v_gene_col: Optional[str] = None,
    heavy_j_gene_col: Optional[str] = None,
    heavy_cdr3_col: Optional[str] = None,
    light_v_gene_col: Optional[str] = None,
    light_j_gene_col: Optional[str] = None,
    light_cdr3_col: Optional[str] = None,
    identity_threshold: float = 0.90,
    linkage_method: str = 'single',
    heavy_clone_output_col_name: str = 'heavy_clone_id',
    light_clone_output_col_name: str = 'light_clone_id',
    paired_clone_output_col_name: str = 'paired_clone_id',
    clone_id_cols_suffix: Optional[str] = None,
    clone_id_prefix: str = 'Clone_',
    verbose: bool = False
) -> pd.DataFrame:
    """
    Assigns clone IDs to BCR sequences, handling both single-chain and paired-chain cases.
    When paired chains are provided, the identity threshold is applied to the CDR3 sequences of the heavy and light chains separately.
    The clone IDs are assigned to the heavy chain and light chain separately, and then combined into a single column for paired chains.
    J-gene is optional, and if not provided, only V-gene and CDR3 length will be used for grouping.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing BCR sequence data
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    heavy_cdr3_col : str, optional
        Column name for heavy chain CDR3 sequence
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    light_cdr3_col : str, optional
        Column name for light chain CDR3 sequence
    identity_threshold : float
        Fraction identity required to be in the same cluster
        (distance cutoff = 1 - identity_threshold). Default is 0.90.
    linkage_method : str
        Linkage method to use for hierarchical clustering ('single', 'complete', or 'average').
        Default is 'single'.
    heavy_clone_output_col_name : str
        Name of the column to store heavy chain clone IDs. Default is 'heavy_clone_id'.
    light_clone_output_col_name : str
        Name of the column to store light chain clone IDs. Default is 'light_clone_id'.
    paired_clone_output_col_name : str
        Name of the column to store paired chain clone IDs. Default is 'paired_clone_id'.
    clone_id_cols_suffix : str, optional
        Suffix to append to all clone ID column names. If provided, the column names will be:
        '{heavy_clone_output_col_name}_{suffix}', '{light_clone_output_col_name}_{suffix}', 
        and '{paired_clone_output_col_name}_{suffix}'. Default None.
    clone_id_prefix : str
        Prefix for the clone IDs. Default is 'Clone_'.
    verbose : bool
        Whether to print verbose progress output. Default is False.

    Returns
    -------
    pd.DataFrame
        DataFrame with added clone ID columns:
        - If only heavy chain provided: heavy_clone_output_col_name
        - If only light chain provided: light_clone_output_col_name
        - If both chains provided: heavy_clone_output_col_name, light_clone_output_col_name, and paired_clone_output_col_name
    
    ### Example usage with different chains:

    # single heavy chain, using defaults:
    df = assign_clones(df, 
                    heavy_v_gene_col='v_gene_heavy',
                    heavy_j_gene_col='j_gene_heavy',
                    heavy_cdr3_col='cdr3_heavy')

    # both chains, using suffix for all clone ID columns:
    df = assign_clones(df,
                    heavy_v_gene_col='v_gene_heavy',
                    heavy_j_gene_col='j_gene_heavy',
                    heavy_cdr3_col='cdr3_heavy',
                    light_v_gene_col='v_gene_light',
                    light_j_gene_col='j_gene_light',
                    light_cdr3_col='cdr3_light',
                    identity_threshold=0.90,
                    linkage_method='single',
                    clone_id_cols_suffix='_single90')

    """
    df = df.copy()
    
    ### Validate input
    heavy_cols = [heavy_v_gene_col, heavy_j_gene_col, heavy_cdr3_col]
    light_cols = [light_v_gene_col, light_j_gene_col, light_cdr3_col]
    
    # Check that at least one chain is provided
    if all(col is None for col in heavy_cols + light_cols):
        raise ValueError("At least one chain (heavy or light) must be provided")
    
    # Set column names based on suffix if provided
    if clone_id_cols_suffix is not None and clone_id_cols_suffix != '':
        heavy_clone_output_col_name = f'{heavy_clone_output_col_name}_{clone_id_cols_suffix}'
        light_clone_output_col_name = f'{light_clone_output_col_name}_{clone_id_cols_suffix}'
        paired_clone_output_col_name = f'{paired_clone_output_col_name}_{clone_id_cols_suffix}'
    
    ### Assign clones for heavy chain if provided
    if heavy_v_gene_col is not None:           
        df = hierarchical_linkage_clonotypes(
            df,
            v_gene_col=heavy_v_gene_col,
            j_gene_col=heavy_j_gene_col,
            cdr3_col=heavy_cdr3_col,
            identity_threshold=identity_threshold,
            linkage_method=linkage_method,
            new_clone_col_name=heavy_clone_output_col_name,
            clone_id_prefix=clone_id_prefix,
            verbose=verbose
        )

    ### Assign clones for light chain if provided
    if light_v_gene_col is not None:    
        df = hierarchical_linkage_clonotypes(
            df,
            v_gene_col=light_v_gene_col,
            j_gene_col=light_j_gene_col,
            cdr3_col=light_cdr3_col,
            identity_threshold=identity_threshold,
            linkage_method=linkage_method,
            new_clone_col_name=light_clone_output_col_name,
            clone_id_prefix=clone_id_prefix,
            verbose=verbose
        )

    ### If both chains are provided, create paired clone IDs
    if heavy_v_gene_col is not None and light_v_gene_col is not None:
        # First, create a mask for rows where either chain is 'Unknown'
        unknown_mask = (
            (df[heavy_clone_output_col_name] == 'Unknown') | 
            (df[light_clone_output_col_name] == 'Unknown')
        )
        
        # Initialize paired clone IDs as 'Unknown' for rows with unknown chains
        df[paired_clone_output_col_name] = 'Unknown'
        
        # For rows where both chains are valid, create paired clone IDs
        valid_rows = ~unknown_mask
        if valid_rows.any():
            # Create ugly paired clone IDs only for valid rows
            df.loc[valid_rows, paired_clone_output_col_name] = (
                df.loc[valid_rows, heavy_clone_output_col_name].astype(str) + '_' + 
                df.loc[valid_rows, light_clone_output_col_name].astype(str)
            )

            # Get nice paired clone IDs with ascending numbers by clone size
            df = remap_cluster_ids_by_size(
                    df,
                    cluster_col=paired_clone_output_col_name,
                    output_col=paired_clone_output_col_name,
                    ignore_value="Unknown",
                    prefix=clone_id_prefix,
                    make_string_ids=True,
                )
    ### Print clone statistics
    # Helper function
    def print_num_unique_clones(df, clone_col, clone_col_name):
        num_unknown = (df[clone_col]=='Unknown').sum()
        print(f'Number of {clone_col_name} clones:', df[clone_col].nunique() - (1 if num_unknown>0 else 0))
        if num_unknown > 0:
            print(f'       unknown {clone_col_name} clones:', num_unknown)

    print('\nNumber of df rows:', df.shape[0])
    if heavy_clone_output_col_name in df.columns:
        print_num_unique_clones(df, heavy_clone_output_col_name, 'heavy chain')
    if light_clone_output_col_name in df.columns:
        print_num_unique_clones(df, light_clone_output_col_name, 'light chain')
    if paired_clone_output_col_name in df.columns:
        print_num_unique_clones(df, paired_clone_output_col_name, 'paired chain')
        
    return df 

def assign_clones_by_donor(
    df: pd.DataFrame,
    donor_col: str,
    # assign_clones() parameters
    heavy_v_gene_col: Optional[str] = None,
    heavy_j_gene_col: Optional[str] = None,
    heavy_cdr3_col: Optional[str] = None,
    light_v_gene_col: Optional[str] = None,
    light_j_gene_col: Optional[str] = None,
    light_cdr3_col: Optional[str] = None,
    identity_threshold: float = 0.90,
    linkage_method: str = 'single',
    heavy_clone_output_col_name: str = 'heavy_clone_id',
    light_clone_output_col_name: str = 'light_clone_id',
    paired_clone_output_col_name: str = 'paired_clone_id',
    clone_id_cols_suffix: Optional[str] = None,
    clone_id_prefix: str = 'Clone_',
    verbose: bool = False
) -> pd.DataFrame:
    """
    Assigns clone IDs to BCR sequences separately for each donor, then combines results.
    Handles both single-chain and paired-chain cases.
    When paired chains are provided, the identity threshold is applied to the CDR3 sequences of the heavy and light chains separately.
    The clone IDs are assigned to the heavy chain and light chain separately, and then combined into a single column for paired chains.
    J-gene is optional, and if not provided, only V-gene and CDR3 length will be used for grouping.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing BCR sequence data
    donor_col : str
        Column name containing donor identifiers
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    heavy_cdr3_col : str, optional
        Column name for heavy chain CDR3 sequence
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    light_cdr3_col : str, optional
        Column name for light chain CDR3 sequence
    identity_threshold : float
        Fraction identity required to be in the same cluster
        (distance cutoff = 1 - identity_threshold). Default is 0.90.
    linkage_method : str
        Linkage method to use for hierarchical clustering ('single', 'complete', or 'average').
        Default is 'single'.
    heavy_clone_output_col_name : str
        Name of the column to store heavy chain clone IDs. Default is 'heavy_clone_id'.
    light_clone_output_col_name : str
        Name of the column to store light chain clone IDs. Default is 'light_clone_id'.
    paired_clone_output_col_name : str
        Name of the column to store paired chain clone IDs. Default is 'paired_clone_id'.
    clone_id_cols_suffix : str, optional
        Suffix to append to all clone ID column names. If provided, the column names will be:
        '{heavy_clone_output_col_name}_{suffix}', '{light_clone_output_col_name}_{suffix}', 
        and '{paired_clone_output_col_name}_{suffix}'. Default None.
    clone_id_prefix : str
        Prefix for the clone IDs. Default is 'Clone_'.
    verbose : bool
        Whether to print verbose progress output. Default is False.

    Returns
    -------
    pd.DataFrame
        Original DataFrame with added clone ID columns, maintaining original row order.
        Clone IDs are prefixed with donor identifiers to ensure uniqueness across donors.
    """
    assert df[donor_col].isna().sum() == 0, f"Error: Donor column contains NaN values. Please ensure all rows have a valid donor identifier."
    
    # Create a copy to avoid modifying the original
    df = df.copy()
    
    # Store original index to maintain row order
    original_index = df.index
    
    # Set column names based on suffix if provided
    if clone_id_cols_suffix is not None:
        heavy_clone_output_col_name = f'{heavy_clone_output_col_name}_{clone_id_cols_suffix}'
        light_clone_output_col_name = f'{light_clone_output_col_name}_{clone_id_cols_suffix}'
        paired_clone_output_col_name = f'{paired_clone_output_col_name}_{clone_id_cols_suffix}'

    # Initialize output columns with 'Unknown'
    if heavy_v_gene_col is not None:
        df[heavy_clone_output_col_name] = 'Unknown'
    if light_v_gene_col is not None:
        df[light_clone_output_col_name] = 'Unknown'
    if heavy_v_gene_col is not None and light_v_gene_col is not None:
        df[paired_clone_output_col_name] = 'Unknown'
    
    # Process each donor separately
    for donor in df[donor_col].unique():
        print(f"\n----- Assigning clones for donor: {donor} -----")
        
        # Get donor-specific data
        donor_mask = df[donor_col] == donor
        donor_df = df[donor_mask].copy()
        
        # Create donor-specific prefix
        donor_prefix = f"{clone_id_prefix}{donor}_"
        
        # Process this donor's data
        donor_df = assign_clones(
            df=donor_df,
            heavy_v_gene_col=heavy_v_gene_col,
            heavy_j_gene_col=heavy_j_gene_col,
            heavy_cdr3_col=heavy_cdr3_col,
            light_v_gene_col=light_v_gene_col,
            light_j_gene_col=light_j_gene_col,
            light_cdr3_col=light_cdr3_col,
            identity_threshold=identity_threshold,
            linkage_method=linkage_method,
            heavy_clone_output_col_name=heavy_clone_output_col_name,
            light_clone_output_col_name=light_clone_output_col_name,
            paired_clone_output_col_name=paired_clone_output_col_name,
            clone_id_cols_suffix=clone_id_cols_suffix,
            clone_id_prefix=donor_prefix,
            verbose=verbose
        )
        
        # Update the clone columns in the original DataFrame
        if heavy_v_gene_col is not None:
            df.loc[donor_mask, heavy_clone_output_col_name] = donor_df[heavy_clone_output_col_name]
        if light_v_gene_col is not None:
            df.loc[donor_mask, light_clone_output_col_name] = donor_df[light_clone_output_col_name]
        if heavy_v_gene_col is not None and light_v_gene_col is not None:
            df.loc[donor_mask, paired_clone_output_col_name] = donor_df[paired_clone_output_col_name]
    
    # Restore original index order
    df = df.loc[original_index]

    print(f"\n----- Done assigning clones for all donors -----")
    
    return df 