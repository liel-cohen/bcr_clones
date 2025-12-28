"""V-J gene analysis visualization functionality."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, Dict, Any

from .utils import plot_clone_hist

def analyze_vj_combinations(df,
                          heavy_v_gene_col=None,
                          heavy_j_gene_col=None,
                          light_v_gene_col=None,
                          light_j_gene_col=None,
                          print_results=True,
                          print_top_x_genes=15,
                          plot_distribution=True,
                          figsize=(11, 3.5),
                          log_scale_heavy=False,
                          log_scale_light=False,
                          log_scale_paired=False,
                          title_fontsize=12,
                          label_fontsize=10,
                          tick_labels_fontsize=9):
    """
    Analyzes V-J gene combinations in the data, handling both single-chain and paired-chain cases.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing BCR sequence data
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    print_results : bool
        Whether to print the results. Default is True.
    print_top_x_genes : int or str
        Number of top combinations to print (if print_results is True). Default is 15.
        If 'all', prints all combinations without filtering.
    plot_distribution : bool
        Whether to plot the distribution of gene combinations. Default is True
    figsize : tuple
        Figure size (width, height). Default is (11, 3.5).
    log_scale_heavy : bool
        Whether to use log scale for heavy chain distribution. Default is False.
    log_scale_light : bool
        Whether to use log scale for light chain distribution. Default is False.
    log_scale_paired : bool
        Whether to use log scale for paired chain distribution. Default is False.
    title_fontsize : int
        Font size for plot titles. Default is 12.
    label_fontsize : int
        Font size for axis labels. Default is 10.
    tick_labels_fontsize : int
        Font size for tick labels. Default is 9.

    Returns
    -------
    dict
        Dictionary containing the analysis results:
        - 'heavy_vj_counts': pd.DataFrame of heavy chain V-J combinations
        - 'light_vj_counts': pd.DataFrame of light chain V-J combinations
        - 'paired_vj_counts': pd.DataFrame of paired chain V-J combinations
        - 'stats': Dictionary with summary statistics
    """
    # Validate input
    heavy_cols = [heavy_v_gene_col, heavy_j_gene_col]
    light_cols = [light_v_gene_col, light_j_gene_col]
    
    # Check that at least one chain is provided
    if all(col is None for col in heavy_cols + light_cols):
        raise ValueError("At least one chain (heavy or light) must be provided")
    
    # Check that if any heavy chain columns are provided, all are provided
    if any(col is not None for col in heavy_cols) and not all(col is not None for col in heavy_cols):
        raise ValueError("All heavy chain columns (V gene, J gene) must be provided if any are specified")

    # Check that if any light chain columns are provided, all are provided  
    if any(col is not None for col in light_cols) and not all(col is not None for col in light_cols):
        raise ValueError("All light chain columns (V gene, J gene) must be provided if any are specified")
    
    results = {}
    
    # Create empty Series with explicit dtype for default values
    empty_series = pd.Series(dtype='int64')
    
    # Analyze heavy chain V-J combinations if provided
    if heavy_v_gene_col is not None:
        heavy_vj_counts = df.groupby([heavy_v_gene_col, heavy_j_gene_col]).size().sort_values(ascending=False).reset_index(name='count')
        results['heavy_vj_counts'] = heavy_vj_counts
        
        if print_results:
            print("\n--------- Heavy chain ---------")
            print(f"Total number of heavy chain V-J combinations: {len(heavy_vj_counts)}")
            print(f"Number of heavy chain V-J combinations with more than 1 sequence: {sum(heavy_vj_counts['count'] > 1)}")
            if print_top_x_genes != 'all':
                print(f"\nTop {print_top_x_genes} heavy chain V-J combinations:")
                print(heavy_vj_counts.head(print_top_x_genes))
            else:
                print("\nAll heavy chain V-J combinations:")
                print(heavy_vj_counts)
    
    # Analyze light chain V-J combinations if provided
    if light_v_gene_col is not None:
        light_vj_counts = df.groupby([light_v_gene_col, light_j_gene_col]).size().sort_values(ascending=False).reset_index(name='count')
        results['light_vj_counts'] = light_vj_counts
        
        if print_results:
            print("\n--------- Light chain V-J pairs ---------")
            print(f"Total number of light chain V-J combinations: {len(light_vj_counts)}")
            print(f"Number of light chain V-J combinations with more than 1 sequence: {sum(light_vj_counts['count'] > 1)}")
            if print_top_x_genes != 'all':
                print(f"\nTop {print_top_x_genes} light chain V-J combinations:")
                print(light_vj_counts.head(print_top_x_genes))
            else:
                print("\nAll light chain V-J combinations:")
                print(light_vj_counts)
    
    # Analyze paired chain V-J combinations if both chains are provided
    if heavy_v_gene_col is not None and light_v_gene_col is not None:
        paired_vj_counts = df.groupby([heavy_v_gene_col, heavy_j_gene_col,
                                     light_v_gene_col, light_j_gene_col]).size().sort_values(ascending=False).reset_index(name='count')
        results['paired_vj_counts'] = paired_vj_counts
        
        if print_results:
            print("\n--------- Paired chains ---------")
            print(f"Total number of heavy-light chain V-J combinations: {len(paired_vj_counts)}")
            print(f"Number of heavy-light chain V-J combinations with more than 1 sequence: {sum(paired_vj_counts['count'] > 1)}")
            if print_top_x_genes != 'all':
                print(f"\nTop {print_top_x_genes} heavy-light chain V-J combinations:")
                print(paired_vj_counts.head(print_top_x_genes))
            else:
                print("\nAll heavy-light chain V-J combinations:")
                print(paired_vj_counts)
    
    # Collect summary statistics using empty_series as default
    stats = {
        'total_sequences': len(df),
        'heavy_vj_combinations': len(results.get('heavy_vj_counts', empty_series)) if heavy_v_gene_col is not None else None,
        'light_vj_combinations': len(results.get('light_vj_counts', empty_series)) if light_v_gene_col is not None else None,
        'paired_vj_combinations': len(results.get('paired_vj_counts', empty_series)) if (heavy_v_gene_col is not None and light_v_gene_col is not None) else None,
    }
    results['stats'] = stats
    
    # Plot distributions if requested
    if plot_distribution:
        plt.figure(figsize=figsize)
        
        # Plot heavy chain distribution
        if heavy_v_gene_col is not None:
            plt.subplot(1, 3, 1)
            heavy_counts = heavy_vj_counts['count']
            ax = plt.gca()
            plot_clone_hist(heavy_counts, ax, x_range_start=1, color='#7d577d')
            n_singletons = sum(heavy_counts == 1)
            plt.title(f'Heavy Chain V-J Combinations\n({n_singletons} singleton combinations)', fontsize=title_fontsize)
            plt.xlabel('Combination Size', fontsize=label_fontsize)
            plt.ylabel(f'Number of Combinations (Total: {len(heavy_counts)})', fontsize=label_fontsize)
            plt.tick_params(axis='both', which='major', labelsize=tick_labels_fontsize)
            if log_scale_heavy:
                plt.yscale('log')
        
        # Plot light chain distribution
        if light_v_gene_col is not None:
            plt.subplot(1, 3, 2)
            light_counts = light_vj_counts['count']
            ax = plt.gca()
            plot_clone_hist(light_counts, ax, x_range_start=1, color='#7d577d')
            n_singletons = sum(light_counts == 1)
            plt.title(f'Light Chain V-J Combinations\n({n_singletons} singleton combinations)', fontsize=title_fontsize)
            plt.xlabel('Combination Size', fontsize=label_fontsize)
            plt.ylabel(f'Number of Combinations (Total: {len(light_counts)})', fontsize=label_fontsize)
            plt.tick_params(axis='both', which='major', labelsize=tick_labels_fontsize)
            if log_scale_light:
                plt.yscale('log')
        
        # Plot paired chain distribution
        if heavy_v_gene_col is not None and light_v_gene_col is not None:
            plt.subplot(1, 3, 3)
            paired_counts = paired_vj_counts['count']
            ax = plt.gca()
            plot_clone_hist(paired_counts, ax, x_range_start=1, color='#356e89')
            n_singletons = sum(paired_counts == 1)
            plt.title(f'Paired Chain V-J Combinations\n({n_singletons} singleton combinations)', fontsize=title_fontsize)
            plt.xlabel('Combination Size', fontsize=label_fontsize)
            plt.ylabel(f'Number of Combinations (Total: {len(paired_counts)})', fontsize=label_fontsize)
            plt.tick_params(axis='both', which='major', labelsize=tick_labels_fontsize)
            if log_scale_paired:
                plt.yscale('log')
        
        plt.tight_layout()
        plt.show()
    
    return results 