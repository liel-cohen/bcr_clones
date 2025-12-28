"""Clone distribution plotting functions."""

import pandas as pd
import matplotlib.pyplot as plt

from .utils import plot_clone_hist

def plot_clone_distributions(df,
                           heavy_clone_col=None,
                           light_clone_col=None,
                           paired_clone_col=None,
                           figsize=(11, 4),
                           title_prefix='',
                           title_fontsize=12,
                           label_fontsize=10,
                           tick_labels_fontsize=9,
                           log_scale_heavy=False,
                           log_scale_light=False,
                           log_scale_paired=False,
                           write_singletons_num=True,
                           heavy_color='#7b1d49',
                           light_color='#7b1d49',
                           paired_color='#38afbc'):
    """
    Creates sequence distribution plots for clone sizes. Can get single-chain or paired-chain clone columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing clone assignments
    heavy_clone_col : str, optional
        Column name for heavy chain clone IDs
    light_clone_col : str, optional
        Column name for light chain clone IDs
    paired_clone_col : str, optional
        Column name for paired chain clone IDs
    figsize : tuple
        Figure size (width, height). Default is (15, 5)
    title_fontsize : int
        Font size for titles. Default is 14
    label_fontsize : int
        Font size for axis labels. Default is 10
    tick_labels_fontsize : int
        Font size for tick labels. Default is 9
    log_scale_heavy : bool
        Whether to use log scale for heavy chain distribution. Default is False.
    log_scale_light : bool
        Whether to use log scale for light chain distribution. Default is False.
    log_scale_paired : bool
        Whether to use log scale for paired chain distribution. Default is False.
    write_singletons_num : bool
        Whether to write the number of singleton clones in the title. Default is True
    heavy_color : str
        Color for heavy chain histogram. Default is '#7b1d49'
    light_color : str
        Color for light chain histogram. Default is '#7b1d49'
    paired_color : str
        Color for paired chain histogram. Default is '#38afbc'
    """
    # Validate input
    clone_cols = [heavy_clone_col, light_clone_col, paired_clone_col]
    
    # Check that at least one chain is provided
    if all(col is None for col in clone_cols):
        raise ValueError("At least one chain (heavy, light, or paired) must be provided")
    
    plt.figure(figsize=figsize)
    
    # Plot heavy chain distribution
    if heavy_clone_col is not None:
        plt.subplot(1, 3, 1)
        heavy_counts = df[heavy_clone_col].value_counts()
        ax = plt.gca()
        plot_clone_hist(heavy_counts, ax, x_range_start=1, color=heavy_color, tick_labels_fontsize=tick_labels_fontsize)
        n_singletons = sum(heavy_counts == 1)
        title = title_prefix
        if title_prefix != '':
            title += ' - '
        title += 'Heavy Chain Clones'
        if write_singletons_num:
            title += f'\n({len(heavy_counts)-n_singletons:,} expanded out of {len(heavy_counts):,})'
        plt.title(title, fontsize=title_fontsize)
        plt.xlabel('Clone Size', fontsize=label_fontsize)
        plt.ylabel('Number of Clones', fontsize=label_fontsize)
        if log_scale_heavy:
            plt.yscale('log')
    
    # Plot light chain distribution
    if light_clone_col is not None:
        plt.subplot(1, 3, 2)
        light_counts = df[light_clone_col].value_counts()
        ax = plt.gca()
        plot_clone_hist(light_counts, ax, x_range_start=1, color=light_color, tick_labels_fontsize=tick_labels_fontsize)
        n_singletons = sum(light_counts == 1)
        title = title_prefix
        if title_prefix != '':
            title += ' - '
        title += 'Light Chain Clones'
        if write_singletons_num:
            title += f'\n({len(light_counts)-n_singletons:,} expanded out of {len(light_counts):,})'
        plt.title(title, fontsize=title_fontsize)
        plt.xlabel('Clone Size', fontsize=label_fontsize)
        plt.ylabel('Number of Clones', fontsize=label_fontsize)
        if log_scale_light:
            plt.yscale('log')
    
    # Plot paired chain distribution
    if paired_clone_col is not None:
        plt.subplot(1, 3, 3)
        paired_counts = df[paired_clone_col].value_counts()
        ax = plt.gca()
        plot_clone_hist(paired_counts, ax, x_range_start=1, color=paired_color, tick_labels_fontsize=tick_labels_fontsize)
        n_singletons = sum(paired_counts == 1)
        title = title_prefix
        if title_prefix != '':
            title += ' - '
        title += 'Paired Chain Clones'
        if write_singletons_num:
            title += f'\n({len(paired_counts)-n_singletons:,} expanded out of {len(paired_counts):,})'
        plt.title(title, fontsize=title_fontsize)
        plt.xlabel('Clone Size', fontsize=label_fontsize)
        plt.ylabel('Number of Clones', fontsize=label_fontsize)
        if log_scale_paired:
            plt.yscale('log')
    
    plt.tight_layout()


def plot_clone_distributions_by_vj(df,
                                 clone_col,
                                 heavy_v_gene_col=None,
                                 heavy_j_gene_col=None,
                                 light_v_gene_col=None,
                                 light_j_gene_col=None,
                                 top_x_combinations=5,
                                 figsize_per_row=(11, 2.7),
                                 title_fontsize=12,
                                 label_fontsize=10,
                                 tick_labels_fontsize=9,    
                                 log_scale=False,
                                 log_scale_x=False,
                                 max_figure_cols=4,
                                 write_singletons_num=True,
                                 show_singletons_on_plot=False,
                                 selection_criteria='frequency',
                                 color='#08a173'):
    """
    Creates plots showing clone size distributions for each V-J gene combination (heavy/light/paired), for top n V-J combinations (or all),
        either by combination frequency or by clone size (combinations with the largest clones).
            If both heavy and light chain columns are provided, uses paired combinations.
            If only heavy chain columns are provided, uses heavy chain combinations.
            If only light chain columns are provided, uses light chain combinations.
            By default doesn't show sequences that are singletons (belong to a cluster with only one sequence).    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing clone assignments and gene information
    clone_col : str
        Column name for clone IDs to analyze
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    top_x_combinations : int or str
        Number of top V-J combinations to show. Default is 5.
        If 'all', shows all combinations without filtering.
    figsize_per_row : tuple
        Figure size (width, height) of each figure row. Default is (15, 10)
    title_fontsize : int
        Font size for the title. Default is 12
    label_fontsize : int
        Font size for axis labels. Default is 9
    tick_labels_fontsize : int
        Font size for tick labels. Default is 9
    log_scale : bool
        Whether to use a log scale for the y-axis. Default is False
    log_scale_x : bool
        Whether to use a log scale for the x-axis. Default is False
    max_figure_cols : int
        Maximum number of columns in the figure. Default is 4
    write_singletons_num : bool
        Whether to include the number of non-singletons in the title. Default is True
    show_singletons_on_plot : bool
        Whether to include singletons (clones with only 1 sequence) in the plot. Default is False
    selection_criteria : str
        Criteria for selecting top V-J combinations. Can be either:
        - 'frequency': Select combinations with highest frequency (current behavior)
        - 'clone_size': Select combinations that appear in the largest clones
    color: Bar color (default is '#08a173')
    """
    # Validate input
    if heavy_v_gene_col is not None and heavy_j_gene_col is not None and light_v_gene_col is not None and light_j_gene_col is not None:
        # Use paired combinations
        vj_cols = [heavy_v_gene_col, heavy_j_gene_col, light_v_gene_col, light_j_gene_col]
        chain_type = "paired"
    elif heavy_v_gene_col is not None and heavy_j_gene_col is not None:
        # Use heavy chain combinations
        vj_cols = [heavy_v_gene_col, heavy_j_gene_col]
        chain_type = "heavy"
    elif light_v_gene_col is not None and light_j_gene_col is not None:
        # Use light chain combinations
        vj_cols = [light_v_gene_col, light_j_gene_col]
        chain_type = "light"
    else:
        raise ValueError("Must provide either heavy chain or light chain V-J gene columns")
    
    # Get top V-J combinations based on selection criteria
    if selection_criteria == 'frequency':
        # Sort by frequency
        vj_counts = df.groupby(vj_cols).size().sort_values(ascending=False)
        if top_x_combinations == 'all':
            top_combinations = vj_counts
        else:
            top_combinations = vj_counts.head(top_x_combinations)
    elif selection_criteria == 'clone_size':
        # Sort by maximum clone size
        # First get clone sizes for each sequence
        clone_sizes = df.groupby(clone_col).size()
        # Then get maximum clone size for each V-J combination
        vj_max_clone_sizes = df.groupby(vj_cols).apply(
            lambda x: clone_sizes[x[clone_col]].max()
        ).sort_values(ascending=False)
        if top_x_combinations == 'all':
            top_combinations = vj_max_clone_sizes
        else:
            top_combinations = vj_max_clone_sizes.head(top_x_combinations)
    else:
        raise ValueError("selection_criteria must be either 'frequency' or 'clone_size'")
    
    # Calculate number of rows and columns for subplots
    n_plots = len(top_combinations)
    n_cols = min(max_figure_cols, n_plots)
    n_rows = (n_plots + n_cols - 1) // n_cols
    
    # Create figure
    plt.figure(figsize=(figsize_per_row[0], figsize_per_row[1]*n_rows))
    
    # Add main title
    combinations_text = "All" if top_x_combinations == 'all' else f"Top {top_x_combinations}"
    main_title = f"Clonal Distribution of {combinations_text} {chain_type.capitalize()} Chain V-J Gene Combinations"
    if selection_criteria == 'clone_size':
        main_title += " (By Largest Clone Size)"
    if not show_singletons_on_plot:
        main_title += " (Excluding Singletons)"
    plt.suptitle(main_title, y=1.02, fontsize=title_fontsize*1.2)
    
    # Plot distribution for each top combination
    for idx, (vj_combo, count) in enumerate(top_combinations.items(), 1):
        ax = plt.subplot(n_rows, n_cols, idx)
        
        # Create mask for this V-J combination
        if len(vj_cols) == 2:  # Single chain
            mask = (df[vj_cols[0]] == vj_combo[0]) & (df[vj_cols[1]] == vj_combo[1])
        else:  # Paired chain
            mask = (df[vj_cols[0]] == vj_combo[0]) & (df[vj_cols[1]] == vj_combo[1]) & \
                   (df[vj_cols[2]] == vj_combo[2]) & (df[vj_cols[3]] == vj_combo[3])
        
        # Get clone counts for this combination
        clone_counts = df[mask][clone_col].value_counts()
        
        # Filter out singletons if show_singletons_on_plot is False
        if not show_singletons_on_plot:
            clone_counts = clone_counts[clone_counts > 1]
        
        #### Plot histogram
        if len(clone_counts) > 0:  # plot if there are non-singleton clones
            plot_clone_hist(clone_counts, ax, color=color, x_range_start=2, tick_labels_fontsize=tick_labels_fontsize)
        else: 
            clone_counts = df[mask][clone_col].value_counts() # get singleton counts again
            plot_clone_hist(clone_counts, ax, color='#aeaeae', x_range_start=1, tick_labels_fontsize=tick_labels_fontsize)

        # Calculate statistics
        n_singletons = sum(df[mask][clone_col].value_counts() == 1)
        n_clones = len(df[mask][clone_col].value_counts())
        total_seqs = df[mask][clone_col].value_counts().sum()
        
        # Create title with V-J combination and statistics
        if len(vj_cols) == 2:  # Single chain
            title = f"{vj_combo[0]} / {vj_combo[1]}\n"
        else:  # Paired chain
            title = f"H: {vj_combo[0]} / {vj_combo[1]}\nL: {vj_combo[2]} / {vj_combo[3]}\n"
        
        if write_singletons_num:
            title += f"({n_clones-n_singletons:,} expanded out of {n_clones:,})"
        plt.title(title, fontsize=title_fontsize)
        
        # Show x-axis labels
        ax.set_xlabel('Clone Size', fontsize=label_fontsize)
        
        # Only show y-axis labels on the leftmost column
        if (idx - 1) % n_cols != 0:
            ax.set_ylabel('')
        else:
            ax.set_ylabel('Number of Clones', fontsize=label_fontsize)
    

        if log_scale:
            plt.yscale('log')

        if log_scale_x:
            plt.xscale('log')
    
    plt.tight_layout()