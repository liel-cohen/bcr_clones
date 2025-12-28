"""Clustering and labels comparison visualization functions."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import colorsys
import random
from matplotlib import colors

from .utils import categ_stacked_barplot


def plot_confusion_matrix_top_combinations(df,
                                         cluster1_col,
                                         cluster2_col,
                                         heavy_v_gene_col=None,
                                         heavy_j_gene_col=None,
                                         light_v_gene_col=None,
                                         light_j_gene_col=None,
                                         top_x_genes=15,
                                         annotate_values=True,
                                         annotate_threshold=0,
                                         figsize=(12, 8),
                                         cmap='viridis',
                                         title_fontsize=14,
                                         label_fontsize=10,
                                         annot_fontsize=8,
                                         title=None,
                                         show_title=True,
                                         cluster1_name="Clustering 1",
                                         cluster2_name="Clustering 2",
                                         grid_linewidth=0.5, grid_linecolor='black'):
    """
    Creates a clustermap of the confusion matrix between two clusterings,
    showing only the rows that have the top N V-J gene combinations.
    If both heavy and light chain columns are provided, uses paired combinations.
    If only heavy chain columns are provided, uses heavy chain combinations.
    If only light chain columns are provided, uses light chain combinations.
    Does not show sequences that are singletons (belong to a cluster with only one sequence) in both clusterings.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the cluster assignments and gene information
    cluster1_col : str
        Column name for the first clustering
    cluster2_col : str
        Column name for the second clustering
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    top_x_genes : int or str
        Number of top combinations to show. Default is 15.
        If 'all', shows all combinations without filtering.
    annotate_values : bool
        Whether to annotate the values on the clustermap. Default is True.
    annotate_threshold : int
        Only annotate values larger than this threshold. Default is 0.
    figsize : tuple
        Figure size (width, height). Default is (12, 8).
    cmap : str
        Colormap to use. Default is 'viridis'.
    title_fontsize : int
        Font size for the title. Default is 14.
    label_fontsize : int
        Font size for axis labels. Default is 10.
    annot_fontsize : int
        Font size for value annotations. Default is 8.
    title : str, optional
        Custom title for the plot. If None, a default title will be used.
    show_title : bool
        Whether to show the title. Default is True.
    cluster1_name : str
        Display name for the first clustering. Default is "Clustering 1"
    cluster2_name : str
        Display name for the second clustering. Default is "Clustering 2"
    grid_linewidth : float
        Line width for the grid. Default is 0.5.
    grid_linecolor : str
        Color for the grid. Default is 'black'.

    Returns
    -------
    seaborn.matrix.ClusterGrid
        The clustermap object
    """
    df = df.copy()

    # Drop rows with missing values in cluster columns, print warning if rows were dropped
    original_len = len(df)
    df = df.dropna(subset=[cluster1_col, cluster2_col])
    df = df[~df[cluster1_col].isin(['Unknown']) & ~df[cluster2_col].isin(['Unknown'])]
    dropped_rows = original_len - len(df)
    if dropped_rows > 0:
        print(f"Warning: Dropped {dropped_rows} rows with missing or 'Unknown' values in cluster columns")
    
    # Create DataFrame with both clusterings
    cluster_df = pd.DataFrame({
        'cluster1': df[cluster1_col],
        'cluster2': df[cluster2_col]
    })
    
    # create mask for filtering by genes
    if top_x_genes == 'all':
        # If 'all', include all sequences
        mask = pd.Series(True, index=df.index)
    else:
        # Get top V-J gene combinations
        gene_combinations = analyze_vj_combinations(df,
                                              heavy_v_gene_col=heavy_v_gene_col,
                                              heavy_j_gene_col=heavy_j_gene_col,
                                              light_v_gene_col=light_v_gene_col,
                                              light_j_gene_col=light_j_gene_col,
                                              print_top_x_genes=top_x_genes,
                                              print_results=False,
                                              plot_distribution=False)
    
        mask = pd.Series(False, index=df.index)
        
        if heavy_v_gene_col is not None and heavy_j_gene_col is not None and light_v_gene_col is not None and light_j_gene_col is not None:
            # Use paired combinations if both chains are provided
            top_paired = gene_combinations['paired_vj_counts'].head(top_x_genes)
            for _, row in top_paired.iterrows():
                mask |= ((df[heavy_v_gene_col] == row[heavy_v_gene_col]) & 
                        (df[heavy_j_gene_col] == row[heavy_j_gene_col]) &
                        (df[light_v_gene_col] == row[light_v_gene_col]) & 
                        (df[light_j_gene_col] == row[light_j_gene_col]))
        elif heavy_v_gene_col is not None and heavy_j_gene_col is not None:
            # Use heavy chain combinations if only heavy chain is provided
            top_heavy = gene_combinations['heavy_vj_counts'].head(top_x_genes)
            for _, row in top_heavy.iterrows():
                mask |= ((df[heavy_v_gene_col] == row[heavy_v_gene_col]) & 
                        (df[heavy_j_gene_col] == row[heavy_j_gene_col]))
        elif light_v_gene_col is not None and light_j_gene_col is not None:
            # Use light chain combinations if only light chain is provided
            top_light = gene_combinations['light_vj_counts'].head(top_x_genes)
            for _, row in top_light.iterrows():
                mask |= ((df[light_v_gene_col] == row[light_v_gene_col]) & 
                        (df[light_j_gene_col] == row[light_j_gene_col]))
    
    filtered_df_with_singletons = cluster_df[mask]
    
    # Count sequences per cluster for both clusterings
    cluster1_counts = cluster_df['cluster1'].value_counts()
    cluster2_counts = cluster_df['cluster2'].value_counts()
    
    # Identify singleton clusters
    cluster1_singletons = cluster1_counts[cluster1_counts == 1].index
    cluster2_singletons = cluster2_counts[cluster2_counts == 1].index
    
    # Remove rows where both clusters are singletons
    filtered_df = filtered_df_with_singletons[~((filtered_df_with_singletons['cluster1'].isin(cluster1_singletons)) & 
                                                (filtered_df_with_singletons['cluster2'].isin(cluster2_singletons)))]
    
    
    # Count sequences that were singletons in both clusterings and were thus removed
    n_singleton_singleton = len(filtered_df_with_singletons) - len(filtered_df)

    # Create confusion matrix
    conf_matrix = pd.crosstab(filtered_df['cluster1'], filtered_df['cluster2'])
    
    # Create annotation matrix (only show values above threshold on the heatmap)
    annot_matrix = conf_matrix.copy()
    if annotate_values:
        annot_matrix = annot_matrix.applymap(lambda x: str(x) if x > annotate_threshold else '')
    
    # Create mask for zero values (so that they are not shown with color on the heatmap)
    zeros_mask = conf_matrix == 0
    
    # Create clustermap
    g = sns.clustermap(conf_matrix, col_cluster=False, row_cluster=False, 
                      cmap=cmap,
                      annot=annot_matrix if annotate_values else False,
                      fmt='',
                      cbar_kws={'label': 'Count'},
                      figsize=figsize,
                      mask=zeros_mask,
                      vmin=1,
                      linewidths=grid_linewidth,
                      linecolor=grid_linecolor)  
    
    # Customize the plot
    g.ax_heatmap.set_xlabel(cluster2_name, fontsize=label_fontsize)
    g.ax_heatmap.set_ylabel(cluster1_name, fontsize=label_fontsize)
    
    # Remove cluster labels
    g.ax_heatmap.set_xticks([])
    g.ax_heatmap.set_yticks([])
    
    # Add black frame around the heatmap
    for spine in g.ax_heatmap.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1)
    
    # Set annotation font size
    if annotate_values:
        for text in g.ax_heatmap.texts:
            text.set_fontsize(annot_fontsize)
    
    # Add title if requested
    if show_title:
        if title is None:
            chain_type = "Paired" if (heavy_v_gene_col is not None and light_v_gene_col is not None) else "Heavy" if heavy_v_gene_col is not None else "Light"
            combinations_text = "All" if top_x_genes == 'all' else f"Top {top_x_genes}"
            title = (f'{combinations_text} {chain_type} Chain V-J Gene Combinations\n')
        else:
            title = (f'{title}\n\n')
        
        title += (f'{cluster1_name}: {filtered_df["cluster1"].nunique()} clusters, ' +
                  f'{cluster2_name}: {filtered_df["cluster2"].nunique()} clusters,\n' +
                  f'containing {len(filtered_df)} sequences.\n' +
                  f'Additionally, {n_singleton_singleton} sequences were singletons\nin both clusterings (not shown).')
            
        g.fig.suptitle(title, y=1.02, fontsize=title_fontsize)
    
    return g


def plot_sankey_compare_clusts(df, cluster1_col, cluster2_col,
                                heavy_v_gene_col=None,
                                heavy_j_gene_col=None,
                                light_v_gene_col=None,
                                light_j_gene_col=None,
                                top_x_genes=15,
                                selection_criteria='frequency',
                                filter_clone_size_same_both_methods=None,
                                title="Cluster Correspondence Sankey Diagram",
                                figsize=(800, 800),
                                font_size=12,
                                node_pad=15,
                                node_thickness=20,
                                node_line_width=0.5,
                                node_line_color="black",
                                link_opacity=0.4,
                                cluster1_name="Clustering 1",
                                cluster2_name="Clustering 2"):
    """
    Creates a Sankey diagram showing the correspondence between two clusterings,
    showing only the rows that have the top N V-J gene combinations, either by combination frequency or by clone size (combinations with the largest clones).
    If both heavy and light chain columns are provided, uses paired combinations.
    If only heavy chain columns are provided, uses heavy chain combinations.
    If only light chain columns are provided, uses light chain combinations.

    Does not show sequences that are singletons (belong to a cluster with only one sequence) in both clusterings.   

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the cluster assignments and gene information
    cluster1_col : str
        Column name for the first clustering
    cluster2_col : str
        Column name for the second clustering
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    top_x_genes : int or str
        Number of top combinations to show. Default is 15.
        If 'all', shows all combinations without filtering.
    selection_criteria : str
        Criteria for selecting top V-J combinations. Can be either:
        - 'frequency': Select combinations with highest frequency (default)
        - 'clone_size': Select combinations that appear in the largest clones
    filter_clone_size_same_both_methods : int
        Filter out clusters that have a bi-directional single mapping (cluster1 maps to exactly one cluster2 and vice versa)
        and have size <= to this threshold. Default is None (no filtering other than singletons).
    title : str
        Title for the plot. Default is "Cluster Correspondence Sankey Diagram"
    figsize : tuple
        Figure size (width, height) in pixels. Default is (800, 600)
    font_size : int
        Font size for labels. Default is 12
    node_pad : int
        Padding between nodes. Default is 15
    node_thickness : int
        Thickness of nodes. Default is 20
    node_line_width : float
        Width of node border lines. Default is 0.5
    node_line_color : str
        Color of node border lines. Default is "black"
    link_opacity : float
        Opacity of the links (0-1). Default is 0.4
    cluster1_name : str
        Display name for the first clustering. Default is "Clustering 1"
    cluster2_name : str
        Display name for the second clustering. Default is "Clustering 2"

    Returns
    -------
    plotly.graph_objects.Figure
        The Sankey diagram figure    
    """
    df = df.copy()

    # Drop rows with missing values in cluster columns, print warning if rows were dropped
    original_len = len(df)
    df = df.dropna(subset=[cluster1_col, cluster2_col])
    df = df[~df[cluster1_col].isin(['Unknown']) & ~df[cluster2_col].isin(['Unknown'])]
    dropped_rows = original_len - len(df)
    if dropped_rows > 0:
        print(f"Warning: Dropped {dropped_rows} rows with missing or 'Unknown' values in cluster columns")

    # Create DataFrame with both clusterings and add prefixes (for duplicate cluster names handling)
    cluster_df = pd.DataFrame({
        'cluster1': 'C1_' + df[cluster1_col].astype(str),
        'cluster2': 'C2_' + df[cluster2_col].astype(str)
    })
    
    # Initialize mask for filtering
    if top_x_genes == 'all':
        # If 'all', include all sequences
        mask = pd.Series(True, index=cluster_df.index)
    else:
        if (heavy_v_gene_col is not None) or (light_v_gene_col is not None):
            # Determine which chain(s) to use
            if heavy_v_gene_col is not None and heavy_j_gene_col is not None and light_v_gene_col is not None and light_j_gene_col is not None:
                vj_cols = [heavy_v_gene_col, heavy_j_gene_col, light_v_gene_col, light_j_gene_col]
                chain_type = "paired"
            elif heavy_v_gene_col is not None and heavy_j_gene_col is not None:
                vj_cols = [heavy_v_gene_col, heavy_j_gene_col]
                chain_type = "heavy"
            elif light_v_gene_col is not None and light_j_gene_col is not None:
                vj_cols = [light_v_gene_col, light_j_gene_col]
                chain_type = "light"
            else:
                raise ValueError("Must provide either heavy chain or light chain V-J gene columns")

            # Get top V-J combinations based on selection criteria
            if selection_criteria == 'frequency':
                # Sort by frequency
                vj_counts = df.groupby(vj_cols).size().sort_values(ascending=False)
                top_combinations = vj_counts.head(top_x_genes)
            elif selection_criteria == 'clone_size':
                # Sort by maximum clone size across both clusterings
                clone_sizes_1 = df.groupby(cluster1_col).size()  # Sizes for first clustering
                clone_sizes_2 = df.groupby(cluster2_col).size()  # Sizes for second clustering
                
                # Get maximum clone size for each V-J combination across both clusterings
                vj_max_clone_sizes = df.groupby(vj_cols).apply(
                    lambda x: max(
                        clone_sizes_1[x[cluster1_col]].max(),  # Max size in clustering 1
                        clone_sizes_2[x[cluster2_col]].max()   # Max size in clustering 2
                    )
                ).sort_values(ascending=False)
                
                top_combinations = vj_max_clone_sizes.head(top_x_genes)
            else:
                raise ValueError("selection_criteria must be either 'frequency' or 'clone_size'")

            # Create mask for filtering based on top combinations
            mask = pd.Series(False, index=df.index)
            for vj_combo in top_combinations.index:
                if chain_type == "paired":
                    mask |= ((df[vj_cols[0]] == vj_combo[0]) & 
                            (df[vj_cols[1]] == vj_combo[1]) &
                            (df[vj_cols[2]] == vj_combo[2]) & 
                            (df[vj_cols[3]] == vj_combo[3]))
                else:
                    mask |= ((df[vj_cols[0]] == vj_combo[0]) & 
                            (df[vj_cols[1]] == vj_combo[1]))
        else:
            # If no gene columns provided, include all sequences
            mask = pd.Series(True, index=cluster_df.index)
    
    # Apply the gene mask to filter the cluster DataFrame
    filtered_df_with_singletons = cluster_df[mask]

    #### Remove singletons and small clones from the filtered DataFrame
    cluster1_singletons = filtered_df_with_singletons['cluster1'].value_counts() == 1
    cluster2_singletons = filtered_df_with_singletons['cluster2'].value_counts() == 1
    
    filtered_df = filtered_df_with_singletons[~((filtered_df_with_singletons['cluster1'].map(cluster1_singletons)) & 
                                                (filtered_df_with_singletons['cluster2'].map(cluster2_singletons)))]
    
    # Count sequences that were singletons in both clusterings and were thus removed
    n_singleton_singleton = len(filtered_df_with_singletons) - len(filtered_df)

    #### Filter out small clusters that have bi-directional single mapping (A→B and B→A)
    if filter_clone_size_same_both_methods is not None:
        # Find clusters that map to exactly one cluster in the other method
        cluster1_to_cluster2 = filtered_df.groupby('cluster1')['cluster2'].nunique()
        cluster2_to_cluster1 = filtered_df.groupby('cluster2')['cluster1'].nunique()
        
        # Find clusters that map to exactly one cluster in both directions
        single_mapping_clusters1 = cluster1_to_cluster2[cluster1_to_cluster2 == 1].index
        single_mapping_clusters2 = cluster2_to_cluster1[cluster2_to_cluster1 == 1].index
        
        # For each cluster in method1 that maps to a single cluster in method2,
        # check if that cluster in method2 maps back to only this cluster in method1
        bi_directional_clusters = []
        for cluster1 in single_mapping_clusters1:
            # Get the unique cluster2 this cluster1 maps to
            unique_cluster2 = filtered_df[filtered_df['cluster1'] == cluster1]['cluster2'].unique()[0]
            # Check if this cluster2 maps back to only this cluster1
            if unique_cluster2 in single_mapping_clusters2:
                unique_cluster1 = filtered_df[filtered_df['cluster2'] == unique_cluster2]['cluster1'].unique()[0]
                if unique_cluster1 == cluster1:
                    bi_directional_clusters.append(cluster1)
        
        # Get the size of these bi-directional clusters
        cluster_sizes = filtered_df[filtered_df['cluster1'].isin(bi_directional_clusters)]['cluster1'].value_counts()
        # Find small bi-directional clusters
        small_bi_directional_clusters = cluster_sizes[cluster_sizes <= filter_clone_size_same_both_methods].index
        
        # Create mask to filter these clusters
        mask = ~filtered_df['cluster1'].isin(small_bi_directional_clusters)
        filtered_df = filtered_df[mask]
        n_small_identical = len(filtered_df_with_singletons) - len(filtered_df) - n_singleton_singleton
    else:
        n_small_identical = 0
    
    # Count sequences per cluster
    cluster1_counts = filtered_df['cluster1'].value_counts()
    cluster2_counts = filtered_df['cluster2'].value_counts()
    
    # Count flows between clusters
    flows = filtered_df.value_counts().reset_index(name='count')
    
    # Get unique labels and create index mapping
    all_labels = list(pd.unique(flows['cluster1'].tolist() + flows['cluster2'].tolist()))
    label_index = {label: idx for idx, label in enumerate(all_labels)}
    
    # Create hover text for nodes
    node_hover_text = []
    for label in all_labels:
        is_cluster1 = label.startswith('C1_')
        cluster_label = label[3:]  # Remove prefix for display
        
        if is_cluster1:
            # Get the original cluster ID from the filtered DataFrame
            cluster_rows = df[df[cluster1_col].astype(str) == cluster_label]
            cluster_size = cluster1_counts[label]
            hover_text = f"{cluster1_name}: Cluster {cluster_label}<br>"
            hover_text += f"Size: {cluster_size} sequences<br>"
            if heavy_v_gene_col is not None and heavy_j_gene_col is not None:
                v_genes = cluster_rows[heavy_v_gene_col].unique()
                j_genes = cluster_rows[heavy_j_gene_col].unique()
                hover_text += f"Heavy V: {', '.join(v_genes)}<br>"
                hover_text += f"Heavy J: {', '.join(j_genes)}"
                if light_v_gene_col is not None and light_j_gene_col is not None:
                    v_genes_light = cluster_rows[light_v_gene_col].unique()
                    j_genes_light = cluster_rows[light_j_gene_col].unique()
                    hover_text += f"<br>Light V: {', '.join(v_genes_light)}<br>"
                    hover_text += f"Light J: {', '.join(j_genes_light)}"
            elif light_v_gene_col is not None and light_j_gene_col is not None:
                v_genes = cluster_rows[light_v_gene_col].unique()
                j_genes = cluster_rows[light_j_gene_col].unique()
                hover_text += f"Light V: {', '.join(v_genes)}<br>"
                hover_text += f"Light J: {', '.join(j_genes)}"
        else:
            # Get the original cluster ID from the filtered DataFrame
            cluster_rows = df[df[cluster2_col].astype(str) == cluster_label]
            cluster_size = cluster2_counts[label]
            hover_text = f"{cluster2_name}: Cluster {cluster_label}<br>"
            hover_text += f"Size: {cluster_size} sequences<br>"
            if heavy_v_gene_col is not None and heavy_j_gene_col is not None:
                v_genes = cluster_rows[heavy_v_gene_col].unique()
                j_genes = cluster_rows[heavy_j_gene_col].unique()
                hover_text += f"Heavy V: {', '.join(v_genes)}<br>"
                hover_text += f"Heavy J: {', '.join(j_genes)}"
                if light_v_gene_col is not None and light_j_gene_col is not None:
                    v_genes_light = cluster_rows[light_v_gene_col].unique()
                    j_genes_light = cluster_rows[light_j_gene_col].unique()
                    hover_text += f"<br>Light V: {', '.join(v_genes_light)}<br>"
                    hover_text += f"Light J: {', '.join(j_genes_light)}"
            elif light_v_gene_col is not None and light_j_gene_col is not None:
                v_genes = cluster_rows[light_v_gene_col].unique()
                j_genes = cluster_rows[light_j_gene_col].unique()
                hover_text += f"Light V: {', '.join(v_genes)}<br>"
                hover_text += f"Light J: {', '.join(j_genes)}"
        node_hover_text.append(hover_text)
    
    # Create hover text for links
    link_hover_text = []
    for _, row in flows.iterrows():
        cluster1 = row['cluster1'][3:]  # Remove prefix
        cluster2 = row['cluster2'][3:]  # Remove prefix
        count = row['count']
        hover_text = f"From Cluster {cluster1} to Cluster {cluster2}<br>"
        hover_text += f"Count: {count}"
        link_hover_text.append(hover_text)
    
    # Generate unique colors for each link
    n_links = len(flows)
    link_colors = []
    for i in range(n_links):
        hue = i / n_links
        r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
        r, g, b = int(r * 255), int(g * 255), int(b * 255)
        link_colors.append(f'rgba({r}, {g}, {b}, {link_opacity})')

    # Shuffle colors for better contrast
    random.seed(42)
    random.shuffle(link_colors)
    
    # Create Sankey diagram
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=node_pad,
            thickness=node_thickness,
            line=dict(color=node_line_color, width=node_line_width),
            label=['' for _ in all_labels],
            color=["#bebebe" if label.startswith('C1_') else "#5d5d5d" for label in all_labels],
            hovertemplate="%{customdata}<extra></extra>",
            customdata=node_hover_text
        ),
        link=dict(
            source=[label_index[src] for src in flows['cluster1']],
            target=[label_index[tgt] for tgt in flows['cluster2']],
            value=flows['count'],
            color=link_colors,
            hovertemplate="%{customdata}<extra></extra>",
            customdata=link_hover_text
        ))])
    
    # Create statistics text
    chain_type = "Paired" if (heavy_v_gene_col is not None and light_v_gene_col is not None) else "Heavy" if heavy_v_gene_col is not None else "Light"
    combinations_text = "All" if top_x_genes == 'all' else f"Top {top_x_genes}"
    selection_text = " (By Largest Clone Size)" if selection_criteria == 'clone_size' else ""
    stats_text = (f"<u>{combinations_text} {chain_type} Chain V-J Gene Combinations{selection_text}</u><br>"
                  f'<b>{cluster1_name}</b>: <b>{filtered_df["cluster1"].nunique()}</b> clusters, ' +
                  f'<b>{cluster2_name}</b>: <b>{filtered_df["cluster2"].nunique()}</b> clusters. ' +
                  f'Total of <b>{len(filtered_df)} sequences</b>.<br>' +
                  f'Additionally, not shown: <b>{n_singleton_singleton}</b> sequences that were singletons in both clusterings')
    
    if n_small_identical > 0:
        stats_text += f',<br>and <b>{n_small_identical}</b> sequences that clustered into the same cluster of size ≤ {filter_clone_size_same_both_methods}.'
    
    # Adjust top margin for text, to avoid text overlapping the diagram
    top_margin_for_text = 170 if n_small_identical > 0 else 140
    if figsize[1] > 800:
        top_margin_for_text = top_margin_for_text + 30 * (figsize[1] - 800) / 800

    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{stats_text}</sub>",
            y=0.98,
            x=0.5,
            xanchor='center',
            yanchor='top'
        ),
        font_size=font_size,
        height=figsize[1],
        width=figsize[0],
        margin=dict(t=top_margin_for_text)
    )
    
    return fig


def plot_sankey_cluster_labels(df, cluster_col, labels_col,
                heavy_v_gene_col=None,
                heavy_j_gene_col=None,
                light_v_gene_col=None,
                light_j_gene_col=None,
                top_x_genes=15,
                selection_criteria='frequency',
                min_clone_size=2,
                title="Cluster-Class Correspondence Sankey Diagram",
                figsize=(800, 800),
                font_size=12,
                node_pad=15,
                node_thickness=20,
                node_line_width=0.5,
                node_line_color="black",
                link_opacity=0.4,
                clustering_name="Cluster",
                labels_name="Class",
                label_colors_dict=None):
    """
    Creates a Sankey diagram showing the correspondence between clusters and class labels,
    showing only the rows that have the top N V-J gene combinations, by gene combinations frequency or clone size (combinations with the largest clones).
    If both heavy and light chain columns are provided, uses paired V-J combinations.
    If only heavy chain columns are provided, uses heavy chain V-J combinations.
    If only light chain columns are provided, uses light chain V-J combinations.
    If no gene columns provided, includes all sequences.

    Also, removes singletons and small clones from the diagram.
    
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the cluster assignments and gene information
    cluster_col : str
        Column name for the clustering
    labels_col : str
        Column name for the labels to compare against
    heavy_v_gene_col : str, optional
        Column name for heavy chain V gene
    heavy_j_gene_col : str, optional
        Column name for heavy chain J gene
    light_v_gene_col : str, optional
        Column name for light chain V gene
    light_j_gene_col : str, optional
        Column name for light chain J gene
    top_x_genes : int or str
        Number of top V-J combinations to show. Default is 15.
        If 'all', shows all combinations without filtering.
    selection_criteria : str
        Criteria for selecting top V-J combinations. Can be either:
        - 'frequency': Select combinations with highest frequency (default)
        - 'clone_size': Select combinations that appear in the largest clones
    min_clone_size : int, optional
        Minimum size of clones to include in the diagram. 
        Clones with fewer sequences than this value will be excluded.
        Default is 2.
    title : str
        Title for the plot. Default is "Cluster-Class Correspondence Sankey Diagram"
    figsize : tuple
        Figure size (width, height) in pixels. Default is (800, 600)
    font_size : int
        Font size for labels. Default is 12
    node_pad : int
        Padding between nodes. Default is 15
    node_thickness : int
        Thickness of nodes. Default is 20
    node_line_width : float
        Width of node border lines. Default is 0.5
    node_line_color : str
        Color of node border lines. Default is "black"
    link_opacity : float
        Opacity of the links (0-1). Default is 0.4
    clustering_name : str
        Display name for the clustering. Default is "Cluster"
    labels_name : str
        Display name for the labels. Default is "Class"
    label_colors_dict : dict, optional
        Dictionary mapping label values to colors (default: None)
        If None, colors will be generated automatically

    Returns
    -------
    plotly.graph_objects.Figure
        The Sankey diagram figure
    """
    df = df.copy()

    # Drop rows with missing values (np.nan, 'Unknown') in cluster column
    original_len = len(df)
    df = df.dropna(subset=[cluster_col, labels_col])
    df = df[~df[cluster_col].isin(['Unknown'])]
    dropped_rows = original_len - len(df)
    if dropped_rows > 0:
        print(f"Warning: Dropped {dropped_rows} rows with missing or 'Unknown' values in cluster column")

    # Create DataFrame with clusters and labels and add prefixes
    cluster_df = pd.DataFrame({
        'cluster': 'C_' + df[cluster_col].astype(str),
        'label': 'L_' + df[labels_col].astype(str)
    })
    
    # Initialize mask for filtering
    if top_x_genes == 'all':
        # If 'all', include all sequences
        mask = pd.Series(True, index=cluster_df.index)
        print(f'Sankey: portraying all sequences (no gene filtering)')

    else:
        if (heavy_v_gene_col is not None) or (light_v_gene_col is not None):
            # Determine which chain(s) to use
            if heavy_v_gene_col is not None and heavy_j_gene_col is not None and light_v_gene_col is not None and light_j_gene_col is not None:
                vj_cols = [heavy_v_gene_col, heavy_j_gene_col, light_v_gene_col, light_j_gene_col]
                chain_type = "paired"
            elif heavy_v_gene_col is not None and heavy_j_gene_col is not None:
                vj_cols = [heavy_v_gene_col, heavy_j_gene_col]
                chain_type = "heavy"
            elif light_v_gene_col is not None and light_j_gene_col is not None:
                vj_cols = [light_v_gene_col, light_j_gene_col]
                chain_type = "light"
            else:
                raise ValueError("Must provide either heavy chain or light chain V-J gene columns")

            # Get top V-J combinations based on selection criteria
            if selection_criteria == 'frequency':
                # Sort by frequency
                vj_counts = df.groupby(vj_cols).size().sort_values(ascending=False)
                top_combinations = vj_counts.head(top_x_genes)
            elif selection_criteria == 'clone_size':
                # Sort by maximum clone size in the clustering
                clone_sizes = df.groupby(cluster_col).size()
                
                # Get maximum clone size for each V-J combination
                vj_max_clone_sizes = df.groupby(vj_cols).apply(
                    lambda x: clone_sizes[x[cluster_col]].max()
                ).sort_values(ascending=False)
                
                top_combinations = vj_max_clone_sizes.head(top_x_genes)
            else:
                raise ValueError("selection_criteria must be either 'frequency' or 'clone_size'")

            print(f'Selected {top_x_genes} gene combinations by {selection_criteria}, using genes {vj_cols}')

            # Create mask for filtering based on top combinations
            mask = pd.Series(False, index=df.index)
            for vj_combo in top_combinations.index:
                if chain_type == "paired":
                    mask |= ((df[vj_cols[0]] == vj_combo[0]) & 
                            (df[vj_cols[1]] == vj_combo[1]) &
                            (df[vj_cols[2]] == vj_combo[2]) & 
                            (df[vj_cols[3]] == vj_combo[3]))
                else:
                    mask |= ((df[vj_cols[0]] == vj_combo[0]) & 
                            (df[vj_cols[1]] == vj_combo[1]))
        else:
            # If no gene columns provided, include all sequences
            mask = pd.Series(True, index=cluster_df.index)
            print(f'Sankey: portraying all sequences (no gene filtering - no gene columns provided)')

    
    # Apply the gene mask to filter the cluster DataFrame
    filtered_df_w_small_clones = cluster_df[mask]

    # Remove singletons and small clones from the filtered DataFrame
    cluster_sizes = filtered_df_w_small_clones['cluster'].value_counts()
    filtered_df = filtered_df_w_small_clones[~filtered_df_w_small_clones['cluster'].map(lambda x: cluster_sizes[x] < min_clone_size)]
    
    # Count sequences that were filtered out
    n_filtered = len(filtered_df_w_small_clones) - len(filtered_df)
    if n_filtered > 0:
        print(f"*Filtered out {n_filtered} sequences from clones smaller than {min_clone_size}")
    
    # Count sequences per cluster and label
    cluster_counts = filtered_df['cluster'].value_counts()
    label_counts = filtered_df['label'].value_counts()
    
    # Count flows between clusters and labels
    flows = filtered_df.value_counts().reset_index(name='count')
    
    # Get unique labels and create index mapping
    all_labels = list(pd.unique(flows['cluster'].tolist() + flows['label'].tolist()))
    label_index = {label: idx for idx, label in enumerate(all_labels)}
    
    # Create hover text for nodes
    node_hover_text = []
    for label in all_labels:
        is_cluster = label.startswith('C_')
        node_label = label[2:]  # Remove prefix for display
        
        if is_cluster:
            node_mask = filtered_df['cluster'] == label
            cluster_size = cluster_counts[label]
            hover_text = f"{clustering_name}: {node_label}<br>"
            hover_text += f"Size: {cluster_size} sequences<br>"
            if heavy_v_gene_col is not None and heavy_j_gene_col is not None:
                # Get the original cluster ID from the filtered DataFrame
                cluster_rows = df[df[cluster_col].astype(str) == node_label]
                v_genes = cluster_rows[heavy_v_gene_col].unique()
                j_genes = cluster_rows[heavy_j_gene_col].unique()
                hover_text += f"Heavy V: {', '.join(v_genes)}<br>"
                hover_text += f"Heavy J: {', '.join(j_genes)}"
                if light_v_gene_col is not None and light_j_gene_col is not None:
                    v_genes_light = cluster_rows[light_v_gene_col].unique()
                    j_genes_light = cluster_rows[light_j_gene_col].unique()
                    hover_text += f"<br>Light V: {', '.join(v_genes_light)}<br>"
                    hover_text += f"Light J: {', '.join(j_genes_light)}"
            elif light_v_gene_col is not None and light_j_gene_col is not None:
                # Get the original cluster ID from the filtered DataFrame
                cluster_rows = df[df[cluster_col].astype(str) == node_label]
                v_genes = cluster_rows[light_v_gene_col].unique()
                j_genes = cluster_rows[light_j_gene_col].unique()
                hover_text += f"Light V: {', '.join(v_genes)}<br>"
                hover_text += f"Light J: {', '.join(j_genes)}"
        else:
            node_mask = filtered_df['label'] == label
            label_size = label_counts[label]
            hover_text = f"{labels_name}: {node_label}<br>"
            hover_text += f"Size: {label_size} sequences"
        node_hover_text.append(hover_text)
    
    # Create hover text for links
    link_hover_text = []
    for _, row in flows.iterrows():
        cluster = row['cluster'][2:]  # Remove prefix
        label = row['label'][2:]  # Remove prefix
        count = row['count']
        hover_text = f"From {clustering_name} {cluster} to {labels_name} {label}<br>"
        hover_text += f"Count: {count}"
        link_hover_text.append(hover_text)
    
    # Generate colors for each unique label
    unique_labels = sorted(filtered_df['label'].unique())
    if label_colors_dict is not None:
        # Convert colors to rgba format, and add opacity
        label_colors_dict = {
                                label: f'rgba({int(r * 255)}, {int(g * 255)}, {int(b * 255)}, {a})'
                                for label, color in label_colors_dict.items()
                                for r, g, b, a in [colors.to_rgba(color, alpha=link_opacity)]
                            }
        # Add prefix to labels
        label_colors_dict = {'L_' + label: color for label, color in label_colors_dict.items()}
        
        # Validate label_colors_dict
        missing_colors = set([label for label in unique_labels]) - set(label_colors_dict.keys())
        if len(missing_colors) > 0:
            raise ValueError(f"label_colors_dict missing colors for labels: {missing_colors}")
        
        # Use provided colors
        label_colors = {label: f"{color}" for label, color in label_colors_dict.items()}
    else:
        # Generate colors automatically
        label_colors = {}
        for i, label in enumerate(unique_labels):
            hue = i / len(unique_labels)
            r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
            r, g, b = int(r * 255), int(g * 255), int(b * 255)
            label_colors[label] = f'rgba({r}, {g}, {b}, {link_opacity})'
    
    # Assign colors to links based on their target label
    link_colors = [label_colors[tgt] for tgt in flows['label']]
    
    # Create Sankey diagram
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=node_pad,
            thickness=node_thickness,
            line=dict(color=node_line_color, width=node_line_width),
            label=['' for _ in all_labels],
            color=["#bebebe" if label.startswith('C_') else "#5d5d5d" for label in all_labels],
            hovertemplate="%{customdata}<extra></extra>",
            customdata=node_hover_text
        ),
        link=dict(
            source=[label_index[src] for src in flows['cluster']],
            target=[label_index[tgt] for tgt in flows['label']],
            value=flows['count'],
            color=link_colors,
            hovertemplate="%{customdata}<extra></extra>",
            customdata=link_hover_text
        ))])
    
    # Create statistics text
    chain_type = "Paired" if (heavy_v_gene_col is not None and light_v_gene_col is not None) else "Heavy" if heavy_v_gene_col is not None else "Light"
    combinations_text = "All" if top_x_genes == 'all' else f"Top {top_x_genes}"
    selection_text = " (By Largest Clone Size)" if selection_criteria == 'clone_size' else ""
    stats_text = (f"{combinations_text} {chain_type} Chain V-J Gene Combinations{selection_text}<br>"
                  f'{clustering_name}: {filtered_df["cluster"].nunique()} clusters, ' +
                  f'{labels_name}: {filtered_df["label"].nunique()} labels, ' +
                  f'containing {len(filtered_df)} sequences.<br>' +
                  f'Additionally, {n_filtered} sequences from clones < {min_clone_size} (not shown).')
    
    # Update layout
    fig.update_layout(
        title=dict(
            text=f"{title}<br><sub>{stats_text}</sub>",
            y=0.95,
            x=0.5,
            xanchor='center',
            yanchor='top'
        ),
        font_size=font_size,
        height=figsize[1],
        width=figsize[0],
        margin=dict(t=150)
    )

    return fig


def plot_top_n_clones_labels(df, clone_col, label_col, label_title='Label', n_clones=10, min_clone_size=None,
                      figsize=(11, 6), title=None, x_rotation=90, 
                      value_labels_fontsize=9, value_labels_rotation=None,
                      legend_order=None, label_colors_dict=None):
    """
    Plot the top n clones by size, or the clones with sizes larger than a threshold, 
    showing the distribution of labels within each clone.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing clone and label information
    clone_col : str
        Column name containing clone IDs
    label_col : str
        Column name containing labels to show in the stacked barplot
    label_title : str, optional
        Title of the legend (default: 'Label')
    n_clones : int, optional
        Number of top clones to plot (default: 10)
    min_clone_size : int, optional
        Minimum size of clones to plot (default: None)
    figsize : tuple, optional
        Figure size (default: (15, 6))
    title : str, optional
        Title of the plot
    x_rotation : int, optional
        Rotation of the x-axis labels (default: 90)
    value_labels_fontsize : int, optional
        Font size of the value labels (default: 9)
    value_labels_rotation : int, optional
        Rotation of the value labels (default: None [auto-selected])
    legend_order : list, optional
        Order of the legend categories (default: None)
    label_colors_dict : dict, optional
        Dictionary mapping label values to colors (default: None)
        If None, random colors will be generated
    """
    df = df.copy()

    clone_sizes = df[clone_col].value_counts()

    if min_clone_size is None:    
        # Get top n clones
        top_clones = clone_sizes.head(n_clones).index.tolist()
    else:
        # Get clones with sizes larger than the threshold
        top_clones = clone_sizes[clone_sizes >= min_clone_size].index.tolist()

    if title is None:
        if len(top_clones) < n_clones:
            title = f'Clones by {label_title}'
        else:
            if min_clone_size is None:
                title = f'Top {len(top_clones)} Clones by {label_title}'
            else:
                title = f'Clones with size >= {min_clone_size} by {label_title}'

    if legend_order is None:
        legend_order = df[label_col].unique()
    else:
        # make sure all legend_order categories are present in df[label_col] and vice versa
        missing_categories = set(legend_order) - set(df[label_col].unique())
        if len(missing_categories) > 0:
            raise ValueError(f"legend_order contains categories not present in column {label_col}: {missing_categories}")
        missing_categories = set(df[label_col].unique()) - set(legend_order)
        if len(missing_categories) > 0:
            raise ValueError(f"column {label_col} contains categories not present in legend_order: {missing_categories}")
    
    # Validate label_colors if provided
    if label_colors_dict is not None:
        missing_colors = set(legend_order) - set(label_colors_dict.keys())
        if len(missing_colors) > 0:
            raise ValueError(f"label_colors dictionary missing colors for categories: {missing_colors}")
        
        # Convert dictionary to list in legend_order
        colors = [label_colors_dict[cat] for cat in legend_order]
    else:
        colors_list = ['teal', 'orange', 'orchid', 'springgreen', 'maroon', 'green',
                       '#6d0186', 'deepskyblue','#653805', 'blue', 'olive', '#b2f9f2', '#fb9191', 'indigo', 'tan']
        colors = [colors_list[i] for i in range(len(legend_order))]
                
    # Plot using categ_stacked_barplot
    ax, pivot = categ_stacked_barplot(
        df=df[df[clone_col].isin(top_clones)],
        x_cat_col=clone_col,
        legend_cat_col=label_col,
        x_cat_order=top_clones,
        legend_cat_order=legend_order,
        legend_cat_colors=colors,
        figsize=figsize,
        x_rot=x_rotation,
        plot_title=title,
        y_title='Count',
        x_title='Clone ID',
        legend_title=label_title,
        value_labels_fontsize=value_labels_fontsize,
        axesTicksFontSize=12,
        axesTitleFontSize=14,
        legendFontSize=12,
        legendTitleFontSize=14,
        bbox_to_anchor_bp=(1.02, 1),
        value_labels_rotation=value_labels_rotation
    )