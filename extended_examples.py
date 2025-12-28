# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import bcr_clones

pd.set_option('display.width', 200) # for better display of the printed dataframes

# %% [markdown]
# ## Mock Data Analysis
# 
# Let's start by analyzing a mock dataset to demonstrate the functionality (a real dataset is analyzed after)
#

# %% [markdown]
# ### Create Mock Data
# 
# We create a mock dataset with example paired-chain BCR sequences, and isotypes.

# %%
# Create mock data for testing
mock_data = {
    'v_gene_heavy': ['IGHV1-18', 'IGHV1-18', 'IGHV1-18', 'IGHV1-18', 'IGHV1-18', 'IGHV1-3', 'IGHV1-3', 'IGHV2-1', 'IGHV2-1', 'IGHV3-1', 'IGHV3-1', 'IGHV44-4',
                    'IGHV1-18', 'IGHV1-18', 'IGHV2-1', 'IGHV2-1', 'IGHV3-1',
                    'IGHV1-18', 'IGHV1-18', 'IGHV1-3', 'IGHV1-3', 'IGHV2-1', 'IGHV2-1'],
    'j_gene_heavy': ['IGHJ4', 'IGHJ4', 'IGHJ4', 'IGHJ4', 'IGHJ4', 'IGHJ6', 'IGHJ6', 'IGHJ4', 'IGHJ4', 'IGHJ5', 'IGHJ5', 'IGHJ5',
                    'IGHJ4', 'IGHJ4', 'IGHJ4', 'IGHJ4', 'IGHJ5',
                    'IGHJ4', 'IGHJ4', 'IGHJ6', 'IGHJ6', 'IGHJ4', 'IGHJ4'],
    'cdr3_aa_heavy': ['CARDGAA', 'CARDGAA',  'CARDGGG', 'CARDGGA', 'CARDGAG', 'CARAAAA', 'CARAAAT', 'CASDGGG', 'CASDGAG', 'CAKGGGG', 'CAKGGGA', 'CARSVGG',
                   'CARDGGT', 'CARDGGG', 'CASDGGA', 'CASDGGG', 'CAKGGGT',
                   'CARDGGA', 'CARDGAG', 'CARAAAA', 'CARAAAT', 'CASDGGG', 'CASDGAG'],
    'v_gene_light': ['IGKV1-2', 'IGKV1-2', 'IGKV1-2', 'IGKV1-2', 'IGKV1-2', 'IGKV1-3', 'IGKV1-3', 'IGKV2-1', 'IGKV2-1', 'IGKV3-1', 'IGKV3-1', 'IGKV3-1',
                    'IGKV1-2', 'IGKV1-2', 'IGKV2-1', 'IGKV2-1', 'IGKV3-1',
                    'IGKV9-3', 'IGKV9-3', 'IGKV1-3', 'IGKV1-3', 'IGKV24-1', 'IGKV24-1'],
    'j_gene_light': ['IGKJ4', 'IGKJ4', 'IGKJ4', 'IGKJ4', 'IGKJ4', 'IGKJ2', 'IGKJ2', 'IGKJ4', 'IGKJ4', 'IGKJ1', 'IGKJ1', 'IGKJ1',
                    'IGKJ4', 'IGKJ4', 'IGKJ4', 'IGKJ4', 'IGKJ1',
                    'IGKJ8', 'IGKJ8', 'IGKJ2', 'IGKJ2', 'IGKJ10', 'IGKJ11'],
    'cdr3_aa_light': ['CQQSYS', 'CQQSYS', 'CQQSYS', 'CQQSYA', 'CQQSYT', 'CQQAAA', 'CQQAAT', 'CQQGYS', 'CQQGYA', 'CQQRSS', 'CQQRSA', 'CQQYGT',
                   'CQQSYT', 'CQQSYS', 'CQQGYS', 'CQQGYA', 'CQQRST',
                   'CPPSYAF', 'CPPSYTF', 'CQQAAA', 'CQQAAT', 'CWQGYS', 'CWQGYA']
}

mock_df = pd.DataFrame(mock_data)

# %%
# Generate random antigen labels
def generate_isotype_column(df):
    num_isotypes_in_df = 0
    while num_isotypes_in_df < 3:
        df['isotype'] = np.random.choice(["IgG", "IgA", "IgM"], 
                                            size=len(df), p=[0.6, 0.3, 0.1])
        num_isotypes_in_df = df['isotype'].nunique()
    
    return df

mock_df = generate_isotype_column(mock_df)

# %% [markdown]
# #### Gene Column Names
# 
# We specify the column names of V, J genes and CDR3 sequences that are used in the dataframe. 
# They are used throughout the analysis.

# %%
# Define gene column names for the analysis
heavy_v_gene_col = 'v_gene_heavy'
heavy_j_gene_col = 'j_gene_heavy'
heavy_cdr3_col = 'cdr3_aa_heavy'
light_v_gene_col = 'v_gene_light'
light_j_gene_col = 'j_gene_light'
light_cdr3_col = 'cdr3_aa_light'


# %% [markdown]
# #### Print the dataframe
# %%
print("Mock DataFrame:")
print("-" * 100)
print(mock_df[[heavy_v_gene_col, heavy_j_gene_col, heavy_cdr3_col,
               light_v_gene_col, light_j_gene_col, light_cdr3_col]].sort_values(by=[heavy_v_gene_col, heavy_j_gene_col, 
                                                                                    light_v_gene_col, light_j_gene_col]))

# %% [markdown]
# ### Analyze V-J Gene Combinations
# 
# The function prints the number of V-J gene combinations in the data, prints the top combinations, and plots the distribution of the number of sequences per V-J gene combination.

# %%
###### Number of V-J genes combinations in the data
gene_combinations = bcr_clones.analyze_vj_combinations(mock_df,
                          heavy_v_gene_col=heavy_v_gene_col,
                          heavy_j_gene_col=heavy_j_gene_col,
                          light_v_gene_col=light_v_gene_col,
                          light_j_gene_col=light_j_gene_col,
                          print_top_x_genes='all', # since it's a tiny dataset. Otherwise, set to a number.
                          print_results=True,
                          plot_distribution=True,
                          figsize=(11, 4))

# %% [markdown]
# #### Define identity thresholds for the different clustering methods
# 

# %%
single_linkage_threshold_mock = 0.8  # This is a low threshold, just for demonstration
complete_linkage_threshold_mock = 0.8 # This is a low threshold, just for demonstration

# %% [markdown]
# ### Clone Assignment with Single Linkage
# 
# Let's first assign clones using single linkage hierarchical clustering with the identity threshold defined above.
# Single linkage is a more permissive approach that will:
# - Merge clusters based only on the **closest pair of sequences** between clusters.
# - Results in **elongated, chain-like clusters**, where a single close match can bridge otherwise dissimilar sequences.
# - Potentially creates looser, more diverse clones
# 
# The output will include the original dataframe with the following clone ID columns added:
# `paired_clone_single`, `heavy_clone_single` , `light_clone_single`
#
# **Note:** If your dataframe contains sequences from multiple donors and you would like to cluster them separately by donor, 
# use `bcr_clones.assign_clones_by_donor()` or `bcr_clones.assign_clones_hilary_by_donor()` instead.

# %%
print(f"Running assign_clones with paired chains - single linkage, identity threshold {single_linkage_threshold_mock}:")
print("-" * 100)

mock_df = bcr_clones.assign_clones(
    mock_df,
    heavy_v_gene_col=heavy_v_gene_col,
    heavy_j_gene_col=heavy_j_gene_col,
    heavy_cdr3_col=heavy_cdr3_col,
    light_v_gene_col=light_v_gene_col,
    light_j_gene_col=light_j_gene_col,
    light_cdr3_col=light_cdr3_col,
    identity_threshold=single_linkage_threshold_mock,
    linkage_method='single',
    paired_clone_output_col_name='paired_clone_single',
    heavy_clone_output_col_name='heavy_clone_single',
    light_clone_output_col_name='light_clone_single'
)

# %%
print("\nResulting DataFrame:")
print("-" * 100)
print(mock_df[[heavy_v_gene_col, heavy_j_gene_col, heavy_cdr3_col,
               light_v_gene_col, light_j_gene_col, light_cdr3_col,
               'paired_clone_single', 'heavy_clone_single',
               'light_clone_single']].sort_values(by=['paired_clone_single', 'heavy_clone_single', 'light_clone_single']))

# %% [markdown]
# ### Clone Assignment with Complete Linkage
# 
# Now let's assign clones using complete linkage with the identity threshold defined above.
# Complete linkage is a more strict approach that will:
# - Merge clusters based on the **farthest** pair of sequences
# - Only allow sequences with {complete_linkage_threshold_mock}% or higher similarity to be grouped together
# - Create more homogeneous clones

# %%
print(f"Running assign_clones with paired chains - complete linkage, identity threshold {complete_linkage_threshold_mock}:")
print("-" * 100)

mock_df = bcr_clones.assign_clones(
    mock_df,
    heavy_v_gene_col=heavy_v_gene_col,
    heavy_j_gene_col=heavy_j_gene_col,
    heavy_cdr3_col=heavy_cdr3_col,
    light_v_gene_col=light_v_gene_col,
    light_j_gene_col=light_j_gene_col,
    light_cdr3_col=light_cdr3_col,
    identity_threshold=complete_linkage_threshold_mock,
    linkage_method='complete',
    paired_clone_output_col_name='paired_clone_complete',
    heavy_clone_output_col_name='heavy_clone_complete',
    light_clone_output_col_name='light_clone_complete'
)

# %% [markdown]
# ### Display Results
# 
# Let's examine the results of both clustering methods:

# %%
print(f"\n\n Clone counts for paired complete-{complete_linkage_threshold_mock} clustering: (num clones = {mock_df['paired_clone_complete'].nunique()})")
print("-" * 100)
print(mock_df[['paired_clone_complete']].value_counts())

# %%
print(f"\n\n Clone counts for paired single-{single_linkage_threshold_mock} clustering: (num clones = {mock_df['paired_clone_single'].nunique()})")
print("-" * 100)
print(mock_df[['paired_clone_single']].value_counts())

# %% [markdown]
#
# Both clustering methods together:

# %%
print(f"\n\n Entire dataframe with paired clones from both methods:")
print("-" * 100)
all_mock_clone_cols = ['paired_clone_single', 'heavy_clone_single', 'light_clone_single',
                       'paired_clone_complete', 'heavy_clone_complete', 'light_clone_complete', 'isotype']
print(mock_df[all_mock_clone_cols].sort_values(by=all_mock_clone_cols))

# %%
print(f"\n\n Paired clone counts for both methods:")
print("-" * 100)
print(mock_df[['paired_clone_single', 'paired_clone_complete']].value_counts())

# %% [markdown]
# ### Visualize Clone Distributions
# 

# %% [markdown]
# #### Overall clone size distribution - single linkage
# Plot the clone size distribution - number of clones with each clone size, for heavy, light and paired clone IDs.

# %%
bcr_clones.plot_clone_distributions(mock_df,
                           heavy_clone_col='heavy_clone_single',
                           light_clone_col='light_clone_single',
                           paired_clone_col='paired_clone_single',
                           figsize=(11, 3.5),
                           title_fontsize=14,
                           label_fontsize=10)
plt.show()

# %% [markdown]
# #### Distribution of **paired** clones by **paired** V-J gene combinations - single linkage
# For each V-J heavy+light combination, plot the distribution of paired clone sizes.
# %%
bcr_clones.plot_clone_distributions_by_vj(mock_df,
                               clone_col='paired_clone_single',
                               top_x_combinations='all', # since it's a tiny dataset. Otherwise, set to a number.
                               heavy_v_gene_col=heavy_v_gene_col,
                               heavy_j_gene_col=heavy_j_gene_col,
                               light_v_gene_col=light_v_gene_col,
                               light_j_gene_col=light_j_gene_col,
                               figsize_per_row=(11, 3), # size of each row in the plot
                               title_fontsize=11,
                               label_fontsize=9, # font size of the axis labels
                               max_figure_cols=5 # number of columns in the plot
                               )
plt.show()

# %% [markdown]
# #### Distribution of **paired** clones by **heavy** V-J gene combinations - single linkage
# For each V-J heavy combination, plot the distribution of paired clone sizes.

# %%
bcr_clones.plot_clone_distributions_by_vj(mock_df,
                               clone_col='paired_clone_single',
                               top_x_combinations='all', # since it's a tiny dataset. Otherwise, set to a number.
                               heavy_v_gene_col=heavy_v_gene_col,
                               heavy_j_gene_col=heavy_j_gene_col,
                               figsize_per_row=(11, 3),
                               title_fontsize=11,
                               label_fontsize=9,
                               max_figure_cols=5)
plt.show()

# %% [markdown]
# ### Compare Clustering Methods
# 
# Let's create visualizations to compare the two clustering methods results:
# 1. Sankey diagram showing how clones (clusters) from one method map to the other
# 2. Confusion matrix showing the overlap between clustering methods clones
# 

# %%
# Create Sankey diagram to compare the two clusterings
bcr_clones.plot_sankey_compare_clusts(
                  df=mock_df,
                  cluster1_col='paired_clone_single',
                  cluster2_col='paired_clone_complete',
                  top_x_genes='all', # since it's a tiny dataset. Otherwise, set to a number.
                  title="Clone Correspondence Sankey Diagram",
                  figsize=(800, 800),
                  font_size=14,
                  node_pad=20,
                  node_thickness=25,
                  link_opacity=0.7, # opacity of the links (ribbons)
                  cluster1_name=f'Single-{single_linkage_threshold_mock}',
                  cluster2_name=f'Complete-{complete_linkage_threshold_mock}')

# %%
# Plot confusion matrix to compare the two clusterings
bcr_clones.plot_confusion_matrix_top_combinations(df=mock_df,
                                     cluster1_col='paired_clone_single',
                                     cluster2_col='paired_clone_complete',
                                     top_x_genes='all', # since it's a tiny dataset. Otherwise, set to a number.
                                     annotate_values=True, # annotate the values in the matrix
                                     figsize=(7, 6.5),
                                     cmap='cividis_r',
                                     cluster1_name=f'Single-{single_linkage_threshold_mock}',
                                     cluster2_name=f'Complete-{complete_linkage_threshold_mock}')
plt.show()

# %% [markdown]
# ### Clone-Isotype Correspondence 
# 
# Specify the colors for the isotypes

# %%
isotype_colors_dict = {'IgG': 'teal', 'IgA': 'orange', 'IgM': 'maroon'}

# %% [markdown]
# ### Clone-Isotype Correspondence 
# 
# Sankey diagram showing the relationship between clones (clusters) and isotypes

# %%
bcr_clones.plot_sankey_cluster_labels(mock_df, 'paired_clone_single', 'isotype',
                top_x_genes='all', # since it's a tiny dataset. Otherwise, set to a number.
                title="Clone-Isotype Sankey Diagram",
                figsize=(800, 800),
                font_size=14,
                node_pad=20,
                node_thickness=25,
                node_line_color="black",
                link_opacity=0.7,
                clustering_name=f'Clone (single-{single_linkage_threshold_mock})',
                labels_name="Isotype",
                label_colors_dict=isotype_colors_dict)

# %% [markdown]
# Barplot showing the top n clones and their isotypes
# 
#%%
# Plot top 10 clones split by isotype
bcr_clones.plot_top_n_clones_labels(mock_df, 'paired_clone_single', 'isotype', label_title='Isotype', 
                         n_clones=10, figsize=(9, 4), x_rotation=0, 
                         legend_order=['IgG', 'IgA', 'IgM'], label_colors_dict=isotype_colors_dict) 

# %% [markdown]
# ## Real Dataset Analysis
# 
# Now let's analyze a real dataset with paired BCR sequences (single donor, OAS database). This dataset contains:
# - Productive heavy and light chain sequences, V-J gene assignments, CDR3 sequences
# - Randomly created antigen labels for demonstration
# 
# We'll apply the same analysis pipeline, but this time we'll focus the clone analysis on the major V-J gene combinations and largest clones.

# %% [markdown]
# ### Load and Prepare Data
# 
# First, we load the real dataset and prepare it for analysis:
# 1. Filter for productive sequences, remove duplicates (by V-J genes and CDR3 nucleotide sequences)
# 2. Generate random antigen labels for demonstration
# 3. Process gene names to remove allele information, for the clone assignment

# %%
print("\nAnalyzing a real dataset:")
print("-" * 100)

# Read the real dataset
paired_data_link = 'https://www.dropbox.com/scl/fi/7kjvhm03wya3pveepbj1g/paired_BCR_f_OAS_run_1287204.csv?rlkey=91r05xupuoad6mk4w6a7ajyys&e=1&dl=1'
df_paired = pd.read_csv(paired_data_link, skiprows=1)

# Drop non-productive sequences, make sure no duplicate indexes
df_paired = df_paired[df_paired['productive_heavy'] == 'T']
df_paired = df_paired[df_paired['productive_light'] == 'T']
assert df_paired.index.is_unique, "Dataframe indexes are not unique"

print('Number of productive sequences in the dataset: ', len(df_paired))

# Drop duplicated by sequence column
df_paired = df_paired.drop_duplicates(subset=['sequence_heavy', 'sequence_light'])
print('Number of sequences in the dataset after dropping duplicates (by sequence_heavy, sequence_light): ', len(df_paired))

# Create gene columns with no alleles
df_paired['v_gene_heavy'] = df_paired['v_call_heavy'].str.split('*').str[0]
df_paired['j_gene_heavy'] = df_paired['j_call_heavy'].str.split('*').str[0]
df_paired['v_gene_light'] = df_paired['v_call_light'].str.split('*').str[0]
df_paired['j_gene_light'] = df_paired['j_call_light'].str.split('*').str[0]

# Generate random antigen labels
df_paired['antigen'] = np.random.choice(["Virus1", "Virus2", "Virus3", "Unknown"], 
                                        size=len(df_paired), p=[0.45, 0.3, 0.2, 0.05])

# %% [markdown]
# ### Define Gene & CDR3 Column Names
# 
# Define the column names used in the dataframe.

# %%
# Define gene column names for the analysis
heavy_v_gene_col = 'v_gene_heavy'
heavy_j_gene_col = 'j_gene_heavy'
heavy_cdr3_col = 'cdr3_aa_heavy'
light_v_gene_col = 'v_gene_light'
light_j_gene_col = 'j_gene_light'
light_cdr3_col = 'cdr3_aa_light'

# %%
# Define identity thresholds for different clustering methods
single_linkage_threshold_paired = 0.90
complete_linkage_threshold_paired = 0.85

# %% [markdown]
# ### Distribution of V-J Gene Combinations
# 
# Let's have a look at the overall distribution of the V-J gene combinations in the dataset.

# %%
###### Number of V-J genes combinations in the data
gene_combinations = bcr_clones.analyze_vj_combinations(df_paired,
                          heavy_v_gene_col=heavy_v_gene_col,
                          heavy_j_gene_col=heavy_j_gene_col,
                          light_v_gene_col=light_v_gene_col,
                          light_j_gene_col=light_j_gene_col,
                          print_top_x_genes=5, # number of top V-J combinations to print to console
                          print_results=True, # print the results to console
                          plot_distribution=True,
                          log_scale_paired=True)

# %% [markdown]
# ### Assign Clones
# 
# Now let's assign clones using different clustering methods:
# 1. Complete linkage with {complete_linkage_threshold_paired} identity threshold
# 2. Single linkage with {single_linkage_threshold_paired} identity threshold
# 

# %%
# Run clone assignment - complete linkage
print(f"Running clone assignment - complete linkage, identity threshold {complete_linkage_threshold_paired}")
df_paired = bcr_clones.assign_clones(
    df_paired,
    heavy_v_gene_col=heavy_v_gene_col,
    heavy_j_gene_col=heavy_j_gene_col,
    heavy_cdr3_col=heavy_cdr3_col,
    light_v_gene_col=light_v_gene_col,
    light_j_gene_col=light_j_gene_col,
    light_cdr3_col=light_cdr3_col,
    identity_threshold=complete_linkage_threshold_paired,
    linkage_method='complete',
    heavy_clone_output_col_name='heavy_clone_id_complete',
    light_clone_output_col_name='light_clone_id_complete',
    paired_clone_output_col_name='paired_clone_id_complete',
    verbose=False # True:print the progress for each V-J-CDR3length group to console
)

# %%
# Run clone assignment - single linkage
print(f"Running clone assignment - single linkage, identity threshold {single_linkage_threshold_paired}")
df_paired = bcr_clones.assign_clones(
    df_paired,
    heavy_v_gene_col=heavy_v_gene_col,
    heavy_j_gene_col=heavy_j_gene_col,
    heavy_cdr3_col=heavy_cdr3_col,
    light_v_gene_col=light_v_gene_col,
    light_j_gene_col=light_j_gene_col,
    light_cdr3_col=light_cdr3_col,
    identity_threshold=single_linkage_threshold_paired,
    linkage_method='single',
    heavy_clone_output_col_name='heavy_clone_id_single',
    light_clone_output_col_name='light_clone_id_single',
    paired_clone_output_col_name='paired_clone_id_single',
    verbose=False # True:print the progress for each V-J-CDR3length group to console
)

# %% [markdown]
# ### Visualize Clone Distributions
# 
# %% [markdown]
# #### Overall clone size distribution
# Number of clones by their size for heavy, light and paired clone IDs.
# %%
bcr_clones.plot_clone_distributions(df_paired,
                           heavy_clone_col='heavy_clone_id_complete',
                           light_clone_col='light_clone_id_complete',
                           paired_clone_col='paired_clone_id_complete',
                           figsize=(11, 4),
                           title_fontsize=14,
                           label_fontsize=10,
                           log_scale_paired=True, log_scale_heavy=True, log_scale_light=True)

# %% [markdown]
# #### Distribution of **paired** clones by top 15 **paired** V-J gene combinations (ranked by clone size)
# Rank the paired V-J combinations by clone size (combinations with the largest clones are at the top), and show the top 15.
# 
# Complete linkage
# %%
bcr_clones.plot_clone_distributions_by_vj(df_paired,
                               clone_col='paired_clone_id_complete', # use the paired clone IDs
                               selection_criteria='clone_size',
                               top_x_combinations=15,
                               heavy_v_gene_col=heavy_v_gene_col,
                               heavy_j_gene_col=heavy_j_gene_col,
                               light_v_gene_col=light_v_gene_col,
                               light_j_gene_col=light_j_gene_col,
                               figsize_per_row=(11, 2.5),
                               title_fontsize=11,
                               label_fontsize=9,
                               log_scale=False,
                               max_figure_cols=5)

# %% [markdown]
# #### Distribution of **paired** clones by top 15 **heavy** V-J gene combinations (ranked by frequency)
# Rank the heavy V-J combinations by their frequency, and show the top 15.
#
# Complete linkage

# %%
bcr_clones.plot_clone_distributions_by_vj(df_paired,
                               clone_col='paired_clone_id_complete',
                               selection_criteria='frequency',
                               top_x_combinations=15,
                               heavy_v_gene_col=heavy_v_gene_col,
                               heavy_j_gene_col=heavy_j_gene_col,
                               figsize_per_row=(11, 2.5),
                               title_fontsize=11,
                               label_fontsize=9,
                               log_scale=False,
                               max_figure_cols=5)

# %% [markdown]
# ### Compare Clustering Methods
# 

# %%
print(f"\nComparing complete-{complete_linkage_threshold_paired} and single-{single_linkage_threshold_paired} clone assignments:")

print(f"Number of unique paired clones in complete-{complete_linkage_threshold_paired} clustering: {df_paired['paired_clone_id_complete'].nunique()}")
print(f"Number of unique paired clones in single-{single_linkage_threshold_paired} clustering: {df_paired['paired_clone_id_single'].nunique()}")

# %% [markdown]
# #### Clone Correspondence Sankey Diagram - complete vs single
#
# showing paired clones from top 4 paired V-J combinations (ranked by clone size)
# 
#
# %%
# Create Sankey diagram with V-J gene filtering
bcr_clones.plot_sankey_compare_clusts(
                  df=df_paired,
                  cluster1_col='paired_clone_id_complete',
                  cluster2_col='paired_clone_id_single',
                  selection_criteria='clone_size',
                  top_x_genes=4, 
                  heavy_v_gene_col=heavy_v_gene_col,
                  heavy_j_gene_col=heavy_j_gene_col,
                  light_v_gene_col=light_v_gene_col,
                  light_j_gene_col=light_j_gene_col, 
                  title=f"Clone Correspondence - Complete-{complete_linkage_threshold_paired} vs Single-{single_linkage_threshold_paired}",
                  figsize=(800, 800),
                  font_size=14, node_pad=20, node_thickness=25,
                  link_opacity=0.7, # opacity of the links (ribbons)
                  cluster1_name=f'Complete-{complete_linkage_threshold_paired}',
                  cluster2_name=f'Single-{single_linkage_threshold_paired}')


# %% [markdown]
# 
# Same, but filter out clones that are identical in both clusterings, with size <= 3
# 
# %%

bcr_clones.plot_sankey_compare_clusts(
                  df=df_paired,
                  cluster1_col='paired_clone_id_complete',
                  cluster2_col='paired_clone_id_single',
                  selection_criteria='clone_size',
                  top_x_genes=4, 
                  filter_clone_size_same_both_methods=3,
                  heavy_v_gene_col=heavy_v_gene_col,
                  heavy_j_gene_col=heavy_j_gene_col,
                  light_v_gene_col=light_v_gene_col,
                  light_j_gene_col=light_j_gene_col, 
                  title=f"Clone Correspondence - Complete-{complete_linkage_threshold_paired} vs Single-{single_linkage_threshold_paired}",
                  figsize=(800, 800),
                  font_size=14, node_pad=20, node_thickness=25,
                  link_opacity=0.7, # opacity of the links (ribbons)
                  cluster1_name=f'Complete-{complete_linkage_threshold_paired}',
                  cluster2_name=f'Single-{single_linkage_threshold_paired}')


# %% [markdown]
# ### Clone - Antigen Correspondence
# 
# Specify the colors for the antigens

# %%
antigen_colors_dict = {'Virus1': 'forestgreen', 'Virus2': '#89018b', 'Virus3': 'deepskyblue', 'Unknown': 'gray'}

# %% [markdown]
# #### Clone vs Antigen Sankey Diagram
# 
# Showing paired clones from top 3 paired V-J combinations (ranked by clone size)
# 
# %%
bcr_clones.plot_sankey_cluster_labels(df_paired, 'paired_clone_id_complete', 'antigen',
                selection_criteria='clone_size',
                heavy_v_gene_col=heavy_v_gene_col,
                heavy_j_gene_col=heavy_j_gene_col,
                light_v_gene_col=light_v_gene_col,
                light_j_gene_col=light_j_gene_col,
                top_x_genes=3,  
                title="Clone-Antigen Sankey Diagram",
                figsize=(800, 800),
                font_size=14,
                node_pad=20,
                node_thickness=25,
                node_line_color="black",
                link_opacity=0.7,
                clustering_name=f'Clones (complete-{complete_linkage_threshold_paired})',
                labels_name="Antigen",
                label_colors_dict=antigen_colors_dict)


# %% [markdown]
# #### Barplot of the top 40 clones and their antigens
# 
#%%
# Plot top clones split by antigen
bcr_clones.plot_top_n_clones_labels(df_paired, 'paired_clone_id_complete', 'antigen', label_title='Antigen', 
                  n_clones=40, figsize=(11, 4), legend_order=['Virus1', 'Virus2', 'Virus3', 'Unknown'],
                  label_colors_dict=antigen_colors_dict)

# %% [markdown]
# ### Analyze Specific V-J Gene Combinations
# 
# Let's analyze only sequences with a specific V-J gene combination.

# %%
#### Example plots using only sequences with a specific V-J gene combination
hv_gene = 'IGHV4-39'
hj_gene = 'IGHJ5'

print(f"\n-------- Analyzing clones only for sequences with heavy chain {hv_gene} and {hj_gene} --------")

# Filter for specific V-J combination
vj_filtered_df = df_paired[
    (df_paired[heavy_v_gene_col] == hv_gene) &
    (df_paired[heavy_j_gene_col] == hj_gene)
]

print(f"\nNumber of sequences: {len(vj_filtered_df)}")
print(f"Number of unique clones in original clustering: {vj_filtered_df['paired_clone_id_complete'].nunique()}")
print(f"Number of unique clones in new clustering: {vj_filtered_df['paired_clone_id_single'].nunique()}")

# %%
# Plot confusion matrix comparing complete and single linkage for filtered data
bcr_clones.plot_confusion_matrix_top_combinations(
    df=vj_filtered_df,
    cluster1_col='paired_clone_id_complete',
    cluster2_col='paired_clone_id_single',
    top_x_genes='all',  # Show all combinations since we pre-filtered
    annotate_values=True,  # Annotate since fewer values
    figsize=(8, 7.5),
    title=f"Confusion Matrix ({hv_gene}/{hj_gene} only)",
    cmap='cividis_r'
)

# %%
# Create Sankey diagram comparing complete and single linkage for filtered data (not showing clones that are identical in both with size <= 2)
bcr_clones.plot_sankey_compare_clusts(
    df=vj_filtered_df,
    cluster1_col='paired_clone_id_complete',
    cluster2_col='paired_clone_id_single',
    top_x_genes='all',  # Show all since pre-filtered
    filter_clone_size_same_both_methods=2,
    title=f"{hv_gene}/{hj_gene} - Complete-{complete_linkage_threshold_paired} vs Single-{single_linkage_threshold_paired}",
    figsize=(800, 800),
    font_size=12, node_pad=15, node_thickness=20,
    link_opacity=0.7,
    cluster1_name=f'Complete-{complete_linkage_threshold_paired}',
    cluster2_name=f'Single-{single_linkage_threshold_paired}'
) 

# %%
# Create Sankey diagram comparing clones and antigen for filtered data - single linkage
bcr_clones.plot_sankey_cluster_labels(vj_filtered_df, 'paired_clone_id_single', 'antigen',
                top_x_genes='all',  
                title=f"Clone-Antigen (single-{single_linkage_threshold_paired}) - {hv_gene}/{hj_gene} only",
                figsize=(800, 800), font_size=14,
                node_pad=20, node_thickness=25, node_line_color="black",
                link_opacity=0.7,
                clustering_name=f'Clone (single-{single_linkage_threshold_paired})',
                labels_name="Antigen", label_colors_dict=antigen_colors_dict)

 
# %%
# Plot top clones split by antigen - single linkage
bcr_clones.plot_top_n_clones_labels(vj_filtered_df, 'paired_clone_id_single', 'antigen', label_title='Antigen', 
                  n_clones=30, figsize=(11, 4), legend_order=['Virus1', 'Virus2', 'Virus3', 'Unknown'],
                  label_colors_dict=antigen_colors_dict) 