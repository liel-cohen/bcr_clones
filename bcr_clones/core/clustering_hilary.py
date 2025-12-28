import pandas as pd
import numpy as np
from typing import Optional, List

# Lazy import for hilary - only imported when needed
def _check_hilary_installed():
    """Check if hilary is installed and raise helpful error if not."""
    try:
        from hilary.apriori import Apriori
        from hilary.utils import create_classes
        from hilary.inference import HILARy
        return Apriori, create_classes, HILARy
    except ImportError:
        raise ImportError(
            "The 'hilary' package is required to use HILARy clustering functions. "
            "Install it with: pip install bcr_clones[hilary] or pip install hilary"
        )


def validate_columns(df: pd.DataFrame, col_names: List[str], chain_type: str) -> None:
    """
    Validate that all required columns exist and contain non-empty values.
    
    Args:
        df: Input dataframe
        col_names: List of column names to validate
        chain_type: Type of chain ('heavy' or 'light')
        
    Raises:
        ValueError: If any column is missing or contains empty values
    """
    # Check if all required columns exist
    missing_cols = [col for col in col_names if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required {chain_type} chain columns: {missing_cols}")
    
    # Check for empty values
    empty_cols = []
    for col in col_names:
        if df[col].isna().any() or (df[col] == '').any():
            empty_cols.append(col)
    
    if empty_cols:
        raise ValueError(f"Empty values found in {chain_type} chain columns: {empty_cols}")


def extract_and_validate_chain_dataframe(
    df: pd.DataFrame,
    v_call_col: str,
    j_call_col: str,
    junction_col: str,
    v_sequence_alignment_col: str,
    j_sequence_alignment_col: str,
    v_germline_alignment_col: str,
    j_germline_alignment_col: str,
    chain_type: str
) -> pd.DataFrame:
    """
    Extract required columns from a dataframe and validate for NaN values.
    
    Args:
        df: Input dataframe containing all columns
        v_call_col: Column name for V gene call
        j_call_col: Column name for J gene call
        junction_col: Column name for junction nucleotide sequence
        v_sequence_alignment_col: Column name for V sequence alignment
        j_sequence_alignment_col: Column name for J sequence alignment
        v_germline_alignment_col: Column name for V germline alignment
        j_germline_alignment_col: Column name for J germline alignment
        chain_type: Type of chain ('heavy' or 'light')
        
    Returns:
        pd.DataFrame: Processed dataframe with required columns
        
    Raises:
        ValueError: If any NaN values are found in the extracted columns
    """
    # List of required columns
    required_cols = [
        v_call_col,
        j_call_col,
        junction_col,
        v_sequence_alignment_col,
        j_sequence_alignment_col,
        v_germline_alignment_col,
        j_germline_alignment_col
    ]
    
    # Validate columns
    validate_columns(df, required_cols, chain_type)
    
    # Extract required columns
    chain_df = df[['mock_index_for_hilary'] + required_cols].copy()
    
    # Rename columns to match HILARy expected names
    chain_df.rename(columns={
        'mock_index_for_hilary': 'sequence_id',
        v_call_col: 'v_call',
        j_call_col: 'j_call',
        junction_col: 'junction',
        v_sequence_alignment_col: 'v_sequence_alignment',
        j_sequence_alignment_col: 'j_sequence_alignment',
        v_germline_alignment_col: 'v_germline_alignment',
        j_germline_alignment_col: 'j_germline_alignment'
    }, inplace=True)
    
    # Set index to sequence_id
    chain_df.index = chain_df['sequence_id']
    
    return chain_df


def log_threshold_summary(apriori, logger=print):
    """
    Logs how many VJ-length classes had learned vs fallback thresholds.
    
    Args:
        apriori: The Apriori object after get_thresholds() has been called.
        logger: Logging function (e.g., print, logging.info)
    """
    classes = apriori.classes.copy()
    valid_lengths = set(apriori.lengths)

    # Identify fallback rows based on length not in supported range
    fallback_mask = ~classes["cdr3_length"].isin(valid_lengths)

    # Also catch classes with fallback thresholds based on edge-case logic (e.g., l % 3 or missing cdf)
    fallback_mask |= (classes["precise_threshold"] == classes["cdr3_length"] // 5)

    num_fallback = fallback_mask.sum()
    num_learned = len(classes) - num_fallback

    logger(f"📊 Threshold summary:")
    logger(f"  - Learned thresholds: {num_learned}")
    logger(f"  - Fallback thresholds: {num_fallback}")

    if num_fallback > 0:
        uncommon_lengths = sorted(set(classes[fallback_mask]["cdr3_length"]) - valid_lengths)
        if uncommon_lengths:
            logger(f"  - Uncommon CDR3 lengths (not in model): {uncommon_lengths}")


def assign_clones_hilary(
    df: pd.DataFrame,
    # Heavy chain columns
    heavy_v_call_col: str,
    heavy_j_call_col: str,
    heavy_junction_col: str,
    heavy_v_sequence_alignment_col: str,
    heavy_j_sequence_alignment_col: str,
    heavy_v_germline_alignment_col: str,
    heavy_j_germline_alignment_col: str,
    # Light chain columns (optional)
    light_v_call_col: Optional[str] = None,
    light_j_call_col: Optional[str] = None,
    light_junction_col: Optional[str] = None,
    light_v_sequence_alignment_col: Optional[str] = None,
    light_j_sequence_alignment_col: Optional[str] = None,
    light_v_germline_alignment_col: Optional[str] = None,
    light_j_germline_alignment_col: Optional[str] = None,
    # HILARy parameters
    hilary_model: str = 'cdr3-method', # 'cdr3-method' or 'full-method'
    precision: float = 0.99,
    sensitivity: float = 0.9,
    silent: bool = False,
    threads: int = 2,
    suffix: str = '_HILARy'
) -> pd.DataFrame:
    """
    Run HILARy clustering on heavy chain data, or for both heavy and light chains for paired analysis.
    The input dataframe must contain AIRR-formatted columns of the V and J genes, 
    junction nucleotide sequence, V and J sequence alignments, and V and J germline alignments.
    
    Args:
        df: Input dataframe containing all columns
        # Heavy chain columns
        heavy_v_call_col: Column name for heavy chain V gene call
        heavy_j_call_col: Column name for heavy chain J gene call
        heavy_junction_col: Column name for heavy chain junction nucleotide sequence
        heavy_v_sequence_alignment_col: Column name for heavy chain V sequence alignment
        heavy_j_sequence_alignment_col: Column name for heavy chain J sequence alignment
        heavy_v_germline_alignment_col: Column name for heavy chain V germline alignment
        heavy_j_germline_alignment_col: Column name for heavy chain J germline alignment
        # Light chain columns (optional)
        light_v_call_col: Column name for light chain V gene call
        light_j_call_col: Column name for light chain J gene call
        light_junction_col: Column name for light chain junction nucleotide sequence
        light_v_sequence_alignment_col: Column name for light chain V sequence alignment
        light_j_sequence_alignment_col: Column name for light chain J sequence alignment
        light_v_germline_alignment_col: Column name for light chain V germline alignment
        light_j_germline_alignment_col: Column name for light chain J germline alignment
        # HILARy parameters
        hilary_model: Model to use for clustering ('cdr3-method' or 'full-method')
        precision: Precision threshold for clustering (default: 0.99)
        sensitivity: Sensitivity threshold for clustering (default: 0.9)
        silent: Whether to suppress hilary packageprogress output (default: False)
        threads: Number of threads to use (default: 2)
        suffix: Suffix to add to the hilary clone_id column (default: '_hilary')
        
    Returns:
        pd.DataFrame: Original dataframe with added clone_id column(s)
        
    Raises:
        ValueError: If any required column is missing or contains empty values
        ImportError: If hilary package is not installed
    """
    # Check if hilary is installed and import it
    Apriori, create_classes, HILARy = _check_hilary_installed()
    
    ##### Preprocess input #####
    # Create a copy of the input dataframe to avoid modifying it
    df = df.copy()
    df['mock_index_for_hilary'] = [f'ind_{i}' for i in range(len(df))]

    # Define light chain columns
    light_cols = [
        light_v_call_col, light_j_call_col, light_junction_col,
        light_v_sequence_alignment_col, light_j_sequence_alignment_col,
        light_v_germline_alignment_col, light_j_germline_alignment_col
    ]
    
    # Check if any light chain column is provided
    if any(col is not None for col in light_cols):
        if any(col is None for col in light_cols):
            raise ValueError("If any light chain column is provided, all light chain columns must be provided")
    
    # Extract and validate heavy chain dataframe
    df_heavy = extract_and_validate_chain_dataframe(
        df=df,
        v_call_col=heavy_v_call_col,
        j_call_col=heavy_j_call_col,
        junction_col=heavy_junction_col,
        v_sequence_alignment_col=heavy_v_sequence_alignment_col,
        j_sequence_alignment_col=heavy_j_sequence_alignment_col,
        v_germline_alignment_col=heavy_v_germline_alignment_col,
        j_germline_alignment_col=heavy_j_germline_alignment_col,
        chain_type='heavy'
    )
    
    # Extract and validate light chain dataframe if provided
    df_light = None
    if all(col is not None for col in light_cols):
        df_light = extract_and_validate_chain_dataframe(
            df=df,
            v_call_col=light_v_call_col,
            j_call_col=light_j_call_col,
            junction_col=light_junction_col,
            v_sequence_alignment_col=light_v_sequence_alignment_col,
            j_sequence_alignment_col=light_j_sequence_alignment_col,
            v_germline_alignment_col=light_v_germline_alignment_col,
            j_germline_alignment_col=light_j_germline_alignment_col,
            chain_type='light'
        )
        assert df_heavy.index.equals(df_light.index), "Heavy and light chain dataframes dont have the same index - check why"
    
    paired = df_light is not None

    # Set parameters based on whether light chain data is provided
    if paired:
        xy_threshold = 4
        lengths = np.arange(57, 144 + 3, 3).astype(int)
    else:
        xy_threshold = 0
        lengths = np.arange(15, 81 + 3, 3).astype(int)

    ##### Run HILARy #####
    print(f'Running HILARy {hilary_model}, {"paired" if paired else "single"}-chain mode')
    
    # Create apriori object
    apriori = Apriori(
        precision=precision,
        sensitivity=sensitivity,
        paired=df_light is not None,
        lengths=lengths,
        silent=silent,
        threads=threads
    )
    
    # Preprocess data
    df_processed = apriori.preprocess(df=df_heavy, df_kappa=df_light)
    
    # Create VJl classes
    apriori.classes = create_classes(df_processed)

    if apriori.classes["pair_count"].sum() == 0:
        print("⚠️ Warning: No VJ-length classes had ≥2 sequences. Thresholds are not learned from data, only fallback thresholds will be used.")
    
    # Infer histogram, parameters rho and mu, and sensitivity & precision thresholds
    apriori.get_histograms(df_processed)
    apriori.get_parameters()
    apriori.get_thresholds()

    log_threshold_summary(apriori)
    
    # Create hilary object and compute clusters
    hilary = HILARy(apriori, df=df_processed)
    dataframe_cdr3 = hilary.compute_prec_sens_clusters(df=df_processed)
    
    if hilary_model == 'full-method':
        # Infer clonal families
        hilary.get_xy_thresholds(df=dataframe_cdr3)
        hilary.classes["xy_threshold"] = hilary.classes["xy_threshold"] + xy_threshold
        
        dataframe_inferred = hilary.infer(df=dataframe_cdr3)
    elif hilary_model == 'cdr3-method':
        dataframe_inferred = dataframe_cdr3
        dataframe_inferred['clone_id'] = dataframe_cdr3["precise_cluster"]
    else:
        raise ValueError(f"Invalid hilary_model: {hilary_model}. Must be 'cdr3-method' or 'full-method'.")

    ##### Add clone_id to original dataframe, check it and return #####

    # Determine clone_id column name, and rename it
    suffix = f'_{suffix}' if suffix[0] != '_' else suffix
    clone_id_col = f"clone_id{suffix}"
    
    dataframe_inferred = dataframe_inferred.rename(columns={'clone_id': clone_id_col,
                                                            'sequence_id': 'mock_index_for_hilary'})

    # Add clone_id to original dataframe based on mock_index_for_hilary
    df = df.merge(
        dataframe_inferred[['mock_index_for_hilary', clone_id_col]],
        on='mock_index_for_hilary',
        how='left',
        suffixes=('', '_2')
    )
    if clone_id_col + '_2' in df.columns:
        print(f"*Warning: added column {clone_id_col + '_2'}, {clone_id_col} already exists.")
    
    # Drop mock_index_for_hilary column
    df = df.drop(columns=['mock_index_for_hilary'])
    
    # Check for missing clone IDs
    missing_clones = df[clone_id_col].isna().sum()
    if missing_clones > 0:
        print(f"Warning: {missing_clones} sequences were not assigned a clone ID!")
    
    return df


def assign_clones_hilary_by_donor(
    df: pd.DataFrame,
    donor_col: str,
    # Heavy chain columns
    heavy_v_call_col: str,
    heavy_j_call_col: str,
    heavy_junction_col: str,
    heavy_v_sequence_alignment_col: str,
    heavy_j_sequence_alignment_col: str,
    heavy_v_germline_alignment_col: str,
    heavy_j_germline_alignment_col: str,
    # Light chain columns (optional)
    light_v_call_col: Optional[str] = None,
    light_j_call_col: Optional[str] = None,
    light_junction_col: Optional[str] = None,
    light_v_sequence_alignment_col: Optional[str] = None,
    light_j_sequence_alignment_col: Optional[str] = None,
    light_v_germline_alignment_col: Optional[str] = None,
    light_j_germline_alignment_col: Optional[str] = None,
    # HILARy parameters
    hilary_model: str = 'cdr3-method',
    precision: float = 0.99,
    sensitivity: float = 0.9,
    silent: bool = False,
    threads: int = 2,
    suffix: str = '_HILARy'
) -> pd.DataFrame:
    """
    Run HILARy clustering on BCR sequences separately for each donor, then combines results.
    Handles both single-chain and paired-chain cases.
    The input dataframe must contain AIRR-formatted columns of the V and J genes, 
    junction nucleotide sequence, V and J sequence alignments, and V and J germline alignments.
    
    Args:
        df: Input dataframe containing all columns
        donor_col: Column name containing donor identifiers
        # Heavy chain columns
        heavy_v_call_col: Column name for heavy chain V gene call
        heavy_j_call_col: Column name for heavy chain J gene call
        heavy_junction_col: Column name for heavy chain junction nucleotide sequence
        heavy_v_sequence_alignment_col: Column name for heavy chain V sequence alignment
        heavy_j_sequence_alignment_col: Column name for heavy chain J sequence alignment
        heavy_v_germline_alignment_col: Column name for heavy chain V germline alignment
        heavy_j_germline_alignment_col: Column name for heavy chain J germline alignment
        # Light chain columns (optional)
        light_v_call_col: Column name for light chain V gene call
        light_j_call_col: Column name for light chain J gene call
        light_junction_col: Column name for light chain junction nucleotide sequence
        light_v_sequence_alignment_col: Column name for light chain V sequence alignment
        light_j_sequence_alignment_col: Column name for light chain J sequence alignment
        light_v_germline_alignment_col: Column name for light chain V germline alignment
        light_j_germline_alignment_col: Column name for light chain J germline alignment
        # HILARy parameters
        hilary_model: Model to use for clustering ('cdr3-method' or 'full-method')
        precision: Precision threshold for clustering (default: 0.99)
        sensitivity: Sensitivity threshold for clustering (default: 0.9)
        silent: Whether to suppress hilary package progress output (default: False)
        threads: Number of threads to use (default: 2)
        suffix: Suffix to add to the hilary clone_id column (default: '_hilary')
        
    Returns:
        pd.DataFrame: Original dataframe with added clone_id column(s), maintaining original row order.
        Clone IDs are prefixed with donor identifiers to ensure uniqueness across donors.
        
    Raises:
        ValueError: If any required column is missing or contains empty values
        ImportError: If hilary package is not installed
    """
    # Check if hilary is installed (will raise ImportError if not)
    _check_hilary_installed()
    
    assert df[donor_col].isna().sum() == 0, f"Error: Donor column contains NaN values. Please ensure all rows have a valid donor identifier."
    
    # Create a copy to avoid modifying the original
    df = df.copy()
    
    # Store original index to maintain row order
    original_index = df.index
    
    # Determine the final clone_id column name
    suffix = f'_{suffix}' if suffix[0] != '_' else suffix
    clone_id_col = f"clone_id{suffix}"
    
    # Initialize output column with NaN
    df[clone_id_col] = np.nan
    
    # Process each donor separately
    for donor in df[donor_col].unique():
        print(f"\n----- Running HILARy for donor: {donor} -----")
        
        # Get donor-specific data
        donor_mask = df[donor_col] == donor
        donor_df = df[donor_mask].copy()
        
        # Create donor-specific suffix to ensure unique clone IDs across donors
        donor_suffix = f"{suffix}_{donor}"
        
        # Process this donor's data
        donor_df = assign_clones_hilary(
            df=donor_df,
            heavy_v_call_col=heavy_v_call_col,
            heavy_j_call_col=heavy_j_call_col,
            heavy_junction_col=heavy_junction_col,
            heavy_v_sequence_alignment_col=heavy_v_sequence_alignment_col,
            heavy_j_sequence_alignment_col=heavy_j_sequence_alignment_col,
            heavy_v_germline_alignment_col=heavy_v_germline_alignment_col,
            heavy_j_germline_alignment_col=heavy_j_germline_alignment_col,
            light_v_call_col=light_v_call_col,
            light_j_call_col=light_j_call_col,
            light_junction_col=light_junction_col,
            light_v_sequence_alignment_col=light_v_sequence_alignment_col,
            light_j_sequence_alignment_col=light_j_sequence_alignment_col,
            light_v_germline_alignment_col=light_v_germline_alignment_col,
            light_j_germline_alignment_col=light_j_germline_alignment_col,
            hilary_model=hilary_model,
            precision=precision,
            sensitivity=sensitivity,
            silent=silent,
            threads=threads,
            suffix=donor_suffix # TODO change to prefix?
        )
        
        # The donor-specific column name that was created
        donor_clone_id_col = f"clone_id{donor_suffix}"
        
        # Update the clone column in the original DataFrame
        df.loc[donor_mask, clone_id_col] = donor_df[donor_clone_id_col]
    
    # Restore original index order
    df = df.loc[original_index]

    print(f"\n----- Done running HILARy for all donors -----")
    
    return df 