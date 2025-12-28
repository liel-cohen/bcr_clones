"""Sequence comparison utilities for BCR clone assignment."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from typing import Union, List

def hamming_identity_fraction(seq1: str, seq2: str) -> float:
    """
    Computes the fraction of matching positions between two sequences of the same length.
    
    Args:
        seq1: First sequence
        seq2: Second sequence
        
    Returns:
        float: Fraction of matching positions (1 - Hamming distance/length)
        
    Raises:
        ValueError: If sequences have different lengths
    """
    if len(seq1) != len(seq2):
        raise ValueError("Sequences must have the same length!")
    matches = sum(a == b for a, b in zip(seq1, seq2))
    return matches / len(seq1)

def strings_to_character_arrays(strs: Union[np.ndarray, List[str], pd.Series], validate_equal_lengths: bool = True) -> np.ndarray:
    """
    Create character matrix by viewing strings as 1-character string arrays.
    
    Args:
        strs: Series of strings to convert
        validate_equal_lengths: Whether to validate that all strings have equal length
        
    Returns:
        np.ndarray: Character matrix
        
    Raises:
        ValueError: If strings have unequal lengths and validation is enabled
    """
    char_matrix = np.array(strs)
    char_matrix = (
        char_matrix.astype("bytes").view("S1").reshape((char_matrix.shape[0], -1))
    )

    if validate_equal_lengths and b"" in char_matrix:
        # Note: this won't trip up on spaces in the string, because those are " " and ASCII code 32, not "" and int code 0.
        raise ValueError("Input strings must be of equal lengths.")

    return char_matrix

def strings_to_numeric_vectors(strs: Union[np.ndarray, List[str], pd.Series], validate_equal_lengths: bool = True) -> np.ndarray:
    """
    Convert strings to numeric vectors (one entry per character).
    
    Args:
        strs: Series of strings to convert
        validate_equal_lengths: Whether to validate that all strings have equal length
        
    Returns:
        np.ndarray: Numeric matrix where each row represents a string
    """
    numeric_arr = strings_to_character_arrays(
        strs, validate_equal_lengths=validate_equal_lengths
    ).view(np.uint8)

    if 0 in numeric_arr:
        # Replace blanks (0s -- from \x00) with np.nan. Cast to float first to support np.nan
        numeric_arr = numeric_arr.astype(float)
        np.place(numeric_arr, numeric_arr == 0.0, np.nan)

    return numeric_arr

def get_condensed_hamming_distmat_pdist(seqs: Union[np.ndarray, List[str], pd.Series]) -> np.ndarray:
    """
    Calculate the hamming distance fractions between sequences.
    
    Args:
        seqs: Series of sequences to compare
        
    Returns:
        np.ndarray: Condensed distance matrix

    ------------------------------------------------------------------------------------------------------------------
    *Note to self: the hamming fraction values the scipy pdist function returns are typically smaller than the 
    get_condensed_hamming_distmat_basic_func by epsilons (numbers < 1e-15), probably due to the way 
    the pdist function is implemented using C (vs. the python code in the basic func). 
    When clustering using hierarchical linkage, this difference can cause the results to be just slightly different 
    due to the threshold for cluster assignment: clusters that are assigned the same cluster when using the basic func 
    may be split into multiple clusters when using pdist (their distances can be just epsilon below the threshold
    when using pdist, but not when using the basic func).
    This is not an issue, we just have to stick to one of the implemetations.
    But it caused me confusion when I was benchmarking and comparing results from the two functions,
    so I'm documenting the conclusions.

    """
    if isinstance(seqs, pd.Series):
        seqs_arr = seqs.values
    elif isinstance(seqs, np.ndarray) or isinstance(seqs, list):
        seqs_arr = seqs
    else:
        raise ValueError("Input must be a pandas Series, numpy array, or list")

    # convert array of strings into array of int-arrays
    sequences_as_vectors = strings_to_numeric_vectors(seqs_arr)

    # distance matrix: normalized hamming distance
    dist_mat_condensed = pdist(sequences_as_vectors, metric="hamming") 

    return dist_mat_condensed 