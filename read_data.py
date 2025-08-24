import numpy as np
from ucimlrepo import fetch_ucirepo 

def read_data(): 
    """
    Load the UCI Real Estate Valuation dataset (id=477).

    Args:
        as_numpy (bool): If True, return NumPy arrays; otherwise return DataFrames.

    Returns:
        X, y, name_x, name_y:
            - X: (n_samples, n_features)
            - y: (n_samples, 1)
            - name_x: list[str] with feature names
            - name_y: list[str] with target name(s)
    """
    real_estate_valuation = fetch_ucirepo(id=477) 
    x = real_estate_valuation.data.features
    y = real_estate_valuation.data.targets

    return x, y
    