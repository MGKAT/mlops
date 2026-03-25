import pandas as pd
import pytest
import numpy as np
from src.preprocessing.cleaning import clean_data


def test_clean_data_standardization():
    """Vérifie que la colonne Amount est bien centrée sur 0"""
    test_df = pd.DataFrame(
        {"V1": [1.2, -0.5, 0.8], "Amount": [100.0, 500.0, 900.0], "Class": [0, 0, 1]}
    )
    cleaned_df = clean_data(test_df)
    # Vérifie que la moyenne de Amount est proche de 0 après StandardScaler
    assert np.isclose(cleaned_df["Amount"].mean(), 0, atol=1e-7)


def test_clean_data_no_nans():
    """Vérifie que clean_data supprime bien les valeurs manquantes"""
    test_df = pd.DataFrame(
        {"V1": [1.0, None, 3.0], "Amount": [100.0, 200.0, 300.0], "Class": [0, 1, 0]}
    )
    cleaned_df = clean_data(test_df)
    # Vérifie qu'il n'y a plus aucun NaN dans tout le tableau
    assert cleaned_df.isnull().sum().sum() == 0
