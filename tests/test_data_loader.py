"""
Tests for data loading.
"""

import pytest
import pandas as pd
from src.data.data_loader import MovieDataLoader


def test_create_movie_text():
    """Test movie text creation."""
    loader = MovieDataLoader("data/movies.csv")
    
    test_row = pd.Series({
        'title': 'Test Movie',
        'year': 2024,
        'genre': 'Action',
        'director': 'Test Director',
        'cast': 'Actor 1, Actor 2',
        'rating': 8.5
    })
    
    text = loader._create_movie_text(test_row)
    
    assert 'Test Movie' in text
    assert '2024' in text
    assert 'Action' in text
    assert 'Test Director' in text
