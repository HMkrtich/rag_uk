"""
Data loading and preprocessing for movie dataset.
"""

import pandas as pd
import logging
from pathlib import Path
from typing import List, Dict, Any


logger = logging.getLogger(__name__)


class MovieDataLoader:
    """Handles loading and preprocessing of movie dataset."""
    
    def __init__(self, dataset_path: str):
        """
        Initialize the data loader.
        
        Args:
            dataset_path: Path to the movie dataset CSV file
        """
        self.dataset_path = Path(dataset_path)
    
    def load_data(self) -> pd.DataFrame:
        """
        Load movie dataset from CSV.
        
        Returns:
            DataFrame containing movie data
        """
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.dataset_path}")
        
        logger.info(f"Loading dataset from {self.dataset_path}")
        df = pd.read_csv(self.dataset_path)
        logger.info(f"Loaded {len(df)} movies")
        
        return df
    
    def preprocess(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Preprocess the movie dataset.
        
        Args:
            df: Raw movie dataframe
            
        Returns:
            Preprocessed dataframe
        """
        logger.info("Preprocessing dataset...")
        
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        df = df.fillna('')
        
        logger.info(f"Preprocessing complete. {len(df)} movies remaining")
        
        return df
    
    def create_documents(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Convert dataframe rows to document format for indexing.
        
        Args:
            df: Preprocessed dataframe
            
        Returns:
            List of document dictionaries
        """
        documents = []
        
        for idx, row in df.iterrows():
            # Create a rich text representation of the movie
            text = self._create_movie_text(row)
            
            doc = {
                'text': text,
                'metadata': {
                    'title': row.get('title', ''),
                    'year': row.get('year', ''),
                    'genre': row.get('genre', ''),
                    'director': row.get('director', ''),
                    'cast': row.get('cast', ''),
                    'rating': row.get('rating', ''),
                    'id': idx
                }
            }
            documents.append(doc)
        
        logger.info(f"Created {len(documents)} documents")
        return documents
    
    def _create_movie_text(self, row: pd.Series) -> str:
        """
        Create a text representation of a movie for embedding.
        
        Args:
            row: DataFrame row containing movie information
            
        Returns:
            Text representation of the movie
        """
        parts = []
        
        if 'title' in row and row['title']:
            parts.append(f"Title: {row['title']}")
        
        if 'year' in row and row['year']:
            parts.append(f"Year: {row['year']}")
        
        if 'genre' in row and row['genre']:
            parts.append(f"Genre: {row['genre']}")
        
        if 'director' in row and row['director']:
            parts.append(f"Director: {row['director']}")
        
        if 'cast' in row and row['cast']:
            parts.append(f"Cast: {row['cast']}")
        
        if 'plot' in row and row['plot']:
            parts.append(f"Plot: {row['plot']}")
        
        if 'rating' in row and row['rating']:
            parts.append(f"Rating: {row['rating']}")
        
        return ". ".join(parts)
