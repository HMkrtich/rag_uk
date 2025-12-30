"""
Script to download movie dataset.
We'll use a sample movie dataset for demonstration.
"""

import pandas as pd
import logging
from pathlib import Path


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_sample_dataset():
    """
    Create a sample movie dataset for demonstration.
    In production, you would download from a real source like:
    - TMDB API
    - IMDB datasets
    - Kaggle datasets
    """
    movies = [
        {
            'title': 'The Shawshank Redemption',
            'year': 1994,
            'genre': 'Drama',
            'director': 'Frank Darabont',
            'cast': 'Tim Robbins, Morgan Freeman',
            'plot': 'Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency.',
            'rating': 9.3
        },
        {
            'title': 'The Godfather',
            'year': 1972,
            'genre': 'Crime, Drama',
            'director': 'Francis Ford Coppola',
            'cast': 'Marlon Brando, Al Pacino',
            'plot': 'The aging patriarch of an organized crime dynasty transfers control of his clandestine empire to his reluctant son.',
            'rating': 9.2
        },
        {
            'title': 'The Dark Knight',
            'year': 2008,
            'genre': 'Action, Crime, Drama',
            'director': 'Christopher Nolan',
            'cast': 'Christian Bale, Heath Ledger',
            'plot': 'When the menace known as the Joker emerges from his mysterious past, he wreaks havoc and chaos on the people of Gotham.',
            'rating': 9.0
        },
        {
            'title': 'Inception',
            'year': 2010,
            'genre': 'Action, Sci-Fi, Thriller',
            'director': 'Christopher Nolan',
            'cast': 'Leonardo DiCaprio, Joseph Gordon-Levitt',
            'plot': 'A thief who steals corporate secrets through the use of dream-sharing technology is given the inverse task of planting an idea.',
            'rating': 8.8
        },
        {
            'title': 'Pulp Fiction',
            'year': 1994,
            'genre': 'Crime, Drama',
            'director': 'Quentin Tarantino',
            'cast': 'John Travolta, Uma Thurman, Samuel L. Jackson',
            'plot': 'The lives of two mob hitmen, a boxer, a gangster and his wife intertwine in four tales of violence and redemption.',
            'rating': 8.9
        },
        {
            'title': 'Forrest Gump',
            'year': 1994,
            'genre': 'Drama, Romance',
            'director': 'Robert Zemeckis',
            'cast': 'Tom Hanks, Robin Wright',
            'plot': 'The presidencies of Kennedy and Johnson unfold through the perspective of an Alabama man with an IQ of 75.',
            'rating': 8.8
        },
        {
            'title': 'The Matrix',
            'year': 1999,
            'genre': 'Action, Sci-Fi',
            'director': 'Lana Wachowski, Lilly Wachowski',
            'cast': 'Keanu Reeves, Laurence Fishburne',
            'plot': 'A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers.',
            'rating': 8.7
        },
        {
            'title': 'Interstellar',
            'year': 2014,
            'genre': 'Adventure, Drama, Sci-Fi',
            'director': 'Christopher Nolan',
            'cast': 'Matthew McConaughey, Anne Hathaway',
            'plot': 'A team of explorers travel through a wormhole in space in an attempt to ensure humanity\'s survival.',
            'rating': 8.6
        },
        {
            'title': 'Parasite',
            'year': 2019,
            'genre': 'Drama, Thriller',
            'director': 'Bong Joon Ho',
            'cast': 'Song Kang-ho, Lee Sun-kyun',
            'plot': 'Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan.',
            'rating': 8.6
        },
        {
            'title': 'The Silence of the Lambs',
            'year': 1991,
            'genre': 'Crime, Drama, Thriller',
            'director': 'Jonathan Demme',
            'cast': 'Jodie Foster, Anthony Hopkins',
            'plot': 'A young FBI cadet must receive the help of an incarcerated cannibal killer to catch another serial killer.',
            'rating': 8.6
        }
    ]
    
    return pd.DataFrame(movies)


def main():
    """Main function to download/create dataset."""
    logger.info("Creating movie dataset...")
    
    # Create data directory if it doesn't exist
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    # Create sample dataset
    df = create_sample_dataset()
    
    # Save to CSV
    output_path = data_dir / "movies.csv"
    df.to_csv(output_path, index=False)
    
    logger.info(f"Dataset created successfully with {len(df)} movies")
    logger.info(f"Saved to: {output_path}")
    
    # Display sample
    print("\nSample movies:")
    print(df[['title', 'year', 'genre', 'rating']].head())


if __name__ == "__main__":
    main()
