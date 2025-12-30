"""
Script to build and populate the vector database index.
"""

import logging
from pathlib import Path

from src.utils.config import load_config
from src.data.data_loader import MovieDataLoader
from src.embeddings.embedding_model import EmbeddingModel
from src.indexing.vector_db import VectorDatabase


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main function to build the index."""
    logger.info("Starting index building process...")
    
    # Load configuration
    config = load_config()
    
    # Load data
    data_loader = MovieDataLoader(config['data']['dataset_path'])
    df = data_loader.load_data()
    df = data_loader.preprocess(df)
    documents = data_loader.create_documents(df)
    
    # Initialize embedding model
    embedding_model = EmbeddingModel(config['embeddings']['model'])
    
    # Generate embeddings
    texts = [doc['text'] for doc in documents]
    embeddings = embedding_model.embed_texts(texts)
    
    # Initialize vector database
    vector_db = VectorDatabase(
        persist_directory=config['vector_db']['persist_directory'],
        collection_name=config['vector_db']['collection_name']
    )
    
    # Check if collection already has documents
    existing_count = vector_db.get_count()
    if existing_count > 0:
        logger.warning(f"Collection already contains {existing_count} documents")
        response = input("Do you want to delete and rebuild? (yes/no): ")
        if response.lower() == 'yes':
            vector_db.delete_collection()
            vector_db = VectorDatabase(
                persist_directory=config['vector_db']['persist_directory'],
                collection_name=config['vector_db']['collection_name']
            )
        else:
            logger.info("Keeping existing index")
            return
    
    # Add documents to vector database
    metadatas = [doc['metadata'] for doc in documents]
    ids = [f"movie_{i}" for i in range(len(documents))]
    
    vector_db.add_documents(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )
    
    logger.info(f"Index built successfully with {len(documents)} documents")
    logger.info(f"Total documents in database: {vector_db.get_count()}")


if __name__ == "__main__":
    main()
