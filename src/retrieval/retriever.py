"""
Document retrieval from vector database.
"""

import logging
from typing import List, Dict, Any

from src.embeddings.embedding_model import EmbeddingModel
from src.indexing.vector_db import VectorDatabase


logger = logging.getLogger(__name__)


class MovieRetriever:
    """Handles retrieval of relevant documents."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the retriever.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.top_k = config['retrieval']['top_k']
        
        # Initialize embedding model
        self.embedding_model = EmbeddingModel(config['embeddings']['model'])
        
        # Initialize vector database
        self.vector_db = VectorDatabase(
            persist_directory=config['vector_db']['persist_directory'],
            collection_name=config['vector_db']['collection_name']
        )
        
        logger.info("Movie retriever initialized")
    
    def retrieve(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query string
            
        Returns:
            List of retrieved documents with metadata
        """
        logger.info(f"Retrieving documents for query: {query}")
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed_query(query)
        
        # Query vector database
        results = self.vector_db.query(
            query_embedding=query_embedding,
            n_results=self.top_k
        )
        
        # Format results
        documents = []
        if results['documents'] and len(results['documents'][0]) > 0:
            for i in range(len(results['documents'][0])):
                doc = {
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'score': 1 - results['distances'][0][i]  # Convert distance to similarity
                }
                documents.append(doc)
        
        logger.info(f"Retrieved {len(documents)} documents")
        return documents
