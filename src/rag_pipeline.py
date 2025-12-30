"""
RAG Pipeline - Orchestrates retrieval and generation.
"""

import logging
from typing import Dict, List, Any

from src.retrieval.retriever import MovieRetriever
from src.generation.generator import LLMGenerator


logger = logging.getLogger(__name__)


class RAGPipeline:
    """Main RAG pipeline that combines retrieval and generation."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the RAG pipeline.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.retriever = MovieRetriever(config)
        self.generator = LLMGenerator(config)
        
        logger.info("RAG Pipeline initialized")
    
    def query(self, question: str) -> Dict[str, Any]:
        """
        Process a query through the RAG pipeline.
        
        Args:
            question: User question
            
        Returns:
            Dictionary containing answer and sources
        """
        logger.info(f"Processing query: {question}")
        
        # Retrieve relevant documents
        retrieved_docs = self.retriever.retrieve(question)
        
        if not retrieved_docs:
            logger.warning("No relevant documents found")
            return {
                'answer': "I couldn't find any relevant information to answer your question.",
                'sources': []
            }
        
        # Generate answer using LLM
        answer = self.generator.generate(question, retrieved_docs)
        
        # Format sources
        sources = [
            {
                'title': doc['metadata'].get('title', 'Unknown'),
                'score': doc['score']
            }
            for doc in retrieved_docs
        ]
        
        return {
            'answer': answer,
            'sources': sources
        }
