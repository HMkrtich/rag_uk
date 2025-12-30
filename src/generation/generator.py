"""
LLM generation using Ollama.
"""

import logging
from typing import List, Dict, Any
import ollama


logger = logging.getLogger(__name__)


class LLMGenerator:
    """Handles text generation using local LLM via Ollama."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the LLM generator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.model = config['llm']['model']
        self.temperature = config['llm']['temperature']
        self.max_tokens = config['llm']['max_tokens']
        
        logger.info(f"LLM generator initialized with model: {self.model}")
        
        # Test connection to Ollama
        try:
            ollama.list()
            logger.info("Successfully connected to Ollama")
        except Exception as e:
            logger.error(f"Failed to connect to Ollama: {e}")
            logger.error("Make sure Ollama is running: https://ollama.ai")
            raise
    
    def generate(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """
        Generate answer using LLM with retrieved context.
        
        Args:
            query: User query
            context_docs: Retrieved context documents
            
        Returns:
            Generated answer
        """
        # Build context from retrieved documents
        context = self._build_context(context_docs)
        
        # Create prompt
        prompt = self._create_prompt(query, context)
        
        logger.info("Generating response with LLM...")
        
        try:
            # Generate response
            response = ollama.generate(
                model=self.model,
                prompt=prompt,
                options={
                    'temperature': self.temperature,
                    'num_predict': self.max_tokens
                }
            )
            
            answer = response['response'].strip()
            logger.info("Response generated successfully")
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"I apologize, but I encountered an error while generating the response: {str(e)}"
    
    def _build_context(self, context_docs: List[Dict[str, Any]]) -> str:
        """
        Build context string from retrieved documents.
        
        Args:
            context_docs: List of retrieved documents
            
        Returns:
            Formatted context string
        """
        if not context_docs:
            return "No relevant information found."
        
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            context_parts.append(f"Document {i}:\n{doc['text']}")
        
        return "\n\n".join(context_parts)
    
    def _create_prompt(self, query: str, context: str) -> str:
        """
        Create prompt for the LLM.
        
        Args:
            query: User query
            context: Context from retrieved documents
            
        Returns:
            Formatted prompt
        """
        prompt = f"""You are a helpful movie expert assistant. Use the following information to answer the user's question about movies.

Context Information:
{context}

User Question: {query}

Instructions:
- Answer based on the context provided above
- If the context doesn't contain relevant information, say so honestly
- Be concise and informative
- Include specific details like movie titles, years, directors, or actors when relevant

Answer:"""
        
        return prompt
