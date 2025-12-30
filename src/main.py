"""
RAG System v1 - Movie Recommendation and Information Retrieval
Main entry point for the application.
"""

import logging
from pathlib import Path

from src.utils.config import load_config
from src.retrieval.retriever import MovieRetriever
from src.generation.generator import LLMGenerator
from src.rag_pipeline import RAGPipeline


def setup_logging(log_level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('rag_system.log'),
            logging.StreamHandler()
        ]
    )


def main():
    """Main function to run the RAG system."""
    # Load configuration
    config = load_config()
    setup_logging(config['system']['log_level'])
    logger = logging.getLogger(__name__)
    
    logger.info("Initializing RAG System...")
    
    try:
        # Initialize RAG pipeline
        rag_pipeline = RAGPipeline(config)
        
        logger.info("RAG System initialized successfully!")
        logger.info("You can now ask questions about movies.")
        print("\n" + "="*50)
        print("Movie RAG System - Interactive Mode")
        print("="*50)
        print("Ask questions about movies, or type 'quit' to exit.\n")
        
        # Interactive loop
        while True:
            query = input("\nYour question: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Thank you for using the Movie RAG System!")
                break
            
            if not query:
                continue
            
            # Get response from RAG pipeline
            response = rag_pipeline.query(query)
            
            print(f"\nAnswer: {response['answer']}")
            
            if config['system']['verbose']:
                print(f"\nRetrieved {len(response['sources'])} relevant documents:")
                for i, doc in enumerate(response['sources'], 1):
                    print(f"{i}. {doc['title']} (Score: {doc['score']:.3f})")
    
    except KeyboardInterrupt:
        logger.info("\nShutting down gracefully...")
        print("\nGoodbye!")
    except Exception as e:
        logger.error(f"Error running RAG system: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
