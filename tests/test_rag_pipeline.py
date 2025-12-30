"""
Tests for the RAG pipeline.
"""

import pytest
from src.rag_pipeline import RAGPipeline
from src.utils.config import load_config


@pytest.fixture
def config():
    """Load configuration for testing."""
    return load_config()


@pytest.fixture
def rag_pipeline(config):
    """Create RAG pipeline instance."""
    return RAGPipeline(config)


def test_rag_pipeline_initialization(config):
    """Test that RAG pipeline initializes correctly."""
    pipeline = RAGPipeline(config)
    assert pipeline is not None
    assert pipeline.retriever is not None
    assert pipeline.generator is not None


def test_query_processing(rag_pipeline):
    """Test query processing."""
    query = "What movies did Christopher Nolan direct?"
    response = rag_pipeline.query(query)
    
    assert 'answer' in response
    assert 'sources' in response
    assert isinstance(response['answer'], str)
    assert isinstance(response['sources'], list)
