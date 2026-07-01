"""
Unit tests for BM25Retriever.
"""

import pytest
import numpy as np
from unittest.mock import Mock, AsyncMock, patch
import asyncio
import pickle
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Settings
from models import Chunk, SearchResult
from retriever_bm25 import BM25Retriever


class TestBM25Retriever:
    """Test suite for BM25Retriever."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Settings()
        settings.BM25_INDEX_PATH = "test_bm25_index.pkl"
        return settings
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample chunks for testing."""
        return [
            Chunk(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits for customers.",
                metadata={"source": "banking.txt", "page": 1}
            ),
            Chunk(
                chunk_id="chunk_002",
                text="Insurance policies cover health and life insurance needs.",
                metadata={"source": "insurance.txt", "page": 2}
            ),
            Chunk(
                chunk_id="chunk_003",
                text="Investment options include stocks bonds and mutual funds.",
                metadata={"source": "investment.txt", "page": 3}
            )
        ]
    
    @pytest.fixture
    def bm25_retriever(self, mock_settings):
        """Create BM25Retriever instance."""
        with patch('retriever_bm25.settings', mock_settings):
            retriever = BM25Retriever()
            return retriever
    
    def test_init(self, bm25_retriever, mock_settings):
        """Test BM25Retriever initialization."""
        assert bm25_retriever.bm25 is None
        assert bm25_retriever.chunks == []
        assert bm25_retriever.k1 == 1.5
        assert bm25_retriever.b == 0.75
    
    def test_build_index(self, bm25_retriever, sample_chunks):
        """Test building BM25 index."""
        bm25_retriever.build_index(sample_chunks)
        
        assert bm25_retriever.bm25 is not None
        assert len(bm25_retriever.chunks) == 3
        assert len(bm25_retriever.chunk_id_to_idx) == 3
    
    def test_build_index_empty_chunks(self, bm25_retriever):
        """Test building index with empty chunks raises error."""
        with pytest.raises(ValueError, match="Chunks list cannot be empty"):
            bm25_retriever.build_index([])
    
    def test_tokenize(self, bm25_retriever):
        """Test text tokenization."""
        text = "Banking services include loans and deposits!"
        tokens = bm25_retriever._tokenize(text)
        
        assert isinstance(tokens, list)
        assert len(tokens) > 0
        assert all(isinstance(token, str) for token in tokens)
        assert "banking" in tokens
        assert "services" in tokens
        assert "loans" in tokens
    
    def test_tokenize_empty_text(self, bm25_retriever):
        """Test tokenizing empty text."""
        tokens = bm25_retriever._tokenize("")
        assert tokens == []
    
    def test_tokenize_punctuation(self, bm25_retriever):
        """Test tokenization removes punctuation."""
        text = "Hello, World! How are you?"
        tokens = bm25_retriever._tokenize(text)
        
        assert "," not in tokens
        assert "!" not in tokens
        assert "?" not in tokens
        assert "hello" in tokens
        assert "world" in tokens
    
    @pytest.mark.asyncio
    async def test_search(self, bm25_retriever, sample_chunks):
        """Test search functionality."""
        bm25_retriever.build_index(sample_chunks)
        
        # Search for banking-related query
        query = "banking loans deposits"
        results = await bm25_retriever.search(query, top_k=2)
        
        assert len(results) <= 2
        assert all(result.source == "bm25" for result in results)
        assert all(result.chunk_id in ["chunk_001", "chunk_002", "chunk_003"] for result in results)
    
    @pytest.mark.asyncio
    async def test_search_no_index(self, bm25_retriever):
        """Test search without building index raises error."""
        with pytest.raises(ValueError, match="BM25 index not loaded"):
            await bm25_retriever.search("banking")
    
    @pytest.mark.asyncio
    async def test_search_empty_query(self, bm25_retriever, sample_chunks):
        """Test search with empty query raises error."""
        bm25_retriever.build_index(sample_chunks)
        
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await bm25_retriever.search("")
    
    @pytest.mark.asyncio
    async def test_search_relevance(self, bm25_retriever, sample_chunks):
        """Test search returns relevant results."""
        bm25_retriever.build_index(sample_chunks)
        
        # Search for banking
        results = await bm25_retriever.search("banking loans", top_k=1)
        
        assert len(results) >= 1
        # The banking chunk should be most relevant
        assert results[0].chunk_id == "chunk_001"
        assert results[0].score > 0
    
    def test_get_chunk_by_id(self, bm25_retriever, sample_chunks):
        """Test retrieving chunk by ID."""
        bm25_retriever.build_index(sample_chunks)
        
        chunk = bm25_retriever.get_chunk_by_id("chunk_001")
        assert chunk is not None
        assert chunk.chunk_id == "chunk_001"
        
        # Test non-existent chunk
        chunk = bm25_retriever.get_chunk_by_id("chunk_999")
        assert chunk is None
    
    def test_get_corpus_size(self, bm25_retriever, sample_chunks):
        """Test getting corpus size."""
        assert bm25_retriever.get_corpus_size() == 0
        
        bm25_retriever.build_index(sample_chunks)
        assert bm25_retriever.get_corpus_size() == 3
    
    def test_get_avg_document_length(self, bm25_retriever, sample_chunks):
        """Test getting average document length."""
        assert bm25_retriever.get_avg_document_length() == 0.0
        
        bm25_retriever.build_index(sample_chunks)
        avg_length = bm25_retriever.get_avg_document_length()
        assert avg_length > 0
    
    def test_get_vocabulary_size(self, bm25_retriever, sample_chunks):
        """Test getting vocabulary size."""
        assert bm25_retriever.get_vocabulary_size() == 0
        
        bm25_retriever.build_index(sample_chunks)
        vocab_size = bm25_retriever.get_vocabulary_size()
        assert vocab_size > 0
    
    def test_save_and_load_index(self, bm25_retriever, sample_chunks, tmp_path):
        """Test saving and loading index."""
        # Build and save index
        bm25_retriever.build_index(sample_chunks)
        index_path = str(tmp_path / "test_bm25.pkl")
        bm25_retriever.save_index(index_path)
        
        # Load index in new retriever
        new_retriever = BM25Retriever(index_path=index_path)
        new_retriever.load_index(index_path)
        
        assert new_retriever.get_corpus_size() == 3
        assert new_retriever.bm25 is not None
    
    @pytest.mark.asyncio
    async def test_close(self, bm25_retriever, sample_chunks):
        """Test closing retriever."""
        bm25_retriever.build_index(sample_chunks)
        await bm25_retriever.close()
        
        assert bm25_retriever.bm25 is None
        assert bm25_retriever.chunks == []


class TestBM25RetrieverIntegration:
    """Integration tests for BM25Retriever."""
    
    @pytest.mark.asyncio
    async def test_full_retrieval_pipeline(self):
        """Test complete retrieval pipeline."""
        chunks = [
            Chunk(
                chunk_id="chunk_001",
                text="Python programming language is widely used for machine learning and data science applications.",
                metadata={"source": "tech.txt"}
            ),
            Chunk(
                chunk_id="chunk_002",
                text="Java is a popular programming language for enterprise applications and Android development.",
                metadata={"source": "tech.txt"}
            ),
            Chunk(
                chunk_id="chunk_003",
                text="Cooking recipes include pasta pizza and salad preparations.",
                metadata={"source": "food.txt"}
            )
        ]
        
        # Create retriever and build index
        retriever = BM25Retriever()
        retriever.build_index(chunks)
        
        # Search for programming-related query
        query = "Python programming machine learning"
        results = await retriever.search(query, top_k=1)
        
        assert len(results) >= 1
        assert results[0].chunk_id == "chunk_001"
        assert results[0].score > 0
        
        await retriever.close()
    
    @pytest.mark.asyncio
    async def test_multiple_query_terms(self):
        """Test search with multiple query terms."""
        chunks = [
            Chunk(
                chunk_id="chunk_001",
                text="The quick brown fox jumps over the lazy dog.",
                metadata={"source": "test.txt"}
            ),
            Chunk(
                chunk_id="chunk_002",
                text="A fast brown fox leaps over a sleepy dog.",
                metadata={"source": "test.txt"}
            ),
            Chunk(
                chunk_id="chunk_003",
                text="The cat sat on the mat.",
                metadata={"source": "test.txt"}
            )
        ]
        
        retriever = BM25Retriever()
        retriever.build_index(chunks)
        
        # Search with multiple terms
        query = "quick brown fox"
        results = await retriever.search(query, top_k=2)
        
        assert len(results) >= 1
        # Should return fox-related chunks
        assert any("fox" in result.text.lower() for result in results)
        
        await retriever.close()