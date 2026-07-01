"""
Unit tests for DenseRetriever.
"""

import pytest
import numpy as np
import faiss
from unittest.mock import Mock, AsyncMock, patch
import asyncio

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Settings
from models import Chunk, SearchResult
from retriever_dense import DenseRetriever


class TestDenseRetriever:
    """Test suite for DenseRetriever."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Settings()
        settings.EMBEDDING_DIMENSION = 3
        settings.FAISS_INDEX_PATH = "test_index.index"
        return settings
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample chunks for testing."""
        return [
            Chunk(
                chunk_id="chunk_001",
                text="This is the first test chunk about banking.",
                metadata={"source": "test.txt", "page": 1},
                embedding=[0.1, 0.2, 0.3]
            ),
            Chunk(
                chunk_id="chunk_002",
                text="This is the second test chunk about insurance.",
                metadata={"source": "test.txt", "page": 2},
                embedding=[0.4, 0.5, 0.6]
            ),
            Chunk(
                chunk_id="chunk_003",
                text="This is the third test chunk about investments.",
                metadata={"source": "test.txt", "page": 3},
                embedding=[0.7, 0.8, 0.9]
            )
        ]
    
    @pytest.fixture
    def dense_retriever(self, mock_settings):
        """Create DenseRetriever instance."""
        with patch('retriever_dense.settings', mock_settings):
            retriever = DenseRetriever()
            return retriever
    
    def test_init(self, dense_retriever, mock_settings):
        """Test DenseRetriever initialization."""
        assert dense_retriever.index is None
        assert dense_retriever.chunks == []
        assert dense_retriever.dimension == 3
        assert dense_retriever.index_path == "test_index.index"
    
    def test_build_index(self, dense_retriever, sample_chunks):
        """Test building FAISS index."""
        dense_retriever.build_index(sample_chunks)
        
        assert dense_retriever.index is not None
        assert dense_retriever.index.ntotal == 3
        assert len(dense_retriever.chunks) == 3
        assert len(dense_retriever.chunk_id_to_idx) == 3
    
    def test_build_index_empty_chunks(self, dense_retriever):
        """Test building index with empty chunks raises error."""
        with pytest.raises(ValueError, match="Chunks list cannot be empty"):
            dense_retriever.build_index([])
    
    def test_build_index_missing_embedding(self, dense_retriever, sample_chunks):
        """Test building index with missing embedding raises error."""
        sample_chunks[0].embedding = None
        with pytest.raises(ValueError, match="has no embedding"):
            dense_retriever.build_index(sample_chunks)
    
    def test_set_chunks(self, dense_retriever, sample_chunks):
        """Test setting chunks."""
        dense_retriever.build_index(sample_chunks)
        dense_retriever.set_chunks(sample_chunks)
        
        assert len(dense_retriever.chunks) == 3
        assert dense_retriever.chunk_id_to_idx["chunk_001"] == 0
        assert dense_retriever.chunk_id_to_idx["chunk_002"] == 1
        assert dense_retriever.chunk_id_to_idx["chunk_003"] == 2
    
    @pytest.mark.asyncio
    async def test_search(self, dense_retriever, sample_chunks):
        """Test search functionality."""
        dense_retriever.build_index(sample_chunks)
        
        # Create a query embedding similar to chunk_001
        query_embedding = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        
        results = await dense_retriever.search(query_embedding, top_k=2)
        
        assert len(results) == 2
        assert results[0].chunk_id == "chunk_001"
        assert results[0].source == "dense"
        assert 0.0 <= results[0].score <= 1.0
    
    @pytest.mark.asyncio
    async def test_search_no_index(self, dense_retriever):
        """Test search without loading index raises error."""
        query_embedding = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        
        with pytest.raises(ValueError, match="FAISS index not loaded"):
            await dense_retriever.search(query_embedding)
    
    @pytest.mark.asyncio
    async def test_search_empty_embedding(self, dense_retriever, sample_chunks):
        """Test search with empty embedding raises error."""
        dense_retriever.build_index(sample_chunks)
        
        with pytest.raises(ValueError, match="Query embedding cannot be empty"):
            await dense_retriever.search(None)
    
    def test_get_chunk_by_id(self, dense_retriever, sample_chunks):
        """Test retrieving chunk by ID."""
        dense_retriever.build_index(sample_chunks)
        
        chunk = dense_retriever.get_chunk_by_id("chunk_001")
        assert chunk is not None
        assert chunk.chunk_id == "chunk_001"
        assert chunk.text == "This is the first test chunk about banking."
        
        # Test non-existent chunk
        chunk = dense_retriever.get_chunk_by_id("chunk_999")
        assert chunk is None
    
    def test_get_index_size(self, dense_retriever, sample_chunks):
        """Test getting index size."""
        assert dense_retriever.get_index_size() == 0
        
        dense_retriever.build_index(sample_chunks)
        assert dense_retriever.get_index_size() == 3
    
    def test_get_corpus_size(self, dense_retriever, sample_chunks):
        """Test getting corpus size."""
        assert dense_retriever.get_corpus_size() == 0
        
        dense_retriever.build_index(sample_chunks)
        assert dense_retriever.get_corpus_size() == 3
    
    def test_save_and_load_index(self, dense_retriever, sample_chunks, tmp_path):
        """Test saving and loading index."""
        # Build and save index
        dense_retriever.build_index(sample_chunks)
        index_path = str(tmp_path / "test_index.index")
        dense_retriever.save_index(index_path)
        
        # Load index in new retriever
        new_retriever = DenseRetriever(index_path=index_path)
        new_retriever.load_index(index_path)
        new_retriever.set_chunks(sample_chunks)
        
        assert new_retriever.get_index_size() == 3
        assert new_retriever.get_corpus_size() == 3
    
    @pytest.mark.asyncio
    async def test_close(self, dense_retriever, sample_chunks):
        """Test closing retriever."""
        dense_retriever.build_index(sample_chunks)
        await dense_retriever.close()
        
        assert dense_retriever.index is None
        assert dense_retriever.chunks == []
        assert dense_retriever.chunk_id_to_idx == {}


class TestDenseRetrieverIntegration:
    """Integration tests for DenseRetriever."""
    
    @pytest.mark.asyncio
    async def test_full_retrieval_pipeline(self):
        """Test complete retrieval pipeline."""
        # Create sample chunks with normalized embeddings
        chunks = [
            Chunk(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits.",
                metadata={"source": "banking.txt"},
                embedding=[0.9, 0.1, 0.1]  # Normalized
            ),
            Chunk(
                chunk_id="chunk_002",
                text="Insurance policies cover health and life.",
                metadata={"source": "insurance.txt"},
                embedding=[0.1, 0.9, 0.1]  # Normalized
            ),
            Chunk(
                chunk_id="chunk_003",
                text="Investment options include stocks and bonds.",
                metadata={"source": "investment.txt"},
                embedding=[0.1, 0.1, 0.9]  # Normalized
            )
        ]
        
        # Normalize embeddings
        for chunk in chunks:
            embedding = np.array(chunk.embedding, dtype=np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            chunk.embedding = embedding.tolist()
        
        # Create retriever and build index
        retriever = DenseRetriever()
        retriever.build_index(chunks)
        
        # Search for banking-related query
        query_embedding = np.array([0.9, 0.1, 0.1], dtype=np.float32)
        results = await retriever.search(query_embedding, top_k=1)
        
        assert len(results) == 1
        assert results[0].chunk_id == "chunk_001"
        assert results[0].score > 0.8  # Should be high similarity
        
        await retriever.close()