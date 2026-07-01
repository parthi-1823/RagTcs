"""
Unit tests for HybridRetriever.
"""

import pytest
import numpy as np
from unittest.mock import Mock, AsyncMock, patch
import asyncio
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Settings
from models import Chunk, SearchResult, RetrievalMetrics
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Retriever
from retriever_hybrid import HybridRetriever
from utils.normalization import ScoreNormalizer


class TestHybridRetriever:
    """Test suite for HybridRetriever."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Settings()
        settings.EMBEDDING_DIMENSION = 3
        settings.TOP_K = 3
        settings.THRESHOLD = 0.7
        settings.DENSE_WEIGHT = 0.7
        settings.BM25_WEIGHT = 0.3
        settings.FUSION_TYPE = "weighted"
        settings.RRF_K = 60
        settings.FAISS_INDEX_PATH = "test_index.index"
        settings.BM25_INDEX_PATH = "test_bm25.pkl"
        return settings
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample chunks for testing."""
        return [
            Chunk(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits.",
                metadata={"source": "banking.txt"},
                embedding=[0.9, 0.1, 0.1]
            ),
            Chunk(
                chunk_id="chunk_002",
                text="Insurance policies cover health and life.",
                metadata={"source": "insurance.txt"},
                embedding=[0.1, 0.9, 0.1]
            ),
            Chunk(
                chunk_id="chunk_003",
                text="Investment options include stocks and bonds.",
                metadata={"source": "investment.txt"},
                embedding=[0.1, 0.1, 0.9]
            )
        ]
    
    @pytest.fixture
    def dense_retriever(self, mock_settings):
        """Create DenseRetriever instance."""
        with patch('retriever_hybrid.settings', mock_settings):
            with patch('retriever_dense.settings', mock_settings):
                retriever = DenseRetriever()
                return retriever
    
    @pytest.fixture
    def bm25_retriever(self, mock_settings):
        """Create BM25Retriever instance."""
        with patch('retriever_hybrid.settings', mock_settings):
            with patch('retriever_bm25.settings', mock_settings):
                retriever = BM25Retriever()
                return retriever
    
    @pytest.fixture
    def hybrid_retriever(self, mock_settings, dense_retriever, bm25_retriever):
        """Create HybridRetriever instance."""
        with patch('retriever_hybrid.settings', mock_settings):
            retriever = HybridRetriever(
                dense_retriever=dense_retriever,
                bm25_retriever=bm25_retriever
            )
            return retriever
    
    def test_init(self, hybrid_retriever, mock_settings):
        """Test HybridRetriever initialization."""
        assert hybrid_retriever.dense_retriever is not None
        assert hybrid_retriever.bm25_retriever is not None
        assert hybrid_retriever.normalizer is not None
        assert hybrid_retriever.fusion_type == "weighted"
        assert hybrid_retriever.dense_weight == 0.7
        assert hybrid_retriever.bm25_weight == 0.3
    
    def test_weighted_fusion(self, hybrid_retriever):
        """Test weighted fusion strategy."""
        dense_results = [
            SearchResult(
                chunk_id="chunk_001",
                text="Banking services",
                score=0.9,
                source="dense"
            ),
            SearchResult(
                chunk_id="chunk_002",
                text="Insurance policies",
                score=0.7,
                source="dense"
            )
        ]
        
        bm25_results = [
            SearchResult(
                chunk_id="chunk_002",
                text="Insurance policies",
                score=0.8,
                source="bm25"
            ),
            SearchResult(
                chunk_id="chunk_003",
                text="Investment options",
                score=0.6,
                source="bm25"
            )
        ]
        
        fused = hybrid_retriever._weighted_fusion(dense_results, bm25_results)
        
        assert len(fused) == 3  # All unique chunks
        
        # Check chunk_001 (only in dense)
        chunk_001 = next(r for r in fused if r.chunk_id == "chunk_001")
        expected_score_001 = 0.7 * 0.9 + 0.3 * 0.0
        assert abs(chunk_001.score - expected_score_001) < 0.01
        
        # Check chunk_002 (in both)
        chunk_002 = next(r for r in fused if r.chunk_id == "chunk_002")
        expected_score_002 = 0.7 * 0.7 + 0.3 * 0.8
        assert abs(chunk_002.score - expected_score_002) < 0.01
    
    def test_reciprocal_rank_fusion(self, hybrid_retriever):
        """Test Reciprocal Rank Fusion strategy."""
        dense_results = [
            SearchResult(chunk_id="chunk_001", text="Banking", score=0.9, source="dense"),
            SearchResult(chunk_id="chunk_002", text="Insurance", score=0.7, source="dense")
        ]
        
        bm25_results = [
            SearchResult(chunk_id="chunk_002", text="Insurance", score=0.8, source="bm25"),
            SearchResult(chunk_id="chunk_003", text="Investment", score=0.6, source="bm25")
        ]
        
        hybrid_retriever.fusion_type = "rrf"
        hybrid_retriever.rrf_k = 60
        
        fused = hybrid_retriever._reciprocal_rank_fusion(dense_results, bm25_results)
        
        assert len(fused) == 3
        
        # chunk_002 appears at rank 2 in dense and rank 1 in bm25
        # RRF score = 1/(60+2) + 1/(60+1) = 0.0161 + 0.0164 = 0.0325
        chunk_002 = next(r for r in fused if r.chunk_id == "chunk_002")
        expected_score = 1.0 / (60 + 2) + 1.0 / (60 + 1)
        assert abs(chunk_002.score - expected_score) < 0.001
    
    def test_apply_threshold_filter(self, hybrid_retriever):
        """Test threshold filtering."""
        results = [
            SearchResult(chunk_id="chunk_001", text="Text 1", score=0.9, source="hybrid"),
            SearchResult(chunk_id="chunk_002", text="Text 2", score=0.6, source="hybrid"),
            SearchResult(chunk_id="chunk_003", text="Text 3", score=0.8, source="hybrid")
        ]
        
        filtered = hybrid_retriever._apply_threshold_filter(results, threshold=0.7)
        
        assert len(filtered) == 2
        assert all(result.score >= 0.7 for result in filtered)
        assert filtered[0].chunk_id == "chunk_001"  # Highest score first
    
    @pytest.mark.asyncio
    async def test_search_weighted_fusion(self, hybrid_retriever, sample_chunks, mock_settings):
        """Test search with weighted fusion."""
        # Build indices
        with patch('retriever_dense.settings', mock_settings):
            hybrid_retriever.dense_retriever.build_index(sample_chunks)
        
        with patch('retriever_bm25.settings', mock_settings):
            hybrid_retriever.bm25_retriever.build_index(sample_chunks)
        
        # Create query embedding
        query_embedding = np.array([0.9, 0.1, 0.1], dtype=np.float32)
        
        # Perform search
        results, metrics = await hybrid_retriever.search(
            query="banking loans",
            query_embedding=query_embedding,
            top_k=3,
            threshold=0.0  # Low threshold to get results
        )
        
        assert isinstance(results, list)
        assert isinstance(metrics, RetrievalMetrics)
        assert metrics.dense_results > 0
        assert metrics.bm25_results > 0
    
    @pytest.mark.asyncio
    async def test_search_rrf_fusion(self, hybrid_retriever, sample_chunks, mock_settings):
        """Test search with RRF fusion."""
        # Build indices
        with patch('retriever_dense.settings', mock_settings):
            hybrid_retriever.dense_retriever.build_index(sample_chunks)
        
        with patch('retriever_bm25.settings', mock_settings):
            hybrid_retriever.bm25_retriever.build_index(sample_chunks)
        
        # Create query embedding
        query_embedding = np.array([0.9, 0.1, 0.1], dtype=np.float32)
        
        # Perform search with RRF
        results, metrics = await hybrid_retriever.search(
            query="banking loans",
            query_embedding=query_embedding,
            top_k=3,
            threshold=0.0,
            fusion_type="rrf"
        )
        
        assert isinstance(results, list)
        assert isinstance(metrics, RetrievalMetrics)
    
    @pytest.mark.asyncio
    async def test_search_no_results_above_threshold(self, hybrid_retriever, sample_chunks, mock_settings):
        """Test search with no results above threshold."""
        # Build indices
        with patch('retriever_dense.settings', mock_settings):
            hybrid_retriever.dense_retriever.build_index(sample_chunks)
        
        with patch('retriever_bm25.settings', mock_settings):
            hybrid_retriever.bm25_retriever.build_index(sample_chunks)
        
        # Create query embedding
        query_embedding = np.array([0.1, 0.1, 0.1], dtype=np.float32)
        
        # Perform search with very high threshold
        results, metrics = await hybrid_retriever.search(
            query="unrelated query",
            query_embedding=query_embedding,
            top_k=3,
            threshold=0.99  # Very high threshold
        )
        
        # May have no results or very few
        assert isinstance(results, list)
        assert isinstance(metrics, RetrievalMetrics)
    
    def test_get_fusion_stats(self, hybrid_retriever):
        """Test getting fusion statistics."""
        stats = hybrid_retriever.get_fusion_stats()
        
        assert "fusion_type" in stats
        assert "dense_weight" in stats
        assert "bm25_weight" in stats
        assert "rrf_k" in stats
        assert stats["fusion_type"] == "weighted"
    
    @pytest.mark.asyncio
    async def test_close(self, hybrid_retriever, sample_chunks, mock_settings):
        """Test closing hybrid retriever."""
        # Build indices
        with patch('retriever_dense.settings', mock_settings):
            hybrid_retriever.dense_retriever.build_index(sample_chunks)
        
        with patch('retriever_bm25.settings', mock_settings):
            hybrid_retriever.bm25_retriever.build_index(sample_chunks)
        
        await hybrid_retriever.close()
        
        assert hybrid_retriever.dense_retriever.index is None
        assert hybrid_retriever.bm25_retriever.bm25 is None


class TestHybridRetrieverIntegration:
    """Integration tests for HybridRetriever."""
    
    @pytest.mark.asyncio
    async def test_full_hybrid_search(self):
        """Test complete hybrid search pipeline."""
        # Create sample chunks
        chunks = [
            Chunk(
                chunk_id="chunk_001",
                text="Python is a programming language used for web development and data science.",
                metadata={"source": "tech.txt"},
                embedding=[0.9, 0.1, 0.1]
            ),
            Chunk(
                chunk_id="chunk_002",
                text="Machine learning algorithms require programming knowledge.",
                metadata={"source": "tech.txt"},
                embedding=[0.8, 0.2, 0.1]
            ),
            Chunk(
                chunk_id="chunk_003",
                text="Cooking pasta requires boiling water and adding sauce.",
                metadata={"source": "food.txt"},
                embedding=[0.1, 0.1, 0.9]
            )
        ]
        
        # Normalize embeddings
        for chunk in chunks:
            embedding = np.array(chunk.embedding, dtype=np.float32)
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            chunk.embedding = embedding.tolist()
        
        # Create retrievers
        dense_retriever = DenseRetriever()
        bm25_retriever = BM25Retriever()
        
        dense_retriever.build_index(chunks)
        bm25_retriever.build_index(chunks)
        
        # Create hybrid retriever
        hybrid_retriever = HybridRetriever(
            dense_retriever=dense_retriever,
            bm25_retriever=bm25_retriever
        )
        
        # Search for programming-related query
        query_embedding = np.array([0.9, 0.1, 0.1], dtype=np.float32)
        results, metrics = await hybrid_retriever.search(
            query="Python programming",
            query_embedding=query_embedding,
            top_k=2,
            threshold=0.0
        )
        
        assert len(results) > 0
        assert metrics.dense_results > 0
        assert metrics.bm25_results > 0
        
        await hybrid_retriever.close()