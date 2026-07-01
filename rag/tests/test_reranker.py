"""
Unit tests for CohereReRanker.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Settings
from models import SearchResult, RerankResponse
from reranker import CohereReRanker


class TestCohereReRanker:
    """Test suite for CohereReRanker."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Settings()
        settings.COHERE_API_KEY = "test_api_key"
        settings.RERANK_MODEL = "cohere-rerank-v3.5"
        settings.RERANK_TOP_N = 3
        settings.RERANK_TIMEOUT = 30
        return settings
    
    @pytest.fixture
    def sample_documents(self):
        """Create sample documents for testing."""
        return [
            SearchResult(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits.",
                score=0.9,
                source="dense",
                metadata={"source": "banking.txt"}
            ),
            SearchResult(
                chunk_id="chunk_002",
                text="Insurance policies cover health and life.",
                score=0.7,
                source="dense",
                metadata={"source": "insurance.txt"}
            ),
            SearchResult(
                chunk_id="chunk_003",
                text="Investment options include stocks and bonds.",
                score=0.5,
                source="bm25",
                metadata={"source": "investment.txt"}
            )
        ]
    
    @pytest.fixture
    def mock_cohere_response(self):
        """Create mock Cohere rerank response."""
        mock_response = Mock()
        mock_response.results = [
            Mock(index=0, relevance_score=0.95),  # chunk_001
            Mock(index=2, relevance_score=0.85),  # chunk_003
            Mock(index=1, relevance_score=0.75)   # chunk_002
        ]
        return mock_response
    
    @pytest.fixture
    def reranker(self, mock_settings):
        """Create CohereReRanker instance."""
        with patch('reranker.settings', mock_settings):
            with patch('reranker.cohere'):
                reranker = CohereReRanker(api_key="test_api_key")
                return reranker
    
    def test_init(self, reranker, mock_settings):
        """Test CohereReRanker initialization."""
        assert reranker.api_key == "test_api_key"
        assert reranker.model == "cohere-rerank-v3.5"
        assert reranker.top_n == 3
        assert reranker.timeout == 30
    
    def test_init_missing_api_key(self):
        """Test initialization without API key raises error."""
        with patch('reranker.settings') as mock_settings:
            mock_settings.COHERE_API_KEY = None
            
            with pytest.raises(ValueError, match="Cohere API key is required"):
                CohereReRanker()
    
    @pytest.mark.asyncio
    async def test_rerank(self, reranker, sample_documents, mock_cohere_response):
        """Test reranking functionality."""
        query = "banking loans"
        
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.return_value = mock_cohere_response
            
            response = await reranker.rerank(query, sample_documents, top_n=3)
            
            assert isinstance(response, RerankResponse)
            assert len(response.results) == 3
            assert response.results[0].chunk_id == "chunk_001"  # Highest relevance
            assert response.results[0].score == 0.95
            assert response.processing_time > 0
    
    @pytest.mark.asyncio
    async def test_rerank_empty_documents(self, reranker):
        """Test reranking with empty documents raises error."""
        with pytest.raises(ValueError, match="Documents list cannot be empty"):
            await reranker.rerank("query", [])
    
    @pytest.mark.asyncio
    async def test_rerank_empty_query(self, reranker, sample_documents):
        """Test reranking with empty query raises error."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await reranker.rerank("", sample_documents)
    
    @pytest.mark.asyncio
    async def test_rerank_with_retry_success(self, reranker, sample_documents, mock_cohere_response):
        """Test reranking with retry on success."""
        query = "banking loans"
        
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.return_value = mock_cohere_response
            
            response = await reranker.rerank_with_retry(query, sample_documents, max_retries=3)
            
            assert isinstance(response, RerankResponse)
            assert len(response.results) == 3
            assert mock_rerank.call_count == 1
    
    @pytest.mark.asyncio
    async def test_rerank_with_retry_failure(self, reranker, sample_documents):
        """Test reranking with retry on failure."""
        query = "banking loans"
        
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.side_effect = RuntimeError("API error")
            
            with pytest.raises(RuntimeError, match="Re-ranking failed after 3 attempts"):
                await reranker.rerank_with_retry(query, sample_documents, max_retries=3)
            
            assert mock_rerank.call_count == 3
    
    @pytest.mark.asyncio
    async def test_rerank_with_retry_eventual_success(self, reranker, sample_documents, mock_cohere_response):
        """Test reranking with retry that succeeds after failure."""
        query = "banking loans"
        
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            # Fail twice, then succeed
            mock_rerank.side_effect = [
                RuntimeError("API error"),
                RuntimeError("API error"),
                mock_cohere_response
            ]
            
            response = await reranker.rerank_with_retry(query, sample_documents, max_retries=3)
            
            assert isinstance(response, RerankResponse)
            assert len(response.results) == 3
            assert mock_rerank.call_count == 3
    
    @pytest.mark.asyncio
    async def test_rerank_cohere_error_handling(self, reranker, sample_documents):
        """Test Cohere API error handling."""
        import cohere
        
        query = "banking loans"
        
        # Test BadRequestError
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.side_effect = cohere.errors.BadRequestError("Bad request")
            
            with pytest.raises(RuntimeError, match="Invalid request to Cohere API"):
                await reranker.rerank(query, sample_documents)
        
        # Test RateLimitError
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.side_effect = cohere.errors.RateLimitError("Rate limit")
            
            with pytest.raises(RuntimeError, match="Cohere API rate limit exceeded"):
                await reranker.rerank(query, sample_documents)
    
    @pytest.mark.asyncio
    async def test_rerank_preserves_metadata(self, reranker, sample_documents, mock_cohere_response):
        """Test that reranking preserves document metadata."""
        query = "banking loans"
        
        with patch.object(reranker.client, 'rerank', new_callable=AsyncMock) as mock_rerank:
            mock_rerank.return_value = mock_cohere_response
            
            response = await reranker.rerank(query, sample_documents)
            
            # Check that metadata is preserved
            for result in response.results:
                original = next(d for d in sample_documents if d.chunk_id == result.chunk_id)
                assert result.metadata == original.metadata
    
    @pytest.mark.asyncio
    async def test_close(self, reranker):
        """Test closing reranker."""
        with patch.object(reranker.client, 'close', new_callable=AsyncMock) as mock_close:
            await reranker.close()
            mock_close.assert_called_once()


class TestCohereReRankerIntegration:
    """Integration tests for CohereReRanker."""
    
    @pytest.mark.asyncio
    async def test_rerank_ordering(self):
        """Test that reranking properly orders documents."""
        # This test would require actual Cohere API credentials
        # For now, we'll skip it or mock the API call
        pytest.skip("Requires Cohere API credentials")