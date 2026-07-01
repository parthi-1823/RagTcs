"""
Unit tests for QAChain.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Settings
from models import Chunk, SearchResult, QAResponse, Citation
from qa_chain import QAChain
from embeddings import EmbeddingService
from retriever_hybrid import HybridRetriever
from reranker import CohereReRanker


class TestQAChain:
    """Test suite for QAChain."""
    
    @pytest.fixture
    def mock_settings(self):
        """Create mock settings."""
        settings = Settings()
        settings.OPENAI_API_KEY = "test_openai_key"
        settings.COHERE_API_KEY = "test_cohere_key"
        settings.LLM_MODEL = "gpt-4o"
        settings.LLM_TEMPERATURE = 0.1
        settings.LLM_MAX_TOKENS = 1000
        settings.EMBEDDING_MODEL = "gpt-4o-mini"
        settings.TOP_K = 3
        settings.THRESHOLD = 0.7
        settings.RERANK_TOP_N = 3
        settings.FUSION_TYPE = "weighted"
        return settings
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Create mock embedding service."""
        service = Mock(spec=EmbeddingService)
        service.embed_query = AsyncMock(return_value=[0.9, 0.1, 0.1])
        service.close = AsyncMock()
        return service
    
    @pytest.fixture
    def mock_hybrid_retriever(self):
        """Create mock hybrid retriever."""
        retriever = Mock(spec=HybridRetriever)
        
        # Mock search results
        mock_results = [
            SearchResult(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits.",
                score=0.9,
                source="hybrid",
                metadata={"source": "banking.txt"}
            ),
            SearchResult(
                chunk_id="chunk_002",
                text="Insurance policies cover health and life.",
                score=0.8,
                source="hybrid",
                metadata={"source": "insurance.txt"}
            )
        ]
        
        mock_metrics = Mock()
        mock_metrics.model_dump = Mock(return_value={})
        
        retriever.search = AsyncMock(return_value=(mock_results, mock_metrics))
        retriever.close = AsyncMock()
        return retriever
    
    @pytest.fixture
    def mock_reranker(self):
        """Create mock reranker."""
        reranker = Mock(spec=CohereReRanker)
        
        mock_response = Mock()
        mock_response.results = [
            SearchResult(
                chunk_id="chunk_001",
                text="Banking services include loans and deposits.",
                score=0.95,
                source="reranked",
                metadata={"source": "banking.txt"}
            )
        ]
        mock_response.processing_time = 0.5
        
        reranker.rerank_with_retry = AsyncMock(return_value=mock_response)
        reranker.close = AsyncMock()
        return reranker
    
    @pytest.fixture
    def qa_chain(self, mock_settings, mock_embedding_service, mock_hybrid_retriever, mock_reranker):
        """Create QAChain instance."""
        with patch('qa_chain.settings', mock_settings):
            with patch('qa_chain.AsyncOpenAI'):
                chain = QAChain(
                    embedding_service=mock_embedding_service,
                    hybrid_retriever=mock_hybrid_retriever,
                    reranker=mock_reranker
                )
                return chain
    
    @pytest.mark.asyncio
    async def test_answer(self, qa_chain, mock_hybrid_retriever, mock_reranker):
        """Test answer generation."""
        query = "What are banking services?"
        
        # Mock OpenAI response
        mock_openai_response = Mock()
        mock_openai_response.choices = [Mock(message=Mock(content="Banking services include loans and deposits [1]."))]
        
        with patch.object(qa_chain.openai_client.chat.completions, 'create', new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response
            
            response = await qa_chain.answer(query)
            
            assert isinstance(response, QAResponse)
            assert "Banking services" in response.answer
            assert len(response.citations) > 0
            assert 0.0 <= response.confidence <= 1.0
            assert response.retrieval_time > 0
            assert response.total_time > 0
    
    @pytest.mark.asyncio
    async def test_answer_empty_query(self, qa_chain):
        """Test answer with empty query raises error."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            await qa_chain.answer("")
    
    @pytest.mark.asyncio
    async def test_answer_no_results(self, qa_chain, mock_hybrid_retriever):
        """Test answer when no results found."""
        # Mock empty search results
        mock_hybrid_retriever.search.return_value = ([], Mock())
        
        response = await qa_chain.answer("unrelated query")
        
        assert isinstance(response, QAResponse)
        assert response.answer == "No relevant information found."
        assert response.confidence == 0.0
        assert len(response.citations) == 0
    
    @pytest.mark.asyncio
    async def test_answer_with_citations(self, qa_chain):
        """Test that answer includes proper citations."""
        query = "What are banking services?"
        
        # Mock OpenAI response with citations
        mock_openai_response = Mock()
        mock_openai_response.choices = [
            Mock(message=Mock(content="Banking services include loans and deposits [1] and [2]."))
        ]
        
        with patch.object(qa_chain.openai_client.chat.completions, 'create', new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_openai_response
            
            response = await qa_chain.answer(query)
            
            assert len(response.citations) > 0
            assert all("chunk_id" in citation for citation in response.citations)
            assert all("text" in citation for citation in response.citations)
    
    def test_calculate_confidence(self, qa_chain):
        """Test confidence calculation."""
        search_results = [
            SearchResult(chunk_id="chunk_001", text="Text 1", score=0.9, source="hybrid"),
            SearchResult(chunk_id="chunk_002", text="Text 2", score=0.8, source="hybrid"),
            SearchResult(chunk_id="chunk_003", text="Text 3", score=0.7, source="hybrid")
        ]
        
        confidence = qa_chain._calculate_confidence(search_results)
        
        # Average of 0.9, 0.8, 0.7 = 0.8
        assert abs(confidence - 0.8) < 0.01
        assert 0.0 <= confidence <= 1.0
    
    def test_calculate_confidence_empty_results(self, qa_chain):
        """Test confidence calculation with empty results."""
        confidence = qa_chain._calculate_confidence([])
        assert confidence == 0.0
    
    def test_create_citations(self, qa_chain):
        """Test citation creation."""
        search_results = [
            SearchResult(
                chunk_id="chunk_001",
                text="Banking services",
                score=0.9,
                source="hybrid",
                metadata={"source": "banking.txt"}
            )
        ]
        
        citations = qa_chain._create_citations(search_results)
        
        assert len(citations) == 1
        assert citations[0]["chunk_id"] == "chunk_001"
        assert citations[0]["text"] == "Banking services"
        assert citations[0]["metadata"]["source"] == "banking.txt"
    
    def test_build_prompt(self, qa_chain):
        """Test prompt building."""
        query = "What are banking services?"
        context = "[1] Banking services include loans.\n[2] Insurance policies cover health."
        citations = [
            {"chunk_id": "chunk_001"},
            {"chunk_id": "chunk_002"}
        ]
        
        prompt = qa_chain._build_prompt(query, context, citations)
        
        assert query in prompt
        assert "Banking services include loans" in prompt
        assert "chunk_001" in prompt
        assert "chunk_002" in prompt
    
    @pytest.mark.asyncio
    async def test_answer_stream(self, qa_chain):
        """Test streaming answer generation."""
        query = "What are banking services?"
        
        # Mock streaming response
        async def mock_stream():
            for token in ["Banking", " services", " include", " loans."]:
                yield Mock(choices=[Mock(delta=Mock(content=token))])
        
        mock_stream_obj = Mock()
        mock_stream_obj.__aiter__ = Mock(return_value=mock_stream())
        
        with patch.object(qa_chain.openai_client.chat.completions, 'create', new_callable=AsyncMock) as mock_create:
            mock_create.return_value = mock_stream_obj
            
            tokens = []
            async for token in qa_chain.answer_stream(query):
                tokens.append(token)
            
            assert len(tokens) > 0
            assert "".join(tokens) == "Banking services include loans."
    
    @pytest.mark.asyncio
    async def test_answer_stream_empty_query(self, qa_chain):
        """Test streaming answer with empty query raises error."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            async for _ in qa_chain.answer_stream(""):
                pass
    
    @pytest.mark.asyncio
    async def test_close(self, qa_chain):
        """Test closing QA chain."""
        await qa_chain.close()
        
        qa_chain.embedding_service.close.assert_called_once()
        qa_chain.hybrid_retriever.close.assert_called_once()
        qa_chain.reranker.close.assert_called_once()
        qa_chain.openai_client.close.assert_called_once()


class TestQAChainIntegration:
    """Integration tests for QAChain."""
    
    @pytest.mark.asyncio
    async def test_full_qa_pipeline(self):
        """Test complete QA pipeline (requires mocking all external APIs)."""
        # This test would require extensive mocking of all external services
        # For now, we'll create a simplified version
        pytest.skip("Full integration test requires complete mocking of all external APIs")