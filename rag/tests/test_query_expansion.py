"""
Unit tests for QueryExpansionService.
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from query_expansion import QueryExpansionService
from config import Settings


@pytest.mark.asyncio
async def test_generate_hyde_query():
    """Test HyDE query generation."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.choices = [Mock(message=Mock(content="Loan eligibility rules include age criteria, income requirements, and credit score minimums."))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test HyDE generation
    hyde_query = await service.generate_hyde_query("What are loan eligibility rules?")
    
    # Assertions
    assert hyde_query is not None
    assert len(hyde_query) > 0
    assert "loan" in hyde_query.lower() or "eligibility" in hyde_query.lower()
    
    # Verify API was called
    mock_client.chat.completions.create.assert_called_once()


@pytest.mark.asyncio
async def test_generate_multi_queries():
    """Test multi-query generation."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.choices = [Mock(message=Mock(content="What qualifies a person for a loan?\nLoan approval requirements\nEligibility criteria for loans"))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test multi-query generation
    multi_queries = await service.generate_multi_queries("What are loan eligibility rules?", num_queries=3)
    
    # Assertions
    assert multi_queries is not None
    assert len(multi_queries) <= 3
    assert len(multi_queries) > 0
    
    # Verify API was called
    mock_client.chat.completions.create.assert_called_once()


@pytest.mark.asyncio
async def test_expand_query_with_hyde_and_multi_query():
    """Test query expansion with both HyDE and Multi-Query."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    
    # Mock HyDE response
    hyde_response = Mock()
    hyde_response.choices = [Mock(message=Mock(content="Loan eligibility rules include age criteria, income requirements, and credit score minimums."))]
    
    # Mock Multi-Query response
    multi_query_response = Mock()
    multi_query_response.choices = [Mock(message=Mock(content="What qualifies a person for a loan?\nLoan approval requirements\nEligibility criteria for loans"))]
    
    # Set up mock to return different responses
    mock_client.chat.completions.create.side_effect = [hyde_response, multi_query_response]
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=True,
        use_multi_query=True,
        num_multi_queries=3
    )
    
    # Assertions
    assert result["original_query"] == "What are loan eligibility rules?"
    assert result["hyde_query"] is not None
    assert len(result["multi_queries"]) == 3
    assert len(result["all_queries"]) == 5  # 1 original + 1 HyDE + 3 multi-queries
    
    # Verify API was called twice (once for HyDE, once for multi-query)
    assert mock_client.chat.completions.create.call_count == 2


@pytest.mark.asyncio
async def test_expand_query_with_hyde_only():
    """Test query expansion with only HyDE."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.choices = [Mock(message=Mock(content="Loan eligibility rules include age criteria."))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=True,
        use_multi_query=False
    )
    
    # Assertions
    assert result["original_query"] == "What are loan eligibility rules?"
    assert result["hyde_query"] is not None
    assert len(result["multi_queries"]) == 0
    assert len(result["all_queries"]) == 2  # 1 original + 1 HyDE


@pytest.mark.asyncio
async def test_expand_query_with_multi_query_only():
    """Test query expansion with only Multi-Query."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.choices = [Mock(message=Mock(content="What qualifies a person for a loan?\nLoan approval requirements"))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=False,
        use_multi_query=True,
        num_multi_queries=2
    )
    
    # Assertions
    assert result["original_query"] == "What are loan eligibility rules?"
    assert result["hyde_query"] is None
    assert len(result["multi_queries"]) == 2
    assert len(result["all_queries"]) == 3  # 1 original + 2 multi-queries


@pytest.mark.asyncio
async def test_expand_query_disabled():
    """Test query expansion when both HyDE and Multi-Query are disabled."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=False,
        use_multi_query=False
    )
    
    # Assertions
    assert result["original_query"] == "What are loan eligibility rules?"
    assert result["hyde_query"] is None
    assert len(result["multi_queries"]) == 0
    assert len(result["all_queries"]) == 1  # Only original query
    
    # Verify API was not called
    mock_client.chat.completions.create.assert_not_called()


@pytest.mark.asyncio
async def test_expand_query_empty_query():
    """Test query expansion with empty query."""
    service = QueryExpansionService(api_key="test-key")
    
    # Test with empty query
    result = await service.expand_query(query="")
    
    # Assertions
    assert result["original_query"] == ""
    assert result["hyde_query"] is None
    assert len(result["multi_queries"]) == 0
    assert len(result["all_queries"]) == 1


@pytest.mark.asyncio
async def test_generate_hyde_query_empty_query():
    """Test HyDE generation with empty query."""
    service = QueryExpansionService(api_key="test-key")
    
    # Test with empty query
    with pytest.raises(ValueError, match="Query cannot be empty"):
        await service.generate_hyde_query("")


@pytest.mark.asyncio
async def test_generate_multi_queries_invalid_num():
    """Test multi-query generation with invalid num_queries."""
    service = QueryExpansionService(api_key="test-key")
    
    # Test with invalid num_queries
    with pytest.raises(ValueError, match="num_queries must be at least 1"):
        await service.generate_multi_queries("test query", num_queries=0)


@pytest.mark.asyncio
async def test_expand_query_failure_handling():
    """Test query expansion failure handling."""
    # Mock OpenAI client that raises exception
    mock_client = AsyncMock()
    mock_client.chat.completions.create.side_effect = Exception("API Error")
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion (should return original query on failure)
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=True,
        use_multi_query=True
    )
    
    # Assertions - should return original query on failure
    assert result["original_query"] == "What are loan eligibility rules?"
    assert result["hyde_query"] is None
    assert len(result["multi_queries"]) == 0
    assert len(result["all_queries"]) == 1


@pytest.mark.asyncio
async def test_query_expansion_service_close():
    """Test closing the query expansion service."""
    service = QueryExpansionService(api_key="test-key")
    
    # Mock client close
    service.client.close = AsyncMock()
    
    # Close service
    await service.close()
    
    # Verify client was closed
    service.client.close.assert_called_once()


@pytest.mark.asyncio
async def test_query_expansion_with_custom_model():
    """Test query expansion with custom model."""
    service = QueryExpansionService(api_key="test-key", model="gpt-4-turbo")
    
    assert service.model == "gpt-4-turbo"


@pytest.mark.asyncio
async def test_expand_query_performance():
    """Test query expansion performance and timing."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.choices = [Mock(message=Mock(content="Test response"))]
    mock_client.chat.completions.create.return_value = mock_response
    
    # Create service with mock
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    # Test expansion
    result = await service.expand_query(
        query="test query",
        use_hyde=True,
        use_multi_query=True,
        num_multi_queries=3
    )
    
    # Assertions
    assert "expansion_time" in result
    assert result["expansion_time"] >= 0
    assert isinstance(result["expansion_time"], float)