"""
Unit tests for ResultDeduplicator utility.
"""

import pytest
from unittest.mock import Mock
from utils.deduplication import ResultDeduplicator
from models import SearchResult


@pytest.mark.asyncio
async def test_deduplicate_results_single_duplicate():
    """Test deduplication with a single duplicate."""
    # Create test results with one duplicate
    results = [
        SearchResult(
            chunk_id="chunk_1",
            text="Text 1",
            score=0.9,
            source="dense",
            metadata={}
        ),
        SearchResult(
            chunk_id="chunk_2",
            text="Text 2",
            score=0.8,
            source="bm25",
            metadata={}
        ),
        SearchResult(
            chunk_id="chunk_1",  # Duplicate
            text="Text 1",
            score=0.7,  # Lower score
            source="hybrid",
            metadata={}
        )
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions
    assert len(deduplicated) == 2
    assert deduplicated[0].chunk_id == "chunk_1"
    assert deduplicated[0].score == 0.9  # Should keep higher score
    assert deduplicated[1].chunk_id == "chunk_2"
    assert deduplicated[1].score == 0.8


@pytest.mark.asyncio
async def test_deduplicate_results_multiple_duplicates():
    """Test deduplication with multiple duplicates."""
    # Create test results with multiple duplicates
    results = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.9, source="dense", metadata={}),
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.8, source="bm25", metadata={}),
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.7, source="hybrid", metadata={}),
        SearchResult(chunk_id="chunk_3", text="Text 3", score=0.6, source="dense", metadata={}),
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.95, source="bm25", metadata={}),  # Higher score
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions
    assert len(deduplicated) == 3
    assert deduplicated[0].chunk_id == "chunk_2"
    assert deduplicated[0].score == 0.95  # Should keep highest score
    assert deduplicated[1].chunk_id == "chunk_1"
    assert deduplicated[1].score == 0.9
    assert deduplicated[2].chunk_id == "chunk_3"


@pytest.mark.asyncio
async def test_deduplicate_results_no_duplicates():
    """Test deduplication with no duplicates."""
    # Create test results with no duplicates
    results = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.9, source="dense", metadata={}),
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.8, source="bm25", metadata={}),
        SearchResult(chunk_id="chunk_3", text="Text 3", score=0.7, source="hybrid", metadata={})
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions
    assert len(deduplicated) == 3
    assert deduplicated[0].score == 0.9
    assert deduplicated[1].score == 0.8
    assert deduplicated[2].score == 0.7


@pytest.mark.asyncio
async def test_deduplicate_results_empty_list():
    """Test deduplication with empty list."""
    # Deduplicate empty list
    deduplicated = ResultDeduplicator.deduplicate_results([])
    
    # Assertions
    assert len(deduplicated) == 0


@pytest.mark.asyncio
async def test_deduplicate_results_sorted_correctly():
    """Test that deduplicated results are sorted by score descending."""
    # Create test results in random order
    results = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.5, source="dense", metadata={}),
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.9, source="bm25", metadata={}),
        SearchResult(chunk_id="chunk_3", text="Text 3", score=0.7, source="hybrid", metadata={}),
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions - should be sorted descending
    assert deduplicated[0].score == 0.9
    assert deduplicated[1].score == 0.7
    assert deduplicated[2].score == 0.5


@pytest.mark.asyncio
async def test_merge_and_deduplicate_multiple_lists():
    """Test merging and deduplicating multiple result lists."""
    # Create multiple result lists
    list1 = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.9, source="dense", metadata={}),
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.8, source="bm25", metadata={})
    ]
    list2 = [
        SearchResult(chunk_id="chunk_2", text="Text 2", score=0.85, source="hybrid", metadata={}),
        SearchResult(chunk_id="chunk_3", text="Text 3", score=0.7, source="dense", metadata={})
    ]
    list3 = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.95, source="bm25", metadata={})
    ]
    
    # Merge and deduplicate
    merged = ResultDeduplicator.merge_and_deduplicate([list1, list2, list3])
    
    # Assertions
    assert len(merged) == 3
    assert merged[0].chunk_id == "chunk_1"
    assert merged[0].score == 0.95  # Highest score
    assert merged[1].chunk_id == "chunk_2"
    assert merged[1].score == 0.85  # Higher of 0.8 and 0.85
    assert merged[2].chunk_id == "chunk_3"


@pytest.mark.asyncio
async def test_merge_and_deduplicate_empty_lists():
    """Test merging and deduplicating empty lists."""
    # Merge empty lists
    merged = ResultDeduplicator.merge_and_deduplicate([[], [], []])
    
    # Assertions
    assert len(merged) == 0


@pytest.mark.asyncio
async def test_get_deduplication_stats():
    """Test deduplication statistics calculation."""
    # Test with duplicates
    stats = ResultDeduplicator.get_deduplication_stats(original_count=100, deduplicated_count=70)
    
    # Assertions
    assert stats["original_count"] == 100
    assert stats["deduplicated_count"] == 70
    assert stats["duplicates_removed"] == 30
    assert stats["deduplication_rate"] == 0.3
    
    # Test with no duplicates
    stats = ResultDeduplicator.get_deduplication_stats(original_count=50, deduplicated_count=50)
    
    assert stats["duplicates_removed"] == 0
    assert stats["deduplication_rate"] == 0.0
    
    # Test with empty input
    stats = ResultDeduplicator.get_deduplication_stats(original_count=0, deduplicated_count=0)
    
    assert stats["duplicates_removed"] == 0
    assert stats["deduplication_rate"] == 0.0


@pytest.mark.asyncio
async def test_deduplicate_preserves_metadata():
    """Test that deduplication preserves metadata from highest scoring result."""
    # Create results with different metadata
    results = [
        SearchResult(
            chunk_id="chunk_1",
            text="Text 1",
            score=0.9,
            source="dense",
            metadata={"source": "doc1.pdf", "page": 1}
        ),
        SearchResult(
            chunk_id="chunk_1",
            text="Text 1",
            score=0.7,
            source="hybrid",
            metadata={"source": "doc2.pdf", "page": 2}  # Different metadata
        )
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions - should keep metadata from higher scored result
    assert len(deduplicated) == 1
    assert deduplicated[0].metadata["source"] == "doc1.pdf"
    assert deduplicated[0].metadata["page"] == 1


@pytest.mark.asyncio
async def test_deduplicate_with_many_duplicates():
    """Test deduplication with many duplicates of the same chunk."""
    # Create many results for the same chunk
    results = [
        SearchResult(chunk_id="chunk_1", text="Text 1", score=0.5 + i*0.1, source="dense", metadata={})
        for i in range(10)
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions
    assert len(deduplicated) == 1
    assert deduplicated[0].score == 0.5 + 9*0.1  # Should keep highest score (0.5 + 0.9 = 1.4, but capped at 1.0)
    assert deduplicated[0].score == 1.0


@pytest.mark.asyncio
async def test_deduplicate_maintains_result_properties():
    """Test that all result properties are maintained during deduplication."""
    # Create test results
    results = [
        SearchResult(
            chunk_id="chunk_1",
            text="Important text content",
            score=0.9,
            source="dense",
            metadata={"key": "value"},
            original_score=0.95
        ),
        SearchResult(
            chunk_id="chunk_1",
            text="Important text content",
            score=0.8,
            source="bm25",
            metadata={"key": "different"},
            original_score=0.85
        )
    ]
    
    # Deduplicate
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    # Assertions - all properties should be preserved from highest scored result
    assert len(deduplicated) == 1
    result = deduplicated[0]
    assert result.chunk_id == "chunk_1"
    assert result.text == "Important text content"
    assert result.score == 0.9
    assert result.source == "dense"
    assert result.metadata == {"key": "value"}
    assert result.original_score == 0.95