"""
Deduplication utility for merging and deduplicating retrieval results.
Ensures unique chunks are returned with the highest scores.
"""

import logging
from typing import List, Dict, Any
from collections import defaultdict
from models import SearchResult

logger = logging.getLogger(__name__)


class ResultDeduplicator:
    """
    Utility for merging and deduplicating search results from multiple queries.
    
    When using query expansion (HyDE + Multi-Query), the same chunks may be
    retrieved multiple times with different scores. This utility:
    
    1. Merges results from all queries
    2. Deduplicates by chunk_id
    3. Keeps the highest score for each chunk
    4. Sorts by final score
    
    Attributes:
        None (stateless utility class)
    """
    
    @staticmethod
    def deduplicate_results(results: List[SearchResult]) -> List[SearchResult]:
        """
        Deduplicate search results by chunk_id, keeping the highest score.
        
        Args:
            results: List of SearchResult objects (may contain duplicates)
            
        Returns:
            Deduplicated list of SearchResult objects sorted by score (descending)
        """
        if not results:
            return []
        
        # Use dictionary to keep highest score for each chunk_id
        best_results: Dict[str, SearchResult] = {}
        
        for result in results:
            chunk_id = result.chunk_id
            
            if chunk_id not in best_results:
                # First occurrence - add it
                best_results[chunk_id] = result
            else:
                # Duplicate - keep the one with higher score
                existing = best_results[chunk_id]
                if result.score > existing.score:
                    best_results[chunk_id] = result
                    logger.debug(
                        f"Updated chunk {chunk_id}: score {existing.score:.3f} -> {result.score:.3f}"
                    )
        
        # Convert back to list and sort by score descending
        deduplicated = list(best_results.values())
        deduplicated.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(
            f"Deduplication: {len(results)} results -> {len(deduplicated)} unique results"
        )
        
        return deduplicated
    
    @staticmethod
    def merge_and_deduplicate(
        result_lists: List[List[SearchResult]]
    ) -> List[SearchResult]:
        """
        Merge multiple result lists and deduplicate.
        
        Args:
            result_lists: List of result lists from different queries
            
        Returns:
            Merged and deduplicated list of SearchResult objects
        """
        # Flatten all results
        all_results = []
        for results in result_lists:
            all_results.extend(results)
        
        # Deduplicate
        return ResultDeduplicator.deduplicate_results(all_results)
    
    @staticmethod
    def get_deduplication_stats(
        original_count: int,
        deduplicated_count: int
    ) -> Dict[str, Any]:
        """
        Get statistics about deduplication.
        
        Args:
            original_count: Number of results before deduplication
            deduplicated_count: Number of results after deduplication
            
        Returns:
            Dictionary with deduplication statistics
        """
        duplicates_removed = original_count - deduplicated_count
        deduplication_rate = duplicates_removed / original_count if original_count > 0 else 0.0
        
        return {
            "original_count": original_count,
            "deduplicated_count": deduplicated_count,
            "duplicates_removed": duplicates_removed,
            "deduplication_rate": deduplication_rate
        }