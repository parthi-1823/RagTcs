"""
Score normalization utilities for hybrid search.
Implements Min-Max normalization to scale scores to [0, 1] range.
"""

import logging
import numpy as np
from typing import List, Dict, Tuple

from models import SearchResult

logger = logging.getLogger(__name__)


class ScoreNormalizer:
    """
    Normalizes scores from different retrieval systems to a common scale.
    
    Why Normalization is Critical:
    - Dense retrieval (cosine similarity): Scores range [0, 1] by default
    - BM25 retrieval: Scores are unbounded, can range from 0 to 20+
    - Without normalization, BM25 scores would dominate weighted fusion
    - Min-Max normalization maps both to [0, 1] while preserving relative ordering
    
    Min-Max Normalization Formula:
    normalized_score = (score - min_score) / (max_score - min_score + epsilon)
    
    Where:
    - min_score: Minimum score in the set
    - max_score: Maximum score in the set
    - epsilon: Small constant (1e-10) to prevent division by zero
    
    Edge Cases:
    - If all scores are identical: normalized_score = 0.5 (or 0.0 if score is 0)
    - If max_score == min_score: epsilon prevents division by zero
    """
    
    def __init__(self, epsilon: float = 1e-10):
        """
        Initialize the score normalizer.
        
        Args:
            epsilon: Small constant to prevent division by zero
        """
        self.epsilon = epsilon
        logger.info(f"Initialized ScoreNormalizer with epsilon={epsilon}")
    
    def min_max_normalize(self, scores: List[float]) -> List[float]:
        """
        Apply Min-Max normalization to a list of scores.
        
        Args:
            scores: List of raw scores
            
        Returns:
            List of normalized scores in [0, 1] range
            
        Raises:
            ValueError: If scores list is empty
        """
        if not scores:
            raise ValueError("Scores list cannot be empty")
        
        scores_array = np.array(scores, dtype=np.float32)
        min_score = float(np.min(scores_array))
        max_score = float(np.max(scores_array))
        
        # Handle edge case where all scores are identical
        if max_score == min_score:
            logger.warning(
                f"All scores are identical ({min_score}), "
                f"normalizing to 0.5 (or 0.0 if score is 0)"
            )
            if min_score == 0.0:
                return [0.0] * len(scores)
            else:
                return [0.5] * len(scores)
        
        # Apply Min-Max normalization
        # Formula: (score - min) / (max - min + epsilon)
        normalized = (scores_array - min_score) / (max_score - min_score + self.epsilon)
        
        # Clip to [0, 1] range for safety
        normalized = np.clip(normalized, 0.0, 1.0)
        
        logger.debug(
            f"Min-Max normalization: min={min_score:.4f}, max={max_score:.4f}, "
            f"range={max_score - min_score:.4f}"
        )
        
        return normalized.tolist()
    
    def normalize_search_results(
        self,
        results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Normalize scores in a list of SearchResult objects.
        
        Args:
            results: List of SearchResult objects with raw scores
            
        Returns:
            List of SearchResult objects with normalized scores
        """
        if not results:
            return []
        
        # Extract scores
        scores = [result.score for result in results]
        
        # Normalize scores
        normalized_scores = self.min_max_normalize(scores)
        
        # Update SearchResult objects
        normalized_results = []
        for result, normalized_score in zip(results, normalized_scores):
            normalized_result = SearchResult(
                chunk_id=result.chunk_id,
                text=result.text,
                score=normalized_score,
                source=result.source,
                metadata=result.metadata,
                original_score=result.original_score
            )
            normalized_results.append(normalized_result)
        
        logger.debug(f"Normalized {len(normalized_results)} search results")
        
        return normalized_results
    
    def normalize_dense_and_bm25(
        self,
        dense_results: List[SearchResult],
        bm25_results: List[SearchResult]
    ) -> Tuple[List[SearchResult], List[SearchResult]]:
        """
        Normalize dense and BM25 results separately to [0, 1] range.
        
        This is critical for hybrid fusion because:
        - Dense scores are already in [0, 1] (cosine similarity)
        - BM25 scores can be much larger (0 to 20+)
        - Normalizing both to [0, 1] ensures fair weighted combination
        
        Args:
            dense_results: Results from dense retrieval
            bm25_results: Results from BM25 retrieval
            
        Returns:
            Tuple of (normalized_dense_results, normalized_bm25_results)
        """
        # Normalize dense results
        normalized_dense = self.normalize_search_results(dense_results) if dense_results else []
        
        # Normalize BM25 results
        normalized_bm25 = self.normalize_search_results(bm25_results) if bm25_results else []
        
        logger.info(
            f"Normalized {len(normalized_dense)} dense and {len(normalized_bm25)} BM25 results"
        )
        
        return normalized_dense, normalized_bm25
    
    def get_normalization_stats(
        self,
        results: List[SearchResult]
    ) -> Dict[str, float]:
        """
        Get statistics about score distribution before and after normalization.
        
        Args:
            results: List of SearchResult objects
            
        Returns:
            Dictionary with statistics
        """
        if not results:
            return {}
        
        original_scores = [r.original_score for r in results if r.original_score is not None]
        normalized_scores = [r.score for r in results]
        
        stats = {
            "original_min": float(np.min(original_scores)) if original_scores else 0.0,
            "original_max": float(np.max(original_scores)) if original_scores else 0.0,
            "original_mean": float(np.mean(original_scores)) if original_scores else 0.0,
            "normalized_min": float(np.min(normalized_scores)),
            "normalized_max": float(np.max(normalized_scores)),
            "normalized_mean": float(np.mean(normalized_scores)),
            "count": len(results)
        }
        
        return stats