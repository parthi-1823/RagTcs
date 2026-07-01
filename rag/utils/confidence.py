"""
Confidence calculation utilities for QA responses.
Implements various confidence scoring strategies.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional

from models import SearchResult

logger = logging.getLogger(__name__)


class ConfidenceCalculator:
    """
    Calculates confidence scores for QA responses.
    
    Confidence Score Strategy:
    - Primary: Average of top-k retrieval scores
    - Secondary: Weighted average considering score distribution
    - Tertiary: Adjusted based on result count and score variance
    
    The confidence score helps users understand how reliable the answer is:
    - High confidence (0.8-1.0): Strong evidence from multiple high-scoring sources
    - Medium confidence (0.5-0.8): Moderate evidence from sources
    - Low confidence (0.0-0.5): Weak evidence or few sources
    
    Attributes:
        min_confidence: Minimum confidence threshold
        high_confidence_threshold: Threshold for high confidence
        medium_confidence_threshold: Threshold for medium confidence
    """
    
    def __init__(
        self,
        min_confidence: float = 0.0,
        high_confidence_threshold: float = 0.8,
        medium_confidence_threshold: float = 0.5
    ):
        """
        Initialize the confidence calculator.
        
        Args:
            min_confidence: Minimum confidence value
            high_confidence_threshold: Threshold for high confidence
            medium_confidence_threshold: Threshold for medium confidence
        """
        self.min_confidence = min_confidence
        self.high_confidence_threshold = high_confidence_threshold
        self.medium_confidence_threshold = medium_confidence_threshold
        
        logger.info(
            f"Initialized ConfidenceCalculator with thresholds: "
            f"high={high_confidence_threshold}, medium={medium_confidence_threshold}"
        )
    
    def calculate_average_confidence(self, search_results: List[SearchResult]) -> float:
        """
        Calculate confidence as the average of retrieval scores.
        
        This is the primary confidence calculation method.
        
        Formula:
        confidence = (score1 + score2 + ... + scoreN) / N
        
        Args:
            search_results: List of SearchResult objects
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        if not search_results:
            logger.warning("No search results provided, returning minimum confidence")
            return self.min_confidence
        
        # Extract scores
        scores = [result.score for result in search_results]
        
        # Calculate average
        confidence = sum(scores) / len(scores)
        
        # Ensure within bounds
        confidence = max(self.min_confidence, min(1.0, confidence))
        
        logger.debug(
            f"Average confidence: {confidence:.3f} "
            f"(from {len(scores)} scores: {[f'{s:.3f}' for s in scores]})"
        )
        
        return confidence
    
    def calculate_weighted_confidence(
        self,
        search_results: List[SearchResult],
        weights: Optional[List[float]] = None
    ) -> float:
        """
        Calculate confidence as a weighted average of retrieval scores.
        
        Higher-ranked results can be given more weight.
        
        Formula:
        confidence = Σ(weight_i * score_i) / Σ(weights)
        
        Args:
            search_results: List of SearchResult objects (assumed sorted by relevance)
            weights: Optional weights for each result (uses exponential decay if not provided)
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        if not search_results:
            return self.min_confidence
        
        scores = [result.score for result in search_results]
        
        if weights is None:
            # Use exponential decay: higher-ranked results get more weight
            # This emphasizes the top results which are typically most relevant
            weights = [1.0 / (i + 1) for i in range(len(scores))]
        
        # Calculate weighted average
        weighted_sum = sum(score * weight for score, weight in zip(scores, weights))
        weight_sum = sum(weights)
        
        if weight_sum == 0:
            return self.min_confidence
        
        confidence = weighted_sum / weight_sum
        confidence = max(self.min_confidence, min(1.0, confidence))
        
        logger.debug(f"Weighted confidence: {confidence:.3f}")
        
        return confidence
    
    def calculate_variance_adjusted_confidence(
        self,
        search_results: List[SearchResult]
    ) -> float:
        """
        Calculate confidence adjusted for score variance.
        
        Lower variance (more consistent scores) increases confidence.
        Higher variance (inconsistent scores) decreases confidence.
        
        Formula:
        base_confidence = average(scores)
        variance_penalty = 1 - (std_dev / mean)  # Coefficient of variation
        adjusted_confidence = base_confidence * (1 - variance_penalty * 0.3)
        
        Args:
            search_results: List of SearchResult objects
            
        Returns:
            Adjusted confidence score (0.0 to 1.0)
        """
        if not search_results or len(search_results) < 2:
            return self.calculate_average_confidence(search_results)
        
        scores = [result.score for result in search_results]
        
        # Calculate base confidence (average)
        base_confidence = sum(scores) / len(scores)
        
        # Calculate variance
        variance = np.var(scores)
        std_dev = np.sqrt(variance)
        mean = np.mean(scores)
        
        # Calculate coefficient of variation (CV)
        # CV = std_dev / mean (if mean > 0)
        if mean > 0:
            cv = std_dev / mean
            # Penalty for high variance (max 30% penalty)
            variance_penalty = min(cv * 0.3, 0.3)
        else:
            variance_penalty = 0.0
        
        # Adjust confidence
        adjusted_confidence = base_confidence * (1 - variance_penalty)
        adjusted_confidence = max(self.min_confidence, min(1.0, adjusted_confidence))
        
        logger.debug(
            f"Variance-adjusted confidence: {adjusted_confidence:.3f} "
            f"(base: {base_confidence:.3f}, variance: {variance:.4f}, penalty: {variance_penalty:.3f})"
        )
        
        return float(adjusted_confidence)
    
    def calculate_confidence(
        self,
        search_results: List[SearchResult],
        method: str = "average"
    ) -> float:
        """
        Calculate confidence using the specified method.
        
        Args:
            search_results: List of SearchResult objects
            method: Confidence calculation method ("average", "weighted", "variance_adjusted")
            
        Returns:
            Confidence score (0.0 to 1.0)
            
        Raises:
            ValueError: If method is invalid
        """
        if not search_results:
            return self.min_confidence
        
        if method == "average":
            return self.calculate_average_confidence(search_results)
        elif method == "weighted":
            return self.calculate_weighted_confidence(search_results)
        elif method == "variance_adjusted":
            return self.calculate_variance_adjusted_confidence(search_results)
        else:
            raise ValueError(f"Invalid confidence calculation method: {method}")
    
    def get_confidence_level(self, confidence: float) -> str:
        """
        Get human-readable confidence level.
        
        Args:
            confidence: Confidence score (0.0 to 1.0)
            
        Returns:
            Confidence level string ("high", "medium", "low")
        """
        if confidence >= self.high_confidence_threshold:
            return "high"
        elif confidence >= self.medium_confidence_threshold:
            return "medium"
        else:
            return "low"
    
    def get_confidence_metadata(
        self,
        search_results: List[SearchResult],
        method: str = "average"
    ) -> Dict[str, Any]:
        """
        Get detailed confidence metadata.
        
        Args:
            search_results: List of SearchResult objects
            method: Confidence calculation method
            
        Returns:
            Dictionary with confidence metadata
        """
        if not search_results:
            return {
                "confidence": self.min_confidence,
                "level": "low",
                "result_count": 0,
                "method": method
            }
        
        confidence = self.calculate_confidence(search_results, method)
        level = self.get_confidence_level(confidence)
        scores = [result.score for result in search_results]
        
        metadata = {
            "confidence": confidence,
            "level": level,
            "result_count": len(search_results),
            "method": method,
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "scores": scores
        }
        
        return metadata