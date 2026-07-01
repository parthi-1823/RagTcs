"""
Hybrid retrieval combining dense (FAISS) and sparse (BM25) retrieval.
Implements weighted fusion and Reciprocal Rank Fusion (RRF).
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
from collections import defaultdict

from config import settings
from models import SearchResult, RetrievalMetrics
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Retriever
from utils.normalization import ScoreNormalizer
from utils.deduplication import ResultDeduplicator

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Hybrid retrieval combining dense and sparse retrieval results.
    
    Hybrid Search Strategy:
    1. Retrieve top_k results from dense retrieval (FAISS)
    2. Retrieve top_k results from sparse retrieval (BM25)
    3. Normalize scores from both retrievers to [0, 1] range
    4. Fuse results using either weighted fusion or RRF
    5. Filter by threshold
    6. Return top_k results
    
    Fusion Strategies:
    
    1. Weighted Fusion (Default):
       final_score = (dense_weight * dense_score) + (bm25_weight * bm25_score)
       - Simple linear combination
       - Weights control the influence of each retriever
       - Requires score normalization first
    
    2. Reciprocal Rank Fusion (RRF):
       RRF_score = Σ 1 / (k + rank)
       - Based on ranking positions, not scores
       - More robust to score scale differences
       - k is a constant (typically 60) to prevent high scores for top ranks
       - Doesn't require score normalization
    
    Why Normalization is Required for Weighted Fusion:
    - Dense scores: [0, 1] (cosine similarity)
    - BM25 scores: [0, 20+] (unbounded)
    - Without normalization, BM25 would dominate the weighted sum
    - Min-Max normalization ensures both contribute fairly
    
    Attributes:
        dense_retriever: DenseRetriever instance
        bm25_retriever: BM25Retriever instance
        normalizer: ScoreNormalizer instance
    """
    
    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        normalizer: Optional[ScoreNormalizer] = None
    ):
        """
        Initialize the hybrid retriever with dependency injection.
        
        Args:
            dense_retriever: DenseRetriever instance
            bm25_retriever: BM25Retriever instance
            normalizer: ScoreNormalizer instance (creates default if not provided)
        """
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.normalizer = normalizer or ScoreNormalizer()
        
        # Configuration from settings
        self.dense_weight = settings.DENSE_WEIGHT
        self.bm25_weight = settings.BM25_WEIGHT
        self.fusion_type = settings.FUSION_TYPE
        self.rrf_k = settings.RRF_K
        self.top_k = settings.TOP_K
        self.threshold = settings.THRESHOLD
        
        logger.info(
            f"Initialized HybridRetriever with fusion_type={self.fusion_type}, "
            f"dense_weight={self.dense_weight}, bm25_weight={self.bm25_weight}"
        )
    
    def _weighted_fusion(
        self,
        dense_results: List[SearchResult],
        bm25_results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Combine dense and BM25 results using weighted fusion.
        
        Weighted Fusion Formula:
        final_score = (dense_weight * dense_score) + (bm25_weight * bm25_score)
        
        For chunks that appear in both result sets:
        - Use both scores in the weighted sum
        
        For chunks that appear in only one result set:
        - Use the available score with its weight
        - The missing score is treated as 0.0
        
        Args:
            dense_results: Normalized dense retrieval results
            bm25_results: Normalized BM25 retrieval results
            
        Returns:
            List of fused SearchResult objects
        """
        # Create dictionaries for easy lookup
        dense_dict = {result.chunk_id: result for result in dense_results}
        bm25_dict = {result.chunk_id: result for result in bm25_results}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(dense_dict.keys()) | set(bm25_dict.keys())
        
        # Fuse scores
        fused_results = []
        for chunk_id in all_chunk_ids:
            dense_score = dense_dict.get(chunk_id).score if chunk_id in dense_dict else 0.0
            bm25_score = bm25_dict.get(chunk_id).score if chunk_id in bm25_dict else 0.0
            
            # Calculate weighted fusion score
            final_score = (self.dense_weight * dense_score) + (self.bm25_weight * bm25_score)
            
            # Get chunk data from whichever result set has it
            result_data = dense_dict.get(chunk_id) or bm25_dict.get(chunk_id)
            
            # Create fused result
            fused_result = SearchResult(
                chunk_id=chunk_id,
                text=result_data.text,
                score=final_score,
                source="hybrid",
                metadata=result_data.metadata,
                original_score=final_score
            )
            fused_results.append(fused_result)
        
        # Sort by final score descending
        fused_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.debug(
            f"Weighted fusion: {len(dense_results)} dense + {len(bm25_results)} BM25 = "
            f"{len(fused_results)} fused results"
        )
        
        return fused_results
    
    def _reciprocal_rank_fusion(
        self,
        dense_results: List[SearchResult],
        bm25_results: List[SearchResult]
    ) -> List[SearchResult]:
        """
        Combine dense and BM25 results using Reciprocal Rank Fusion (RRF).
        
        RRF Formula:
        RRF_score(chunk) = Σ 1 / (k + rank)
        
        Where:
        - rank: Position of chunk in result list (1-based)
        - k: Constant to prevent high scores for top ranks (typically 60)
        
        RRF is based on ranking positions, not scores, so it doesn't require
        score normalization. It's more robust when score distributions differ
        significantly between retrievers.
        
        Args:
            dense_results: Dense retrieval results
            bm25_results: BM25 retrieval results
            
        Returns:
            List of fused SearchResult objects
        """
        # Create dictionaries for easy lookup
        dense_dict = {result.chunk_id: result for result in dense_results}
        bm25_dict = {result.chunk_id: result for result in bm25_results}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(dense_dict.keys()) | set(bm25_dict.keys())
        
        # Calculate RRF scores
        rrf_scores = defaultdict(float)
        chunk_data = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results, start=1):
            rrf_score = 1.0 / (self.rrf_k + rank)
            rrf_scores[result.chunk_id] += rrf_score
            chunk_data[result.chunk_id] = result
        
        # Process BM25 results
        for rank, result in enumerate(bm25_results, start=1):
            rrf_score = 1.0 / (self.rrf_k + rank)
            rrf_scores[result.chunk_id] += rrf_score
            chunk_data[result.chunk_id] = result
        
        # Create fused results
        fused_results = []
        for chunk_id in all_chunk_ids:
            result_data = chunk_data[chunk_id]
            rrf_score = rrf_scores[chunk_id]
            
            fused_result = SearchResult(
                chunk_id=chunk_id,
                text=result_data.text,
                score=rrf_score,
                source="hybrid",
                metadata=result_data.metadata,
                original_score=rrf_score
            )
            fused_results.append(fused_result)
        
        # Sort by RRF score descending
        fused_results.sort(key=lambda x: x.score, reverse=True)
        
        logger.debug(
            f"RRF fusion: {len(dense_results)} dense + {len(bm25_results)} BM25 = "
            f"{len(fused_results)} fused results"
        )
        
        return fused_results
    
    def _apply_threshold_filter(
        self,
        results: List[SearchResult],
        threshold: float
    ) -> List[SearchResult]:
        """
        Filter results by minimum score threshold.
        
        Args:
            results: List of SearchResult objects
            threshold: Minimum score threshold (0.0 to 1.0)
            
        Returns:
            Filtered list of SearchResult objects
        """
        filtered_results = [result for result in results if result.score >= threshold]
        
        logger.info(
            f"Threshold filtering: {len(results)} results -> {len(filtered_results)} results "
            f"(threshold={threshold})"
        )
        
        return filtered_results
    
    async def search(
        self,
        query: str,
        query_embedding,
        top_k: int = 3,
        threshold: float = 0.7,
        fusion_type: Optional[str] = None,
        dense_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        rrf_k: Optional[int] = None
    ) -> tuple[List[SearchResult], RetrievalMetrics]:
        """
        Perform hybrid search combining dense and sparse retrieval.
        
        Args:
            query: User query string
            query_embedding: Normalized query embedding vector
            top_k: Number of final results to return
            threshold: Minimum score threshold for filtering
            fusion_type: Type of fusion ("weighted" or "rrf")
            dense_weight: Weight for dense retrieval (for weighted fusion)
            bm25_weight: Weight for BM25 retrieval (for weighted fusion)
            rrf_k: RRF constant (for RRF fusion)
            
        Returns:
            Tuple of (search_results, metrics)
            
        Raises:
            ValueError: If parameters are invalid
            RuntimeError: If retrieval fails
        """
        start_time = time.time()
        
        # Use provided parameters or fall back to settings
        fusion_type = fusion_type or self.fusion_type
        dense_weight = dense_weight if dense_weight is not None else self.dense_weight
        bm25_weight = bm25_weight if bm25_weight is not None else self.bm25_weight
        rrf_k = rrf_k if rrf_k is not None else self.rrf_k
        
        # Validate parameters
        if fusion_type not in ["weighted", "rrf"]:
            raise ValueError(f"Invalid fusion_type: {fusion_type}. Must be 'weighted' or 'rrf'")
        
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Threshold must be in [0, 1], got {threshold}")
        
        try:
            # Step 1: Dense retrieval (retrieve more than needed for fusion)
            logger.info("Starting dense retrieval...")
            dense_results = await self.dense_retriever.search(
                query_embedding=query_embedding,
                top_k=top_k * 5  # Retrieve more for better fusion
            )
            
            # Step 2: BM25 retrieval (retrieve more than needed for fusion)
            logger.info("Starting BM25 retrieval...")
            bm25_results = await self.bm25_retriever.search(
                query=query,
                top_k=top_k * 5  # Retrieve more for better fusion
            )
            
            # Step 3: Normalize scores (required for weighted fusion)
            if fusion_type == "weighted":
                logger.info("Normalizing scores for weighted fusion...")
                normalized_dense, normalized_bm25 = self.normalizer.normalize_dense_and_bm25(
                    dense_results, bm25_results
                )
                dense_results = normalized_dense
                bm25_results = normalized_bm25
            
            # Step 4: Fuse results
            logger.info(f"Fusing results using {fusion_type} fusion...")
            if fusion_type == "weighted":
                # Update weights for this search
                self.dense_weight = dense_weight
                self.bm25_weight = bm25_weight
                fused_results = self._weighted_fusion(dense_results, bm25_results)
            else:  # rrf
                self.rrf_k = rrf_k
                fused_results = self._reciprocal_rank_fusion(dense_results, bm25_results)
            
            # Step 5: Apply threshold filtering
            logger.info(f"Applying threshold filter (threshold={threshold})...")
            filtered_results = self._apply_threshold_filter(fused_results, threshold)
            
            # Step 6: Take top_k results
            final_results = filtered_results[:top_k]
            
            # Create metrics
            metrics = RetrievalMetrics(
                dense_results=len(dense_results),
                bm25_results=len(bm25_results),
                fused_results=len(fused_results),
                threshold_filtered=len(filtered_results),
                final_results=len(final_results),
                reranked_results=0  # Will be updated after reranking
            )
            
            elapsed_time = time.time() - start_time
            logger.info(
                f"Hybrid search completed in {elapsed_time:.3f}s: "
                f"{metrics.dense_results} dense + {metrics.bm25_results} BM25 -> "
                f"{metrics.fused_results} fused -> {metrics.threshold_filtered} after threshold -> "
                f"{metrics.final_results} final"
            )
            
            return final_results, metrics
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {str(e)}")
            raise RuntimeError(f"Hybrid search failed: {str(e)}")
    
    def get_fusion_stats(self) -> Dict[str, Any]:
        """
        Get current fusion configuration statistics.
        
        Returns:
            Dictionary with fusion configuration
        """
        return {
            "fusion_type": self.fusion_type,
            "dense_weight": self.dense_weight,
            "bm25_weight": self.bm25_weight,
            "rrf_k": self.rrf_k,
            "top_k": self.top_k,
            "threshold": self.threshold
        }
    
    async def close(self):
        """Clean up resources."""
        await self.dense_retriever.close()
        await self.bm25_retriever.close()
        logger.info("HybridRetriever resources cleaned up")