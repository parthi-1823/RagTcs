"""
Cohere Re-ranking service for improving retrieval quality.
Uses Cohere's rerank API to reorder documents by relevance.
"""

import asyncio
import logging
import time
from typing import List, Optional
import cohere

from config import settings
from models import SearchResult, RerankResponse

logger = logging.getLogger(__name__)


class CohereReRanker:
    """
    Re-ranking service using Cohere's rerank API.
    
    Re-ranking improves retrieval quality by:
    1. Taking initial retrieval results (from hybrid search)
    2. Using a more powerful cross-encoder model to score relevance
    3. Reordering documents by true relevance to the query
    
    Why Re-ranking is Important:
    - Initial retrieval (FAISS + BM25) is fast but approximate
    - Re-ranking uses a more sophisticated model (cross-encoder)
    - Cross-encoders consider query-document pairs jointly
    - Significantly improves precision, especially for top-k results
    
    Cohere Rerank Models:
    - cohere-rerank-v3.5: Latest model with best performance
    - Supports multiple languages
    - Returns relevance scores from 0 to 1
    
    Attributes:
        api_key: Cohere API key
        model: Rerank model name
        client: Cohere client instance
    """
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize the Cohere re-ranker.
        
        Args:
            api_key: Cohere API key (uses settings if not provided)
            model: Rerank model name (uses settings if not provided)
            
        Raises:
            ValueError: If API key is not provided
        """
        self.api_key = api_key or settings.COHERE_API_KEY
        if not self.api_key:
            raise ValueError("Cohere API key is required. Set COHERE_API_KEY environment variable.")
        
        self.model = model or settings.RERANK_MODEL
        self.top_n = settings.RERANK_TOP_N
        self.timeout = settings.RERANK_TIMEOUT
        
        # Initialize Cohere client
        self.client = cohere.AsyncClient(api_key=self.api_key)
        
        logger.info(f"Initialized CohereReRanker with model: {self.model}")
    
    async def rerank(
        self,
        query: str,
        documents: List[SearchResult],
        top_n: Optional[int] = None
    ) -> RerankResponse:
        """
        Re-rank documents using Cohere's rerank API.
        
        Args:
            query: User query string
            documents: List of SearchResult objects to re-rank
            top_n: Number of top documents to return (uses settings if not provided)
            
        Returns:
            RerankResponse with re-ranked documents and processing time
            
        Raises:
            ValueError: If documents list is empty
            RuntimeError: If reranking fails
        """
        start_time = time.time()
        top_n = top_n or self.top_n
        
        if not documents:
            raise ValueError("Documents list cannot be empty")
        
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            # Extract document texts for Cohere API
            # Cohere expects a list of strings
            doc_texts = [doc.text for doc in documents]
            
            logger.info(
                f"Re-ranking {len(documents)} documents with Cohere "
                f"(model={self.model}, top_n={top_n})"
            )
            
            # Call Cohere rerank API
            # This is an async call that returns relevance scores
            response = await self.client.rerank(
                model=self.model,
                query=query,
                documents=doc_texts,
                top_n=min(top_n, len(documents))
            )
            
            # Process results
            # Cohere returns results sorted by relevance score (descending)
            reranked_results = []
            for result in response.results:
                # Get the original document
                original_doc = documents[result.index]
                
                # Create new SearchResult with Cohere relevance score
                # Cohere scores are already in [0, 1] range
                reranked_result = SearchResult(
                    chunk_id=original_doc.chunk_id,
                    text=original_doc.text,
                    score=result.relevance_score,  # Cohere relevance score [0, 1]
                    source="reranked",
                    metadata=original_doc.metadata,
                    original_score=original_doc.original_score
                )
                reranked_results.append(reranked_result)
            
            elapsed_time = time.time() - start_time
            
            logger.info(
                f"Re-ranking completed in {elapsed_time:.3f}s, "
                f"returned {len(reranked_results)} results"
            )
            
            return RerankResponse(
                results=reranked_results,
                processing_time=elapsed_time
            )
            
        except cohere.errors.BadRequestError as e:
            logger.error(f"Cohere bad request error: {str(e)}")
            raise RuntimeError(f"Invalid request to Cohere API: {str(e)}")
        
        except cohere.errors.UnauthorizedError as e:
            logger.error(f"Cohere authentication error: {str(e)}")
            raise RuntimeError(f"Cohere API authentication failed: {str(e)}")
        
        except cohere.errors.RateLimitError as e:
            logger.error(f"Cohere rate limit error: {str(e)}")
            raise RuntimeError(f"Cohere API rate limit exceeded: {str(e)}")
        
        except asyncio.TimeoutError:
            logger.error(f"Cohere API timeout after {self.timeout}s")
            raise RuntimeError(f"Cohere API request timed out after {self.timeout}s")
        
        except Exception as e:
            logger.error(f"Re-ranking failed: {str(e)}")
            raise RuntimeError(f"Re-ranking failed: {str(e)}")
    
    async def rerank_with_retry(
        self,
        query: str,
        documents: List[SearchResult],
        top_n: Optional[int] = None,
        max_retries: int = 3
    ) -> RerankResponse:
        """
        Re-rank documents with retry logic for transient failures.
        
        Args:
            query: User query string
            documents: List of SearchResult objects to re-rank
            top_n: Number of top documents to return
            max_retries: Maximum number of retry attempts
            
        Returns:
            RerankResponse with re-ranked documents
            
        Raises:
            RuntimeError: If all retry attempts fail
        """
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Re-ranking attempt {attempt}/{max_retries}")
                return await self.rerank(query, documents, top_n)
            
            except RuntimeError as e:
                last_error = e
                logger.warning(f"Re-ranking attempt {attempt} failed: {str(e)}")
                
                if attempt < max_retries:
                    # Exponential backoff
                    wait_time = 2 ** attempt
                    logger.info(f"Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
        
        # All retries failed
        logger.error(f"All {max_retries} re-ranking attempts failed")
        raise RuntimeError(f"Re-ranking failed after {max_retries} attempts: {str(last_error)}")
    
    async def close(self):
        """Close the Cohere client."""
        await self.client.close()
        logger.info("CohereReRanker client closed")