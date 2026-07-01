"""
Cohere service wrapper for re-ranking operations.
Provides centralized Cohere API interactions with error handling and retries.
"""

import asyncio
import logging
from typing import List, Optional
import cohere

from config import settings

logger = logging.getLogger(__name__)


class CohereService:
    """
    Service for Cohere API interactions.
    
    Handles:
    - Document re-ranking
    - Error handling and retries
    - Rate limiting
    - Timeout management
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Cohere service.
        
        Args:
            api_key: Cohere API key (uses settings if not provided)
            
        Raises:
            ValueError: If API key is not provided
        """
        self.api_key = api_key or settings.COHERE_API_KEY
        if not self.api_key:
            raise ValueError("Cohere API key is required. Set COHERE_API_KEY environment variable.")
        
        self.client = cohere.AsyncClient(api_key=self.api_key)
        self.default_model = settings.RERANK_MODEL
        self.timeout = settings.RERANK_TIMEOUT
        self.max_retries = settings.MAX_RETRIES
        
        logger.info(f"Initialized CohereService with model: {self.default_model}")
    
    async def rerank(
        self,
        query: str,
        documents: List[str],
        model: Optional[str] = None,
        top_n: Optional[int] = None
    ):
        """
        Re-rank documents using Cohere's rerank API.
        
        Args:
            query: Query string
            documents: List of document texts to rerank
            model: Rerank model name (uses default if not provided)
            top_n: Number of top documents to return
            
        Returns:
            Cohere rerank response
            
        Raises:
            RuntimeError: If API call fails
        """
        model = model or self.default_model
        top_n = top_n or len(documents)
        
        try:
            logger.debug(
                f"Calling Cohere rerank API with model: {model}, "
                f"documents: {len(documents)}, top_n: {top_n}"
            )
            
            response = await self.client.rerank(
                model=model,
                query=query,
                documents=documents,
                top_n=min(top_n, len(documents))
            )
            
            logger.debug(f"Re-ranking completed, returned {len(response.results)} results")
            return response
            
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
            logger.error(f"Cohere rerank failed: {str(e)}")
            raise RuntimeError(f"Cohere API call failed: {str(e)}")
    
    async def rerank_with_retry(
        self,
        query: str,
        documents: List[str],
        model: Optional[str] = None,
        top_n: Optional[int] = None,
        max_retries: int = 3
    ):
        """
        Re-rank documents with retry logic for transient failures.
        
        Args:
            query: Query string
            documents: List of document texts
            model: Rerank model name
            top_n: Number of top documents to return
            max_retries: Maximum number of retry attempts
            
        Returns:
            Cohere rerank response
            
        Raises:
            RuntimeError: If all retry attempts fail
        """
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                logger.info(f"Cohere rerank attempt {attempt}/{max_retries}")
                return await self.rerank(query, documents, model, top_n)
            
            except RuntimeError as e:
                last_error = e
                logger.warning(f"Cohere rerank attempt {attempt} failed: {str(e)}")
                
                if attempt < max_retries:
                    # Exponential backoff
                    wait_time = 2 ** attempt
                    logger.info(f"Retrying in {wait_time}s...")
                    await asyncio.sleep(wait_time)
        
        # All retries failed
        logger.error(f"All {max_retries} Cohere rerank attempts failed")
        raise RuntimeError(f"Cohere rerank failed after {max_retries} attempts: {str(last_error)}")
    
    async def close(self):
        """Close the Cohere client."""
        await self.client.close()
        logger.info("CohereService client closed")