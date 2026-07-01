"""
Query Expansion Service for RAG pipeline.
Implements HyDE (Hypothetical Document Embeddings) and Multi-Query generation.
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
from openai import AsyncOpenAI

from config import settings
from models import Chunk

logger = logging.getLogger(__name__)


class QueryExpansionService:
    """
    Service for expanding user queries to improve retrieval quality.
    
    Implements two query expansion strategies:
    
    1. HyDE (Hypothetical Document Embeddings):
       - Generates a hypothetical answer to the query
       - Uses the hypothetical answer embedding for retrieval
       - Helps bridge the vocabulary gap between query and documents
    
    2. Multi-Query Generation:
       - Generates multiple alternate formulations of the query
       - Retrieves documents for each variant
       - Merges and deduplicates results
       - Improves recall by covering different query perspectives
    
    Attributes:
        client: OpenAI async client
        model: LLM model for query expansion
        temperature: Generation temperature
    """
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize the query expansion service.
        
        Args:
            api_key: OpenAI API key (uses settings if not provided)
            model: LLM model name (uses settings if not provided)
        """
        self.api_key = api_key or settings.OPENAI_API_KEY
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = model or settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        
        logger.info(f"Initialized QueryExpansionService with model: {self.model}")
    
    async def generate_hyde_query(self, query: str) -> str:
        """
        Generate a hypothetical answer (HyDE) for the query.
        
        HyDE works by:
        1. Generating a plausible answer to the query
        2. Using the embedding of this hypothetical answer for retrieval
        3. The hypothetical answer acts as a "bridge" between query and document vocabulary
        
        Args:
            query: User query string
            
        Returns:
            Hypothetical answer string
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If generation fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            logger.info(f"Generating HyDE query for: {query[:100]}...")
            
            prompt = f"""Generate a detailed, factual hypothetical answer to the following question. 
The answer should be written as if it were extracted from a banking/insurance document.

Question: {query}

Hypothetical Answer (write 2-3 sentences):"""
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that generates hypothetical answers for document retrieval. Always provide factual, concise answers based on general knowledge."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,  # Slightly higher for diversity
                max_tokens=200
            )
            
            hyde_query = response.choices[0].message.content.strip()
            
            logger.info(f"Generated HyDE query: {hyde_query[:100]}...")
            return hyde_query
            
        except Exception as e:
            logger.error(f"Failed to generate HyDE query: {str(e)}")
            raise RuntimeError(f"HyDE generation failed: {str(e)}")
    
    async def generate_multi_queries(self, query: str, num_queries: int = 3) -> List[str]:
        """
        Generate multiple alternate formulations of the query.
        
        Multi-query retrieval:
        1. Generates different ways to ask the same question
        2. Retrieves documents for each variant
        3. Merges results to improve recall
        4. Captures different aspects and phrasings of the query
        
        Args:
            query: Original user query
            num_queries: Number of alternate queries to generate
            
        Returns:
            List of alternate query strings
            
        Raises:
            ValueError: If query is empty or num_queries is invalid
            RuntimeError: If generation fails
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        if num_queries < 1:
            raise ValueError("num_queries must be at least 1")
        
        try:
            logger.info(f"Generating {num_queries} multi-queries for: {query[:100]}...")
            
            prompt = f"""Generate {num_queries} different ways to ask the following question. 
Each alternate question should capture the same intent but use different wording and perspective.

Original Question: {query}

Alternate Questions (one per line, no numbering):"""
            
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant that generates alternate query formulations. Provide diverse phrasings that capture the same intent."
                    },
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,  # Higher temperature for diversity
                max_tokens=300
            )
            
            # Parse response
            content = response.choices[0].message.content.strip()
            alternate_queries = [line.strip() for line in content.split('\n') if line.strip()]
            
            # Ensure we have the requested number of queries
            alternate_queries = alternate_queries[:num_queries]
            
            logger.info(f"Generated {len(alternate_queries)} multi-queries")
            return alternate_queries
            
        except Exception as e:
            logger.error(f"Failed to generate multi-queries: {str(e)}")
            raise RuntimeError(f"Multi-query generation failed: {str(e)}")
    
    async def expand_query(
        self,
        query: str,
        use_hyde: bool = True,
        use_multi_query: bool = True,
        num_multi_queries: int = 3
    ) -> Dict[str, Any]:
        """
        Expand query using HyDE and/or Multi-Query strategies.
        
        Args:
            query: Original user query
            use_hyde: Whether to generate HyDE query
            use_multi_query: Whether to generate multi-queries
            num_multi_queries: Number of alternate queries to generate
            
        Returns:
            Dictionary containing:
            - original_query: Original query
            - hyde_query: HyDE query (if use_hyde=True)
            - multi_queries: List of alternate queries (if use_multi_query=True)
            - all_queries: List of all queries for retrieval
        """
        start_time = time.time()
        
        result = {
            "original_query": query,
            "hyde_query": None,
            "multi_queries": [],
            "all_queries": [query]
        }
        
        try:
            # Generate HyDE query
            if use_hyde:
                hyde_query = await self.generate_hyde_query(query)
                result["hyde_query"] = hyde_query
                result["all_queries"].append(hyde_query)
            
            # Generate multi-queries
            if use_multi_query:
                multi_queries = await self.generate_multi_queries(query, num_multi_queries)
                result["multi_queries"] = multi_queries
                result["all_queries"].extend(multi_queries)
            
            elapsed_time = time.time() - start_time
            logger.info(
                f"Query expansion completed in {elapsed_time:.3f}s: "
                f"1 original + {1 if use_hyde else 0} HyDE + {len(result['multi_queries'])} multi-queries = "
                f"{len(result['all_queries'])} total queries"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Query expansion failed: {str(e)}")
            # Return original query on failure
            return {
                "original_query": query,
                "hyde_query": None,
                "multi_queries": [],
                "all_queries": [query]
            }
    
    async def close(self):
        """Close the OpenAI client."""
        await self.client.close()
        logger.info("QueryExpansionService client closed")