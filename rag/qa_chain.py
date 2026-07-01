"""
QA Chain orchestrating the complete RAG pipeline.
Combines retrieval, reranking, and LLM generation for question answering.
"""

import asyncio
import logging
import time
from typing import Optional, AsyncGenerator
from openai import AsyncOpenAI

from config import settings
from models import (
    Chunk, SearchResult, Citation, QAResponse, RetrievalMetrics,
    QARequest, HybridSearchResponse, QueryExpansionResult
)
from retriever_hybrid import HybridRetriever
from reranker import CohereReRanker
from embeddings import EmbeddingService
from query_expansion import QueryExpansionService
from utils.deduplication import ResultDeduplicator

logger = logging.getLogger(__name__)


class QAChain:
    """
    Complete QA pipeline orchestrating retrieval, reranking, and generation.
    
    Pipeline Flow:
    1. Generate query embedding
    2. Hybrid search (dense + sparse)
    3. Threshold filtering
    4. Top-k selection
    5. Cohere re-ranking
    6. GPT-4o generation with citations
    7. Confidence calculation
    
    Attributes:
        embedding_service: Service for generating embeddings
        hybrid_retriever: Hybrid retrieval system
        reranker: Cohere re-ranker
        llm_model: LLM model name
    """
    
    def __init__(
        self,
        embedding_service: EmbeddingService,
        hybrid_retriever: HybridRetriever,
        reranker: CohereReRanker,
        query_expansion_service: Optional[QueryExpansionService] = None,
        llm_model: Optional[str] = None
    ):
        """
        Initialize the QA chain with dependency injection.
        
        Args:
            embedding_service: EmbeddingService instance
            hybrid_retriever: HybridRetriever instance
            reranker: CohereReRanker instance
            query_expansion_service: QueryExpansionService instance (creates default if not provided)
            llm_model: LLM model name (uses settings if not provided)
            
        Raises:
            ValueError: If OpenAI API key is not provided
        """
        self.embedding_service = embedding_service
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.query_expansion_service = query_expansion_service or QueryExpansionService()
        
        # LLM configuration
        self.llm_model = llm_model or settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self.max_tokens = settings.LLM_MAX_TOKENS
        
        # Initialize OpenAI client
        api_key = settings.OPENAI_API_KEY
        if not api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        self.openai_client = AsyncOpenAI(api_key=api_key)
        
        logger.info(f"Initialized QAChain with LLM model: {self.llm_model}")
    
    def _build_prompt(self, query: str, context: str, citations: list) -> str:
        """
        Build the prompt for the LLM with context and citation instructions.
        
        Args:
            query: User query
            context: Retrieved context text
            citations: List of citation information
            
        Returns:
            Formatted prompt string
        """
        # Build citation reference list
        citation_refs = []
        for i, citation in enumerate(citations, 1):
            citation_refs.append(f"[{i}] {citation['chunk_id']}")
        
        prompt = f"""You are an expert AI assistant for a banking/insurance RAG system. Your task is to answer questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY based on the context provided below
2. If the context doesn't contain the answer, say "I don't have enough information to answer this question based on the provided context."
3. Always cite your sources using the citation references [1], [2], etc.
4. Be precise, accurate, and professional
5. For banking/insurance contexts, be extra careful with numerical data and policy details

Context:
{context}

Citation References:
{chr(10).join(citation_refs)}

Question: {query}

Instructions:
- Provide a clear, concise answer
- Include citation references [1], [2], etc. after each factual statement
- If you're uncertain, express that uncertainty
- Do not hallucinate or make up information

Answer:"""
        
        return prompt
    
    def _calculate_confidence(self, search_results: list) -> float:
        """
        Calculate confidence score based on retrieval scores.
        
        Confidence is the average of the top retrieved scores.
        This provides a measure of how well the retrieved documents match the query.
        
        Args:
            search_results: List of SearchResult objects
            
        Returns:
            Confidence score (0.0 to 1.0)
        """
        if not search_results:
            return 0.0
        
        # Get scores from search results
        scores = [result.score for result in search_results]
        
        # Calculate average (mean) of scores
        confidence = sum(scores) / len(scores)
        
        # Ensure confidence is in [0, 1] range
        confidence = max(0.0, min(1.0, confidence))
        
        logger.info(f"Calculated confidence score: {confidence:.3f} from {len(scores)} results")
        
        return confidence
    
    def _create_citations(self, search_results: list) -> list:
        """
        Create citation objects from search results.
        
        Args:
            search_results: List of SearchResult objects
            
        Returns:
            List of citation dictionaries
        """
        citations = []
        for result in search_results:
            citation = {
                "chunk_id": result.chunk_id,
                "text": result.text,
                "score": result.score,
                "metadata": result.metadata
            }
            citations.append(citation)
        
        return citations
    
    async def _generate_answer(
        self,
        query: str,
        search_results: list
    ) -> tuple[str, list]:
        """
        Generate answer using LLM with retrieved context.
        
        Args:
            query: User query
            search_results: List of SearchResult objects
            
        Returns:
            Tuple of (answer_text, citations)
        """
        # Create citations
        citations = self._create_citations(search_results)
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(search_results, 1):
            context_parts.append(f"[{i}] {result.text}")
        
        context = "\n\n".join(context_parts)
        
        # Build prompt
        prompt = self._build_prompt(query, context, citations)
        
        # Call OpenAI API
        try:
            response = await self.openai_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant for a banking/insurance RAG system. Answer questions based ONLY on the provided context. Always cite your sources."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            answer = response.choices[0].message.content.strip()
            
            logger.info(f"Generated answer of length {len(answer)} characters")
            
            return answer, citations
            
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            raise RuntimeError(f"LLM generation failed: {str(e)}")
    
    async def _generate_answer_stream(
        self,
        query: str,
        search_results: list
    ) -> AsyncGenerator[str, None]:
        """
        Generate answer using LLM with streaming.
        
        Args:
            query: User query
            search_results: List of SearchResult objects
            
        Yields:
            Tokens of the generated answer
        """
        # Create citations
        citations = self._create_citations(search_results)
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(search_results, 1):
            context_parts.append(f"[{i}] {result.text}")
        
        context = "\n\n".join(context_parts)
        
        # Build prompt
        prompt = self._build_prompt(query, context, citations)
        
        # Call OpenAI API with streaming
        try:
            stream = await self.openai_client.chat.completions.create(
                model=self.llm_model,
                messages=[
                    {"role": "system", "content": "You are a helpful AI assistant for a banking/insurance RAG system. Answer questions based ONLY on the provided context. Always cite your sources."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            
            logger.info("Streaming answer completed")
            
        except Exception as e:
            logger.error(f"LLM streaming generation failed: {str(e)}")
            raise RuntimeError(f"LLM streaming generation failed: {str(e)}")
    
    async def answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        fusion_type: Optional[str] = None,
        stream: bool = False,
        use_query_expansion: bool = True
    ) -> QAResponse:
        """
        Answer a question using the complete RAG pipeline.
        
        Args:
            query: User query string
            top_k: Number of results to retrieve (uses settings if not provided)
            threshold: Minimum score threshold (uses settings if not provided)
            fusion_type: Type of fusion (uses settings if not provided)
            stream: Whether to stream the response (not used in non-streaming mode)
            use_query_expansion: Whether to use query expansion (HyDE + Multi-Query)
            
        Returns:
            QAResponse with answer, citations, and confidence
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If pipeline fails
        """
        total_start_time = time.time()
        
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        # Use provided parameters or fall back to settings
        top_k = top_k or settings.TOP_K
        threshold = threshold or settings.THRESHOLD
        fusion_type = fusion_type or settings.FUSION_TYPE
        
        try:
            # Step 1: Query Expansion (if enabled)
            expansion_start = time.time()
            expansion_result = None
            all_queries = [query]
            
            if use_query_expansion:
                logger.info("Performing query expansion...")
                expansion_result = await self.query_expansion_service.expand_query(
                    query=query,
                    use_hyde=settings.USE_HYDE,
                    use_multi_query=settings.USE_MULTI_QUERY,
                    num_multi_queries=settings.NUM_MULTI_QUERIES
                )
                all_queries = expansion_result.all_queries
                logger.info(f"Query expansion generated {len(all_queries)} queries")
            
            expansion_time = time.time() - expansion_start
            
            # Step 2: Generate embeddings for all queries and retrieve
            logger.info(f"Processing {len(all_queries)} queries...")
            retrieval_start = time.time()
            
            # Retrieve for each query
            all_results = []
            for q in all_queries:
                # Generate embedding for this query
                query_embedding = await self.embedding_service.embed_query(q)
                
                # Hybrid search
                search_results, metrics = await self.hybrid_retriever.search(
                    query=q,
                    query_embedding=query_embedding,
                    top_k=top_k * 5,  # Retrieve more for deduplication
                    threshold=threshold,
                    fusion_type=fusion_type
                )
                
                all_results.extend(search_results)
            
            # Deduplicate and merge results from all queries
            logger.info(f"Deduplicating {len(all_results)} results from {len(all_queries)} queries...")
            deduplicated_results = ResultDeduplicator.merge_and_deduplicate([all_results])
            
            # Apply threshold and take top_k
            filtered_results = [r for r in deduplicated_results if r.score >= threshold]
            search_results = filtered_results[:top_k]
            
            retrieval_time = time.time() - retrieval_start
            
            # Check if we have any results
            if not search_results:
                logger.warning("No results found above threshold")
                return QAResponse(
                    answer="No relevant information found.",
                    citations=[],
                    confidence=0.0,
                    retrieval_time=retrieval_time,
                    rerank_time=0.0,
                    llm_time=0.0,
                    total_time=time.time() - total_start_time,
                    metadata={"error": "no_results"},
                    timestamp=time.time()
                )
            
            # Step 3: Re-ranking
            rerank_start = time.time()
            rerank_response = await self.reranker.rerank_with_retry(
                query=query,
                documents=search_results,
                top_n=settings.RERANK_TOP_N
            )
            reranked_results = rerank_response.results
            rerank_time = time.time() - rerank_start
            
            # Step 4: Generate answer
            llm_start = time.time()
            answer, citations = await self._generate_answer(query, reranked_results)
            llm_time = time.time() - llm_start
            
            # Step 5: Calculate confidence
            confidence = self._calculate_confidence(reranked_results)
            
            # Calculate total time
            total_time = time.time() - total_start_time
            
            # Log metrics
            logger.info(
                f"QA pipeline completed in {total_time:.3f}s: "
                f"retrieval={retrieval_time:.3f}s, rerank={rerank_time:.3f}s, "
                f"llm={llm_time:.3f}s, confidence={confidence:.3f}"
            )
            
            # Create response
            response = QAResponse(
                answer=answer,
                citations=citations,
                confidence=confidence,
                retrieval_time=retrieval_time,
                rerank_time=rerank_time,
                llm_time=llm_time,
                total_time=total_time,
                metadata={
                    "metrics": metrics.model_dump(),
                    "rerank_metrics": {
                        "input_count": len(search_results),
                        "output_count": len(reranked_results)
                    },
                    "query": query,
                    "fusion_type": fusion_type,
                    "threshold": threshold,
                    "top_k": top_k
                },
                timestamp=time.time()
            )
            
            return response
            
        except Exception as e:
            logger.error(f"QA pipeline failed: {str(e)}")
            raise RuntimeError(f"QA pipeline failed: {str(e)}")
    
    async def answer_stream(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        fusion_type: Optional[str] = None
    ) -> AsyncGenerator[str, None]:
        """
        Answer a question with streaming response.
        
        Args:
            query: User query string
            top_k: Number of results to retrieve
            threshold: Minimum score threshold
            fusion_type: Type of fusion
            
        Yields:
            Tokens of the generated answer
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        # Use provided parameters or fall back to settings
        top_k = top_k or settings.TOP_K
        threshold = threshold or settings.THRESHOLD
        fusion_type = fusion_type or settings.FUSION_TYPE
        
        try:
            # Generate query embedding
            query_embedding = await self.embedding_service.embed_query(query)
            
            # Hybrid search
            search_results, _ = await self.hybrid_retriever.search(
                query=query,
                query_embedding=query_embedding,
                top_k=top_k,
                threshold=threshold,
                fusion_type=fusion_type
            )
            
            if not search_results:
                yield "No relevant information found."
                return
            
            # Re-ranking
            rerank_response = await self.reranker.rerank_with_retry(
                query=query,
                documents=search_results,
                top_n=settings.RERANK_TOP_N
            )
            reranked_results = rerank_response.results
            
            # Stream answer
            async for token in self._generate_answer_stream(query, reranked_results):
                yield token
            
        except Exception as e:
            logger.error(f"Streaming QA pipeline failed: {str(e)}")
            raise RuntimeError(f"Streaming QA pipeline failed: {str(e)}")
    
    async def close(self):
        """Clean up all resources."""
        await self.embedding_service.close()
        await self.hybrid_retriever.close()
        await self.reranker.close()
        await self.openai_client.close()
        logger.info("QAChain resources cleaned up")