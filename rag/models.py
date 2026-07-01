"""
Pydantic v2 models for the Advanced RAG Hybrid Search & QA Pipeline.
Defines data structures for chunks, search results, citations, and responses.
"""

from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime


class Chunk(BaseModel):
    """
    Represents a document chunk with metadata.
    
    Attributes:
        chunk_id: Unique identifier for the chunk
        text: The actual text content of the chunk
        metadata: Additional metadata (source, page, etc.)
        embedding: Optional pre-computed embedding vector
    """
    model_config = ConfigDict(strict=True)
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Text content of the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    embedding: Optional[List[float]] = Field(None, description="Pre-computed embedding vector")


class SearchResult(BaseModel):
    """
    Represents a single search result from retrieval.
    
    Attributes:
        chunk_id: Unique identifier for the retrieved chunk
        text: The text content of the retrieved chunk
        score: Relevance score (0.0 to 1.0 after normalization)
        source: Source of retrieval ("dense", "bm25", or "hybrid")
        metadata: Additional metadata from the chunk
        original_score: Original score before normalization (for debugging)
    """
    model_config = ConfigDict(strict=True)
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Text content of the chunk")
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized relevance score")
    source: str = Field(..., description="Retrieval source: dense, bm25, or hybrid")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    original_score: Optional[float] = Field(None, description="Original score before normalization")


class Citation(BaseModel):
    """
    Represents a citation in the final answer.
    
    Attributes:
        chunk_id: Unique identifier for the cited chunk
        text: The actual text from the chunk that supports the answer
        metadata: Additional metadata for the citation
    """
    model_config = ConfigDict(strict=True)
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Cited text from the chunk")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Citation metadata")


class QAResponse(BaseModel):
    """
    Represents the complete QA response with answer, citations, and confidence.
    
    Attributes:
        answer: The generated answer from the LLM
        citations: List of citations supporting the answer
        confidence: Confidence score (0.0 to 1.0)
        retrieval_time: Time taken for retrieval in seconds
        rerank_time: Time taken for reranking in seconds
        llm_time: Time taken for LLM generation in seconds
        total_time: Total time taken in seconds
        metadata: Additional response metadata
    """
    model_config = ConfigDict(strict=True)
    
    answer: str = Field(..., description="Generated answer from LLM")
    citations: List[Citation] = Field(default_factory=list, description="Supporting citations")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    retrieval_time: float = Field(..., description="Retrieval time in seconds")
    rerank_time: float = Field(..., description="Rerank time in seconds")
    llm_time: float = Field(..., description="LLM generation time in seconds")
    total_time: float = Field(..., description="Total time in seconds")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Response metadata")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")


class RetrievalMetrics(BaseModel):
    """
    Metrics for a retrieval operation.
    
    Attributes:
        dense_results: Number of dense retrieval results
        bm25_results: Number of BM25 retrieval results
        fused_results: Number of results after fusion
        threshold_filtered: Number of results after threshold filtering
        final_results: Number of final results after top-k
        reranked_results: Number of results after reranking
    """
    model_config = ConfigDict(strict=True)
    
    dense_results: int = Field(..., description="Number of dense results")
    bm25_results: int = Field(..., description="Number of BM25 results")
    fused_results: int = Field(..., description="Number of fused results")
    threshold_filtered: int = Field(..., description="Number after threshold filtering")
    final_results: int = Field(..., description="Number after top-k selection")
    reranked_results: int = Field(..., description="Number after reranking")


class HybridSearchRequest(BaseModel):
    """
    Request model for hybrid search.
    
    Attributes:
        query: User query string
        query_embedding: Pre-computed query embedding
        top_k: Number of results to return
        threshold: Minimum score threshold
        fusion_type: Type of fusion ("weighted" or "rrf")
        dense_weight: Weight for dense retrieval (used if fusion_type="weighted")
        bm25_weight: Weight for BM25 retrieval (used if fusion_type="weighted")
        rrf_k: Constant for RRF (used if fusion_type="rrf")
    """
    model_config = ConfigDict(strict=True)
    
    query: str = Field(..., description="User query")
    query_embedding: Optional[List[float]] = Field(None, description="Query embedding vector")
    top_k: int = Field(3, description="Number of results to return")
    threshold: float = Field(0.7, ge=0.0, le=1.0, description="Minimum score threshold")
    fusion_type: str = Field("weighted", description="Fusion type: weighted or rrf")
    dense_weight: float = Field(0.7, description="Weight for dense retrieval")
    bm25_weight: float = Field(0.3, description="Weight for BM25 retrieval")
    rrf_k: int = Field(60, description="RRF constant")


class HybridSearchResponse(BaseModel):
    """
    Response model for hybrid search.
    
    Attributes:
        results: List of search results
        metrics: Retrieval metrics
        query: Original query
        processing_time: Total processing time
    """
    model_config = ConfigDict(strict=True)
    
    results: List[SearchResult] = Field(..., description="Search results")
    metrics: RetrievalMetrics = Field(..., description="Retrieval metrics")
    query: str = Field(..., description="Original query")
    processing_time: float = Field(..., description="Processing time in seconds")


class RerankRequest(BaseModel):
    """
    Request model for reranking.
    
    Attributes:
        query: User query
        documents: List of documents to rerank
        top_n: Number of top documents to return
    """
    model_config = ConfigDict(strict=True)
    
    query: str = Field(..., description="User query")
    documents: List[SearchResult] = Field(..., description="Documents to rerank")
    top_n: int = Field(3, description="Number of top documents to return")


class RerankResponse(BaseModel):
    """
    Response model for reranking.
    
    Attributes:
        results: Reranked documents
        processing_time: Time taken for reranking
    """
    model_config = ConfigDict(strict=True)
    
    results: List[SearchResult] = Field(..., description="Reranked documents")
    processing_time: float = Field(..., description="Reranking time in seconds")


class QARequest(BaseModel):
    """
    Request model for QA pipeline.
    
    Attributes:
        query: User query
        top_k: Number of results to retrieve
        threshold: Minimum score threshold
        fusion_type: Type of fusion
        stream: Whether to stream the response
    """
    model_config = ConfigDict(strict=True)
    
    query: str = Field(..., description="User query")
    top_k: int = Field(3, description="Number of results to retrieve")
    threshold: float = Field(0.7, description="Minimum score threshold")
    fusion_type: str = Field("weighted", description="Fusion type")
    stream: bool = Field(False, description="Whether to stream the response")


class QueryExpansionResult(BaseModel):
    """
    Result of query expansion.
    
    Attributes:
        original_query: Original user query
        hyde_query: Generated HyDE query (if enabled)
        multi_queries: List of generated multi-queries (if enabled)
        all_queries: List of all queries to be used for retrieval
        expansion_time: Time taken for query expansion
    """
    model_config = ConfigDict(strict=True)
    
    original_query: str = Field(..., description="Original user query")
    hyde_query: Optional[str] = Field(None, description="HyDE query")
    multi_queries: List[str] = Field(default_factory=list, description="Multi-queries")
    all_queries: List[str] = Field(..., description="All queries for retrieval")
    expansion_time: float = Field(..., description="Expansion time in seconds")


class HealthCheck(BaseModel):
    """
    Health check response model.
    
    Attributes:
        status: Health status
        version: Application version
        components: Status of individual components
        timestamp: Check timestamp
    """
    model_config = ConfigDict(strict=True)
    
    status: str = Field(..., description="Health status")
    version: str = Field(..., description="Application version")
    components: Dict[str, str] = Field(..., description="Component statuses")
    timestamp: datetime = Field(default_factory=datetime.now, description="Check timestamp")
