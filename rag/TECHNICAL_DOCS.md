# Technical Documentation - Python Implementation Details

This document provides in-depth technical documentation for the Advanced RAG Hybrid Search & QA Pipeline implementation, focusing on Python-specific patterns, architecture decisions, and code organization.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Design Patterns](#design-patterns)
3. [Core Components Deep Dive](#core-components-deep-dive)
4. [Async/Await Implementation](#asyncawait-implementation)
5. [Data Models & Validation](#data-models--validation)
6. [Error Handling & Retries](#error-handling--retries)
7. [Performance Optimizations](#performance-optimizations)
8. [Testing Strategy](#testing-strategy)

---

## Architecture Overview

### Layered Architecture

The application follows a clean layered architecture with clear separation of concerns:

```
┌─────────────────────────────────────────────────────────────┐
│                    Presentation Layer                        │
│                   (main.py - CLI Interface)                  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Orchestration Layer                       │
│                  (qa_chain.py - QAChain)                     │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Service Layer                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Embedding  │  │   Retriever  │  │     Reranker     │  │
│  │   Service    │  │   Hybrid     │  │   (Cohere)       │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    Utility Layer                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │ Normalization│  │  Confidence  │  │   Logging        │  │
│  │   Utils      │  │   Calculator │  │   Config         │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                    External APIs                             │
│     OpenAI (Embeddings + GPT-4o) + Cohere (Reranking)       │
└─────────────────────────────────────────────────────────────┘
```

### Dependency Flow

```
config.py (Central Configuration)
    ↓
models.py (Data Structures)
    ↓
utils/ (Helper Functions)
    ↓
services/ (API Wrappers)
    ↓
retrievers/ (Retrieval Logic)
    ↓
qa_chain.py (Orchestration)
    ↓
main.py (Entry Point)
```

---

## Design Patterns

### 1. Dependency Injection Pattern

**Purpose**: Enables loose coupling and easy testing by injecting dependencies rather than creating them internally.

**Implementation**:

```python
# qa_chain.py
class QAChain:
    def __init__(
        self,
        embedding_service: EmbeddingService,      # Injected dependency
        hybrid_retriever: HybridRetriever,         # Injected dependency
        reranker: CohereReRanker,                  # Injected dependency
        llm_model: Optional[str] = None
    ):
        self.embedding_service = embedding_service
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
```

**Benefits**:
- Easy unit testing with mock objects
- No global state
- Clear dependency graph
- Easy to swap implementations

**Usage Example**:

```python
# Production usage
embedding_service = EmbeddingService()
dense_retriever = DenseRetriever()
bm25_retriever = BM25Retriever()
hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever)
reranker = CohereReRanker()
qa_chain = QAChain(embedding_service, hybrid_retriever, reranker)

# Testing with mocks
mock_embedding = Mock(spec=EmbeddingService)
mock_retriever = Mock(spec=HybridRetriever)
mock_reranker = Mock(spec=CohereReRanker)
qa_chain = QAChain(mock_embedding, mock_retriever, mock_reranker)
```

### 2. Singleton Pattern (Configuration)

**Purpose**: Ensure single instance of configuration across the application.

**Implementation**:

```python
# config.py
class Settings(BaseSettings):
    """Application settings with environment variable support."""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow"
    )
    
    # Configuration fields...

# Global settings instance
settings = Settings()

def get_config() -> Settings:
    """Get the application configuration."""
    return settings
```

**Benefits**:
- Centralized configuration
- Easy to access from anywhere
- Type-safe with Pydantic validation
- Environment variable support

### 3. Factory Pattern (Service Creation)

**Purpose**: Encapsulate object creation logic.

**Implementation**:

```python
# main.py
def create_pipeline() -> QAChain:
    """Factory function to create and configure the QA pipeline."""
    # Create services
    embedding_service = EmbeddingService()
    
    # Create retrievers
    dense_retriever = DenseRetriever()
    bm25_retriever = BM25Retriever()
    
    # Create hybrid retriever
    hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever)
    
    # Create reranker
    reranker = CohereReRanker()
    
    # Create and return QA chain
    return QAChain(embedding_service, hybrid_retriever, reranker)
```

### 4. Strategy Pattern (Fusion Strategies)

**Purpose**: Allow interchangeable fusion algorithms.

**Implementation**:

```python
# retriever_hybrid.py
class HybridRetriever:
    def __init__(self, dense_retriever, bm25_retriever, normalizer=None):
        self.fusion_type = settings.FUSION_TYPE  # "weighted" or "rrf"
    
    async def search(self, ..., fusion_type: Optional[str] = None):
        fusion_type = fusion_type or self.fusion_type
        
        if fusion_type == "weighted":
            fused_results = self._weighted_fusion(dense_results, bm25_results)
        else:  # rrf
            fused_results = self._reciprocal_rank_fusion(dense_results, bm25_results)
```

**Benefits**:
- Easy to add new fusion strategies
- Runtime strategy selection
- Clean separation of fusion logic

### 5. Template Method Pattern (Pipeline Flow)

**Purpose**: Define skeleton of algorithm, let subclasses override steps.

**Implementation**:

```python
# qa_chain.py
class QAChain:
    async def answer(self, query: str, ...) -> QAResponse:
        """Template method defining the pipeline flow."""
        # Step 1: Generate query embedding
        query_embedding = await self.embedding_service.embed_query(query)
        
        # Step 2: Hybrid search
        search_results, metrics = await self.hybrid_retriever.search(...)
        
        # Step 3: Re-ranking
        reranked_results = await self.reranker.rerank_with_retry(...)
        
        # Step 4: Generate answer
        answer, citations = await self._generate_answer(query, reranked_results)
        
        # Step 5: Calculate confidence
        confidence = self._calculate_confidence(reranked_results)
        
        return QAResponse(...)
```

---

## Core Components Deep Dive

### 1. Configuration Management (config.py)

**Technology**: Pydantic Settings v2

**Key Features**:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",                    # Load from .env file
        env_file_encoding="utf-8",          # UTF-8 encoding
        case_sensitive=False,               # Case-insensitive field names
        extra="allow"                       # Allow extra fields
    )
    
    # Typed configuration fields with defaults
    LLM_MODEL: str = "gpt-4o"
    TOP_K: int = 3
    THRESHOLD: float = 0.7
    OPENAI_API_KEY: Optional[str] = None
```

**Why Pydantic Settings?**
- Type validation at runtime
- Automatic environment variable loading
- Default values for all parameters
- IDE autocomplete support
- Easy runtime updates with `update_config()`

**Runtime Configuration Update**:

```python
from config import update_config

# Update configuration at runtime
update_config(
    TOP_K=5,
    THRESHOLD=0.8,
    FUSION_TYPE="rrf"
)
```

### 2. Data Models (models.py)

**Technology**: Pydantic v2 with strict mode

**Key Features**:

```python
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime

class SearchResult(BaseModel):
    """Represents a single search result from retrieval."""
    
    model_config = ConfigDict(strict=True)  # Strict validation
    
    chunk_id: str = Field(..., description="Unique chunk identifier")
    text: str = Field(..., description="Text content of the chunk")
    score: float = Field(..., ge=0.0, le=1.0, description="Normalized relevance score")
    source: str = Field(..., description="Retrieval source: dense, bm25, or hybrid")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    original_score: Optional[float] = Field(None, description="Original score before normalization")
```

**Pydantic Benefits**:
- Automatic data validation
- Type coercion and checking
- JSON serialization with `.model_dump()`
- Detailed error messages
- IDE support with type hints

**Field Validators**:

```python
score: float = Field(
    ..., 
    ge=0.0,           # Greater than or equal to 0.0
    le=1.0,           # Less than or equal to 1.0
    description="Normalized relevance score"
)
```

### 3. Embedding Service (embeddings.py)

**Technology**: OpenAI API + NumPy + AsyncIO

**Key Implementation Details**:

```python
import numpy as np
from openai import AsyncOpenAI

class EmbeddingService:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = settings.EMBEDDING_MODEL
        self.dimension = settings.EMBEDDING_DIMENSION
    
    async def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        # Call OpenAI API
        response = await self.client.embeddings.create(
            input=text,
            model=self.model
        )
        
        # Extract embedding
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        
        # L2 Normalize for cosine similarity
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
```

**Why L2 Normalization?**

```python
# Cosine Similarity Formula:
# cos(θ) = (A·B) / (||A|| × ||B||)

# When vectors are L2-normalized (||A|| = ||B|| = 1):
# cos(θ) = (A·B) / (1 × 1) = A·B

# Therefore, for normalized vectors:
# cosine_similarity = inner_product (dot product)

# FAISS IndexFlatIP computes inner product
# So with normalized vectors, IndexFlatIP = cosine similarity
```

**Batch Processing**:

```python
async def generate_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
    """Generate embeddings for multiple texts in batch."""
    # Single API call for multiple texts (more efficient)
    response = await self.client.embeddings.create(
        input=texts,  # Pass list of texts
        model=self.model
    )
    
    # Process all embeddings
    embeddings = []
    for item in response.data:
        embedding = np.array(item.embedding, dtype=np.float32)
        # Normalize each embedding
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        embeddings.append(embedding)
    
    return embeddings
```

### 4. Dense Retriever (retriever_dense.py)

**Technology**: FAISS + NumPy

**Key Implementation Details**:

```python
import faiss
import numpy as np

class DenseRetriever:
    def __init__(self, index_path: Optional[str] = None):
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
    
    def build_index(self, chunks: List[Chunk]) -> None:
        """Build FAISS index from chunks with embeddings."""
        # Extract embeddings
        embeddings = [chunk.embedding for chunk in chunks]
        embeddings_array = np.array(embeddings, dtype=np.float32)
        
        # Create FAISS index (IndexFlatIP for inner product)
        # IndexFlatIP = exact search, no approximation
        self.index = faiss.IndexFlatIP(self.dimension)
        
        # Add vectors to index
        self.index.add(embeddings_array)
        
        # Store chunks and build mapping
        self.set_chunks(chunks)
    
    async def search(self, query_embedding: np.ndarray, top_k: int = 20) -> List[SearchResult]:
        """Search for similar chunks using dense retrieval."""
        # Ensure query embedding is normalized
        query_embedding = np.array(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Reshape for FAISS (expects 2D array)
        query_embedding = query_embedding.reshape(1, -1)
        
        # Search FAISS index
        # Returns: scores (inner product = cosine similarity)
        #          indices (positions in the index)
        scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
        
        # Convert to SearchResult objects
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # Skip invalid indices
                continue
            
            chunk = self.chunks[idx]
            result = SearchResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=float(score),  # Already cosine similarity
                source="dense",
                metadata=chunk.metadata,
                original_score=float(score)
            )
            results.append(result)
        
        return results
```

**FAISS IndexFlatIP Explained**:

```python
# IndexFlatIP Characteristics:
# 1. Exact search (no approximation)
# 2. Computes inner product (dot product)
# 3. O(n) complexity (linear scan)
# 4. Best for small to medium datasets (< 1M vectors)

# For normalized vectors:
# inner_product = cosine_similarity

# Example:
# A = [0.6, 0.8] (normalized)
# B = [0.8, 0.6] (normalized)
# A·B = (0.6 * 0.8) + (0.8 * 0.6) = 0.48 + 0.48 = 0.96
# This is the cosine similarity!
```

### 5. BM25 Retriever (retriever_bm25.py)

**Technology**: rank-bm25 library + pickle

**Key Implementation Details**:

```python
from rank_bm25 import BM25Okapi
import pickle

class BM25Retriever:
    def __init__(self, index_path: Optional[str] = None):
        self.index_path = index_path or settings.BM25_INDEX_PATH
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        
        # BM25 parameters
        self.k1 = 1.5  # Term frequency saturation (typical: 1.2-2.0)
        self.b = 0.75  # Length normalization (typical: 0.75)
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25 indexing."""
        import re
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and split on whitespace
        tokens = re.findall(r'\b\w+\b', text)
        
        # Remove empty tokens
        tokens = [token for token in tokens if token]
        
        return tokens
    
    def build_index(self, chunks: List[Chunk]) -> None:
        """Build BM25 index from chunks."""
        # Tokenize all chunk texts
        tokenized_corpus = [self._tokenize(chunk.text) for chunk in chunks]
        
        # Build BM25 index
        # BM25Okapi automatically computes IDF and document statistics
        self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
        
        # Store chunks
        self.chunks = chunks
    
    async def search(self, query: str, top_k: int = 20) -> List[SearchResult]:
        """Search for relevant chunks using BM25."""
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        if not tokenized_query:
            return []
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top_k indices (sorted by score descending)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        # Convert to SearchResult objects
        results = []
        for idx in top_indices:
            score = float(scores[idx])
            
            if score == 0.0:  # Skip zero scores
                continue
            
            chunk = self.chunks[idx]
            result = SearchResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                score=score,  # Raw BM25 score (not normalized yet)
                source="bm25",
                metadata=chunk.metadata,
                original_score=score
            )
            results.append(result)
        
        return results
```

**BM25 Formula Explained**:

```python
# BM25 Score Formula:
# score(D, Q) = Σ IDF(q_i) * (f(q_i, D) * (k1 + 1)) / (f(q_i, D) + k1 * (1 - b + b * |D| / avgdl))

# Where:
# - f(q_i, D) = frequency of query term q_i in document D
# - |D| = length of document D (in words)
# - avgdl = average document length
# - k1 = term frequency saturation parameter (1.5 in our implementation)
# - b = length normalization parameter (0.75 in our implementation)

# IDF (Inverse Document Frequency):
# IDF(q_i) = log((N - n(q_i) + 0.5) / (n(q_i) + 0.5) + 1)
# Where:
# - N = total number of documents
# - n(q_i) = number of documents containing query term q_i
```

**Why BM25 Scores Need Normalization**:

```python
# BM25 scores are unbounded:
# - Can range from 0 to 20+ depending on corpus
# - Dense scores (cosine similarity) are bounded [0, 1]
# - Without normalization, BM25 would dominate weighted fusion

# Min-Max Normalization:
# normalized = (score - min_score) / (max_score - min_score + ε)
# Maps scores to [0, 1] range while preserving relative ordering
```

### 6. Hybrid Retriever (retriever_hybrid.py)

**Technology**: Custom fusion logic + normalization utils

**Key Implementation Details**:

```python
from utils.normalization import ScoreNormalizer

class HybridRetriever:
    def __init__(self, dense_retriever, bm25_retriever, normalizer=None):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.normalizer = normalizer or ScoreNormalizer()
        
        # Configuration
        self.dense_weight = settings.DENSE_WEIGHT  # 0.7
        self.bm25_weight = settings.BM25_WEIGHT    # 0.3
        self.fusion_type = settings.FUSION_TYPE    # "weighted" or "rrf"
        self.rrf_k = settings.RRF_K                # 60
        self.top_k = settings.TOP_K                # 3
        self.threshold = settings.THRESHOLD        # 0.7
    
    def _weighted_fusion(self, dense_results, bm25_results) -> List[SearchResult]:
        """Combine dense and BM25 results using weighted fusion."""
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
            
            # Get chunk data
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
        
        return fused_results
    
    def _reciprocal_rank_fusion(self, dense_results, bm25_results) -> List[SearchResult]:
        """Combine dense and BM25 results using RRF."""
        # Create dictionaries
        dense_dict = {result.chunk_id: result for result in dense_results}
        bm25_dict = {result.chunk_id: result for result in bm25_results}
        
        # Get all unique chunk IDs
        all_chunk_ids = set(dense_dict.keys()) | set(bm25_dict.keys())
        
        # Calculate RRF scores
        rrf_scores = defaultdict(float)
        chunk_data = {}
        
        # Process dense results (rank starts at 1)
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
        
        return fused_results
    
    async def search(self, query: str, query_embedding, top_k: int = 3, 
                     threshold: float = 0.7, fusion_type: Optional[str] = None) -> tuple:
        """Perform hybrid search combining dense and sparse retrieval."""
        # Step 1: Dense retrieval (retrieve more than needed)
        dense_results = await self.dense_retriever.search(
            query_embedding=query_embedding,
            top_k=top_k * 5  # Retrieve 5x more for better fusion
        )
        
        # Step 2: BM25 retrieval
        bm25_results = await self.bm25_retriever.search(
            query=query,
            top_k=top_k * 5
        )
        
        # Step 3: Normalize scores (for weighted fusion)
        if fusion_type == "weighted":
            normalized_dense, normalized_bm25 = self.normalizer.normalize_dense_and_bm25(
                dense_results, bm25_results
            )
            dense_results = normalized_dense
            bm25_results = normalized_bm25
        
        # Step 4: Fuse results
        if fusion_type == "weighted":
            fused_results = self._weighted_fusion(dense_results, bm25_results)
        else:  # rrf
            fused_results = self._reciprocal_rank_fusion(dense_results, bm25_results)
        
        # Step 5: Apply threshold filtering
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
            reranked_results=0
        )
        
        return final_results, metrics
```

**Fusion Strategy Comparison**:

```python
# Weighted Fusion:
# - Requires score normalization
# - Linear combination of scores
# - Weights control influence
# final_score = (0.7 * dense_score) + (0.3 * bm25_score)

# Reciprocal Rank Fusion (RRF):
# - Based on ranking positions, not scores
# - More robust to score scale differences
# - Doesn't require normalization
# RRF_score = Σ 1 / (k + rank)
# where k = 60 (constant)
```

### 7. Re-ranker (reranker.py)

**Technology**: Cohere API + AsyncIO + Retry Logic

**Key Implementation Details**:

```python
import cohere
from tenacity import retry, stop_after_attempt, wait_exponential

class CohereReRanker:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.COHERE_API_KEY
        self.model = model or settings.RERANK_MODEL
        self.top_n = settings.RERANK_TOP_N
        self.timeout = settings.RERANK_TIMEOUT
        
        # Initialize Cohere async client
        self.client = cohere.AsyncClient(api_key=self.api_key)
    
    async def rerank(self, query: str, documents: List[SearchResult], 
                     top_n: Optional[int] = None) -> RerankResponse:
        """Re-rank documents using Cohere's rerank API."""
        start_time = time.time()
        top_n = top_n or self.top_n
        
        # Extract document texts
        doc_texts = [doc.text for doc in documents]
        
        # Call Cohere rerank API
        response = await self.client.rerank(
            model=self.model,
            query=query,
            documents=doc_texts,
            top_n=min(top_n, len(documents))
        )
        
        # Process results
        reranked_results = []
        for result in response.results:
            original_doc = documents[result.index]
            
            reranked_result = SearchResult(
                chunk_id=original_doc.chunk_id,
                text=original_doc.text,
                score=result.relevance_score,  # Cohere score [0, 1]
                source="reranked",
                metadata=original_doc.metadata,
                original_score=original_doc.original_score
            )
            reranked_results.append(reranked_result)
        
        return RerankResponse(
            results=reranked_results,
            processing_time=time.time() - start_time
        )
    
    async def rerank_with_retry(self, query: str, documents: List[SearchResult],
                                top_n: Optional[int] = None, 
                                max_retries: int = 3) -> RerankResponse:
        """Re-rank with retry logic for transient failures."""
        last_error = None
        
        for attempt in range(1, max_retries + 1):
            try:
                return await self.rerank(query, documents, top_n)
            except RuntimeError as e:
                last_error = e
                if attempt < max_retries:
                    # Exponential backoff
                    wait_time = 2 ** attempt
                    await asyncio.sleep(wait_time)
        
        raise RuntimeError(f"Re-ranking failed after {max_retries} attempts: {str(last_error)}")
```

**Why Re-ranking?**

```python
# Initial Retrieval (FAISS + BM25):
# - Fast but approximate
# - Bi-encoders (separate encoding of query and document)
# - Good for recall, not optimal for precision

# Re-ranking (Cohere Cross-Encoder):
# - More accurate but slower
# - Cross-encoder (joint encoding of query-document pair)
# - Significantly improves precision for top-k results

# Pipeline:
# 1. Retrieve top 15 results with FAISS + BM25 (fast)
# 2. Re-rank top 15 with Cohere (accurate)
# 3. Return top 3 results (high precision)
```

### 8. QA Chain (qa_chain.py)

**Technology**: AsyncIO + OpenAI API + Prompt Engineering

**Key Implementation Details**:

```python
from openai import AsyncOpenAI

class QAChain:
    def __init__(self, embedding_service, hybrid_retriever, reranker, llm_model=None):
        self.embedding_service = embedding_service
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        
        # LLM configuration
        self.llm_model = llm_model or settings.LLM_MODEL
        self.temperature = settings.LLM_TEMPERATURE
        self.max_tokens = settings.LLM_MAX_TOKENS
        
        # Initialize OpenAI client
        self.openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    
    def _build_prompt(self, query: str, context: str, citations: list) -> str:
        """Build the prompt for the LLM with context and citation instructions."""
        # Build citation reference list
        citation_refs = [f"[{i}] {citation['chunk_id']}" for i, citation in enumerate(citations, 1)]
        
        prompt = f"""You are an expert AI assistant for a banking/insurance RAG system. 
Your task is to answer questions based ONLY on the provided context.

IMPORTANT RULES:
1. Answer ONLY based on the context provided below
2. If the context doesn't contain the answer, say "I don't have enough information..."
3. Always cite your sources using the citation references [1], [2], etc.
4. Be precise, accurate, and professional
5. For banking/insurance contexts, be extra careful with numerical data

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
        """Calculate confidence score based on retrieval scores."""
        if not search_results:
            return 0.0
        
        # Get scores from search results
        scores = [result.score for result in search_results]
        
        # Calculate average (mean) of scores
        confidence = sum(scores) / len(scores)
        
        # Ensure confidence is in [0, 1] range
        confidence = max(0.0, min(1.0, confidence))
        
        return confidence
    
    async def answer(self, query: str, top_k: Optional[int] = None,
                     threshold: Optional[float] = None, 
                     fusion_type: Optional[str] = None) -> QAResponse:
        """Answer a question using the complete RAG pipeline."""
        total_start_time = time.time()
        
        # Step 1: Generate query embedding
        retrieval_start = time.time()
        query_embedding = await self.embedding_service.embed_query(query)
        
        # Step 2: Hybrid search
        search_results, metrics = await self.hybrid_retriever.search(
            query=query,
            query_embedding=query_embedding,
            top_k=top_k or settings.TOP_K,
            threshold=threshold or settings.THRESHOLD,
            fusion_type=fusion_type or settings.FUSION_TYPE
        )
        retrieval_time = time.time() - retrieval_start
        
        # Check if we have any results
        if not search_results:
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
        
        # Create response
        response = QAResponse(
            answer=answer,
            citations=citations,
            confidence=confidence,
            retrieval_time=retrieval_time,
            rerank_time=rerank_time,
            llm_time=llm_time,
            total_time=time.time() - total_start_time,
            metadata={
                "metrics": metrics.model_dump(),
                "query": query,
                "fusion_type": fusion_type or settings.FUSION_TYPE,
                "threshold": threshold or settings.THRESHOLD,
                "top_k": top_k or settings.TOP_K
            },
            timestamp=time.time()
        )
        
        return response
```

**Complete Pipeline Flow**:

```python
# 1. User Query
query = "What are banking services?"

# 2. Generate Embedding (OpenAI)
query_embedding = await embedding_service.embed_query(query)
# Result: 1536-dimensional normalized vector

# 3. Hybrid Search
search_results, metrics = await hybrid_retriever.search(
    query=query,
    query_embedding=query_embedding,
    top_k=3,
    threshold=0.7,
    fusion_type="weighted"
)
# Result: Top 3 chunks with scores

# 4. Re-ranking
reranked_results = await reranker.rerank_with_retry(
    query=query,
    documents=search_results,
    top_n=3
)
# Result: Re-ranked chunks with Cohere scores

# 5. LLM Generation
answer, citations = await qa_chain._generate_answer(query, reranked_results)
# Result: Generated answer with citations

# 6. Confidence Calculation
confidence = qa_chain._calculate_confidence(reranked_results)
# Result: Confidence score (0.0 to 1.0)

# 7. Final Response
response = QAResponse(
    answer=answer,
    citations=citations,
    confidence=confidence,
    ...
)
```

---

## Async/Await Implementation

### Why Async?

The application uses async/await extensively for:

1. **I/O-bound operations**: API calls to OpenAI and Cohere
2. **Concurrency**: Multiple operations can run concurrently
3. **Performance**: Better resource utilization
4. **Scalability**: Handle multiple requests efficiently

### Async Service Example

```python
import asyncio
from openai import AsyncOpenAI

class EmbeddingService:
    def __init__(self, api_key: str):
        # Use AsyncOpenAI client (not synchronous OpenAI client)
        self.client = AsyncOpenAI(api_key=api_key)
    
    async def generate_embedding(self, text: str) -> np.ndarray:
        """Async method for generating embeddings."""
        # Await the async API call
        response = await self.client.embeddings.create(
            input=text,
            model=self.model
        )
        
        # Process response
        embedding = np.array(response.data[0].embedding, dtype=np.float32)
        return embedding
    
    async def close(self):
        """Close the async client."""
        await self.client.close()
```

### Concurrent Operations

```python
async def parallel_retrieval():
    """Example of concurrent retrieval."""
    # Create tasks
    task1 = dense_retriever.search(query_embedding, top_k=20)
    task2 = bm25_retriever.search(query, top_k=20)
    
    # Run concurrently
    dense_results, bm25_results = await asyncio.gather(task1, task2)
    
    # Both retrievals happen in parallel!
    return dense_results, bm25_results
```

### Async Context Manager

```python
class QAChain:
    async def __aenter__(self):
        """Async context manager entry."""
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.close()

# Usage
async with QAChain(embedding_service, hybrid_retriever, reranker) as qa_chain:
    response = await qa_chain.answer("What is insurance?")
    # Resources automatically cleaned up
```

---

## Data Models & Validation

### Pydantic v2 Models

**Purpose**: Type-safe data validation and serialization

**Key Features**:

```python
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
from datetime import datetime

class QAResponse(BaseModel):
    """Complete QA response model."""
    
    model_config = ConfigDict(strict=True)  # Strict validation
    
    answer: str = Field(..., description="Generated answer from LLM")
    citations: List[Citation] = Field(default_factory=list, description="Supporting citations")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    retrieval_time: float = Field(..., description="Retrieval time in seconds")
    rerank_time: float = Field(..., description="Rerank time in seconds")
    llm_time: float = Field(..., description="LLM generation time in seconds")
    total_time: float = Field(..., description="Total time in seconds")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Response metadata")
    timestamp: datetime = Field(default_factory=datetime.now, description="Response timestamp")
```

**Validation Examples**:

```python
# Valid response
response = QAResponse(
    answer="Banking services include...",
    citations=[...],
    confidence=0.85,
    retrieval_time=0.5,
    rerank_time=0.3,
    llm_time=2.1,
    total_time=2.9,
    metadata={},
    timestamp=datetime.now()
)

# Invalid response (will raise ValidationError)
try:
    response = QAResponse(
        answer="...",
        confidence=1.5,  # ERROR: Must be <= 1.0
        ...
    )
except ValidationError as e:
    print(e.errors())
    # [{'type': 'greater_than_equal', 'loc': ('confidence',), 'msg': 'Input should be greater than or equal to 0', ...}]
```

**Serialization**:

```python
# Convert to dictionary
response_dict = response.model_dump()

# Convert to JSON
response_json = response.model_dump_json()

# Exclude fields
response_dict = response.model_dump(exclude={'metadata'})

# Include only specific fields
response_dict = response.model_dump(include={'answer', 'confidence', 'citations'})
```

---

## Error Handling & Retries

### Exception Hierarchy

```python
# Custom exceptions
class RAGException(Exception):
    """Base exception for RAG system."""
    pass

class EmbeddingError(RAGException):
    """Embedding generation error."""
    pass

class RetrievalError(RAGException):
    """Retrieval error."""
    pass

class RerankError(RAGException):
    """Re-ranking error."""
    pass

class GenerationError(RAGException):
    """LLM generation error."""
    pass
```

### Retry Logic with Tenacity

```python
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

class EmbeddingService:
    @retry(
        stop=stop_after_attempt(3),  # Max 3 attempts
        wait=wait_exponential(multiplier=1, min=2, max=10),  # Exponential backoff
        retry=retry_if_exception_type(RuntimeError)  # Retry on RuntimeError
    )
    async def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding with retry logic."""
        try:
            response = await self.client.embeddings.create(
                input=text,
                model=self.model
            )
            return np.array(response.data[0].embedding, dtype=np.float32)
        except Exception as e:
            raise RuntimeError(f"Embedding generation failed: {str(e)}")
```

**Retry Strategy**:

```python
# Exponential backoff:
# Attempt 1: Immediate
# Attempt 2: Wait 2 seconds
# Attempt 3: Wait 4 seconds
# Total: 3 attempts over ~6 seconds

# wait_exponential(multiplier=1, min=2, max=10)
# wait = min(2^attempt, 10) seconds
```

### Error Handling Pattern

```python
async def answer(self, query: str) -> QAResponse:
    try:
        # Step 1: Generate embedding
        query_embedding = await self.embedding_service.embed_query(query)
        
        # Step 2: Hybrid search
        search_results, metrics = await self.hybrid_retriever.search(...)
        
        # Step 3: Re-ranking
        reranked_results = await self.reranker.rerank_with_retry(...)
        
        # Step 4: Generate answer
        answer, citations = await self._generate_answer(query, reranked_results)
        
        return QAResponse(...)
    
    except ValueError as e:
        # Invalid input
        logger.error(f"Invalid input: {str(e)}")
        raise
    
    except RuntimeError as e:
        # Service failure
        logger.error(f"Pipeline failed: {str(e)}")
        raise
    
    except Exception as e:
        # Unexpected error
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        raise RuntimeError(f"QA pipeline failed: {str(e)}")
```

---

## Performance Optimizations

### 1. Batch Processing

```python
# ❌ Bad: Individual API calls
for text in texts:
    embedding = await client.embeddings.create(input=text, model=model)

# ✅ Good: Batch API call
response = await client.embeddings.create(input=texts, model=model)
# Single API call for all texts
```

### 2. Connection Pooling

```python
# Create client once, reuse for multiple requests
class EmbeddingService:
    def __init__(self, api_key: str):
        # Client is created once and reused
        self.client = AsyncOpenAI(api_key=api_key)
    
    async def close(self):
        # Close client when done
        await self.client.close()
```

### 3. Async Operations

```python
# ❌ Bad: Sequential operations
dense_results = await dense_retriever.search(...)
bm25_results = await bm25_retriever.search(...)

# ✅ Good: Concurrent operations
dense_task = dense_retriever.search(...)
bm25_task = bm25_retriever.search(...)
dense_results, bm25_results = await asyncio.gather(dense_task, bm25_task)
```

### 4. Caching

```python
from functools import lru_cache

class EmbeddingService:
    @lru_cache(maxsize=1000)
    def _cached_embedding(self, text: str) -> tuple:
        """Cache embeddings for repeated queries."""
        # Convert numpy array to tuple for hashing
        embedding = await self.generate_embedding(text)
        return tuple(embedding)
```

### 5. Index Optimization

```python
# For large datasets (> 1M vectors), use IVF index:
# faiss.IndexIVFFlat instead of faiss.IndexFlatIP

# IVF (Inverted File) index:
# - Partitions vectors into clusters
# - Faster search at slight accuracy cost
# - O(log n) complexity

# Example:
quantizer = faiss.IndexFlatIP(dimension)
index = faiss.IndexIVFFlat(quantizer, dimension, nlist=100)
index.train(embeddings)
index.add(embeddings)
```

---

## Testing Strategy

### Unit Test Example

```python
import pytest
from unittest.mock import Mock, AsyncMock

@pytest.mark.asyncio
async def test_embedding_service():
    """Test embedding service."""
    # Create mock client
    mock_client = AsyncMock()
    mock_response = Mock()
    mock_response.data = [Mock(embedding=[0.1, 0.2, 0.3])]
    mock_client.embeddings.create.return_value = mock_response
    
    # Create service with mock
    service = EmbeddingService(api_key="test-key")
    service.client = mock_client
    
    # Test embedding generation
    embedding = await service.generate_embedding("test text")
    
    # Assertions
    assert embedding is not None
    assert len(embedding) == 1536
    mock_client.embeddings.create.assert_called_once()
```

### Integration Test Example

```python
@pytest.mark.asyncio
async def test_hybrid_retriever_integration():
    """Test hybrid retriever with real indices."""
    # Load real indices
    dense_retriever = DenseRetriever("data/faiss_index.index")
    bm25_retriever = BM25Retriever("data/bm25_index.pkl")
    
    dense_retriever.load_index()
    bm25_retriever.load_index()
    
    # Create hybrid retriever
    hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever)
    
    # Test search
    query_embedding = np.random.randn(1536)
    query_embedding = query_embedding / np.linalg.norm(query_embedding)
    
    results, metrics = await hybrid_retriever.search(
        query="test query",
        query_embedding=query_embedding,
        top_k=3
    )
    
    # Assertions
    assert len(results) <= 3
    assert all(0.0 <= r.score <= 1.0 for r in results)
```

### Test Fixtures

```python
# conftest.py
import pytest

@pytest.fixture
def sample_chunks():
    """Create sample chunks for testing."""
    return [
        Chunk(
            chunk_id="chunk_1",
            text="Banking services include loans and deposits.",
            metadata={"source": "banking_guide.pdf"}
        ),
        Chunk(
            chunk_id="chunk_2",
            text="Insurance policies provide coverage for risks.",
            metadata={"source": "insurance_handbook.pdf"}
        )
    ]

@pytest.fixture
def mock_embedding_service():
    """Create mock embedding service."""
    service = Mock(spec=EmbeddingService)
    service.embed_query = AsyncMock(return_value=np.random.randn(1536))
    return service
```

---

## Query Expansion

### HyDE (Hypothetical Document Embeddings)

**Purpose**: Bridge the vocabulary gap between user queries and document corpus.

**Implementation**:

```python
class QueryExpansionService:
    async def generate_hyde_query(self, query: str) -> str:
        """
        Generate a hypothetical answer to the query.
        
        HyDE works by:
        1. Generating a plausible answer using LLM
        2. Converting the answer to an embedding
        3. Using this embedding for retrieval
        4. The hypothetical answer acts as a "bridge" between query and document vocabulary
        """
        prompt = f"""Generate a detailed, factual hypothetical answer to the following question.
        The answer should be written as if it were extracted from a banking/insurance document.
        
        Question: {query}
        
        Hypothetical Answer (write 2-3 sentences):"""
        
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[...],
            temperature=0.7,
            max_tokens=200
        )
        
        return response.choices[0].message.content.strip()
```

**Why HyDE Works**:

```python
# Problem: Query-Document Vocabulary Mismatch
# Query: "loan eligibility"
# Document: "qualification criteria for lending"

# HyDE Solution:
# 1. Generate hypothetical answer: "Loan eligibility includes age requirements, 
#    income verification, and credit score minimums..."
# 2. Embed hypothetical answer (contains document-like vocabulary)
# 3. Retrieve using this embedding
# 4. Better matches with actual documents
```

### Multi-Query Retrieval

**Purpose**: Improve recall by retrieving documents for multiple query formulations.

**Implementation**:

```python
async def generate_multi_queries(self, query: str, num_queries: int = 3) -> List[str]:
    """
    Generate multiple alternate formulations of the query.
    
    Multi-query retrieval:
    1. Generates different ways to ask the same question
    2. Retrieves documents for each variant
    3. Merges and deduplicates results
    4. Improves recall by covering different query perspectives
    """
    prompt = f"""Generate {num_queries} different ways to ask the following question.
    Each alternate question should capture the same intent but use different wording.
    
    Original Question: {query}
    
    Alternate Questions (one per line, no numbering):"""
    
    response = await self.client.chat.completions.create(
        model=self.model,
        messages=[...],
        temperature=0.7,
        max_tokens=300
    )
    
    # Parse response
    content = response.choices[0].message.content.strip()
    alternate_queries = [line.strip() for line in content.split('\n') if line.strip()]
    
    return alternate_queries[:num_queries]
```

**Example**:

```python
# Original Query: "What are loan eligibility rules?"

# Generated Multi-Queries:
# 1. "What qualifies a person for a loan?"
# 2. "Loan approval requirements"
# 3. "Eligibility criteria for loans"

# Retrieve for all 4 queries (original + 3 multi-queries)
# Merge and deduplicate results
# Better coverage of relevant documents
```

### Query Expansion Pipeline

```python
async def expand_query(
    self,
    query: str,
    use_hyde: bool = True,
    use_multi_query: bool = True,
    num_multi_queries: int = 3
) -> Dict[str, Any]:
    """
    Expand query using HyDE and/or Multi-Query strategies.
    
    Returns:
        Dictionary containing:
        - original_query: Original query
        - hyde_query: HyDE query (if use_hyde=True)
        - multi_queries: List of alternate queries (if use_multi_query=True)
        - all_queries: List of all queries for retrieval
    """
    result = {
        "original_query": query,
        "hyde_query": None,
        "multi_queries": [],
        "all_queries": [query]
    }
    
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
    
    return result
```

## Result Deduplication

### Purpose

When using query expansion (HyDE + Multi-Query), the same chunks may be retrieved multiple times with different scores. The deduplication utility:

1. Merges results from all queries
2. Deduplicates by chunk_id
3. Keeps the highest score for each chunk
4. Sorts by final score

### Implementation

```python
class ResultDeduplicator:
    @staticmethod
    def deduplicate_results(results: List[SearchResult]) -> List[SearchResult]:
        """
        Deduplicate search results by chunk_id, keeping the highest score.
        """
        # Use dictionary to keep highest score for each chunk_id
        best_results: Dict[str, SearchResult] = {}
        
        for result in results:
            chunk_id = result.chunk_id
            
            if chunk_id not in best_results:
                best_results[chunk_id] = result
            else:
                # Duplicate - keep the one with higher score
                existing = best_results[chunk_id]
                if result.score > existing.score:
                    best_results[chunk_id] = result
        
        # Convert back to list and sort by score descending
        deduplicated = list(best_results.values())
        deduplicated.sort(key=lambda x: x.score, reverse=True)
        
        return deduplicated
    
    @staticmethod
    def merge_and_deduplicate(
        result_lists: List[List[SearchResult]]
    ) -> List[SearchResult]:
        """
        Merge multiple result lists and deduplicate.
        """
        # Flatten all results
        all_results = []
        for results in result_lists:
            all_results.extend(results)
        
        # Deduplicate
        return ResultDeduplicator.deduplicate_results(all_results)
```

### Usage in QA Chain

```python
# Retrieve for each expanded query
all_results = []
for q in all_queries:
    query_embedding = await self.embedding_service.embed_query(q)
    search_results, metrics = await self.hybrid_retriever.search(
        query=q,
        query_embedding=query_embedding,
        top_k=top_k * 5  # Retrieve more for deduplication
    )
    all_results.extend(search_results)

# Deduplicate and merge results from all queries
deduplicated_results = ResultDeduplicator.merge_and_deduplicate([all_results])

# Apply threshold and take top_k
filtered_results = [r for r in deduplicated_results if r.score >= threshold]
search_results = filtered_results[:top_k]
```

## Updated Pipeline Flow

```
User Query
      ↓
Query Expansion
      ↓
├─ HyDE Generation (hypothetical answer)
      ↓
├─ Multi-Query Generation (3 alternate queries)
      ↓
All Queries: [original, hyde, query1, query2, query3]
      ↓
Generate Embeddings for All Queries (Parallel)
      ↓
Hybrid Search for Each Query
      ↓
Merge All Results
      ↓
Deduplicate (Keep Highest Score per Chunk)
      ↓
Threshold Filtering (≥ 0.7)
      ↓
Top-K Selection (Top 3)
      ↓
Cohere ReRank
      ↓
Top 3 Results
      ↓
GPT-4o Generation
      ↓
Answer + Citations + Confidence
```

## Configuration

### Query Expansion Settings

```python
# config.py

# Query Expansion Configuration
USE_HYDE: bool = True
USE_MULTI_QUERY: bool = True
NUM_MULTI_QUERIES: int = 3
HYDE_TEMPERATURE: float = 0.7
MULTI_QUERY_TEMPERATURE: float = 0.7
```

### Runtime Configuration

```python
from config import update_config

# Disable query expansion
update_config(
    USE_HYDE=False,
    USE_MULTI_QUERY=False
)

# Adjust number of multi-queries
update_config(
    NUM_MULTI_QUERIES=5
)
```

## Performance Considerations

### Query Expansion Overhead

```python
# Query expansion adds:
# - HyDE: ~1-2s (1 LLM call)
# - Multi-Query: ~1-2s (1 LLM call)
# - Total expansion time: ~2-4s

# But improves retrieval quality:
# - Better recall (more relevant documents)
# - Better precision (better ranked documents)
# - Net improvement in answer quality
```

### Optimization Strategies

```python
# 1. Parallel embedding generation
embeddings = await asyncio.gather(*[
    embedding_service.embed_query(q) for q in all_queries
])

# 2. Parallel retrieval
search_tasks = [
    hybrid_retriever.search(query=q, query_embedding=emb, top_k=15)
    for q, emb in zip(all_queries, embeddings)
]
results = await asyncio.gather(*search_tasks)

# 3. Efficient deduplication
deduplicated = ResultDeduplicator.merge_and_deduplicate(results)
```

## Testing

### Query Expansion Tests

```python
@pytest.mark.asyncio
async def test_expand_query_with_hyde_and_multi_query():
    """Test query expansion with both HyDE and Multi-Query."""
    # Mock OpenAI client
    mock_client = AsyncMock()
    
    # Mock responses
    hyde_response = Mock()
    hyde_response.choices = [Mock(message=Mock(content="Hypothetical answer..."))]
    
    multi_query_response = Mock()
    multi_query_response.choices = [Mock(message=Mock(content="Query 1\nQuery 2\nQuery 3"))]
    
    mock_client.chat.completions.create.side_effect = [
        hyde_response, 
        multi_query_response
    ]
    
    # Test expansion
    service = QueryExpansionService(api_key="test-key")
    service.client = mock_client
    
    result = await service.expand_query(
        query="What are loan eligibility rules?",
        use_hyde=True,
        use_multi_query=True,
        num_multi_queries=3
    )
    
    # Assertions
    assert result["hyde_query"] is not None
    assert len(result["multi_queries"]) == 3
    assert len(result["all_queries"]) == 5
```

### Deduplication Tests

```python
@pytest.mark.asyncio
async def test_deduplicate_results():
    """Test deduplication keeps highest score."""
    results = [
        SearchResult(chunk_id="chunk_1", score=0.9, ...),
        SearchResult(chunk_id="chunk_1", score=0.7, ...),  # Duplicate
    ]
    
    deduplicated = ResultDeduplicator.deduplicate_results(results)
    
    assert len(deduplicated) == 1
    assert deduplicated[0].score == 0.9  # Keeps highest
```

## Summary

This technical documentation covers:

1. **Architecture**: Clean layered architecture with dependency injection
2. **Design Patterns**: Dependency Injection, Singleton, Factory, Strategy, Template Method
3. **Core Components**: Detailed implementation of each component
4. **Async/Await**: Full async implementation for performance
5. **Data Models**: Pydantic v2 for type safety and validation
6. **Error Handling**: Comprehensive error handling with retries
7. **Performance**: Batch processing, connection pooling, caching
8. **Query Expansion**: HyDE and Multi-Query for improved retrieval
9. **Result Deduplication**: Merge and deduplicate results from multiple queries
10. **Testing**: Unit and integration test strategies

The implementation follows Python best practices and modern async patterns for building production-ready RAG systems.
