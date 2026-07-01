# Advanced RAG - Hybrid Search & QA Pipeline

A production-ready Python implementation of an Advanced RAG (Retrieval-Augmented Generation) system with hybrid search capabilities, combining dense (FAISS) and sparse (BM25) retrieval with Cohere re-ranking and GPT-4o for question answering.

## 🎯 Features

### Core Capabilities
- **Hybrid Search**: Combines dense (semantic) and sparse (keyword) retrieval
- **Dual Retrieval Strategies**:
  - FAISS with cosine similarity for semantic search
  - BM25 for keyword-based search
- **Query Expansion**:
  - **HyDE (Hypothetical Document Embeddings)**: Generates hypothetical answers to bridge vocabulary gaps
  - **Multi-Query Retrieval**: Generates multiple query formulations for improved recall
- **Score Normalization**: Min-Max normalization for fair fusion
- **Multiple Fusion Strategies**:
  - Weighted Fusion (default)
  - Reciprocal Rank Fusion (RRF)
- **Result Deduplication**: Merges and deduplicates results from multiple queries
- **Cohere Re-ranking**: Improves result quality with cross-encoder models (cohere-rerank-v3.5)
- **GPT-4o Integration**: Generates accurate, cited answers
- **Streaming Support**: Real-time token streaming for responses
- **Confidence Scoring**: Calculates reliability of answers
- **Citation Tracking**: Every factual statement is traceable to source chunks

### Production Features
- ✅ **Async Architecture**: Full async/await support for high performance
- ✅ **Dependency Injection**: No global objects, easy testing
- ✅ **Comprehensive Logging**: Performance metrics and debugging
- ✅ **Error Handling**: Robust error handling with retries
- ✅ **Pydantic v2 Models**: Type-safe data validation
- ✅ **Unit Tests**: Comprehensive test coverage with pytest
- ✅ **Centralized Configuration**: Easy to modify via config file or env vars
- ✅ **CLI Interface**: Interactive and single-query modes

## 🏗️ Architecture

```
User Query
    ↓
Generate Query Embedding (OpenAI)
    ↓
Normalize Query Embedding
    ↓
┌─────────────────────────────────────┐
│  Parallel Retrieval                 │
│  ┌──────────────┐  ┌─────────────┐ │
│  │ FAISS Dense  │  │ BM25 Sparse │ │
│  │ Search       │  │ Search      │ │
│  └──────────────┘  └─────────────┘ │
└─────────────────────────────────────┘
    ↓
Score Normalization (Min-Max)
    ↓
Hybrid Fusion (Weighted or RRF)
    ↓
Threshold Filtering (≥ 0.7)
    ↓
Top-K Selection (Top 3)
    ↓
Cohere Re-ranking
    ↓
GPT-4o Generation
    ↓
Answer + Citations + Confidence
```

## 📦 Installation

### Prerequisites
- Python 3.9+
- OpenAI API Key
- Cohere API Key

### Setup

1. **Clone the repository**
```bash
cd rag
```

2. **Create virtual environment**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Configure environment**
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your API keys
nano .env
```

5. **Set up your indices**
```python
# You need to have:
# - data/faiss_index.index (FAISS index with normalized embeddings)
# - data/bm25_index.pkl (BM25 index)
```

## 🚀 Usage

### Command Line Interface

#### Interactive Mode
```bash
python main.py --interactive
```

#### Single Query
```bash
python main.py --query "What are banking services?"
```

#### Streaming Response
```bash
python main.py --query "What are insurance policies?" --stream
```

#### Custom Configuration
```bash
python main.py \
  --query "What is investment?" \
  --top-k 5 \
  --threshold 0.8 \
  --fusion rrf \
  --log-level DEBUG
```

### Python API

#### Basic Usage
```python
import asyncio
from main import RAGPipeline

async def main():
    # Initialize pipeline
    pipeline = RAGPipeline(
        faiss_index_path="data/faiss_index.index",
        bm25_index_path="data/bm25_index.pkl"
    )
    
    # Load indices
    await pipeline.load_indices()
    
    # Process query
    response = await pipeline.query(
        question="What are banking services?",
        top_k=3,
        threshold=0.7,
        fusion_type="weighted"
    )
    
    # Print results
    print(f"Answer: {response.answer}")
    print(f"Confidence: {response.confidence:.3f}")
    print(f"Citations: {len(response.citations)}")
    
    # Cleanup
    await pipeline.close()

asyncio.run(main())
```

#### Streaming Response
```python
async def stream_example():
    pipeline = RAGPipeline()
    await pipeline.load_indices()
    
    print("Answer: ", end="", flush=True)
    async for token in pipeline.query_stream("What is insurance?"):
        print(token, end="", flush=True)
    print()
    
    await pipeline.close()

asyncio.run(stream_example())
```

#### Direct Component Usage
```python
from embeddings import EmbeddingService
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Retriever
from retriever_hybrid import HybridRetriever
from reranker import CohereReRanker
from qa_chain import QAChain

# Initialize services
embedding_service = EmbeddingService()
dense_retriever = DenseRetriever()
bm25_retriever = BM25Retriever()
hybrid_retriever = HybridRetriever(dense_retriever, bm25_retriever)
reranker = CohereReRanker()
qa_chain = QAChain(embedding_service, hybrid_retriever, reranker)

# Load indices
dense_retriever.load_index("data/faiss_index.index")
bm25_retriever.load_index("data/bm25_index.pkl")

# Process query
response = await qa_chain.answer("What are banking services?")
```

## ⚙️ Configuration

### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `OPENAI_API_KEY` | OpenAI API key | - | Yes |
| `COHERE_API_KEY` | Cohere API key | - | Yes |
| `LLM_MODEL` | LLM model name | `gpt-4o` | No |
| `EMBEDDING_MODEL` | Embedding model | `gpt-4o-mini` | No |
| `TOP_K` | Number of results | `3` | No |
| `THRESHOLD` | Score threshold | `0.7` | No |
| `DENSE_WEIGHT` | Dense retrieval weight | `0.7` | No |
| `BM25_WEIGHT` | BM25 retrieval weight | `0.3` | No |
| `FUSION_TYPE` | Fusion strategy | `weighted` | No |
| `RERANK_MODEL` | Cohere rerank model | `cohere-rerank-v3.5` | No |

### Runtime Configuration

```python
from config import update_config

# Update configuration at runtime
update_config(
    TOP_K=5,
    THRESHOLD=0.8,
    FUSION_TYPE="rrf"
)
```

## 🔬 Retrieval Strategies

### Dense Retrieval (FAISS)
- Uses FAISS `IndexFlatIP` for exact inner product search
- Embeddings are L2-normalized for cosine similarity
- Inner product = cosine similarity when vectors are normalized
- Best for semantic similarity and conceptual matching

### Sparse Retrieval (BM25)
- Traditional keyword-based retrieval
- TF-IDF inspired scoring with term frequency saturation
- Document length normalization
- Best for exact keyword matching

### Hybrid Fusion

#### Weighted Fusion (Default)
```python
final_score = (0.7 * dense_score) + (0.3 * bm25_score)
```
- Simple linear combination
- Requires score normalization first
- Weights control influence of each retriever

#### Reciprocal Rank Fusion (RRF)
```python
RRF_score = Σ 1 / (k + rank)
```
- Based on ranking positions, not scores
- More robust to score scale differences
- Doesn't require normalization

### Score Normalization

**Why is normalization required?**
- Dense scores: [0, 1] (cosine similarity)
- BM25 scores: [0, 20+] (unbounded)
- Without normalization, BM25 would dominate weighted fusion

**Min-Max Normalization:**
```python
normalized_score = (score - min_score) / (max_score - min_score + 1e-10)
```

## 📊 Confidence Calculation

Confidence is calculated as the **average of top retrieval scores**:

```python
confidence = (score1 + score2 + score3) / 3
```

**Confidence Levels:**
- **High** (0.8-1.0): Strong evidence from multiple high-scoring sources
- **Medium** (0.5-0.8): Moderate evidence from sources
- **Low** (0.0-0.5): Weak evidence or few sources

## 🧪 Testing

### Run All Tests
```bash
pytest tests/ -v
```

### Run Specific Test File
```bash
pytest tests/test_dense.py -v
pytest tests/test_bm25.py -v
pytest tests/test_hybrid.py -v
pytest tests/test_reranker.py -v
pytest tests/test_qa_chain.py -v
```

### Run with Coverage
```bash
pytest tests/ --cov=. --cov-report=html
```

### Test Categories
- **Unit Tests**: Test individual components
- **Integration Tests**: Test complete pipelines
- **Mock Tests**: Test without external API calls

## 📁 Project Structure

```
rag/
├── config.py                    # Centralized configuration
├── models.py                    # Pydantic v2 models
├── embeddings.py                # Embedding service
├── retriever_dense.py           # FAISS dense retrieval
├── retriever_bm25.py            # BM25 sparse retrieval
├── retriever_hybrid.py          # Hybrid search with fusion
├── reranker.py                  # Cohere re-ranking
├── qa_chain.py                  # Complete QA pipeline
├── main.py                      # CLI entry point
│
├── services/
│   ├── openai_service.py        # OpenAI API wrapper
│   └── cohere_service.py        # Cohere API wrapper
│
├── utils/
│   ├── normalization.py         # Score normalization
│   ├── confidence.py            # Confidence calculation
│   └── logging_config.py        # Logging configuration
│
├── tests/
│   ├── __init__.py
│   ├── test_dense.py            # Dense retriever tests
│   ├── test_bm25.py             # BM25 retriever tests
│   ├── test_hybrid.py           # Hybrid retriever tests
│   ├── test_reranker.py         # Re-ranker tests
│   └── test_qa_chain.py         # QA chain tests
│
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment configuration template
└── README.md                    # This file
```

## 🔍 Key Concepts Explained

### FAISS Cosine Similarity
FAISS `IndexFlatIP` computes inner product (dot product). When embeddings are L2-normalized:
```
cosine_similarity = (A·B) / (||A|| × ||B||)
                  = (A·B) / (1 × 1)  [when normalized]
                  = A·B                [inner product]
```

### BM25 Normalization
BM25 scores are unbounded (0 to 20+). Min-Max normalization maps them to [0, 1]:
```
normalized = (score - min) / (max - min + ε)
```
This ensures fair combination with dense retrieval scores.

### Hybrid Fusion
Combines results from multiple retrievers:
- **Weighted**: Linear combination of normalized scores
- **RRF**: Rank-based fusion, robust to score scale differences

### Cohere Re-ranking
Uses cross-encoder model to re-rank initial retrieval results:
- More accurate than bi-encoders
- Considers query-document pairs jointly
- Significantly improves precision

## 🎓 Usage Examples

### Banking/Insurance RAG

```python
# Query about banking services
response = await pipeline.query(
    "What types of loans are available for home purchase?"
)

# Output:
# Answer: Based on the provided context, home purchase loans include...
# [1] chunk_001: "Home loans are available with fixed and variable rates..."
# [2] chunk_002: "Mortgage options include conventional, FHA, and VA loans..."
# Confidence: 0.892
```

### Streaming for Real-time Applications

```python
# Stream response for better UX
async for token in pipeline.query_stream("Explain insurance coverage"):
    print(token, end="", flush=True)
```

### Custom Fusion Strategy

```python
# Use RRF for better robustness
response = await pipeline.query(
    "What is life insurance?",
    fusion_type="rrf",
    top_k=5
)
```

## 🛡️ Error Handling

The system handles:
- ✅ FAISS failures (index not found, dimension mismatch)
- ✅ Cohere failures (rate limits, authentication, timeouts)
- ✅ OpenAI failures (API errors, timeouts)
- ✅ Empty retrieval results
- ✅ Missing chunk metadata
- ✅ Timeout exceptions
- ✅ Retry logic with exponential backoff

## 📈 Performance

### Optimization Tips
1. **Batch Processing**: Use batch embedding generation
2. **Caching**: Cache frequent queries
3. **Index Optimization**: Use IVF indexes for large corpora
4. **Async Operations**: All I/O is async for concurrency
5. **Connection Pooling**: Reuse API clients

### Typical Latencies
- Embedding generation: ~100-200ms
- Dense retrieval: ~10-50ms
- BM25 retrieval: ~5-20ms
- Re-ranking: ~200-500ms
- LLM generation: ~1-3s
- **Total**: ~2-4s for complete pipeline

## 🔐 Security

- API keys stored in environment variables
- No hardcoded credentials
- Input validation with Pydantic
- Error messages don't expose sensitive data
- Configurable timeouts to prevent DoS

## 📝 License

This project is provided as-is for educational and commercial use.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

## 📞 Support

For issues and questions:
- Check the documentation
- Review test files for usage examples
- Ensure API keys are correctly configured

## 🎯 Roadmap

- [ ] Add support for multiple embedding models
- [ ] Implement query expansion
- [ ] Add hybrid search with learned weights
- [ ] Support for multi-modal RAG
- [ ] Add conversation history/memory
- [ ] Implement answer verification
- [ ] Add support for local LLMs (Llama, Mistral)
- [ ] Graph RAG integration

## 🙏 Acknowledgments

- FAISS by Facebook AI Research
- BM25 by Robertson et al.
- Cohere for re-ranking API
- OpenAI for embeddings and GPT-4o

---

**Built for enterprise-grade banking/insurance RAG applications** 🏦