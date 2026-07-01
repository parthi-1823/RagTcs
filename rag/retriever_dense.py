"""
Dense retrieval using FAISS with normalized embeddings.
Implements cosine similarity search using FAISS IndexFlatIP.
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
import numpy as np
import faiss

from config import settings
from models import Chunk, SearchResult

logger = logging.getLogger(__name__)


class DenseRetriever:
    """
    Dense retrieval using FAISS for semantic search.
    
    Uses FAISS IndexFlatIP (Inner Product) which, when combined with
    normalized embeddings, computes cosine similarity.
    
    Cosine Similarity Explanation:
    - Cosine similarity measures the angle between two vectors
    - Formula: cos(θ) = (A·B) / (||A|| * ||B||)
    - When vectors are L2-normalized (||A|| = ||B|| = 1), this simplifies to: cos(θ) = A·B
    - FAISS IndexFlatIP computes the inner product (dot product)
    - Therefore, with normalized embeddings, IndexFlatIP directly gives cosine similarity
    - This is more efficient than computing cosine similarity manually
    
    Attributes:
        index: FAISS index for vector search
        chunks: List of all chunks in the corpus
        chunk_id_to_idx: Mapping from chunk_id to FAISS index
    """
    
    def __init__(self, index_path: Optional[str] = None):
        """
        Initialize the dense retriever.
        
        Args:
            index_path: Path to FAISS index file (uses settings if not provided)
            
        Raises:
            ValueError: If index is not loaded
        """
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.index: Optional[faiss.Index] = None
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        self.dimension = settings.EMBEDDING_DIMENSION
        
        logger.info(f"Initialized DenseRetriever with index path: {self.index_path}")
    
    def load_index(self, index_path: Optional[str] = None) -> None:
        """
        Load FAISS index from disk.
        
        Args:
            index_path: Path to FAISS index file
            
        Raises:
            FileNotFoundError: If index file doesn't exist
            RuntimeError: If index loading fails
        """
        path = index_path or self.index_path
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(path)
            
            if self.index.d != self.dimension:
                raise ValueError(
                    f"Index dimension ({self.index.d}) doesn't match "
                    f"expected dimension ({self.dimension})"
                )
            
            logger.info(
                f"Loaded FAISS index from {path} with {self.index.ntotal} vectors "
                f"and dimension {self.index.d}"
            )
            
        except FileNotFoundError:
            logger.error(f"FAISS index file not found: {path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {str(e)}")
            raise RuntimeError(f"Failed to load FAISS index: {str(e)}")
    
    def set_chunks(self, chunks: List[Chunk]) -> None:
        """
        Set the corpus chunks and build chunk_id to index mapping.
        
        Args:
            chunks: List of all chunks in the corpus
            
        Raises:
            ValueError: If chunks don't have embeddings or count doesn't match index
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        
        # Validate embeddings
        for i, chunk in enumerate(chunks):
            if chunk.embedding is None:
                raise ValueError(f"Chunk {chunk.chunk_id} at index {i} has no embedding")
        
        # Validate count matches index
        if self.index and len(chunks) != self.index.ntotal:
            raise ValueError(
                f"Chunks count ({len(chunks)}) doesn't match "
                f"FAISS index size ({self.index.ntotal})"
            )
        
        self.chunks = chunks
        
        # Build mapping from chunk_id to FAISS index position
        # Assumes chunks are in the same order as they were added to FAISS
        self.chunk_id_to_idx = {chunk.chunk_id: idx for idx, chunk in enumerate(chunks)}
        
        logger.info(f"Set {len(chunks)} chunks for dense retrieval")
    
    def build_index(self, chunks: List[Chunk]) -> None:
        """
        Build FAISS index from chunks with embeddings.
        
        Args:
            chunks: List of chunks with embeddings
            
        Raises:
            ValueError: If chunks are invalid
            RuntimeError: If index building fails
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        
        try:
            # Extract embeddings
            embeddings = []
            for chunk in chunks:
                if chunk.embedding is None:
                    raise ValueError(f"Chunk {chunk.chunk_id} has no embedding")
                embeddings.append(chunk.embedding)
            
            # Convert to numpy array
            embeddings_array = np.array(embeddings, dtype=np.float32)
            
            # Create FAISS index (IndexFlatIP for inner product = cosine similarity with normalized vectors)
            # IndexFlatIP is exact (no approximation) and works well for small to medium datasets
            self.index = faiss.IndexFlatIP(self.dimension)
            
            # Add vectors to index
            self.index.add(embeddings_array)
            
            # Set chunks and build mapping
            self.set_chunks(chunks)
            
            logger.info(
                f"Built FAISS index with {self.index.ntotal} vectors "
                f"of dimension {self.dimension}"
            )
            
        except Exception as e:
            logger.error(f"Failed to build FAISS index: {str(e)}")
            raise RuntimeError(f"Failed to build FAISS index: {str(e)}")
    
    def save_index(self, index_path: Optional[str] = None) -> None:
        """
        Save FAISS index to disk.
        
        Args:
            index_path: Path to save the index
            
        Raises:
            RuntimeError: If saving fails
        """
        if self.index is None:
            raise RuntimeError("No index to save. Build or load an index first.")
        
        path = index_path or self.index_path
        
        try:
            faiss.write_index(self.index, path)
            logger.info(f"Saved FAISS index to {path}")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {str(e)}")
            raise RuntimeError(f"Failed to save FAISS index: {str(e)}")
    
    async def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20
    ) -> List[SearchResult]:
        """
        Search for similar chunks using dense retrieval.
        
        Args:
            query_embedding: Normalized query embedding vector
            top_k: Number of top results to return
            
        Returns:
            List of SearchResult objects with scores from dense retrieval
            
        Raises:
            ValueError: If index not loaded or query_embedding invalid
            RuntimeError: If search fails
        """
        start_time = time.time()
        
        if self.index is None:
            raise ValueError("FAISS index not loaded. Call load_index() or build_index() first.")
        
        if query_embedding is None or len(query_embedding) == 0:
            raise ValueError("Query embedding cannot be empty")
        
        # Ensure query embedding is normalized
        # This is critical for cosine similarity with IndexFlatIP
        query_embedding = np.array(query_embedding, dtype=np.float32)
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_embedding = query_embedding / norm
        
        # Reshape for FAISS (expects 2D array)
        query_embedding = query_embedding.reshape(1, -1)
        
        try:
            # Search FAISS index
            # Returns: scores (inner product = cosine similarity for normalized vectors)
            #          indices (positions in the index)
            scores, indices = self.index.search(query_embedding, min(top_k, self.index.ntotal))
            
            # Convert to SearchResult objects
            results = []
            for score, idx in zip(scores[0], indices[0]):
                # Skip invalid indices (FAISS returns -1 for empty slots)
                if idx == -1:
                    continue
                
                # Get chunk
                chunk = self.chunks[idx]
                
                # Create SearchResult
                # Score is already cosine similarity (0.0 to 1.0) due to normalization
                result = SearchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=float(score),  # Inner product = cosine similarity for normalized vectors
                    source="dense",
                    metadata=chunk.metadata,
                    original_score=float(score)
                )
                results.append(result)
            
            elapsed_time = time.time() - start_time
            logger.info(
                f"Dense retrieval completed in {elapsed_time:.3f}s, "
                f"found {len(results)} results"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"Dense retrieval failed: {str(e)}")
            raise RuntimeError(f"Dense retrieval failed: {str(e)}")
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[Chunk]:
        """
        Retrieve a chunk by its ID.
        
        Args:
            chunk_id: Unique chunk identifier
            
        Returns:
            Chunk object or None if not found
        """
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
    
    def get_index_size(self) -> int:
        """
        Get the number of vectors in the FAISS index.
        
        Returns:
            Number of vectors in the index
        """
        return self.index.ntotal if self.index else 0
    
    def get_corpus_size(self) -> int:
        """
        Get the number of chunks in the corpus.
        
        Returns:
            Number of chunks
        """
        return len(self.chunks)
    
    async def close(self):
        """Clean up resources."""
        self.index = None
        self.chunks = []
        self.chunk_id_to_idx = {}
        logger.info("DenseRetriever resources cleaned up")