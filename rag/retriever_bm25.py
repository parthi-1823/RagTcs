"""
BM25 sparse retrieval using rank-bm25 library.
Implements traditional keyword-based search for hybrid retrieval.
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any
import pickle
import numpy as np
from rank_bm25 import BM25Okapi

from config import settings
from models import Chunk, SearchResult

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    BM25 sparse retrieval for keyword-based search.
    
    BM25 (Best Matching 25) is a probabilistic retrieval function that ranks
    documents based on query term frequency, inverse document frequency, and
    document length normalization.
    
    Key Concepts:
    - TF (Term Frequency): How often a term appears in a document
    - IDF (Inverse Document Frequency): How rare a term is across all documents
    - Document Length Normalization: Prevents bias towards longer documents
    
    BM25 Formula:
    score(D, Q) = Σ IDF(q_i) * (f(q_i, D) * (k1 + 1)) / (f(q_i, D) + k1 * (1 - b + b * |D| / avgdl))
    
    Where:
    - f(q_i, D) = frequency of query term q_i in document D
    - |D| = length of document D (in words)
    - avgdl = average document length
    - k1 = term frequency saturation parameter (typically 1.2-2.0)
    - b = length normalization parameter (typically 0.75)
    
    Why Normalization is Required Before Fusion:
    - BM25 scores are unbounded and can range from 0 to 20+ depending on the corpus
    - Dense retrieval scores (cosine similarity) are bounded [0, 1]
    - To combine them fairly, both must be normalized to the same scale [0, 1]
    - Min-Max normalization maps scores to [0, 1] while preserving relative ordering
    
    Attributes:
        bm25: BM25Okapi index
        chunks: List of all chunks in the corpus
        chunk_id_to_idx: Mapping from chunk_id to index position
    """
    
    def __init__(self, index_path: Optional[str] = None):
        """
        Initialize the BM25 retriever.
        
        Args:
            index_path: Path to BM25 index file (uses settings if not provided)
        """
        self.index_path = index_path or settings.BM25_INDEX_PATH
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Chunk] = []
        self.chunk_id_to_idx: Dict[str, int] = {}
        
        # BM25 parameters (can be tuned)
        self.k1 = 1.5  # Term frequency saturation
        self.b = 0.75  # Length normalization
        
        logger.info(f"Initialized BM25Retriever with index path: {self.index_path}")
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25 indexing.
        
        Simple tokenization that:
        1. Converts to lowercase
        2. Splits on whitespace
        3. Removes punctuation
        4. Removes empty tokens
        
        For production, consider using:
        - NLTK tokenizers
        - spaCy tokenizers
        - Custom tokenizers with stemming/lemmatization
        
        Args:
            text: Input text to tokenize
            
        Returns:
            List of tokens
        """
        import re
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove punctuation and split on whitespace
        tokens = re.findall(r'\b\w+\b', text)
        
        # Remove empty tokens
        tokens = [token for token in tokens if token]
        
        return tokens
    
    def build_index(self, chunks: List[Chunk]) -> None:
        """
        Build BM25 index from chunks.
        
        Args:
            chunks: List of chunks to index
            
        Raises:
            ValueError: If chunks are invalid
            RuntimeError: If index building fails
        """
        if not chunks:
            raise ValueError("Chunks list cannot be empty")
        
        try:
            # Tokenize all chunk texts
            tokenized_corpus = []
            for chunk in chunks:
                tokens = self._tokenize(chunk.text)
                tokenized_corpus.append(tokens)
            
            # Build BM25 index
            # BM25Okapi automatically computes IDF and document statistics
            self.bm25 = BM25Okapi(tokenized_corpus, k1=self.k1, b=self.b)
            
            # Store chunks and build mapping
            self.chunks = chunks
            self.chunk_id_to_idx = {chunk.chunk_id: idx for idx, chunk in enumerate(chunks)}
            
            logger.info(
                f"Built BM25 index with {len(chunks)} documents, "
                f"k1={self.k1}, b={self.b}"
            )
            
        except Exception as e:
            logger.error(f"Failed to build BM25 index: {str(e)}")
            raise RuntimeError(f"Failed to build BM25 index: {str(e)}")
    
    def save_index(self, index_path: Optional[str] = None) -> None:
        """
        Save BM25 index to disk.
        
        Note: BM25Okapi doesn't have a native save method, so we pickle it.
        
        Args:
            index_path: Path to save the index
            
        Raises:
            RuntimeError: If saving fails
        """
        if self.bm25 is None:
            raise RuntimeError("No BM25 index to save. Build an index first.")
        
        path = index_path or self.index_path
        
        try:
            # Save BM25 index and metadata
            index_data = {
                'bm25': self.bm25,
                'chunks': self.chunks,
                'chunk_id_to_idx': self.chunk_id_to_idx,
                'k1': self.k1,
                'b': self.b
            }
            
            with open(path, 'wb') as f:
                pickle.dump(index_data, f)
            
            logger.info(f"Saved BM25 index to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save BM25 index: {str(e)}")
            raise RuntimeError(f"Failed to save BM25 index: {str(e)}")
    
    def load_index(self, index_path: Optional[str] = None) -> None:
        """
        Load BM25 index from disk.
        
        Args:
            index_path: Path to BM25 index file
            
        Raises:
            FileNotFoundError: If index file doesn't exist
            RuntimeError: If index loading fails
        """
        path = index_path or self.index_path
        
        try:
            with open(path, 'rb') as f:
                index_data = pickle.load(f)
            
            self.bm25 = index_data['bm25']
            self.chunks = index_data['chunks']
            self.chunk_id_to_idx = index_data['chunk_id_to_idx']
            self.k1 = index_data.get('k1', 1.5)
            self.b = index_data.get('b', 0.75)
            
            logger.info(
                f"Loaded BM25 index from {path} with {len(self.chunks)} documents"
            )
            
        except FileNotFoundError:
            logger.error(f"BM25 index file not found: {path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load BM25 index: {str(e)}")
            raise RuntimeError(f"Failed to load BM25 index: {str(e)}")
    
    async def search(
        self,
        query: str,
        top_k: int = 20
    ) -> List[SearchResult]:
        """
        Search for relevant chunks using BM25.
        
        Args:
            query: User query string
            top_k: Number of top results to return
            
        Returns:
            List of SearchResult objects with BM25 scores
            
        Raises:
            ValueError: If index not loaded or query is empty
            RuntimeError: If search fails
        """
        start_time = time.time()
        
        if self.bm25 is None:
            raise ValueError("BM25 index not loaded. Call load_index() or build_index() first.")
        
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")
        
        try:
            # Tokenize query
            tokenized_query = self._tokenize(query)
            
            if not tokenized_query:
                logger.warning("Query tokenization resulted in empty tokens")
                return []
            
            # Get BM25 scores for all documents
            # scores is a list of BM25 scores, one per document
            scores = self.bm25.get_scores(tokenized_query)
            
            # Get top_k indices (sorted by score descending)
            # np.argsort returns indices that would sort the array
            # [::-1] reverses to get descending order
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            # Convert to SearchResult objects
            results = []
            for idx in top_indices:
                score = float(scores[idx])
                
                # Skip documents with zero score
                if score == 0.0:
                    continue
                
                # Get chunk
                chunk = self.chunks[idx]
                
                # Create SearchResult
                # Note: BM25 scores are NOT normalized yet (can be > 1.0)
                # They will be normalized later in the hybrid retriever
                result = SearchResult(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    score=score,  # Raw BM25 score (will be normalized later)
                    source="bm25",
                    metadata=chunk.metadata,
                    original_score=score
                )
                results.append(result)
            
            elapsed_time = time.time() - start_time
            logger.info(
                f"BM25 retrieval completed in {elapsed_time:.3f}s, "
                f"found {len(results)} results"
            )
            
            return results
            
        except Exception as e:
            logger.error(f"BM25 retrieval failed: {str(e)}")
            raise RuntimeError(f"BM25 retrieval failed: {str(e)}")
    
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
    
    def get_corpus_size(self) -> int:
        """
        Get the number of documents in the BM25 index.
        
        Returns:
            Number of documents
        """
        return len(self.chunks)
    
    def get_avg_document_length(self) -> float:
        """
        Get the average document length in the corpus.
        
        Returns:
            Average document length (in tokens)
        """
        if self.bm25 is None:
            return 0.0
        return float(self.bm25.avgdl)
    
    def get_vocabulary_size(self) -> int:
        """
        Get the vocabulary size (number of unique terms).
        
        Returns:
            Vocabulary size
        """
        if self.bm25 is None:
            return 0
        return len(self.bm25.idf)
    
    async def close(self):
        """Clean up resources."""
        self.bm25 = None
        self.chunks = []
        self.chunk_id_to_idx = {}
        logger.info("BM25Retriever resources cleaned up")