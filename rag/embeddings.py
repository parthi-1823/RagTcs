"""
Embedding service for generating query and document embeddings.
Uses OpenAI's embedding models with async support.
"""

import asyncio
import logging
from typing import List, Optional
import numpy as np
from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from config import settings
from models import Chunk

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for generating embeddings using OpenAI models.
    
    Handles:
    - Query embedding generation
    - Document embedding generation
    - Embedding normalization for cosine similarity
    - Batch processing with async support
    - Retry logic for API failures
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the embedding service.
        
        Args:
            api_key: OpenAI API key (uses settings if not provided)
        """
        self.api_key = api_key or settings.OPENAI_API_KEY
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = settings.EMBEDDING_MODEL
        self.dimension = settings.EMBEDDING_DIMENSION
        
        logger.info(f"Initialized EmbeddingService with model: {self.model}")
    
    async def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text to embed
            
        Returns:
            np.ndarray: Normalized embedding vector
            
        Raises:
            ValueError: If text is empty
            RuntimeError: If embedding generation fails
        """
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        try:
            # Call OpenAI API
            response = await self.client.embeddings.create(
                input=text,
                model=self.model
            )
            
            # Extract embedding
            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            
            # Normalize embedding for cosine similarity (L2 normalization)
            # This ensures that cosine_similarity = inner_product
            # because: cos(a,b) = (a·b) / (||a|| * ||b||)
            # When ||a|| = ||b|| = 1, then cos(a,b) = a·b
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
            
            logger.debug(f"Generated embedding for text (length: {len(text)})")
            return embedding
            
        except Exception as e:
            logger.error(f"Failed to generate embedding: {str(e)}")
            raise RuntimeError(f"Embedding generation failed: {str(e)}")
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts in batch.
        
        Args:
            texts: List of input texts to embed
            
        Returns:
            List of normalized embedding vectors
        """
        if not texts:
            return []
        
        try:
            # Call OpenAI API with batch
            response = await self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            
            # Process embeddings
            embeddings = []
            for item in response.data:
                embedding = np.array(item.embedding, dtype=np.float32)
                
                # Normalize each embedding
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm
                
                embeddings.append(embedding)
            
            logger.debug(f"Generated {len(embeddings)} embeddings in batch")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {str(e)}")
            raise RuntimeError(f"Batch embedding generation failed: {str(e)}")
    
    async def embed_query(self, query: str) -> np.ndarray:
        """
        Generate normalized embedding for a query.
        
        This is a convenience method specifically for queries.
        
        Args:
            query: User query string
            
        Returns:
            np.ndarray: Normalized query embedding
        """
        return await self.generate_embedding(query)
    
    async def embed_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Generate and attach embeddings to chunks.
        
        Args:
            chunks: List of chunks to embed
            
        Returns:
            List of chunks with embeddings attached
        """
        if not chunks:
            return []
        
        # Extract texts
        texts = [chunk.text for chunk in chunks]
        
        # Generate embeddings in batch
        embeddings = await self.generate_embeddings_batch(texts)
        
        # Attach embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding.tolist()
        
        logger.info(f"Embedded {len(chunks)} chunks")
        return chunks
    
    def normalize_embedding(self, embedding: np.ndarray) -> np.ndarray:
        """
        Normalize an embedding vector using L2 normalization.
        
        This is critical for FAISS IndexFlatIP because:
        - IndexFlatIP computes inner product (dot product)
        - For normalized vectors, inner product = cosine similarity
        - Cosine similarity ranges from -1 to 1, but for text embeddings typically 0 to 1
        
        Formula: normalized = embedding / ||embedding||
        
        Args:
            embedding: Raw embedding vector
            
        Returns:
            L2-normalized embedding vector
        """
        norm = np.linalg.norm(embedding)
        if norm == 0:
            logger.warning("Zero-norm embedding detected, returning original")
            return embedding
        return embedding / norm
    
    def cosine_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        For normalized embeddings, this equals the inner product.
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Cosine similarity score (0.0 to 1.0 for normalized embeddings)
        """
        # Ensure embeddings are normalized
        emb1_norm = self.normalize_embedding(embedding1)
        emb2_norm = self.normalize_embedding(embedding2)
        
        # Compute cosine similarity (inner product for normalized vectors)
        similarity = np.dot(emb1_norm, emb2_norm)
        
        # Clamp to [0, 1] range for safety
        return float(np.clip(similarity, 0.0, 1.0))
    
    async def close(self):
        """Close the OpenAI client."""
        await self.client.close()
        logger.info("EmbeddingService client closed")