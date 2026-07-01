"""
OpenAI service wrapper for LLM and embedding operations.
Provides centralized OpenAI API interactions with error handling and retries.
"""

import asyncio
import logging
from typing import List, Optional, Dict, Any, AsyncGenerator
from openai import AsyncOpenAI
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from config import settings

logger = logging.getLogger(__name__)


class OpenAIService:
    """
    Service for OpenAI API interactions.
    
    Handles:
    - Chat completions (GPT-4o, GPT-4, etc.)
    - Embeddings generation
    - Streaming responses
    - Error handling and retries
    - Rate limiting
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the OpenAI service.
        
        Args:
            api_key: OpenAI API key (uses settings if not provided)
            
        Raises:
            ValueError: If API key is not provided
        """
        self.api_key = api_key or settings.OPENAI_API_KEY
        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")
        
        self.client = AsyncOpenAI(api_key=self.api_key)
        self.default_model = settings.LLM_MODEL
        self.default_embedding_model = settings.EMBEDDING_MODEL
        self.timeout = settings.REQUEST_TIMEOUT
        self.max_retries = settings.MAX_RETRIES
        
        logger.info(f"Initialized OpenAIService with model: {self.default_model}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000,
        stream: bool = False
    ):
        """
        Generate chat completion using OpenAI API.
        
        Args:
            messages: List of message dictionaries with 'role' and 'content'
            model: Model name (uses default if not provided)
            temperature: Sampling temperature (0.0 to 2.0)
            max_tokens: Maximum tokens to generate
            stream: Whether to stream the response
            
        Returns:
            Chat completion response or async generator for streaming
            
        Raises:
            RuntimeError: If API call fails
        """
        model = model or self.default_model
        
        try:
            logger.debug(f"Calling OpenAI chat completion with model: {model}")
            
            response = await self.client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )
            
            if stream:
                return response
            
            logger.debug(f"Received response with {len(response.choices[0].message.content)} characters")
            return response
            
        except Exception as e:
            logger.error(f"OpenAI chat completion failed: {str(e)}")
            raise RuntimeError(f"OpenAI API call failed: {str(e)}")
    
    async def chat_completion_stream(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1000
    ) -> AsyncGenerator[str, None]:
        """
        Generate streaming chat completion.
        
        Args:
            messages: List of message dictionaries
            model: Model name
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            
        Yields:
            Tokens of the generated response
        """
        try:
            stream = await self.chat_completion(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True
            )
            
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            
        except Exception as e:
            logger.error(f"OpenAI streaming failed: {str(e)}")
            raise RuntimeError(f"OpenAI streaming failed: {str(e)}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    async def create_embedding(
        self,
        text: str,
        model: Optional[str] = None
    ) -> List[float]:
        """
        Create embedding for a single text.
        
        Args:
            text: Input text
            model: Embedding model name
            
        Returns:
            Embedding vector as list of floats
            
        Raises:
            RuntimeError: If embedding creation fails
        """
        model = model or self.default_embedding_model
        
        try:
            response = await self.client.embeddings.create(
                input=text,
                model=model
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"Created embedding of dimension {len(embedding)}")
            
            return embedding
            
        except Exception as e:
            logger.error(f"OpenAI embedding creation failed: {str(e)}")
            raise RuntimeError(f"Embedding creation failed: {str(e)}")
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((Exception,))
    )
    async def create_embeddings_batch(
        self,
        texts: List[str],
        model: Optional[str] = None
    ) -> List[List[float]]:
        """
        Create embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            model: Embedding model name
            
        Returns:
            List of embedding vectors
            
        Raises:
            RuntimeError: If embedding creation fails
        """
        model = model or self.default_embedding_model
        
        try:
            response = await self.client.embeddings.create(
                input=texts,
                model=model
            )
            
            embeddings = [item.embedding for item in response.data]
            logger.debug(f"Created {len(embeddings)} embeddings")
            
            return embeddings
            
        except Exception as e:
            logger.error(f"OpenAI batch embedding creation failed: {str(e)}")
            raise RuntimeError(f"Batch embedding creation failed: {str(e)}")
    
    async def close(self):
        """Close the OpenAI client."""
        await self.client.close()
        logger.info("OpenAIService client closed")