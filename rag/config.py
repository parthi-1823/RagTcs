"""
Centralized configuration for the Advanced RAG Hybrid Search & QA Pipeline.
All configuration parameters are defined here for easy modification.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="allow"
    )
    
    # LLM Configuration
    LLM_MODEL: str = "gpt-4o"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 1000
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = "gpt-4o-mini"
    EMBEDDING_DIMENSION: int = 1536
    
    # Retrieval Configuration
    TOP_K: int = 3
    THRESHOLD: float = 0.7
    DENSE_WEIGHT: float = 0.7
    BM25_WEIGHT: float = 0.3
    FUSION_TYPE: str = "weighted"  # Options: "weighted", "rrf"
    RRF_K: int = 60  # Constant for Reciprocal Rank Fusion
    
    # Re-ranking Configuration
    RERANK_MODEL: str = "cohere-rerank-v3.5"
    RERANK_TOP_N: int = 3
    RERANK_TIMEOUT: int = 30
    
    # API Keys (loaded from environment variables)
    OPENAI_API_KEY: Optional[str] = None
    COHERE_API_KEY: Optional[str] = None
    
    # FAISS Configuration
    FAISS_INDEX_PATH: str = "data/faiss_index.index"
    FAISS_INDEX_TYPE: str = "IndexFlatIP"  # Inner Product for normalized vectors
    
    # BM25 Configuration
    BM25_INDEX_PATH: str = "data/bm25_index.pkl"
    
    # Logging Configuration
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Query Expansion Configuration
    USE_HYDE: bool = True
    USE_MULTI_QUERY: bool = True
    NUM_MULTI_QUERIES: int = 3
    HYDE_TEMPERATURE: float = 0.7
    MULTI_QUERY_TEMPERATURE: float = 0.7
    
    # Performance Configuration
    REQUEST_TIMEOUT: int = 60
    MAX_RETRIES: int = 3
    RETRY_DELAY: float = 1.0


# Global settings instance
settings = Settings()


def get_config() -> Settings:
    """
    Get the application configuration.
    
    Returns:
        Settings: Application configuration object
    """
    return settings


def update_config(**kwargs) -> None:
    """
    Update configuration parameters at runtime.
    
    Args:
        **kwargs: Configuration parameters to update
        
    Example:
        update_config(TOP_K=5, THRESHOLD=0.8)
    """
    global settings
    for key, value in kwargs.items():
        if hasattr(settings, key.upper()):
            setattr(settings, key.upper(), value)
        else:
            raise ValueError(f"Unknown configuration parameter: {key}")