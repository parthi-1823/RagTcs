"""
Main entry point for the Advanced RAG Hybrid Search & QA Pipeline.
Provides CLI interface and example usage.
"""

import asyncio
import logging
import sys
from pathlib import Path
from typing import Optional
import argparse

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import settings, update_config
from utils.logging_config import setup_logging, get_logger
from embeddings import EmbeddingService
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Retriever
from retriever_hybrid import HybridRetriever
from reranker import CohereReRanker
from query_expansion import QueryExpansionService
from qa_chain import QAChain
from models import QAResponse

logger = get_logger(__name__)


class RAGPipeline:
    """
    Main RAG pipeline class that orchestrates all components.
    
    This class provides a high-level interface for:
    - Loading indices
    - Processing queries
    - Getting answers with citations
    - Streaming responses
    """
    
    def __init__(
        self,
        faiss_index_path: Optional[str] = None,
        bm25_index_path: Optional[str] = None,
        openai_api_key: Optional[str] = None,
        cohere_api_key: Optional[str] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            faiss_index_path: Path to FAISS index file
            bm25_index_path: Path to BM25 index file
            openai_api_key: OpenAI API key
            cohere_api_key: Cohere API key
        """
        # Update config if paths provided
        if faiss_index_path:
            settings.FAISS_INDEX_PATH = faiss_index_path
        if bm25_index_path:
            settings.BM25_INDEX_PATH = bm25_index_path
        if openai_api_key:
            settings.OPENAI_API_KEY = openai_api_key
        if cohere_api_key:
            settings.COHERE_API_KEY = cohere_api_key
        
        # Initialize components
        self.embedding_service = EmbeddingService()
        self.dense_retriever = DenseRetriever()
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRetriever(
            dense_retriever=self.dense_retriever,
            bm25_retriever=self.bm25_retriever
        )
        self.reranker = CohereReRanker()
        self.query_expansion_service = QueryExpansionService()
        self.qa_chain = QAChain(
            embedding_service=self.embedding_service,
            hybrid_retriever=self.hybrid_retriever,
            reranker=self.reranker,
            query_expansion_service=self.query_expansion_service
        )
        
        logger.info("RAGPipeline initialized")
    
    async def load_indices(self, faiss_path: Optional[str] = None, bm25_path: Optional[str] = None):
        """
        Load FAISS and BM25 indices from disk.
        
        Args:
            faiss_path: Path to FAISS index (uses settings if not provided)
            bm25_path: Path to BM25 index (uses settings if not provided)
        """
        faiss_path = faiss_path or settings.FAISS_INDEX_PATH
        bm25_path = bm25_path or settings.BM25_INDEX_PATH
        
        logger.info(f"Loading indices from {faiss_path} and {bm25_path}")
        
        # Load FAISS index
        self.dense_retriever.load_index(faiss_path)
        
        # Load BM25 index
        self.bm25_retriever.load_index(bm25_path)
        
        logger.info("Indices loaded successfully")
    
    async def query(
        self,
        question: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        fusion_type: Optional[str] = None,
        use_query_expansion: bool = True
    ) -> QAResponse:
        """
        Process a query and return an answer.
        
        Args:
            question: User question
            top_k: Number of results to retrieve
            threshold: Minimum score threshold
            fusion_type: Type of fusion ("weighted" or "rrf")
            use_query_expansion: Whether to use query expansion (HyDE + Multi-Query)
            
        Returns:
            QAResponse with answer, citations, and confidence
        """
        logger.info(f"Processing query: {question[:100]}...")
        
        response = await self.qa_chain.answer(
            query=question,
            top_k=top_k,
            threshold=threshold,
            fusion_type=fusion_type,
            use_query_expansion=use_query_expansion
        )
        
        return response
    
    async def query_stream(
        self,
        question: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        fusion_type: Optional[str] = None
    ):
        """
        Process a query and stream the answer.
        
        Args:
            question: User question
            top_k: Number of results to retrieve
            threshold: Minimum score threshold
            fusion_type: Type of fusion
            
        Yields:
            Tokens of the generated answer
        """
        logger.info(f"Processing streaming query: {question[:100]}...")
        
        async for token in self.qa_chain.answer_stream(
            query=question,
            top_k=top_k,
            threshold=threshold,
            fusion_type=fusion_type
        ):
            yield token
    
    async def close(self):
        """Clean up all resources."""
        await self.qa_chain.close()
        logger.info("RAGPipeline closed")


def print_response(response: QAResponse):
    """
    Pretty print a QA response.
    
    Args:
        response: QAResponse object to print
    """
    print("\n" + "="*80)
    print("ANSWER")
    print("="*80)
    print(response.answer)
    
    print("\n" + "="*80)
    print("CITATIONS")
    print("="*80)
    for i, citation in enumerate(response.citations, 1):
        print(f"\n[{i}] {citation['chunk_id']}")
        print(f"    {citation['text'][:200]}...")
    
    print("\n" + "="*80)
    print("METADATA")
    print("="*80)
    print(f"Confidence: {response.confidence:.3f}")
    print(f"Retrieval Time: {response.retrieval_time:.3f}s")
    print(f"Rerank Time: {response.rerank_time:.3f}s")
    print(f"LLM Time: {response.llm_time:.3f}s")
    print(f"Total Time: {response.total_time:.3f}s")
    print("="*80 + "\n")


async def interactive_mode(pipeline: RAGPipeline):
    """
    Run interactive query mode.
    
    Args:
        pipeline: RAGPipeline instance
    """
    print("\n" + "="*80)
    print("ADVANCED RAG - HYBRID SEARCH & QA PIPELINE")
    print("="*80)
    print("\nEnter your questions (type 'quit' or 'exit' to stop):\n")
    
    while True:
        try:
            # Get user input
            question = input("\nQuestion: ").strip()
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            if not question:
                continue
            
            # Process query
            response = await pipeline.query(question)
            
            # Print response
            print_response(response)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            logger.error(f"Error processing query: {str(e)}")
            print(f"\nError: {str(e)}")


async def single_query_mode(pipeline: RAGPipeline, question: str, stream: bool = False):
    """
    Process a single query.
    
    Args:
        pipeline: RAGPipeline instance
        question: User question
        stream: Whether to stream the response
    """
    if stream:
        print("\nAnswer: ", end="", flush=True)
        async for token in pipeline.query_stream(question):
            print(token, end="", flush=True)
        print("\n")
    else:
        response = await pipeline.query(question)
        print_response(response)


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Advanced RAG Hybrid Search & QA Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python main.py --interactive
  
  # Single query
  python main.py --query "What are banking services?"
  
  # Single query with streaming
  python main.py --query "What are banking services?" --stream
  
  # Custom configuration
  python main.py --query "What is insurance?" --top-k 5 --threshold 0.8 --fusion rrf
        """
    )
    
    parser.add_argument(
        '--interactive', '-i',
        action='store_true',
        help='Run in interactive mode'
    )
    
    parser.add_argument(
        '--query', '-q',
        type=str,
        help='Single query to process'
    )
    
    parser.add_argument(
        '--stream', '-s',
        action='store_true',
        help='Stream the response (only with --query)'
    )
    
    parser.add_argument(
        '--faiss-index',
        type=str,
        help='Path to FAISS index file'
    )
    
    parser.add_argument(
        '--bm25-index',
        type=str,
        help='Path to BM25 index file'
    )
    
    parser.add_argument(
        '--top-k',
        type=int,
        help='Number of results to retrieve'
    )
    
    parser.add_argument(
        '--threshold',
        type=float,
        help='Minimum score threshold (0.0 to 1.0)'
    )
    
    parser.add_argument(
        '--fusion',
        type=str,
        choices=['weighted', 'rrf'],
        help='Fusion type: weighted or rrf'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        default='INFO',
        help='Logging level'
    )
    
    parser.add_argument(
        '--log-file',
        type=str,
        help='Log file path'
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(
        level=args.log_level,
        log_file=args.log_file
    )
    
    logger.info("Starting Advanced RAG Pipeline")
    
    # Update config if provided
    config_updates = {}
    if args.top_k:
        config_updates['TOP_K'] = args.top_k
    if args.threshold:
        config_updates['THRESHOLD'] = args.threshold
    if args.fusion:
        config_updates['FUSION_TYPE'] = args.fusion
    
    if config_updates:
        update_config(**config_updates)
        logger.info(f"Updated config: {config_updates}")
    
    # Create pipeline
    try:
        pipeline = RAGPipeline(
            faiss_index_path=args.faiss_index,
            bm25_index_path=args.bm25_index
        )
        
        # Load indices
        await pipeline.load_indices()
        
        # Run mode
        if args.interactive:
            await interactive_mode(pipeline)
        elif args.query:
            await single_query_mode(pipeline, args.query, stream=args.stream)
        else:
            # Default to interactive mode
            await interactive_mode(pipeline)
        
        # Cleanup
        await pipeline.close()
        
    except FileNotFoundError as e:
        logger.error(f"Index file not found: {str(e)}")
        print(f"\nError: Index file not found. Please ensure indices are built.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Fatal error: {str(e)}", exc_info=True)
        print(f"\nFatal error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())