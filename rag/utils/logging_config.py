"""
Logging configuration for the RAG pipeline.
Provides centralized logging setup with structured logging support.
"""

import logging
import sys
from typing import Optional
from pathlib import Path
from datetime import datetime


def setup_logging(
    level: str = "INFO",
    format_string: Optional[str] = None,
    log_file: Optional[str] = None,
    console: bool = True
) -> logging.Logger:
    """
    Set up logging configuration for the application.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format_string: Custom format string for log messages
        log_file: Optional file path for logging
        console: Whether to log to console
        
    Returns:
        Configured logger instance
        
    Example:
        logger = setup_logging(level="DEBUG", log_file="app.log")
    """
    # Convert string level to logging constant
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    
    # Default format string
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # Create formatter
    formatter = logging.Formatter(format_string)
    
    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    if console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        # Create log directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    # Configure specific loggers
    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("cohere").setLevel(logging.WARNING)
    logging.getLogger("faiss").setLevel(logging.WARNING)
    
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the specified name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Logger instance
    """
    return logging.getLogger(name)


class PerformanceLogger:
    """
    Utility class for logging performance metrics.
    
    Tracks and logs timing information for various operations:
    - Retrieval time
    - Rerank time
    - LLM generation time
    - Total pipeline time
    """
    
    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the performance logger.
        
        Args:
            logger: Logger instance (creates new one if not provided)
        """
        self.logger = logger or get_logger(__name__)
        self.metrics: Dict[str, float] = {}
    
    def log_timing(self, operation: str, duration: float) -> None:
        """
        Log timing for an operation.
        
        Args:
            operation: Name of the operation
            duration: Duration in seconds
        """
        self.metrics[operation] = duration
        self.logger.info(f"{operation} completed in {duration:.3f}s")
    
    def log_metrics(self, metrics: Dict[str, Any]) -> None:
        """
        Log multiple metrics at once.
        
        Args:
            metrics: Dictionary of metric names and values
        """
        for key, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"{key}: {value:.3f}")
            else:
                self.logger.info(f"{key}: {value}")
    
    def get_metrics(self) -> Dict[str, float]:
        """
        Get all recorded metrics.
        
        Returns:
            Dictionary of operation names and durations
        """
        return self.metrics.copy()
    
    def clear_metrics(self) -> None:
        """Clear all recorded metrics."""
        self.metrics.clear()


class StructuredLogger:
    """
    Structured logger that outputs JSON-formatted log messages.
    
    Useful for production environments where logs are parsed by
    log aggregation tools like ELK, Splunk, or Datadog.
    """
    
    def __init__(self, name: str, level: str = "INFO"):
        """
        Initialize the structured logger.
        
        Args:
            name: Logger name
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    
    def _log(self, level: str, message: str, **kwargs) -> None:
        """
        Log a structured message.
        
        Args:
            level: Log level (info, debug, warning, error, critical)
            message: Log message
            **kwargs: Additional key-value pairs to include
        """
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": level.upper(),
            "message": message,
            **kwargs
        }
        
        log_method = getattr(self.logger, level.lower())
        log_method(f"{log_data}")
    
    def info(self, message: str, **kwargs) -> None:
        """Log info message."""
        self._log("info", message, **kwargs)
    
    def debug(self, message: str, **kwargs) -> None:
        """Log debug message."""
        self._log("debug", message, **kwargs)
    
    def warning(self, message: str, **kwargs) -> None:
        """Log warning message."""
        self._log("warning", message, **kwargs)
    
    def error(self, message: str, **kwargs) -> None:
        """Log error message."""
        self._log("error", message, **kwargs)
    
    def critical(self, message: str, **kwargs) -> None:
        """Log critical message."""
        self._log("critical", message, **kwargs)


def log_exception(logger: logging.Logger, e: Exception, context: str = "") -> None:
    """
    Log an exception with full traceback.
    
    Args:
        logger: Logger instance
        e: Exception to log
        context: Additional context information
    """
    import traceback
    
    if context:
        logger.error(f"{context}: {str(e)}")
    else:
        logger.error(f"Exception occurred: {str(e)}")
    
    # Log full traceback at debug level
    logger.debug(f"Traceback:\n{traceback.format_exc()}")


def log_api_call(
    logger: logging.Logger,
    service: str,
    operation: str,
    duration: float,
    success: bool,
    **kwargs
) -> None:
    """
    Log API call metrics.
    
    Args:
        logger: Logger instance
        service: Service name (e.g., "openai", "cohere", "faiss")
        operation: Operation name (e.g., "search", "embed", "rerank")
        duration: Duration in seconds
        success: Whether the call was successful
        **kwargs: Additional metrics
    """
    status = "SUCCESS" if success else "FAILED"
    logger.info(
        f"API Call: {service}.{operation} - {status} - Duration: {duration:.3f}s"
    )
    
    if kwargs:
        logger.debug(f"Additional metrics: {kwargs}")