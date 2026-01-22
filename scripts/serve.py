#!/usr/bin/env python3
"""
Model serving script for MiniGPT.
Provides easy deployment of trained models via REST API.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import uvicorn
from src.api.server import app
from src.utils.logging_utils import setup_logging


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Serve MiniGPT model via REST API")
    
    # Server configuration
    parser.add_argument("--host", type=str, default="0.0.0.0",
                       help="Host to bind to (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000,
                       help="Port to listen on (default: 8000)")
    parser.add_argument("--workers", type=int, default=1,
                       help="Number of worker processes (default: 1)")
    parser.add_argument("--reload", action="store_true",
                       help="Enable auto-reload for development")
    
    # Model configuration
    parser.add_argument("--model-path", type=str,
                       help="Path to trained model checkpoint")
    parser.add_argument("--tokenizer-path", type=str,
                       help="Path to tokenizer (optional)")
    
    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    # Environment file
    parser.add_argument("--env-file", type=str,
                       help="Path to environment file")
    
    return parser.parse_args()


def main():
    """Main serving function."""
    args = parse_arguments()
    
    # Setup logging
    logger = setup_logging(log_level=args.log_level, experiment_name="model_serving")
    logger.info("Starting MiniGPT model serving...")
    
    # Set environment variables
    if args.model_path:
        os.environ["MODEL_PATH"] = args.model_path
    
    if args.tokenizer_path:
        os.environ["TOKENIZER_PATH"] = args.tokenizer_path
    
    # Configure uvicorn
    uvicorn_config = {
        "host": args.host,
        "port": args.port,
        "workers": args.workers,
        "reload": args.reload,
        "log_level": args.log_level.lower(),
        "access_log": True,
    }
    
    # Add environment file if specified
    if args.env_file:
        uvicorn_config["env_file"] = args.env_file
    
    # Log configuration
    logger.info(f"Server configuration:")
    logger.info(f"  Host: {args.host}")
    logger.info(f"  Port: {args.port}")
    logger.info(f"  Workers: {args.workers}")
    logger.info(f"  Reload: {args.reload}")
    logger.info(f"  Model path: {args.model_path or 'Not specified'}")
    logger.info(f"  Tokenizer path: {args.tokenizer_path or 'Not specified'}")
    
    # Start server
    try:
        logger.info("Starting API server...")
        uvicorn.run("src.api.server:app", **uvicorn_config)
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Server failed to start: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()