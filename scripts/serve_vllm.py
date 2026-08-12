#!/usr/bin/env python3
"""
Model serving script for MiniGPT with vLLM.
Provides easy deployment of trained models via REST API using vLLM for inference.
"""

import os
import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import uvicorn
from fastapi import FastAPI, Request
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

from src.utils.logging_utils import setup_logging

app = FastAPI()

llm = None
tokenizer = None
logger = None

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Serve MiniGPT model via REST API with vLLM")
    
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
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--tokenizer-path", type=str,
                       help="Path to tokenizer (optional, will try to load from model_path if not specified)")
    
    # vLLM configuration
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs to use for tensor parallelism")
    
    # Logging
    parser.add_argument("--log-level", type=str, default="INFO",
                       choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       help="Logging level")
    
    return parser.parse_args()

@app.on_event("startup")
async def startup_event():
    """Load the model and tokenizer on startup."""
    global llm, tokenizer, logger

    # Setup logging
    log_level = os.environ.get("LOG_LEVEL", "INFO")
    logger = setup_logging(log_level=log_level, experiment_name="vllm_model_serving")
    
    model_path = os.environ["MODEL_PATH"]
    tokenizer_path = os.environ.get("TOKENIZER_PATH", model_path)
    tensor_parallel_size = int(os.environ.get("TENSOR_PARALLEL_SIZE", 1))

    logger.info("Starting MiniGPT vLLM model serving...")
    
    # Load tokenizer
    try:
        logger.info(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    except Exception as e:
        logger.error(f"Failed to load tokenizer: {e}")
        sys.exit(1)
        
    # Load model with vLLM
    try:
        logger.info(f"Loading model from {model_path} with vLLM")
        llm = LLM(model=model_path, tensor_parallel_size=tensor_parallel_size)
    except Exception as e:
        logger.error(f"Failed to load model with vLLM: {e}")
        sys.exit(1)

@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "ok"}

@app.post("/generate")
async def generate(request: Request):
    """Generate text from a prompt."""
    data = await request.json()
    prompt = data.pop("prompt")
    
    sampling_params = SamplingParams(**data)
    
    outputs = llm.generate(prompt, sampling_params)
    
    generated_text = outputs[0].outputs[0].text
    return {"generated_text": generated_text}

def main():
    """Main serving function."""
    args = parse_arguments()
    
    os.environ["MODEL_PATH"] = args.model_path
    if args.tokenizer_path:
        os.environ["TOKENIZER_PATH"] = args.tokenizer_path
    os.environ["TENSOR_PARALLEL_SIZE"] = str(args.tensor_parallel_size)
    os.environ["LOG_LEVEL"] = args.log_level

    # Configure uvicorn
    uvicorn_config = {
        "host": args.host,
        "port": args.port,
        "workers": args.workers,
        "reload": args.reload,
        "log_level": args.log_level.lower(),
        "access_log": True,
    }
    
    # Start server
    try:
        uvicorn.run("scripts.serve_vllm:app", **uvicorn_config)
    except KeyboardInterrupt:
        logging.info("Server stopped by user")
    except Exception as e:
        logging.error(f"Server failed to start: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
