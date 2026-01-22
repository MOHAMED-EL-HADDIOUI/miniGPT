"""
FastAPI server for MiniGPT model serving.
Provides RESTful API endpoints for text generation and model management.
"""

import os
import time
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..model.factory import ModelFactory
from ..data.dataset import TokenizerBuilder
from ..utils.logging_utils import setup_logging

# Configure logging
logger = setup_logging(log_level="INFO", experiment_name="api_server")

# Create FastAPI app
app = FastAPI(
    title="MiniGPT API",
    description="REST API for MiniGPT language model serving",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["*"]  # Configure for production
)

# Global model state
class ModelState:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.device = None
        self.model_loaded = False
        self.start_time = time.time()

model_state = ModelState()

# Pydantic models for API
class GenerationRequest(BaseModel):
    prompt: str = Field(..., description="Input text prompt", min_length=1, max_length=1000)
    max_new_tokens: int = Field(100, description="Maximum number of tokens to generate", ge=1, le=1000)
    temperature: float = Field(0.8, description="Sampling temperature", gt=0, le=2.0)
    top_k: Optional[int] = Field(None, description="Top-k sampling", ge=1)
    top_p: Optional[float] = Field(None, description="Top-p (nucleus) sampling", gt=0, lt=1)
    repetition_penalty: float = Field(1.0, description="Repetition penalty", gt=0)
    do_sample: bool = Field(True, description="Whether to sample or use greedy decoding")

class GenerationResponse(BaseModel):
    generated_text: str = Field(..., description="Generated text")
    input_length: int = Field(..., description="Length of input prompt")
    output_length: int = Field(..., description="Length of generated text")
    generation_time: float = Field(..., description="Time taken for generation in seconds")
    model_info: Dict[str, Any] = Field(..., description="Model information")

class HealthResponse(BaseModel):
    status: str = Field(..., description="Service status")
    uptime: float = Field(..., description="Service uptime in seconds")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: Optional[str] = Field(None, description="Device being used")

class ModelInfoResponse(BaseModel):
    model_type: str = Field(..., description="Model type")
    parameters: int = Field(..., description="Number of parameters")
    device: str = Field(..., description="Device")
    vocab_size: int = Field(..., description="Vocabulary size")
    max_seq_len: int = Field(..., description="Maximum sequence length")

# Dependency injection for model state
async def get_model_state() -> ModelState:
    if not model_state.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please load model first."
        )
    return model_state

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize model on startup if model path is provided."""
    model_path = os.getenv("MODEL_PATH")
    tokenizer_path = os.getenv("TOKENIZER_PATH")
    
    if model_path and os.path.exists(model_path):
        await load_model(model_path, tokenizer_path)
        logger.info("Model loaded successfully on startup")
    else:
        logger.info("No model path provided. Model will be loaded via API.")

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with service information."""
    return {
        "message": "MiniGPT API Service",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = time.time() - model_state.start_time
    
    return HealthResponse(
        status="healthy" if model_state.model_loaded else "starting",
        uptime=uptime,
        model_loaded=model_state.model_loaded,
        device=str(model_state.device) if model_state.device else None
    )

@app.get("/model/info", response_model=ModelInfoResponse)
async def get_model_info(state: ModelState = Depends(get_model_state)):
    """Get model information."""
    if not state.model_loaded:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Model not loaded"
        )
    
    return ModelInfoResponse(
        model_type=state.model.__class__.__name__,
        parameters=state.model.get_num_parameters(),
        device=str(state.device),
        vocab_size=state.tokenizer.get_vocab_size(),
        max_seq_len=state.model.config.max_seq_len
    )

@app.post("/generate", response_model=GenerationResponse)
async def generate_text(
    request: GenerationRequest,
    state: ModelState = Depends(get_model_state)
):
    """Generate text from prompt."""
    try:
        start_time = time.time()
        
        # Encode prompt
        encoded = state.tokenizer.encode(request.prompt)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long).to(state.device)
        input_length = len(encoded.ids)
        
        # Generate text
        with torch.no_grad():
            generated = state.model.generate(
                input_ids,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                do_sample=request.do_sample
            )
        
        # Decode generated text
        generated_tokens = generated[0].tolist()
        generated_text = state.tokenizer.decode(generated_tokens)
        
        # Calculate timing
        generation_time = time.time() - start_time
        output_length = len(generated_tokens) - input_length
        
        return GenerationResponse(
            generated_text=generated_text,
            input_length=input_length,
            output_length=output_length,
            generation_time=generation_time,
            model_info={
                "model_type": state.model.__class__.__name__,
                "device": str(state.device)
            }
        )
        
    except Exception as e:
        logger.error(f"Generation failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}"
        )

@app.post("/model/load")
async def load_model_endpoint(
    model_path: str,
    tokenizer_path: Optional[str] = None
):
    """Load model from specified paths."""
    try:
        await load_model(model_path, tokenizer_path)
        return {"message": "Model loaded successfully"}
    except Exception as e:
        logger.error(f"Model loading failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model loading failed: {str(e)}"
        )

@app.post("/model/unload")
async def unload_model():
    """Unload the current model."""
    try:
        model_state.model = None
        model_state.tokenizer = None
        model_state.model_loaded = False
        model_state.device = None
        torch.cuda.empty_cache()  # Clear GPU memory if used
        return {"message": "Model unloaded successfully"}
    except Exception as e:
        logger.error(f"Model unloading failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model unloading failed: {str(e)}"
        )

# Helper functions
async def load_model(model_path: str, tokenizer_path: Optional[str] = None):
    """Load model and tokenizer."""
    try:
        # Determine device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model_state.device = device
        
        # Load tokenizer
        if tokenizer_path and os.path.exists(tokenizer_path):
            tokenizer_path = tokenizer_path
        else:
            # Assume tokenizer is in the same directory as model
            model_dir = Path(model_path).parent
            tokenizer_path = model_dir / "tokenizer.json"
        
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")
        
        model_state.tokenizer = TokenizerBuilder.load_tokenizer(str(tokenizer_path))
        logger.info(f"Tokenizer loaded from {tokenizer_path}")
        
        # Create model (you'll need to adapt this based on your model saving format)
        vocab_size = model_state.tokenizer.get_vocab_size()
        
        # For now, creating a default model - you'd want to load the actual trained weights
        model_state.model = ModelFactory.create_model("minigpt", vocab_size=vocab_size)
        
        # Load model weights
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=device)
            if "model_state_dict" in checkpoint:
                model_state.model.load_state_dict(checkpoint["model_state_dict"])
            else:
                model_state.model.load_state_dict(checkpoint)
        
        model_state.model = model_state.model.to(device)
        model_state.model.eval()
        model_state.model_loaded = True
        
        logger.info(f"Model loaded successfully on {device}")
        
    except Exception as e:
        model_state.model_loaded = False
        raise e

# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )

if __name__ == "__main__":
    import uvicorn
    
    # Get configuration from environment
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", 8000))
    reload = os.getenv("API_RELOAD", "false").lower() == "true"
    
    logger.info(f"Starting API server on {host}:{port}")
    
    uvicorn.run(
        "src.api.server:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )