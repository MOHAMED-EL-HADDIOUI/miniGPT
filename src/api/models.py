"""
Pydantic models for API request/response validation.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
import re


class GenerationRequest(BaseModel):
    """Request model for text generation."""
    prompt: str = Field(
        ..., 
        description="Input text prompt",
        min_length=1, 
        max_length=2000,
        example="The future of artificial intelligence"
    )
    max_new_tokens: int = Field(
        100, 
        description="Maximum number of tokens to generate",
        ge=1, 
        le=1000,
        example=150
    )
    temperature: float = Field(
        0.8, 
        description="Sampling temperature (higher = more random)",
        gt=0, 
        le=2.0,
        example=0.9
    )
    top_k: Optional[int] = Field(
        None, 
        description="Top-k sampling (set to null to disable)",
        ge=1,
        example=50
    )
    top_p: Optional[float] = Field(
        None, 
        description="Top-p (nucleus) sampling (set to null to disable)",
        gt=0, 
        lt=1,
        example=0.95
    )
    repetition_penalty: float = Field(
        1.0, 
        description="Penalty for repeated tokens",
        gt=0,
        example=1.2
    )
    do_sample: bool = Field(
        True, 
        description="Whether to sample or use greedy decoding"
    )
    
    @validator('prompt')
    def validate_prompt(cls, v):
        """Validate prompt content."""
        if not v.strip():
            raise ValueError('Prompt cannot be empty or whitespace only')
        return v.strip()
    
    @validator('top_k')
    def validate_top_k(cls, v, values):
        """Ensure top_k is reasonable given vocab size."""
        if v is not None and v > 50000:  # Typical vocab size upper bound
            raise ValueError('top_k cannot exceed typical vocabulary size')
        return v


class GenerationResponse(BaseModel):
    """Response model for text generation."""
    generated_text: str = Field(
        ..., 
        description="Generated text output"
    )
    input_length: int = Field(
        ..., 
        description="Length of input prompt in tokens"
    )
    output_length: int = Field(
        ..., 
        description="Length of generated text in tokens"
    )
    generation_time: float = Field(
        ..., 
        description="Time taken for generation in seconds"
    )
    model_info: Dict[str, Any] = Field(
        ..., 
        description="Information about the model used"
    )


class BatchGenerationRequest(BaseModel):
    """Request model for batch text generation."""
    prompts: List[str] = Field(
        ..., 
        description="List of input prompts",
        min_items=1,
        max_items=32  # Reasonable batch size limit
    )
    max_new_tokens: int = Field(
        100, 
        description="Maximum number of tokens to generate per prompt",
        ge=1, 
        le=500
    )
    temperature: float = Field(
        0.8, 
        description="Sampling temperature",
        gt=0, 
        le=2.0
    )
    # Other parameters same as GenerationRequest...
    
    @validator('prompts')
    def validate_prompts(cls, v):
        """Validate all prompts in batch."""
        if not v:
            raise ValueError('Prompts list cannot be empty')
        
        for i, prompt in enumerate(v):
            if not prompt.strip():
                raise ValueError(f'Prompt {i} cannot be empty')
            if len(prompt) > 2000:
                raise ValueError(f'Prompt {i} exceeds maximum length of 2000 characters')
        
        return [prompt.strip() for prompt in v]


class BatchGenerationResponse(BaseModel):
    """Response model for batch text generation."""
    results: List[GenerationResponse] = Field(
        ..., 
        description="List of generation results"
    )
    batch_size: int = Field(
        ..., 
        description="Number of prompts processed"
    )
    total_time: float = Field(
        ..., 
        description="Total time for batch processing"
    )
    average_time_per_prompt: float = Field(
        ..., 
        description="Average time per prompt"
    )


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(
        ..., 
        description="Service status",
        example="healthy"
    )
    uptime: float = Field(
        ..., 
        description="Service uptime in seconds"
    )
    model_loaded: bool = Field(
        ..., 
        description="Whether model is currently loaded"
    )
    device: Optional[str] = Field(
        None, 
        description="Device being used (CPU/GPU)"
    )


class ModelInfoResponse(BaseModel):
    """Response model for model information."""
    model_type: str = Field(
        ..., 
        description="Type of model",
        example="MiniGPT"
    )
    parameters: int = Field(
        ..., 
        description="Total number of parameters"
    )
    device: str = Field(
        ..., 
        description="Device model is running on",
        example="cuda:0"
    )
    vocab_size: int = Field(
        ..., 
        description="Size of vocabulary"
    )
    max_seq_len: int = Field(
        ..., 
        description="Maximum sequence length supported"
    )
    embed_dim: int = Field(
        ..., 
        description="Embedding dimension"
    )
    num_heads: int = Field(
        ..., 
        description="Number of attention heads"
    )
    num_layers: int = Field(
        ..., 
        description="Number of transformer layers"
    )


class ModelLoadRequest(BaseModel):
    """Request model for loading a model."""
    model_path: str = Field(
        ..., 
        description="Path to model checkpoint file"
    )
    tokenizer_path: Optional[str] = Field(
        None, 
        description="Path to tokenizer file (optional)"
    )
    
    @validator('model_path')
    def validate_model_path(cls, v):
        """Validate model path."""
        if not v:
            raise ValueError('Model path cannot be empty')
        return v


class ErrorResponse(BaseModel):
    """Standard error response model."""
    detail: str = Field(
        ..., 
        description="Error message"
    )
    error_type: Optional[str] = Field(
        None, 
        description="Type of error"
    )
    timestamp: Optional[str] = Field(
        None, 
        description="When error occurred"
    )


class MetricsResponse(BaseModel):
    """Response model for system metrics."""
    cpu_usage: float = Field(
        ..., 
        description="CPU usage percentage"
    )
    memory_usage: float = Field(
        ..., 
        description="Memory usage percentage"
    )
    gpu_usage: Optional[float] = Field(
        None, 
        description="GPU usage percentage (if available)"
    )
    gpu_memory: Optional[float] = Field(
        None, 
        description="GPU memory usage percentage (if available)"
    )
    request_count: int = Field(
        ..., 
        description="Total number of requests processed"
    )
    generation_count: int = Field(
        ..., 
        description="Total number of generations performed"
    )


# Configuration models
class APISettings(BaseModel):
    """API configuration settings."""
    host: str = Field(
        "0.0.0.0", 
        description="Host to bind to"
    )
    port: int = Field(
        8000, 
        description="Port to listen on",
        ge=1,
        le=65535
    )
    reload: bool = Field(
        False, 
        description="Enable auto-reload for development"
    )
    workers: int = Field(
        1, 
        description="Number of worker processes",
        ge=1
    )
    timeout_keep_alive: int = Field(
        5, 
        description="Keep-alive timeout in seconds",
        ge=1
    )


class ModelSettings(BaseModel):
    """Model configuration settings."""
    default_model_path: Optional[str] = Field(
        None, 
        description="Default model path to load on startup"
    )
    default_tokenizer_path: Optional[str] = Field(
        None, 
        description="Default tokenizer path"
    )
    max_batch_size: int = Field(
        32, 
        description="Maximum batch size for generation",
        ge=1,
        le=128
    )
    max_sequence_length: int = Field(
        1024, 
        description="Maximum sequence length",
        ge=1,
        le=4096
    )