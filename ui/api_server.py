from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import torch
import os
from contextlib import contextmanager

from model import MiniGPT
from tokenizer import FastBPETokenizer

app = FastAPI(title="MiniGPT API", version="2.0.0")

model_cache = {}

class GenerationRequest(BaseModel):
    prompt: str = Field(..., description="Input prompt for text generation")
    max_new_tokens: int = Field(100, ge=1, le=500, description="Maximum number of tokens to generate")
    temperature: float = Field(0.8, ge=0.1, le=2.0, description="Sampling temperature")
    top_k: Optional[int] = Field(None, ge=1, description="Top-k sampling parameter")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Nucleus sampling threshold")
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0, description="Repetition penalty")
    model_path: str = Field("checkpoints/final_model.pt", description="Path to model checkpoint")

class GenerationResponse(BaseModel):
    generated_text: str
    tokens_generated: int
    inference_time_ms: float

@contextmanager
def load_model(model_path: str, device: str = "cuda"):
    if model_path not in model_cache:
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        vocab = checkpoint["vocab"]
        vocab_size = len(vocab)
        
        model = MiniGPT(
            vocab_size=vocab_size,
            embed_dim=config["embed_dim"],
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            max_seq_len=config["max_seq_len"],
            dropout=config.get("dropout", 0.1),
            attention_dropout=config.get("attention_dropout", 0.1),
            use_rope=config.get("use_rope", False),
            use_flash_attention=config.get("use_flash_attention", False)
        ).to(device)
        
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        
        tokenizer = FastBPETokenizer()
        tokenizer_path = os.path.join(os.path.dirname(model_path), "tokenizer.json")
        if os.path.exists(tokenizer_path):
            tokenizer.load(tokenizer_path)
        tokenizer.tokenizer.token_to_id = vocab
        tokenizer.id_to_token = {v: k for k, v in vocab.items()}
        
        model_cache[model_path] = {"model": model, "tokenizer": tokenizer, "config": config}
    
    yield model_cache[model_path]

@app.get("/")
async def root():
    return {"message": "MiniGPT API Server", "version": "2.0.0"}

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

@app.post("/generate", response_model=GenerationResponse)
async def generate_text(request: GenerationRequest):
    if not os.path.exists(request.model_path):
        raise HTTPException(status_code=404, detail="Model not found")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    with load_model(request.model_path, device) as cached:
        model = cached["model"]
        tokenizer = cached["tokenizer"]
        
        import time
        start_time = time.time()
        
        input_ids = tokenizer.encode(request.prompt)
        if not input_ids:
            input_ids = [0]
        input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
        
        with torch.no_grad():
            generated = model.generate(
                input_tensor,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                repetition_penalty=request.repetition_penalty,
                use_cache=True
            )
        
        generated_text = tokenizer.decode(generated[0].tolist())
        inference_time = (time.time() - start_time) * 1000
        tokens_generated = generated.shape[1] - len(input_ids)
        
        return GenerationResponse(
            generated_text=generated_text,
            tokens_generated=tokens_generated,
            inference_time_ms=round(inference_time, 2)
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
