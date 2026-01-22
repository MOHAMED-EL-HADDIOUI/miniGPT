#!/usr/bin/env python3
"""
Quick start example demonstrating the reorganized MiniGPT system.
Shows how to create, configure, and train a model with the new architecture.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
from config.config_manager import get_config
from model.factory import ModelFactory
from data.dataset import DatasetFactory, TokenizerBuilder
from utils.logging_utils import setup_logging


def main():
    """Demonstrate the new organized system."""
    
    print("🚀 MiniGPT Professional System Demo")
    print("=" * 50)
    
    # Setup logging
    logger = setup_logging(log_level="INFO", experiment_name="demo_run")
    logger.info("Starting demo...")
    
    # 1. Load Configuration
    print("\n1. Loading Configuration...")
    config = get_config(config_name="small")  # Use small preset for demo
    logger.info(f"Using {config.model.embed_dim}D embeddings, {config.model.num_layers} layers")
    
    # 2. Create Tokenizer
    print("\n2. Creating Tokenizer...")
    tokenizer = TokenizerBuilder.create_bpe_tokenizer(
        vocab_size=config.data.tokenizer_vocab_size,
        special_tokens=config.data.special_tokens
    )
    print(f"   ✓ Created tokenizer with {tokenizer.get_vocab_size()} tokens")
    
    # 3. Create Model
    print("\n3. Creating Model...")
    model = ModelFactory.create_model(
        "minigpt",
        vocab_size=tokenizer.get_vocab_size(),
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        max_seq_len=config.model.max_seq_len,
        dropout=config.model.dropout
    )
    
    params = model.get_num_parameters()
    print(f"   ✓ Created model with {params:,} parameters")
    print(f"   ✓ Model size: ~{params * 4 / 1024 / 1024:.1f} MB (FP32)")
    
    # 4. Show Model Architecture
    print("\n4. Model Architecture:")
    print(f"   - Embedding Dimension: {config.model.embed_dim}")
    print(f"   - Attention Heads: {config.model.num_heads}")
    print(f"   - Transformer Layers: {config.model.num_layers}")
    print(f"   - Max Sequence Length: {config.model.max_seq_len}")
    print(f"   - Normalization: {config.model.norm_type}")
    print(f"   - Feedforward Type: {config.model.ff_type}")
    
    # 5. Demonstrate Generation (without training)
    print("\n5. Demonstrating Text Generation (untrained)...")
    model.eval()
    
    # Simple prompt
    prompt = "The future of artificial intelligence"
    
    # Encode prompt
    encoded = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoded.ids], dtype=torch.long)
    
    print(f"   Prompt: '{prompt}'")
    print(f"   Encoded length: {len(encoded.ids)} tokens")
    
    # Generate (will be random since model is untrained)
    try:
        with torch.no_grad():
            generated = model.generate(
                input_ids,
                max_new_tokens=20,
                temperature=0.8,
                do_sample=True
            )
        
        # Decode output
        generated_tokens = generated[0].tolist()
        decoded = tokenizer.decode(generated_tokens)
        print(f"   Generated: '{decoded}'")
        
    except Exception as e:
        print(f"   ⚠️  Generation failed (expected for untrained model): {e}")
    
    # 6. Show Available Configurations
    print("\n6. Available Predefined Configurations:")
    from config.schemas import PREDEFINED_CONFIGS
    for name, cfg in PREDEFINED_CONFIGS.items():
        print(f"   - {name}: {cfg.model.embed_dim}D, {cfg.model.num_layers} layers")
    
    # 7. Show Model Factory Options
    print("\n7. Available Model Types:")
    from model.factory import ModelFactory
    available_models = ModelFactory.get_available_models()
    for name, desc in available_models.items():
        print(f"   - {name}: {desc}")
    
    print("\n🎉 Demo completed successfully!")
    print("\nNext steps:")
    print("1. Prepare your training data in the 'data/' folder")
    print("2. Run: python scripts/train.py --experiment-name my_first_model")
    print("3. Monitor training with: tensorboard --logdir artifacts/tensorboard/")
    print("4. Generate text with the trained model")


if __name__ == "__main__":
    main()