#!/usr/bin/env python3
"""
Professional training script for MiniGPT.
Handles configuration, data loading, model training, and experiment tracking.
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
from pathlib import Path
import logging

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.config_manager import get_config, save_config_to_file
from model.factory import ModelFactory
from data.dataset import DatasetFactory, TokenizerBuilder, create_dataloader, split_dataset
from utils.logging_utils import setup_logging, TrainingLogger, init_tracking
from training.trainer import Trainer


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train MiniGPT model")
    
    # Configuration
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--config-name", type=str, 
                       choices=["small", "medium", "large", "research"],
                       help="Predefined config name")
    
    # Data
    parser.add_argument("--data-folder", type=str, help="Path to data folder")
    parser.add_argument("--tokenizer-path", type=str, help="Path to tokenizer file")
    parser.add_argument("--vocab-size", type=int, help="Tokenizer vocabulary size")
    
    # Model
    parser.add_argument("--model-type", type=str, default="minigpt",
                       help="Model type to train")
    
    # Training
    parser.add_argument("--batch-size", type=int, help="Training batch size")
    parser.add_argument("--epochs", type=int, help="Number of epochs")
    parser.add_argument("--learning-rate", type=float, help="Learning rate")
    parser.add_argument("--checkpoint-dir", type=str, help="Directory to save checkpoints")
    
    # Experiment tracking
    parser.add_argument("--experiment-name", type=str, help="Experiment name")
    parser.add_argument("--use-wandb", action="store_true", help="Enable Weights & Biases tracking")
    parser.add_argument("--use-tensorboard", action="store_true", help="Enable TensorBoard logging")
    
    # System
    parser.add_argument("--device", type=str, help="Device to use (cuda/cpu)")
    parser.add_argument("--seed", type=int, help="Random seed")
    parser.add_argument("--resume-from", type=str, help="Path to checkpoint to resume from")
    
    return parser.parse_args()


def setup_environment(config):
    """Setup training environment."""
    # Set random seeds
    import random
    import numpy as np
    
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    
    if config.training.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Setup logging
    logger = setup_logging(
        log_level=config.experiment.log_level,
        experiment_name=config.experiment.experiment_name,
    )
    
    # Setup experiment tracking
    init_tracking(
        experiment_name=config.experiment.experiment_name,
        config=config.to_dict(),
        use_wandb=config.experiment.use_wandb,
        use_tensorboard=config.experiment.use_tensorboard,
    )
    
    return logger


def prepare_data(config):
    """Prepare training data and tokenizer."""
    logger = logging.getLogger(__name__)
    
    # Find text files
    data_folder = Path(config.data.data_folder)
    if not data_folder.exists():
        raise FileNotFoundError(f"Data folder not found: {data_folder}")
    
    text_files = list(data_folder.glob("*.txt"))
    if not text_files:
        raise FileNotFoundError(f"No .txt files found in {data_folder}")
    
    logger.info(f"Found {len(text_files)} text files")
    
    # Load or create tokenizer
    if config.data.tokenizer_path and Path(config.data.tokenizer_path).exists():
        logger.info(f"Loading tokenizer from {config.data.tokenizer_path}")
        tokenizer = TokenizerBuilder.load_tokenizer(config.data.tokenizer_path)
    else:
        logger.info("Creating and training new tokenizer")
        tokenizer = TokenizerBuilder.create_bpe_tokenizer(
            vocab_size=config.data.tokenizer_vocab_size,
            min_frequency=config.data.min_frequency,
            special_tokens=config.data.special_tokens,
        )
        
        # Train tokenizer
        tokenizer = TokenizerBuilder.train_tokenizer(
            texts=[str(f) for f in text_files],
            tokenizer=tokenizer,
            output_path=str(data_folder / "tokenizer.json"),
        )
        
        logger.info(f"Tokenizer trained and saved to {data_folder / 'tokenizer.json'}")
    
    # Create dataset
    logger.info("Creating dataset...")
    dataset = DatasetFactory.create_from_files(
        file_paths=[str(f) for f in text_files],
        tokenizer=tokenizer,
        max_seq_len=config.data.max_seq_length,
        stride=config.data.stride,
    )
    
    # Split dataset
    train_dataset, val_dataset = split_dataset(
        dataset,
        train_ratio=config.data.train_split,
        seed=config.data.seed,
    )
    
    logger.info(f"Dataset created: {len(train_dataset)} train, {len(val_dataset)} val samples")
    
    return train_dataset, val_dataset, tokenizer


def create_model(config, tokenizer):
    """Create model instance."""
    logger = logging.getLogger(__name__)
    
    model = ModelFactory.create_model(
        model_type="minigpt",
        vocab_size=tokenizer.get_vocab_size(),
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        max_seq_len=config.model.max_seq_len,
        dropout=config.model.dropout,
        attention_dropout=config.model.attention_dropout,
        use_rope=config.model.use_rope,
        use_flash_attention=config.model.use_flash_attention,
        norm_type=config.model.norm_type,
        ff_type=config.model.ff_type,
        ff_expansion_factor=config.model.ff_expansion_factor,
    )
    
    logger.info(f"Model created with {model.get_num_parameters():,} parameters")
    
    return model


def create_data_loaders(config, train_dataset, val_dataset):
    """Create data loaders."""
    train_loader = create_dataloader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=True,
    )
    
    val_loader = create_dataloader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=False,
    )
    
    return train_loader, val_loader


def create_trainer(config, model, train_loader, val_loader, tokenizer):
    """Create trainer instance."""
    # Create optimizer
    if config.training.optimizer.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
    elif config.training.optimizer.lower() == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")
    
    # Create scheduler
    if config.training.scheduler.lower() == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.training.epochs,
        )
    elif config.training.scheduler.lower() == "warmup_cosine":
        from training.schedulers import WarmupCosineSchedule
        scheduler = WarmupCosineSchedule(
            optimizer,
            warmup_steps=config.training.warmup_steps,
            t_total=len(train_loader) * config.training.epochs,
        )
    else:
        scheduler = None
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        tokenizer=tokenizer,
    )
    
    return trainer


def main():
    """Main training function."""
    # Parse arguments
    args = parse_arguments()
    
    # Load configuration
    config_overrides = {}
    
    # Override config with command line arguments
    if args.data_folder:
        config_overrides["data.data_folder"] = args.data_folder
    if args.tokenizer_path:
        config_overrides["data.tokenizer_path"] = args.tokenizer_path
    if args.vocab_size:
        config_overrides["data.tokenizer_vocab_size"] = args.vocab_size
    if args.batch_size:
        config_overrides["training.batch_size"] = args.batch_size
    if args.epochs:
        config_overrides["training.epochs"] = args.epochs
    if args.learning_rate:
        config_overrides["training.learning_rate"] = args.learning_rate
    if args.checkpoint_dir:
        config_overrides["training.checkpoint_dir"] = args.checkpoint_dir
    if args.experiment_name:
        config_overrides["experiment.experiment_name"] = args.experiment_name
    if args.device:
        config_overrides["training.device"] = args.device
    if args.seed:
        config_overrides["seed"] = args.seed
    if args.use_wandb:
        config_overrides["experiment.use_wandb"] = True
    if args.use_tensorboard:
        config_overrides["experiment.use_tensorboard"] = True
    
    # Load config
    config = get_config(
        config_path=args.config,
        config_name=args.config_name,
        overrides=config_overrides if config_overrides else None,
    )
    
    # Setup environment
    logger = setup_environment(config)
    
    try:
        # Save configuration
        config_save_path = Path(config.training.checkpoint_dir) / f"{config.experiment.experiment_name}_config.yaml"
        config_save_path.parent.mkdir(parents=True, exist_ok=True)
        save_config_to_file(config, str(config_save_path))
        logger.info(f"Configuration saved to {config_save_path}")
        
        # Prepare data
        train_dataset, val_dataset, tokenizer = prepare_data(config)
        
        # Create model
        model = create_model(config, tokenizer)
        
        # Move model to device
        device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        logger.info(f"Model moved to {device}")
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(config, train_dataset, val_dataset)
        
        # Create trainer
        trainer = create_trainer(config, model, train_loader, val_loader, tokenizer)
        
        # Resume from checkpoint if specified
        if args.resume_from:
            trainer.load_checkpoint(args.resume_from)
            logger.info(f"Resumed from checkpoint: {args.resume_from}")
        
        # Start training
        logger.info("Starting training...")
        trainer.train()
        
        logger.info("Training completed successfully!")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.exception(f"Training failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()