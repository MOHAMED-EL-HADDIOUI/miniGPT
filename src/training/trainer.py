"""
Professional trainer class for MiniGPT models.
Handles training loop, validation, checkpointing, and experiment tracking.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple
import logging
from pathlib import Path
import json
from datetime import datetime
import os
from tqdm.auto import tqdm

from ..config.schemas import TrainingConfig
from ..utils.logging_utils import TrainingLogger, get_logger
from .checkpointing import CheckpointManager
from .callbacks import CallbackHandler


class Trainer:
    """
    Professional trainer for MiniGPT models.
    Handles training loop, validation, checkpointing, and logging.
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        config: TrainingConfig = None,
        tokenizer: Optional[Any] = None,
        callbacks: Optional[list] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config or TrainingConfig()
        self.tokenizer = tokenizer
        self.callbacks = CallbackHandler(callbacks or [])
        
        # Device setup
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler() if self.config.use_amp else None
        
        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.early_stopping_counter = 0
        
        # Setup logging
        self.logger = TrainingLogger(
            experiment_name=self.config.experiment.experiment_name,
            config=self.config.to_dict(),
            log_every=self.config.log_every,
            use_wandb=self.config.experiment.use_wandb,
            use_tensorboard=self.config.experiment.use_tensorboard,
        )
        
        # Setup checkpointing
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.config.checkpoint_dir,
            model=model,
            optimizer=optimizer,
            config=config,
        )
        
        # Metrics tracking
        self.train_losses = []
        self.val_losses = []
        
        # Setup device-specific optimizations
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
    
    def train(self):
        """Main training loop."""
        self.logger.logger.info("Starting training...")
        
        for epoch in range(self.current_epoch, self.config.epochs):
            self.current_epoch = epoch
            
            # Run callbacks
            self.callbacks.on_epoch_start(self, epoch)
            
            # Training phase
            train_metrics = self._train_epoch(epoch)
            
            # Validation phase
            val_metrics = self._validate_epoch(epoch)
            
            # Log epoch results
            self.logger.log_epoch(epoch, train_metrics, val_metrics)
            
            # Update metrics
            self.train_losses.append(train_metrics.get("loss", float('inf')))
            self.val_losses.append(val_metrics.get("val_loss", float('inf')))
            
            # Save checkpoint if best model
            current_val_loss = val_metrics.get("val_loss", float('inf'))
            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                self.early_stopping_counter = 0
                
                # Save best model
                self.checkpoint_manager.save_best_model(
                    self.current_epoch,
                    val_loss=current_val_loss,
                    metrics=val_metrics
                )
            else:
                self.early_stopping_counter += 1
            
            # Check early stopping
            if (self.config.early_stopping_patience > 0 and 
                self.early_stopping_counter >= self.config.early_stopping_patience):
                self.logger.logger.info(
                    f"Early stopping triggered after {self.early_stopping_counter} epochs"
                )
                break
            
            # Save regular checkpoint
            if epoch % self.config.save_every == 0:
                self.checkpoint_manager.save_checkpoint(
                    epoch,
                    val_loss=current_val_loss,
                    metrics=val_metrics
                )
            
            # Run callbacks
            self.callbacks.on_epoch_end(self, epoch, train_metrics, val_metrics)
        
        # Save final model
        self.checkpoint_manager.save_final_model(self.current_epoch)
        
        self.logger.logger.info("Training completed!")
        self.logger.finish()
    
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        
        total_loss = 0.0
        total_samples = 0
        progress_bar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch} [Train]",
            leave=False
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            # Run callbacks
            self.callbacks.on_batch_start(self, batch_idx)
            
            # Prepare batch
            batch = self._prepare_batch(batch)
            input_ids, labels = batch['input_ids'], batch['labels']
            
            # Forward pass
            with torch.cuda.amp.autocast() if self.scaler else torch.no_grad():
                outputs = self.model(
                    input_ids=input_ids,
                    labels=labels,
                    return_dict=True
                )
                loss = outputs['loss']
            
            # Backward pass
            self.optimizer.zero_grad()
            
            if self.scaler:
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.max_grad_norm
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                
                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.config.max_grad_norm
                    )
                
                self.optimizer.step()
            
            # Update learning rate if scheduler is available
            if self.scheduler and self.global_step % self.config.gradient_accumulation_steps == 0:
                self.scheduler.step()
            
            # Update metrics
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
            
            # Log step
            if self.global_step % self.config.log_every == 0:
                metrics = {
                    'loss': loss.item(),
                    'learning_rate': self._get_current_lr(),
                    'epoch': epoch,
                    'batch': batch_idx,
                }
                self.logger.log_step(loss.item(), metrics, step=self.global_step)
            
            # Update global step
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self._get_current_lr():.2e}'
            })
            
            # Run callbacks
            self.callbacks.on_batch_end(self, batch_idx, loss.item())
        
        avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
        return {
            'loss': avg_loss,
            'learning_rate': self._get_current_lr(),
            'samples': total_samples,
        }
    
    def _validate_epoch(self, epoch: int) -> Dict[str, float]:
        """Run one validation epoch."""
        self.model.eval()
        
        total_loss = 0.0
        total_samples = 0
        total_correct = 0
        total_tokens = 0
        
        with torch.no_grad():
            progress_bar = tqdm(
                self.val_loader,
                desc=f"Epoch {epoch} [Val]",
                leave=False
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                # Prepare batch
                batch = self._prepare_batch(batch)
                input_ids, labels = batch['input_ids'], batch['labels']
                
                # Forward pass
                with torch.cuda.amp.autocast() if self.scaler else torch.no_grad():
                    outputs = self.model(
                        input_ids=input_ids,
                        labels=labels,
                        return_dict=True
                    )
                    loss = outputs['loss']
                
                # Calculate accuracy
                logits = outputs['logits']
                predictions = torch.argmax(logits, dim=-1)
                
                # Calculate accuracy excluding padding tokens
                valid_mask = labels != -100  # Assuming -100 is ignore index
                correct = (predictions == labels) & valid_mask
                total_correct += correct.sum().item()
                total_tokens += valid_mask.sum().item()
                
                # Update metrics
                total_loss += loss.item() * input_ids.size(0)
                total_samples += input_ids.size(0)
                
                # Update progress bar
                progress_bar.set_postfix({
                    'val_loss': f'{loss.item():.4f}',
                })
        
        avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
        accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
        
        return {
            'val_loss': avg_loss,
            'val_accuracy': accuracy,
            'val_samples': total_samples,
        }
    
    def _prepare_batch(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Prepare batch for training."""
        prepared_batch = {}
        
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                prepared_batch[key] = value.to(self.device)
            else:
                prepared_batch[key] = value
        
        return prepared_batch
    
    def _get_current_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']
    
    def evaluate(self) -> Dict[str, float]:
        """Evaluate model on validation set."""
        self.model.eval()
        
        total_loss = 0.0
        total_samples = 0
        total_correct = 0
        total_tokens = 0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Evaluating"):
                batch = self._prepare_batch(batch)
                input_ids, labels = batch['input_ids'], batch['labels']
                
                outputs = self.model(
                    input_ids=input_ids,
                    labels=labels,
                    return_dict=True
                )
                loss = outputs['loss']
                
                # Calculate accuracy
                logits = outputs['logits']
                predictions = torch.argmax(logits, dim=-1)
                
                valid_mask = labels != -100
                correct = (predictions == labels) & valid_mask
                total_correct += correct.sum().item()
                total_tokens += valid_mask.sum().item()
                
                total_loss += loss.item() * input_ids.size(0)
                total_samples += input_ids.size(0)
        
        return {
            'eval_loss': total_loss / total_samples,
            'eval_accuracy': total_correct / total_tokens,
            'eval_samples': total_samples,
        }
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load training state
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        # Load scaler state if using AMP
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        # Load metrics history
        if 'train_losses' in checkpoint:
            self.train_losses = checkpoint['train_losses']
        if 'val_losses' in checkpoint:
            self.val_losses = checkpoint['val_losses']
        
        print(f"Checkpoint loaded from {checkpoint_path}")
        print(f"Resuming from epoch {self.current_epoch}, step {self.global_step}")
    
    def save_checkpoint(self, path: str):
        """Save current training state to checkpoint."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else {},
        }
        
        # Save scaler state if using AMP
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save metrics history
        checkpoint['train_losses'] = self.train_losses
        checkpoint['val_losses'] = self.val_losses
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get current training statistics."""
        return {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'best_val_loss': self.best_val_loss,
            'early_stopping_counter': self.early_stopping_counter,
            'learning_rate': self._get_current_lr(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }


class EarlyStoppingCallback:
    """Early stopping callback."""
    
    def __init__(self, patience: int = 5, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
    
    def on_epoch_end(self, trainer, epoch, train_metrics, val_metrics):
        current_loss = val_metrics.get('val_loss', float('inf'))
        
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
        
        if self.counter >= self.patience:
            trainer.logger.logger.info(f"Early stopping triggered after {self.patience} epochs")
            return False  # Signal to stop training
        
        return True


class LearningRateSchedulerCallback:
    """Learning rate scheduling callback."""
    
    def on_epoch_end(self, trainer, epoch, train_metrics, val_metrics):
        if trainer.scheduler:
            trainer.scheduler.step()