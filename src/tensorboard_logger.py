import os
from torch.utils.tensorboard import SummaryWriter
from typing import Dict, Any, Optional
import torch
import json


class TensorBoardLogger:
    def __init__(self, log_dir: str, experiment_name: str = None):
        if experiment_name:
            log_dir = os.path.join(log_dir, experiment_name)
        
        self.writer = SummaryWriter(log_dir)
        self.log_dir = log_dir
        self.step = 0
    
    def log_scalar(self, tag: str, value: float, step: Optional[int] = None):
        self.writer.add_scalar(tag, value, step or self.step)
    
    def log_scalars(self, main_tag: str, tag_scalar_dict: Dict[str, float], step: Optional[int] = None):
        self.writer.add_scalars(main_tag, tag_scalar_dict, step or self.step)
    
    def log_histogram(self, tag: str, values: torch.Tensor, step: Optional[int] = None):
        self.writer.add_histogram(tag, values, step or self.step)
    
    def log_text(self, tag: str, text: str, step: Optional[int] = None):
        self.writer.add_text(tag, text, step or self.step)
    
    def log_model_parameters(self, model: torch.nn.Module, step: Optional[int] = None):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.log_histogram(f"parameters/{name}", param.data, step)
                if param.grad is not None:
                    self.log_histogram(f"gradients/{name}", param.grad.data, step)
    
    def log_config(self, config_dict: Dict[str, Any]):
        config_text = json.dumps(config_dict, indent=2)
        self.writer.add_text("config", config_text)
    
    def log_lr(self, lr: float, step: Optional[int] = None):
        self.log_scalar("learning_rate", lr, step or self.step)
    
    def increment_step(self):
        self.step += 1
        return self.step
    
    def close(self):
        self.writer.close()
