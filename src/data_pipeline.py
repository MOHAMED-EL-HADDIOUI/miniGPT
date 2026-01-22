import torch
from torch.utils.data import Dataset, DataLoader
import os
import glob
import random
from typing import List, Optional, Tuple
import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel


class TextDataset(Dataset):
    def __init__(self, data: torch.Tensor, max_seq_len: int, stride: int = None):
        self.data = data
        self.max_seq_len = max_seq_len
        self.stride = stride or max_seq_len // 2
        
        self.indices = list(range(0, len(data) - max_seq_len - 1, self.stride))
    
    def __len__(self):
        return len(self.indices)
    
    def __getitem__(self, idx):
        start = self.indices[idx]
        x = self.data[start:start+self.max_seq_len]
        y = self.data[start+1:start+self.max_seq_len+1]
        return x, y


class DataLoaderFactory:
    @staticmethod
    def load_text_files(folder: str, extensions: List[str] = [".txt"]) -> List[str]:
        texts = []
        for ext in extensions:
            for file_path in glob.glob(os.path.join(folder, f"*{ext}")):
                with open(file_path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
        return texts
    
    @staticmethod
    def create_dataloaders(
        train_data: torch.Tensor,
        val_data: torch.Tensor,
        max_seq_len: int,
        batch_size: int = 32,
        num_workers: int = 0,
        pin_memory: bool = False
    ) -> Tuple[DataLoader, DataLoader]:
        train_dataset = TextDataset(train_data, max_seq_len)
        val_dataset = TextDataset(val_data, max_seq_len)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False
        )
        
        return train_loader, val_loader
    
    @staticmethod
    def split_data(
        data: torch.Tensor,
        train_split: float = 0.9,
        shuffle: bool = True,
        seed: int = 42
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if shuffle:
            torch.manual_seed(seed)
            indices = torch.randperm(len(data))
            data = data[indices]
        
        train_size = int(len(data) * train_split)
        train_data = data[:train_size]
        val_data = data[train_size:]
        
        return train_data, val_data


class DataValidator:
    @staticmethod
    def validate_text(text: str, min_length: int = 10, max_length: int = 1000000) -> bool:
        if len(text) < min_length or len(text) > max_length:
            return False
        return True
    
    @staticmethod
    def validate_dataset(data: torch.Tensor, vocab_size: int) -> Dict[str, any]:
        stats = {
            "total_tokens": len(data),
            "unique_tokens": len(torch.unique(data)),
            "vocab_coverage": len(torch.unique(data)) / vocab_size * 100,
            "min_token": data.min().item(),
            "max_token": data.max().item(),
            "valid_tokens": ((data >= 0) & (data < vocab_size)).sum().item()
        }
        return stats


class DataAugmenter:
    @staticmethod
    def random_swap(text: str, n: int = 1) -> str:
        words = text.split()
        if len(words) < 2:
            return text
        for _ in range(n):
            i, j = random.sample(range(len(words)), 2)
            words[i], words[j] = words[j], words[i]
        return " ".join(words)
    
    @staticmethod
    def random_delete(text: str, p: float = 0.1) -> str:
        words = text.split()
        if not words:
            return text
        words = [w for w in words if random.random() > p]
        return " ".join(words)
    
    @staticmethod
    def back_translation(text: str, translator_model) -> str:
        return text  # Placeholder for actual back-translation
