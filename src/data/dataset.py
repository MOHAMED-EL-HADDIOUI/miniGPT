"""
Enhanced dataset classes for MiniGPT with preprocessing, validation, and augmentation.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
from pathlib import Path
import random
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing


class TextDataset(Dataset):
    """
    Enhanced text dataset with sliding window, validation, and preprocessing.
    """
    
    def __init__(
        self,
        data: torch.Tensor,
        max_seq_len: int,
        stride: Optional[int] = None,
        min_seq_len: int = 10,
        validate_sequences: bool = True,
        vocab_size: Optional[int] = None,
    ):
        self.data = data
        self.max_seq_len = max_seq_len
        self.stride = stride or max_seq_len // 2  # 50% overlap by default
        self.min_seq_len = min_seq_len
        self.validate_sequences = validate_sequences
        self.vocab_size = vocab_size
        
        # Generate indices for sliding window approach
        self.indices = self._generate_indices()
        
        # Validate data if requested
        if validate_sequences and vocab_size is not None:
            self._validate_data()
    
    def _generate_indices(self) -> List[Tuple[int, int]]:
        """Generate start indices for sliding window extraction."""
        indices = []
        total_length = len(self.data)
        
        start = 0
        while start + self.min_seq_len <= total_length:
            end = min(start + self.max_seq_len, total_length)
            indices.append((start, end))
            
            # Move by stride
            start += self.stride
            
            # Ensure we don't skip the last sequence
            if start + self.min_seq_len > total_length and start < total_length:
                # Add final sequence starting from the end
                final_start = max(0, total_length - self.max_seq_len)
                if (final_start, total_length) not in indices:
                    indices.append((final_start, total_length))
                break
        
        return indices
    
    def _validate_data(self):
        """Validate that data is within expected range."""
        if self.vocab_size is not None:
            invalid_tokens = (self.data < 0) | (self.data >= self.vocab_size)
            if invalid_tokens.any():
                invalid_count = invalid_tokens.sum().item()
                total_count = len(self.data)
                raise ValueError(
                    f"Found {invalid_count}/{total_count} ({invalid_count/total_count*100:.2f}%) "
                    f"invalid tokens. Expected tokens in range [0, {self.vocab_size-1}]"
                )
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get input-output pair for language modeling.
        
        Returns:
            input_ids: Input sequence (shifted left)
            labels: Target sequence (shifted right)
        """
        start, end = self.indices[idx]
        
        # Extract sequence
        sequence = self.data[start:end]
        
        # Pad if necessary
        if len(sequence) < self.max_seq_len:
            pad_length = self.max_seq_len - len(sequence)
            # Assuming 0 is padding token
            padded_sequence = torch.cat([
                sequence,
                torch.zeros(pad_length, dtype=sequence.dtype)
            ])
        else:
            padded_sequence = sequence[:self.max_seq_len]
        
        # Create input-output pair for next-token prediction
        input_ids = padded_sequence[:-1]  # All but last token
        labels = padded_sequence[1:]      # All but first token
        
        return input_ids, labels


class PreprocessedTextDataset(Dataset):
    """
    Dataset that handles text preprocessing, tokenization, and encoding on-the-fly.
    """
    
    def __init__(
        self,
        texts: List[str],
        tokenizer: Tokenizer,
        max_seq_len: int,
        stride: Optional[int] = None,
        preprocessing_fn: Optional[callable] = None,
        return_attention_mask: bool = True,
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.stride = stride or max_seq_len // 2
        self.preprocessing_fn = preprocessing_fn or (lambda x: x.strip())
        self.return_attention_mask = return_attention_mask
        
        # Preprocess texts
        self.processed_texts = [self.preprocessing_fn(text) for text in texts]
        
        # Filter out empty texts
        self.valid_indices = [
            i for i, text in enumerate(self.processed_texts) 
            if len(text.strip()) >= 10  # Minimum length
        ]
        
        # Calculate total sequences
        self.total_sequences = self._calculate_total_sequences()
    
    def _calculate_total_sequences(self) -> int:
        """Calculate total number of sequences across all texts."""
        total = 0
        for idx in self.valid_indices:
            text = self.processed_texts[idx]
            encoded = self.tokenizer.encode(text)
            text_length = len(encoded.ids)
            
            if text_length <= self.max_seq_len:
                total += 1
            else:
                # Sliding window calculation
                start = 0
                while start + self.max_seq_len <= text_length:
                    total += 1
                    start += self.stride
        return total
    
    def __len__(self) -> int:
        return self.total_sequences
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get tokenized sequence with attention mask.
        
        Returns:
            Dictionary with 'input_ids', 'attention_mask', and 'labels'
        """
        # Find which text and position this index corresponds to
        current_idx = 0
        for text_idx in self.valid_indices:
            text = self.processed_texts[text_idx]
            encoded = self.tokenizer.encode(text)
            text_length = len(encoded.ids)
            
            # Calculate sequences for this text
            if text_length <= self.max_seq_len:
                sequences_in_text = 1
            else:
                sequences_in_text = max(1, 1 + (text_length - self.max_seq_len) // self.stride)
            
            if idx < current_idx + sequences_in_text:
                # This is our text
                local_idx = idx - current_idx
                
                # Extract sequence
                if text_length <= self.max_seq_len:
                    # Whole text fits
                    start_pos = 0
                    end_pos = text_length
                else:
                    # Sliding window
                    start_pos = local_idx * self.stride
                    end_pos = min(start_pos + self.max_seq_len, text_length)
                
                # Get tokens for this window
                window_tokens = encoded.ids[start_pos:end_pos]
                
                # Pad if necessary
                if len(window_tokens) < self.max_seq_len:
                    pad_length = self.max_seq_len - len(window_tokens)
                    window_tokens.extend([0] * pad_length)  # Assuming 0 is pad token
                    attention_mask = [1] * len(window_tokens[:len(window_tokens)-pad_length]) + [0] * pad_length
                else:
                    attention_mask = [1] * self.max_seq_len
                
                # Convert to tensors
                input_ids = torch.tensor(window_tokens[:-1], dtype=torch.long)  # Remove last for input
                labels = torch.tensor(window_tokens[1:], dtype=torch.long)      # Remove first for labels
                attention_mask = torch.tensor(attention_mask[:-1], dtype=torch.long)
                
                result = {
                    'input_ids': input_ids,
                    'labels': labels,
                }
                
                if self.return_attention_mask:
                    result['attention_mask'] = attention_mask
                
                return result
            
            current_idx += sequences_in_text
        
        # Should never reach here
        raise IndexError(f"Index {idx} out of range")


class DataProcessor:
    """
    Data processor for text preprocessing, cleaning, and formatting.
    """
    
    @staticmethod
    def clean_text(text: str) -> str:
        """Clean and normalize text."""
        if not isinstance(text, str):
            return ""
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove excessive punctuation
        import re
        text = re.sub(r'[^\w\s\.\,\!\?\;\:]', ' ', text)
        
        # Normalize whitespace around punctuation
        text = re.sub(r'\s+([\.!?;:])', r'\1', text)
        
        return text.strip()
    
    @staticmethod
    def filter_text(text: str, min_length: int = 10, max_length: int = 10000) -> bool:
        """Filter text based on length criteria."""
        if not isinstance(text, str):
            return False
        
        cleaned = DataProcessor.clean_text(text)
        length = len(cleaned)
        
        return min_length <= length <= max_length
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
        """Split long text into overlapping chunks."""
        if len(text) <= chunk_size:
            return [text]
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk = text[start:end]
            chunks.append(chunk)
            
            # Move start position with overlap
            start = end - overlap
            if start >= len(text):
                break
        
        return chunks
    
    @staticmethod
    def format_conversation(text: str, user_tag: str = "<|user|>", 
                          assistant_tag: str = "<|assistant|>") -> str:
        """Format text as conversation turns."""
        # Simple heuristic: split on double newlines or dialogue indicators
        paragraphs = text.split('\n\n')
        
        formatted_parts = []
        for i, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
                
            # Alternate between user and assistant
            if i % 2 == 0:
                formatted_parts.append(f"{user_tag}{para}")
            else:
                formatted_parts.append(f"{assistant_tag}{para}")
        
        return ''.join(formatted_parts)


class TokenizerBuilder:
    """
    Builder class for creating and training tokenizers.
    """
    
    @staticmethod
    def create_bpe_tokenizer(
        vocab_size: int = 5000,
        min_frequency: int = 2,
        special_tokens: Optional[List[str]] = None,
    ) -> Tokenizer:
        """Create a BPE tokenizer with specified parameters."""
        if special_tokens is None:
            special_tokens = ["<pad>", "<unk>", "<|user|>", "<|assistant|>", "<|end|>"]
        
        # Create BPE model
        model = BPE(unk_token="<unk>")
        
        # Create tokenizer
        tokenizer = Tokenizer(model)
        
        # Setup pre-tokenizer
        tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
        
        # Setup trainer
        trainer = BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
            show_progress=True,
        )
        
        # Setup post-processor for special tokens
        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B:1 [SEP]:1",
            special_tokens=[
                ("[CLS]", tokenizer.token_to_id("[CLS]")),
                ("[SEP]", tokenizer.token_to_id("[SEP]")),
            ],
        )
        
        return tokenizer
    
    @staticmethod
    def train_tokenizer(
        texts: List[str],
        tokenizer: Tokenizer,
        output_path: str,
    ) -> Tokenizer:
        """Train tokenizer on texts and save to file."""
        # Clean texts
        cleaned_texts = [DataProcessor.clean_text(text) for text in texts]
        cleaned_texts = [text for text in cleaned_texts if len(text) > 0]
        
        # Train tokenizer
        tokenizer.train_from_iterator(cleaned_texts, length=len(cleaned_texts))
        
        # Save tokenizer
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        tokenizer.save(output_path)
        
        return tokenizer
    
    @staticmethod
    def load_tokenizer(tokenizer_path: str) -> Tokenizer:
        """Load tokenizer from file."""
        return Tokenizer.from_file(tokenizer_path)


class DatasetFactory:
    """
    Factory class for creating different types of datasets.
    """
    
    @staticmethod
    def create_from_files(
        file_paths: List[str],
        tokenizer: Tokenizer,
        max_seq_len: int,
        stride: Optional[int] = None,
        file_encoding: str = 'utf-8',
        preprocessing_fn: Optional[callable] = None,
    ) -> PreprocessedTextDataset:
        """Create dataset from text files."""
        texts = []
        
        for file_path in file_paths:
            try:
                with open(file_path, 'r', encoding=file_encoding) as f:
                    content = f.read()
                    texts.append(content)
            except Exception as e:
                print(f"Warning: Could not read file {file_path}: {e}")
        
        return PreprocessedTextDataset(
            texts=texts,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            stride=stride,
            preprocessing_fn=preprocessing_fn,
        )
    
    @staticmethod
    def create_from_tensor(
        data: torch.Tensor,
        max_seq_len: int,
        stride: Optional[int] = None,
        vocab_size: Optional[int] = None,
    ) -> TextDataset:
        """Create dataset from pre-tokenized tensor data."""
        return TextDataset(
            data=data,
            max_seq_len=max_seq_len,
            stride=stride,
            vocab_size=vocab_size,
        )


# Utility functions
def create_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
) -> DataLoader:
    """Create DataLoader with common settings."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=getattr(dataset, 'collate_fn', None),
    )


def split_dataset(
    dataset: Dataset,
    train_ratio: float = 0.9,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Dataset, Dataset]:
    """Split dataset into train and validation sets."""
    if train_ratio + val_ratio != 1.0:
        raise ValueError("train_ratio + val_ratio must equal 1.0")
    
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    random.seed(seed)
    
    # Get indices
    dataset_size = len(dataset)
    indices = list(range(dataset_size))
    random.shuffle(indices)
    
    # Calculate split sizes
    train_size = int(train_ratio * dataset_size)
    
    # Split indices
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    # Create subset datasets
    from torch.utils.data import Subset
    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)
    
    return train_dataset, val_dataset