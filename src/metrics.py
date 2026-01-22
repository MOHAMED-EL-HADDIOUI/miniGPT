import torch
import numpy as np
from typing import List, Dict, Optional
from collections import Counter
import math


class MetricsCalculator:
    def __init__(self, pad_token_id: Optional[int] = None, eos_token_id: Optional[int] = None):
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
    
    def calculate_perplexity(self, model, data_loader, device: str = "cuda", max_batches: Optional[int] = None):
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch_idx, (input_ids, target_ids) in enumerate(data_loader):
                if max_batches is not None and batch_idx >= max_batches:
                    break
                
                input_ids = input_ids.to(device)
                target_ids = target_ids.to(device)
                
                logits = model(input_ids)
                
                if logits.size(1) == 0:
                    continue
                
                B, T, V = logits.shape
                loss = torch.nn.functional.cross_entropy(
                    logits.view(-1, V),
                    target_ids.view(-1),
                    ignore_index=self.pad_token_id if self.pad_token_id is not None else -100,
                    reduction='sum'
                )
                
                total_loss += loss.item()
                total_tokens += (target_ids != self.pad_token_id if self.pad_token_id is not None else torch.ones_like(target_ids)).sum().item()
        
        if total_tokens == 0:
            return float('inf')
        
        avg_loss = total_loss / total_tokens
        perplexity = math.exp(avg_loss)
        return perplexity
    
    def calculate_bleu_score(self, references: List[List[str]], hypotheses: List[List[str]], max_n: int = 4) -> Dict[str, float]:
        def get_ngrams(tokens: List[int], n: int) -> Counter:
            ngrams = []
            for i in range(len(tokens) - n + 1):
                ngrams.append(tuple(tokens[i:i+n]))
            return Counter(ngrams)
        
        scores = {}
        for n in range(1, max_n + 1):
            numerator = 0
            denominator = 0
            
            for ref_tokens, hyp_tokens in zip(references, hypotheses):
                ref_ngrams = get_ngrams(ref_tokens, n)
                hyp_ngrams = get_ngrams(hyp_tokens, n)
                
                for ngram, count in hyp_ngrams.items():
                    numerator += min(count, ref_ngrams.get(ngram, 0))
                
                denominator += max(len(hyp_tokens) - n + 1, 0)
            
            if denominator > 0:
                scores[f"bleu_{n}"] = numerator / denominator
            else:
                scores[f"bleu_{n}"] = 0.0
        
        geometric_mean = 1.0
        for n in range(1, max_n + 1):
            geometric_mean *= scores.get(f"bleu_{n}", 0.0)
        
        geometric_mean = geometric_mean ** (1.0 / max_n)
        
        bp = 1.0
        ref_lengths = [len(ref) for ref in references]
        hyp_lengths = [len(hyp) for hyp in hypotheses]
        
        c = sum(hyp_lengths)
        r = sum(ref_lengths)
        
        if c > 0 and r > 0:
            if c < r:
                bp = math.exp(1 - r / c)
        
        scores["bleu"] = geometric_mean * bp
        return scores
    
    def calculate_diversity_metrics(self, generated_texts: List[str]) -> Dict[str, float]:
        def get_ngrams_from_text(text: str, n: int) -> set:
            tokens = text.split()
            ngrams = set()
            for i in range(len(tokens) - n + 1):
                ngrams.add(tuple(tokens[i:i+n]))
            return ngrams
        
        metrics = {}
        
        unique_ngrams = set()
        total_ngrams = 0
        
        for n in [1, 2, 3, 4]:
            for text in generated_texts:
                ngrams = get_ngrams_from_text(text, n)
                unique_ngrams.update(ngrams)
                total_ngrams += len(ngrams)
            
            if total_ngrams > 0:
                metrics[f"dist_{n}"] = len(unique_ngrams) / total_ngrams
            else:
                metrics[f"dist_{n}"] = 0.0
            
            unique_ngrams = set()
            total_ngrams = 0
        
        return metrics
    
    def calculate_repetition_penalty(self, generated_text: str) -> float:
        tokens = generated_text.split()
        if len(tokens) == 0:
            return 0.0
        
        unique_tokens = set(tokens)
        repetition_ratio = 1.0 - (len(unique_tokens) / len(tokens))
        return repetition_ratio
    
    def calculate_average_length(self, generated_texts: List[str]) -> float:
        lengths = [len(text.split()) for text in generated_texts if text.strip()]
        if len(lengths) == 0:
            return 0.0
        return sum(lengths) / len(lengths)
    
    def evaluate_generation(
        self,
        model,
        tokenizer,
        prompts: List[str],
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_p: float = 0.9,
        device: str = "cuda",
        references: Optional[List[str]] = None
    ) -> Dict[str, float]:
        model.eval()
        generated_texts = []
        
        with torch.no_grad():
            for prompt in prompts:
                input_ids = tokenizer.encode(prompt)
                if not input_ids:
                    input_ids = [0]
                input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
                
                generated = model.generate(
                    input_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p
                )
                
                generated_text = tokenizer.decode(generated[0].tolist())
                generated_texts.append(generated_text)
        
        metrics = {}
        
        metrics["avg_length"] = self.calculate_average_length(generated_texts)
        metrics["repetition"] = self.calculate_repetition_penalty(" ".join(generated_texts))
        metrics.update(self.calculate_diversity_metrics(generated_texts))
        
        if references is not None:
            ref_tokens = [tokenizer.encode(ref) for ref in references]
            hyp_tokens = [tokenizer.encode(gen) for gen in generated_texts]
            bleu_scores = self.calculate_bleu_score(ref_tokens, hyp_tokens)
            metrics.update(bleu_scores)
        
        return metrics
    
    def compute_loss_statistics(self, losses: List[float]) -> Dict[str, float]:
        if not losses:
            return {}
        
        losses_array = np.array(losses)
        
        return {
            "loss_mean": float(np.mean(losses_array)),
            "loss_std": float(np.std(losses_array)),
            "loss_min": float(np.min(losses_array)),
            "loss_max": float(np.max(losses_array)),
            "loss_median": float(np.median(losses_array)),
        }
