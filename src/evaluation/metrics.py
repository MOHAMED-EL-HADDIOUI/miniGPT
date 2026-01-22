"""
Comprehensive evaluation metrics for language model assessment.
Implements various metrics for text generation quality, coherence, and performance.
"""

import torch
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from collections import Counter
import re
from scipy.stats import entropy
import warnings

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    warnings.warn("rouge-score not installed. ROUGE metrics will not be available.")

try:
    from bert_score import score as bert_score
    BERT_SCORE_AVAILABLE = True
except ImportError:
    BERT_SCORE_AVAILABLE = False
    warnings.warn("bert-score not installed. BERTScore metrics will not be available.")


class TextGenerationMetrics:
    """
    Comprehensive metrics for evaluating text generation quality.
    """
    
    def __init__(self, tokenizer=None, device: str = "cpu"):
        self.tokenizer = tokenizer
        self.device = device
        
        # Initialize ROUGE scorer if available
        if ROUGE_AVAILABLE:
            self.rouge_scorer = rouge_scorer.RougeScorer(
                ['rouge1', 'rouge2', 'rougeL'], use_stemmer=True
            )
        else:
            self.rouge_scorer = None
    
    def calculate_perplexity(
        self, 
        model, 
        dataloader, 
        max_batches: Optional[int] = None
    ) -> float:
        """
        Calculate perplexity on validation data.
        
        Args:
            model: Trained model
            dataloader: Validation data loader
            max_batches: Maximum batches to evaluate (for speed)
            
        Returns:
            Perplexity score
        """
        model.eval()
        total_loss = 0.0
        total_tokens = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if max_batches and batch_idx >= max_batches:
                    break
                    
                # Prepare batch
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)
                
                # Forward pass
                outputs = model(input_ids=input_ids, labels=labels, return_dict=True)
                loss = outputs['loss']
                
                # Accumulate
                total_loss += loss.item() * input_ids.size(0)
                total_tokens += input_ids.size(0)
        
        avg_loss = total_loss / total_tokens
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def calculate_bleu_score(
        self, 
        references: List[List[str]], 
        candidates: List[str], 
        max_n: int = 4
    ) -> Dict[str, float]:
        """
        Calculate BLEU scores for text generation.
        
        Args:
            references: List of reference texts (each can have multiple references)
            candidates: List of generated texts
            max_n: Maximum n-gram order
            
        Returns:
            Dictionary with BLEU scores for different n-grams
        """
        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        
        smoothing = SmoothingFunction().method1
        bleu_scores = {f'bleu-{n}': [] for n in range(1, max_n + 1)}
        
        for candidate, refs in zip(candidates, references):
            # Calculate BLEU for each n-gram
            for n in range(1, max_n + 1):
                weights = tuple([1.0/n] * n)
                try:
                    score = sentence_bleu(
                        refs, candidate, 
                        weights=weights, 
                        smoothing_function=smoothing
                    )
                    bleu_scores[f'bleu-{n}'].append(score)
                except Exception:
                    bleu_scores[f'bleu-{n}'].append(0.0)
        
        # Return average scores
        return {k: np.mean(v) for k, v in bleu_scores.items()}
    
    def calculate_rouge_scores(
        self, 
        references: List[str], 
        candidates: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """
        Calculate ROUGE scores if rouge-score is available.
        
        Args:
            references: Reference texts
            candidates: Generated texts
            
        Returns:
            Dictionary of ROUGE scores
        """
        if not self.rouge_scorer:
            return {"error": "ROUGE scorer not available"}
        
        rouge_scores = {
            'rouge1': {'precision': [], 'recall': [], 'fmeasure': []},
            'rouge2': {'precision': [], 'recall': [], 'fmeasure': []},
            'rougeL': {'precision': [], 'recall': [], 'fmeasure': []}
        }
        
        for ref, cand in zip(references, candidates):
            scores = self.rouge_scorer.score(ref, cand)
            
            for rouge_type in ['rouge1', 'rouge2', 'rougeL']:
                rouge_scores[rouge_type]['precision'].append(scores[rouge_type].precision)
                rouge_scores[rouge_type]['recall'].append(scores[rouge_type].recall)
                rouge_scores[rouge_type]['fmeasure'].append(scores[rouge_type].fmeasure)
        
        # Calculate averages
        avg_scores = {}
        for rouge_type, metrics in rouge_scores.items():
            avg_scores[rouge_type] = {
                'precision': np.mean(metrics['precision']),
                'recall': np.mean(metrics['recall']),
                'fmeasure': np.mean(metrics['fmeasure'])
            }
        
        return avg_scores
    
    def calculate_bertscore(
        self, 
        references: List[str], 
        candidates: List[str],
        model_type: str = "bert-base-uncased"
    ) -> Dict[str, float]:
        """
        Calculate BERTScore if bert-score is available.
        
        Args:
            references: Reference texts
            candidates: Generated texts
            model_type: BERT model to use
            
        Returns:
            Dictionary with precision, recall, and f1 scores
        """
        if not BERT_SCORE_AVAILABLE:
            return {"error": "BERTScore not available"}
        
        try:
            P, R, F1 = bert_score(
                candidates, references, 
                model_type=model_type, 
                device=self.device
            )
            
            return {
                'precision': P.mean().item(),
                'recall': R.mean().item(),
                'f1': F1.mean().item()
            }
        except Exception as e:
            return {"error": f"BERTScore calculation failed: {str(e)}"}
    
    def calculate_diversity_metrics(
        self, 
        texts: List[str]
    ) -> Dict[str, float]:
        """
        Calculate text diversity metrics.
        
        Args:
            texts: List of generated texts
            
        Returns:
            Dictionary with diversity metrics
        """
        # Token-level metrics
        all_tokens = []
        unique_tokens = set()
        total_tokens = 0
        
        for text in texts:
            if self.tokenizer:
                tokens = self.tokenizer.encode(text)
                token_list = tokens.ids if hasattr(tokens, 'ids') else tokens
            else:
                # Simple word tokenization
                token_list = text.split()
            
            all_tokens.extend(token_list)
            unique_tokens.update(token_list)
            total_tokens += len(token_list)
        
        # Calculate metrics
        metrics = {
            'total_tokens': total_tokens,
            'unique_tokens': len(unique_tokens),
            'type_token_ratio': len(unique_tokens) / total_tokens if total_tokens > 0 else 0,
            'vocabulary_size': len(unique_tokens)
        }
        
        # Distinct-n metrics (distinct n-grams)
        for n in [1, 2, 3]:
            distinct_ngrams = set()
            total_ngrams = 0
            
            for text in texts:
                if self.tokenizer:
                    tokens = self.tokenizer.encode(text)
                    token_list = tokens.ids if hasattr(tokens, 'ids') else tokens
                else:
                    token_list = text.split()
                
                # Generate n-grams
                for i in range(len(token_list) - n + 1):
                    ngram = tuple(token_list[i:i+n])
                    distinct_ngrams.add(ngram)
                    total_ngrams += 1
            
            metrics[f'distinct_{n}'] = len(distinct_ngrams) / total_ngrams if total_ngrams > 0 else 0
        
        return metrics
    
    def calculate_coherence_metrics(
        self, 
        texts: List[str]
    ) -> Dict[str, float]:
        """
        Calculate text coherence and quality metrics.
        
        Args:
            texts: List of generated texts
            
        Returns:
            Dictionary with coherence metrics
        """
        metrics = {}
        
        # Average text length
        lengths = [len(text.split()) for text in texts]
        metrics['avg_length'] = np.mean(lengths)
        metrics['length_std'] = np.std(lengths)
        
        # Repetition metrics
        repetition_scores = []
        for text in texts:
            words = text.split()
            if len(words) == 0:
                repetition_scores.append(0)
                continue
            
            # Calculate repetition ratio
            word_counts = Counter(words)
            repetitions = sum(count - 1 for count in word_counts.values())
            repetition_ratio = repetitions / len(words)
            repetition_scores.append(repetition_ratio)
        
        metrics['avg_repetition'] = np.mean(repetition_scores)
        
        # Sentence-level metrics (if sentences can be detected)
        sentence_counts = []
        for text in texts:
            # Simple sentence splitting
            sentences = re.split(r'[.!?]+', text)
            sentences = [s.strip() for s in sentences if s.strip()]
            sentence_counts.append(len(sentences))
        
        metrics['avg_sentences'] = np.mean(sentence_counts)
        
        return metrics
    
    def calculate_entropy_metrics(
        self, 
        texts: List[str], 
        tokenizer=None
    ) -> Dict[str, float]:
        """
        Calculate entropy-based metrics for text randomness.
        
        Args:
            texts: List of generated texts
            tokenizer: Optional tokenizer for better tokenization
            
        Returns:
            Dictionary with entropy metrics
        """
        # Collect all tokens
        all_tokens = []
        for text in texts:
            if tokenizer:
                tokens = tokenizer.encode(text)
                token_list = tokens.ids if hasattr(tokens, 'ids') else tokens
            else:
                token_list = text.split()
            
            all_tokens.extend(token_list)
        
        if not all_tokens:
            return {'entropy': 0.0, 'perplexity_approx': float('inf')}
        
        # Calculate token frequency distribution
        token_counts = Counter(all_tokens)
        total_tokens = len(all_tokens)
        
        # Probability distribution
        probabilities = np.array([count/total_tokens for count in token_counts.values()])
        
        # Calculate entropy
        text_entropy = entropy(probabilities, base=2)
        
        # Approximate perplexity from entropy
        approx_perplexity = 2 ** text_entropy
        
        return {
            'entropy': text_entropy,
            'perplexity_approx': approx_perplexity,
            'unique_tokens_ratio': len(token_counts) / total_tokens
        }
    
    def evaluate_generation_quality(
        self, 
        references: List[str], 
        candidates: List[str],
        calculate_all: bool = True
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation of text generation quality.
        
        Args:
            references: Reference texts
            candidates: Generated texts
            calculate_all: Whether to calculate all metrics (may be slow)
            
        Returns:
            Dictionary with all evaluation metrics
        """
        results = {}
        
        # Basic count metrics
        results['sample_count'] = len(candidates)
        results['avg_candidate_length'] = np.mean([len(cand) for cand in candidates])
        results['avg_reference_length'] = np.mean([len(ref) for ref in references])
        
        # BLEU scores
        try:
            bleu_scores = self.calculate_bleu_score(
                [[ref] for ref in references], candidates
            )
            results.update(bleu_scores)
        except Exception as e:
            results['bleu_error'] = str(e)
        
        # ROUGE scores (if available)
        if self.rouge_scorer:
            try:
                rouge_scores = self.calculate_rouge_scores(references, candidates)
                results['rouge'] = rouge_scores
            except Exception as e:
                results['rouge_error'] = str(e)
        
        # BERTScore (if available)
        if BERT_SCORE_AVAILABLE and calculate_all:
            try:
                bert_scores = self.calculate_bertscore(references, candidates)
                results['bertscore'] = bert_scores
            except Exception as e:
                results['bertscore_error'] = str(e)
        
        # Diversity metrics
        diversity_metrics = self.calculate_diversity_metrics(candidates)
        results['diversity'] = diversity_metrics
        
        # Coherence metrics
        coherence_metrics = self.calculate_coherence_metrics(candidates)
        results['coherence'] = coherence_metrics
        
        # Entropy metrics
        entropy_metrics = self.calculate_entropy_metrics(candidates, self.tokenizer)
        results['entropy_metrics'] = entropy_metrics
        
        return results


class ModelBenchmark:
    """
    Benchmarking tools for measuring model performance and efficiency.
    """
    
    def __init__(self, device: str = "cpu"):
        self.device = device
    
    def benchmark_inference_speed(
        self, 
        model, 
        input_lengths: List[int] = [32, 64, 128, 256, 512],
        batch_sizes: List[int] = [1, 2, 4, 8],
        num_iterations: int = 10
    ) -> Dict[str, Any]:
        """
        Benchmark model inference speed across different input sizes and batch sizes.
        
        Args:
            model: Model to benchmark
            input_lengths: List of input sequence lengths to test
            batch_sizes: List of batch sizes to test
            num_iterations: Number of iterations for timing
            
        Returns:
            Dictionary with benchmarking results
        """
        import time
        
        model.eval()
        results = {}
        
        for batch_size in batch_sizes:
            batch_results = {}
            
            for seq_len in input_lengths:
                # Create dummy input
                input_ids = torch.randint(
                    0, 1000, (batch_size, seq_len)
                ).to(self.device)
                
                # Warmup
                with torch.no_grad():
                    _ = model(input_ids)
                
                # Timing
                times = []
                with torch.no_grad():
                    for _ in range(num_iterations):
                        start_time = time.time()
                        _ = model(input_ids)
                        if self.device.startswith("cuda"):
                            torch.cuda.synchronize()
                        end_time = time.time()
                        times.append(end_time - start_time)
                
                # Calculate statistics
                batch_results[seq_len] = {
                    'avg_time': np.mean(times),
                    'std_time': np.std(times),
                    'min_time': np.min(times),
                    'max_time': np.max(times),
                    'throughput': batch_size / np.mean(times),  # sequences/second
                    'tokens_per_second': (batch_size * seq_len) / np.mean(times)
                }
            
            results[f'batch_{batch_size}'] = batch_results
        
        return results
    
    def benchmark_memory_usage(
        self, 
        model, 
        input_length: int = 256,
        batch_size: int = 4
    ) -> Dict[str, float]:
        """
        Benchmark model memory usage.
        
        Args:
            model: Model to benchmark
            input_length: Input sequence length
            batch_size: Batch size
            
        Returns:
            Dictionary with memory usage statistics
        """
        import psutil
        import os
        
        model.eval()
        
        # Get baseline memory
        baseline_memory = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
        
        # Create input
        input_ids = torch.randint(
            0, 1000, (batch_size, input_length)
        ).to(self.device)
        
        # Measure memory before forward pass
        if self.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            mem_before = torch.cuda.memory_allocated() / 1024 / 1024  # MB
        else:
            mem_before = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
        
        # Forward pass
        with torch.no_grad():
            outputs = model(input_ids)
        
        # Measure memory after forward pass
        if self.device.startswith("cuda"):
            mem_after = torch.cuda.memory_allocated() / 1024 / 1024  # MB
            peak_memory = torch.cuda.max_memory_allocated() / 1024 / 1024  # MB
        else:
            mem_after = psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024  # MB
            peak_memory = mem_after  # Approximation for CPU
        
        return {
            'baseline_memory_mb': baseline_memory,
            'memory_before_forward_mb': mem_before,
            'memory_after_forward_mb': mem_after,
            'peak_memory_mb': peak_memory,
            'memory_increase_mb': mem_after - mem_before,
            'peak_memory_increase_mb': peak_memory - mem_before
        }
    
    def benchmark_generation_speed(
        self, 
        model, 
        prompt_length: int = 64,
        max_new_tokens: int = 100,
        batch_size: int = 4,
        num_iterations: int = 5
    ) -> Dict[str, Any]:
        """
        Benchmark text generation speed.
        
        Args:
            model: Model to benchmark
            prompt_length: Length of input prompt
            max_new_tokens: Number of tokens to generate
            batch_size: Batch size
            num_iterations: Number of iterations for timing
            
        Returns:
            Dictionary with generation benchmarking results
        """
        import time
        
        model.eval()
        
        # Create dummy prompts
        input_ids = torch.randint(
            0, 1000, (batch_size, prompt_length)
        ).to(self.device)
        
        times = []
        tokens_generated = []
        
        with torch.no_grad():
            for _ in range(num_iterations):
                start_time = time.time()
                
                generated = model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,  # Greedy for consistent timing
                    temperature=1.0
                )
                
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                
                end_time = time.time()
                
                times.append(end_time - start_time)
                tokens_generated.append(generated.shape[1] - prompt_length)
        
        total_prompt_tokens = prompt_length * batch_size * num_iterations
        total_generated_tokens = sum(tokens_generated)
        total_tokens = total_prompt_tokens + total_generated_tokens
        
        return {
            'avg_generation_time': np.mean(times),
            'std_generation_time': np.std(times),
            'total_prompt_tokens': total_prompt_tokens,
            'total_generated_tokens': total_generated_tokens,
            'total_tokens_processed': total_tokens,
            'tokens_per_second': total_tokens / np.sum(times),
            'sequences_per_second': (batch_size * num_iterations) / np.sum(times)
        }


# Utility functions
def format_evaluation_results(results: Dict[str, Any]) -> str:
    """
    Format evaluation results for pretty printing.
    
    Args:
        results: Evaluation results dictionary
        
    Returns:
        Formatted string representation
    """
    lines = []
    lines.append("=" * 60)
    lines.append("MODEL EVALUATION RESULTS")
    lines.append("=" * 60)
    
    for category, metrics in results.items():
        if isinstance(metrics, dict):
            lines.append(f"\n{category.upper()}:")
            lines.append("-" * 40)
            for metric_name, value in metrics.items():
                if isinstance(value, float):
                    lines.append(f"  {metric_name}: {value:.4f}")
                elif isinstance(value, dict):
                    lines.append(f"  {metric_name}:")
                    for sub_name, sub_value in value.items():
                        if isinstance(sub_value, float):
                            lines.append(f"    {sub_name}: {sub_value:.4f}")
                        else:
                            lines.append(f"    {sub_name}: {sub_value}")
                else:
                    lines.append(f"  {metric_name}: {value}")
        else:
            lines.append(f"{category}: {metrics}")
    
    lines.append("=" * 60)
    return "\n".join(lines)