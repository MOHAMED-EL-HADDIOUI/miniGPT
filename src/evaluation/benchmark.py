"""
Comprehensive benchmarking suite for MiniGPT models.
Measures performance, efficiency, and capability across various metrics.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Optional, Tuple
import time
import numpy as np
import json
from pathlib import Path
import logging
from datetime import datetime
import psutil
import os
import gc

from .metrics import TextGenerationMetrics, ModelBenchmark, format_evaluation_results


class ComprehensiveBenchmark:
    """
    Comprehensive benchmarking suite for MiniGPT models.
    Evaluates performance across multiple dimensions.
    """
    
    def __init__(self, model, tokenizer=None, device: str = "cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.logger = logging.getLogger(__name__)
        
        # Initialize metrics and benchmark tools
        self.text_metrics = TextGenerationMetrics(tokenizer=tokenizer, device=device)
        self.model_benchmark = ModelBenchmark(device=device)
        
        # Benchmark categories
        self.categories = {
            'accuracy': [],
            'efficiency': [],
            'quality': [],
            'robustness': [],
            'scalability': []
        }
    
    def run_complete_benchmark(
        self,
        test_data: Optional[Dict] = None,
        reference_texts: Optional[List[str]] = None,
        candidate_texts: Optional[List[str]] = None,
        run_all_tests: bool = True,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Run comprehensive benchmarking suite.
        
        Args:
            test_data: Dictionary containing test data
            reference_texts: Reference texts for evaluation
            candidate_texts: Generated texts for evaluation
            run_all_tests: Whether to run all benchmark tests
            output_path: Path to save results
            
        Returns:
            Dictionary with complete benchmarking results
        """
        self.logger.info("Starting comprehensive benchmarking...")
        
        results = {
            'benchmark_metadata': {
                'timestamp': datetime.now().isoformat(),
                'device': self.device,
                'model_parameters': self.model.get_num_parameters() if hasattr(self.model, 'get_num_parameters') else 'unknown',
                'model_type': str(type(self.model).__name__)
            },
            'accuracy': {},
            'efficiency': {},
            'quality': {},
            'robustness': {},
            'scalability': {}
        }
        
        # Accuracy benchmarks
        results['accuracy'] = self._run_accuracy_benchmarks(test_data)
        
        # Efficiency benchmarks
        results['efficiency'] = self._run_efficiency_benchmarks()
        
        # Quality benchmarks (if texts provided)
        if reference_texts and candidate_texts:
            results['quality'] = self._run_quality_benchmarks(reference_texts, candidate_texts)
        
        # Robustness benchmarks
        results['robustness'] = self._run_robustness_benchmarks()
        
        # Scalability benchmarks
        if run_all_tests:
            results['scalability'] = self._run_scalability_benchmarks()
        
        # Calculate overall scores
        results['overall_scores'] = self._calculate_overall_scores(results)
        
        # Save results if path provided
        if output_path:
            self._save_results(results, output_path)
        
        self.logger.info("Benchmarking completed successfully!")
        return results
    
    def _run_accuracy_benchmarks(self, test_data: Optional[Dict]) -> Dict[str, Any]:
        """Run accuracy-focused benchmarks."""
        self.logger.info("Running accuracy benchmarks...")
        results = {}
        
        if test_data and 'dataloader' in test_data:
            try:
                # Calculate perplexity
                perplexity = self.text_metrics.calculate_perplexity(
                    self.model, 
                    test_data['dataloader'], 
                    max_batches=10  # Limit for speed
                )
                results['perplexity'] = perplexity
                results['perplexity_ranking'] = self._rank_perplexity(perplexity)
            except Exception as e:
                results['perplexity_error'] = str(e)
        
        # Model parameter efficiency
        if hasattr(self.model, 'get_num_parameters'):
            params = self.model.get_num_parameters()
            results['parameter_count'] = params
            results['parameters_millions'] = params / 1_000_000
        
        return results
    
    def _run_efficiency_benchmarks(self) -> Dict[str, Any]:
        """Run efficiency-focused benchmarks."""
        self.logger.info("Running efficiency benchmarks...")
        results = {}
        
        try:
            # Memory usage
            memory_results = self.model_benchmark.benchmark_memory_usage(
                self.model, input_length=256, batch_size=4
            )
            results['memory_usage'] = memory_results
        except Exception as e:
            results['memory_benchmark_error'] = str(e)
        
        try:
            # Inference speed
            speed_results = self.model_benchmark.benchmark_inference_speed(
                self.model,
                input_lengths=[64, 128, 256],
                batch_sizes=[1, 2, 4],
                num_iterations=5
            )
            results['inference_speed'] = speed_results
        except Exception as e:
            results['speed_benchmark_error'] = str(e)
        
        try:
            # Generation speed
            gen_results = self.model_benchmark.benchmark_generation_speed(
                self.model,
                prompt_length=64,
                max_new_tokens=100,
                batch_size=2,
                num_iterations=3
            )
            results['generation_speed'] = gen_results
        except Exception as e:
            results['generation_benchmark_error'] = str(e)
        
        return results
    
    def _run_quality_benchmarks(
        self, 
        reference_texts: List[str], 
        candidate_texts: List[str]
    ) -> Dict[str, Any]:
        """Run quality-focused benchmarks."""
        self.logger.info("Running quality benchmarks...")
        results = {}
        
        try:
            # Comprehensive quality evaluation
            quality_results = self.text_metrics.evaluate_generation_quality(
                reference_texts, candidate_texts, calculate_all=False
            )
            results.update(quality_results)
        except Exception as e:
            results['quality_evaluation_error'] = str(e)
        
        return results
    
    def _run_robustness_benchmarks(self) -> Dict[str, Any]:
        """Run robustness-focused benchmarks."""
        self.logger.info("Running robustness benchmarks...")
        results = {}
        
        # Test with various input conditions
        try:
            # Test with different temperatures
            temperature_results = {}
            for temp in [0.5, 0.8, 1.0, 1.2]:
                temp_result = self._test_temperature_robustness(temp)
                temperature_results[f'temp_{temp}'] = temp_result
            results['temperature_robustness'] = temperature_results
        except Exception as e:
            results['temperature_robustness_error'] = str(e)
        
        try:
            # Test with different sequence lengths
            length_results = {}
            for length in [32, 64, 128]:
                length_result = self._test_length_robustness(length)
                length_results[f'length_{length}'] = length_result
            results['length_robustness'] = length_results
        except Exception as e:
            results['length_robustness_error'] = str(e)
        
        return results
    
    def _run_scalability_benchmarks(self) -> Dict[str, Any]:
        """Run scalability-focused benchmarks."""
        self.logger.info("Running scalability benchmarks...")
        results = {}
        
        try:
            # Test with increasing batch sizes
            batch_scaling_results = {}
            for batch_size in [1, 2, 4, 8, 16]:
                scaling_result = self._test_batch_scaling(batch_size)
                batch_scaling_results[f'batch_{batch_size}'] = scaling_result
            results['batch_scaling'] = batch_scaling_results
        except Exception as e:
            results['batch_scaling_error'] = str(e)
        
        try:
            # Test with different model sizes (if multiple available)
            size_results = self._test_model_size_comparison()
            results['size_comparison'] = size_results
        except Exception as e:
            results['size_comparison_error'] = str(e)
        
        return results
    
    def _test_temperature_robustness(self, temperature: float) -> Dict[str, Any]:
        """Test model robustness with different temperatures."""
        # Create dummy input
        dummy_input = torch.randint(0, 1000, (1, 32)).to(self.device)
        
        start_time = time.time()
        with torch.no_grad():
            generated = self.model.generate(
                dummy_input,
                max_new_tokens=20,
                temperature=temperature,
                do_sample=True
            )
        end_time = time.time()
        
        return {
            'generation_time': end_time - start_time,
            'output_length': generated.shape[1],
            'temperature_used': temperature
        }
    
    def _test_length_robustness(self, input_length: int) -> Dict[str, Any]:
        """Test model robustness with different input lengths."""
        dummy_input = torch.randint(0, 1000, (1, input_length)).to(self.device)
        
        start_time = time.time()
        with torch.no_grad():
            output = self.model(dummy_input)
        end_time = time.time()
        
        return {
            'inference_time': end_time - start_time,
            'input_length': input_length,
            'output_shape': output['logits'].shape if isinstance(output, dict) else output.shape
        }
    
    def _test_batch_scaling(self, batch_size: int) -> Dict[str, Any]:
        """Test model performance with different batch sizes."""
        dummy_input = torch.randint(0, 1000, (batch_size, 64)).to(self.device)
        
        start_time = time.time()
        with torch.no_grad():
            output = self.model(dummy_input)
        end_time = time.time()
        
        return {
            'inference_time': end_time - start_time,
            'batch_size': batch_size,
            'throughput': batch_size / (end_time - start_time),
            'output_shape': output['logits'].shape if isinstance(output, dict) else output.shape
        }
    
    def _test_model_size_comparison(self) -> Dict[str, Any]:
        """Compare performance across different model configurations."""
        # This would typically compare different model sizes
        # For now, return placeholder with current model info
        return {
            'current_model_params': self.model.get_num_parameters() if hasattr(self.model, 'get_num_parameters') else 'unknown',
            'current_model_type': str(type(self.model).__name__)
        }
    
    def _rank_perplexity(self, perplexity: float) -> str:
        """Rank perplexity score."""
        if perplexity < 10:
            return "Excellent"
        elif perplexity < 30:
            return "Good"
        elif perplexity < 60:
            return "Average"
        elif perplexity < 100:
            return "Below Average"
        else:
            return "Poor"
    
    def _calculate_overall_scores(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Calculate overall benchmark scores."""
        scores = {}
        
        # Accuracy score (inverse of perplexity, normalized)
        if 'accuracy' in results and 'perplexity' in results['accuracy']:
            perplexity = results['accuracy']['perplexity']
            # Lower perplexity is better, so invert and normalize
            accuracy_score = max(0, min(100, 1000 / perplexity))  # Cap at 100
            scores['accuracy'] = accuracy_score
        
        # Efficiency score (based on throughput and memory)
        if 'efficiency' in results:
            eff_data = results['efficiency']
            if 'inference_speed' in eff_data:
                # Take average throughput across batch sizes
                avg_throughput = 0
                throughput_count = 0
                for batch_key, batch_data in eff_data['inference_speed'].items():
                    for length_key, perf_data in batch_data.items():
                        avg_throughput += perf_data.get('throughput', 0)
                        throughput_count += 1
                
                if throughput_count > 0:
                    avg_throughput /= throughput_count
                    # Normalize throughput score (cap at 100)
                    efficiency_score = min(100, avg_throughput * 10)  # Adjust multiplier as needed
                    scores['efficiency'] = efficiency_score
        
        # Quality score (average of available quality metrics)
        if 'quality' in results:
            quality_metrics = results['quality']
            quality_score = 0
            metric_count = 0
            
            # Look for BLEU scores
            for key, value in quality_metrics.items():
                if key.startswith('bleu-') and isinstance(value, (int, float)):
                    quality_score += value * 100  # Convert to percentage
                    metric_count += 1
            
            # Look for other quality metrics
            if 'diversity' in quality_metrics:
                diversity = quality_metrics['diversity']
                if 'type_token_ratio' in diversity:
                    quality_score += diversity['type_token_ratio'] * 50  # Weight appropriately
                    metric_count += 1
            
            if metric_count > 0:
                quality_score /= metric_count
                scores['quality'] = min(100, quality_score)
        
        # Overall score (average of available scores)
        if scores:
            overall_score = sum(scores.values()) / len(scores)
            scores['overall'] = overall_score
        
        return scores
    
    def _save_results(self, results: Dict[str, Any], output_path: str):
        """Save benchmarking results to file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convert tensors to lists for JSON serialization
        serializable_results = self._make_serializable(results)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Benchmarking results saved to {output_path}")
    
    def _make_serializable(self, obj):
        """Convert non-serializable objects to serializable format."""
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {key: self._make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        else:
            return obj


class BenchmarkReporter:
    """
    Generate human-readable benchmark reports.
    """
    
    @staticmethod
    def generate_report(benchmark_results: Dict[str, Any]) -> str:
        """
        Generate a comprehensive benchmark report.
        
        Args:
            benchmark_results: Results from ComprehensiveBenchmark
            
        Returns:
            Formatted report string
        """
        report_lines = []
        report_lines.append("# MiniGPT Benchmark Report")
        report_lines.append("")
        
        # Metadata
        meta = benchmark_results.get('benchmark_metadata', {})
        report_lines.append("## Benchmark Metadata")
        report_lines.append(f"- Timestamp: {meta.get('timestamp', 'N/A')}")
        report_lines.append(f"- Device: {meta.get('device', 'N/A')}")
        report_lines.append(f"- Model Parameters: {meta.get('model_parameters', 'N/A')}")
        report_lines.append(f"- Model Type: {meta.get('model_type', 'N/A')}")
        report_lines.append("")
        
        # Overall Scores
        scores = benchmark_results.get('overall_scores', {})
        if scores:
            report_lines.append("## Overall Scores")
            for category, score in scores.items():
                report_lines.append(f"- {category.title()}: {score:.2f}/100")
            report_lines.append("")
        
        # Detailed Results
        for category, results in benchmark_results.items():
            if category not in ['benchmark_metadata', 'overall_scores']:
                report_lines.append(f"## {category.title()} Benchmarks")
                
                if isinstance(results, dict):
                    BenchmarkReporter._format_category_results(results, report_lines)
                else:
                    report_lines.append(f"  - {results}")
                
                report_lines.append("")
        
        return "\n".join(report_lines)
    
    @staticmethod
    def _format_category_results(results: Dict[str, Any], report_lines: List[str], indent: int = 0):
        """Recursively format category results."""
        for key, value in results.items():
            indent_str = "  " * (indent + 1)
            
            if isinstance(value, dict):
                report_lines.append(f"{indent_str}- {key}:")
                BenchmarkReporter._format_category_results(value, report_lines, indent + 1)
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                # Handle list of dicts (like benchmark results)
                report_lines.append(f"{indent_str}- {key}:")
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        report_lines.append(f"    {indent_str}- Item {i+1}:")
                        BenchmarkReporter._format_category_results(item, report_lines, indent + 2)
                    else:
                        report_lines.append(f"    {indent_str}- {item}")
            elif isinstance(value, float):
                report_lines.append(f"{indent_str}- {key}: {value:.4f}")
            else:
                report_lines.append(f"{indent_str}- {key}: {value}")


def run_model_benchmark(
    model,
    tokenizer=None,
    test_data=None,
    reference_texts=None,
    candidate_texts=None,
    output_path: Optional[str] = None,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Convenience function to run complete model benchmarking.
    
    Args:
        model: Model to benchmark
        tokenizer: Optional tokenizer
        test_data: Optional test data
        reference_texts: Optional reference texts
        candidate_texts: Optional candidate texts
        output_path: Optional path to save results
        device: Device to use
        
    Returns:
        Benchmark results dictionary
    """
    benchmark = ComprehensiveBenchmark(model, tokenizer, device)
    
    results = benchmark.run_complete_benchmark(
        test_data=test_data,
        reference_texts=reference_texts,
        candidate_texts=candidate_texts,
        output_path=output_path
    )
    
    return results


def print_benchmark_report(benchmark_results: Dict[str, Any]):
    """
    Print a formatted benchmark report to console.
    
    Args:
        benchmark_results: Results from ComprehensiveBenchmark
    """
    reporter = BenchmarkReporter()
    report = reporter.generate_report(benchmark_results)
    print(report)
    
    # Also print overall scores summary
    scores = benchmark_results.get('overall_scores', {})
    if scores:
        print("\n" + "="*50)
        print("SUMMARY SCORES")
        print("="*50)
        for category, score in scores.items():
            print(f"{category.upper()}: {score:.2f}/100")
        print("="*50)