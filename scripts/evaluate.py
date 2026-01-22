#!/usr/bin/env python3
"""
Comprehensive model evaluation script for MiniGPT.
Runs detailed evaluation and benchmarking of trained models.
"""

import os
import sys
import argparse
import torch
from pathlib import Path
import json
import logging

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from config.config_manager import get_config
from model.factory import ModelFactory
from data.dataset import DatasetFactory, TokenizerBuilder
from evaluation.metrics import TextGenerationMetrics, format_evaluation_results
from evaluation.benchmark import ComprehensiveBenchmark, print_benchmark_report
from utils.logging_utils import setup_logging


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate MiniGPT model")
    
    # Model loading
    parser.add_argument("--model-path", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--tokenizer-path", type=str,
                       help="Path to tokenizer (if different from model path)")
    
    # Data for evaluation
    parser.add_argument("--data-folder", type=str,
                       help="Path to evaluation data folder")
    parser.add_argument("--test-data-file", type=str,
                       help="Specific test data file")
    
    # Evaluation settings
    parser.add_argument("--batch-size", type=int, default=8,
                       help="Batch size for evaluation")
    parser.add_argument("--max-eval-batches", type=int, default=50,
                       help="Maximum batches to evaluate")
    parser.add_argument("--generate-samples", type=int, default=100,
                       help="Number of samples to generate for quality evaluation")
    
    # Benchmark settings
    parser.add_argument("--run-benchmarks", action="store_true",
                       help="Run comprehensive benchmarks")
    parser.add_argument("--benchmark-all", action="store_true",
                       help="Run all benchmark tests (may be slow)")
    
    # Output settings
    parser.add_argument("--output-dir", type=str, default="artifacts/evaluation",
                       help="Directory to save evaluation results")
    parser.add_argument("--save-results", action="store_true",
                       help="Save detailed results to files")
    
    # Device settings
    parser.add_argument("--device", type=str,
                       help="Device to use (cuda/cpu)")
    
    return parser.parse_args()


def load_model_and_tokenizer(args, config):
    """Load model and tokenizer from checkpoint."""
    logger = logging.getLogger(__name__)
    
    # Load tokenizer
    if args.tokenizer_path:
        tokenizer_path = args.tokenizer_path
    else:
        # Assume tokenizer is in the same directory as model
        model_dir = Path(args.model_path).parent
        tokenizer_path = model_dir / "tokenizer.json"
    
    if tokenizer_path.exists():
        logger.info(f"Loading tokenizer from {tokenizer_path}")
        tokenizer = TokenizerBuilder.load_tokenizer(str(tokenizer_path))
    else:
        logger.warning(f"Tokenizer not found at {tokenizer_path}")
        tokenizer = None
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    
    # For now, we'll create a model with the config and load weights
    # In practice, you'd want to save/load the complete model
    model = ModelFactory.create_model(
        "minigpt",
        vocab_size=tokenizer.get_vocab_size() if tokenizer else 5000,
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        max_seq_len=config.model.max_seq_len,
        dropout=config.model.dropout,
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location="cpu")
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    logger.info("Model loaded successfully")
    
    return model, tokenizer


def prepare_evaluation_data(args, config, tokenizer):
    """Prepare evaluation data."""
    logger = logging.getLogger(__name__)
    
    if not args.data_folder:
        logger.info("No data folder specified, skipping data-based evaluation")
        return None
    
    data_folder = Path(args.data_folder)
    if not data_folder.exists():
        logger.warning(f"Data folder not found: {data_folder}")
        return None
    
    # Find text files
    text_files = list(data_folder.glob("*.txt"))
    if not text_files:
        logger.warning(f"No .txt files found in {data_folder}")
        return None
    
    logger.info(f"Found {len(text_files)} text files for evaluation")
    
    # Create dataset
    dataset = DatasetFactory.create_from_files(
        file_paths=[str(f) for f in text_files],
        tokenizer=tokenizer,
        max_seq_len=config.data.max_seq_length,
        stride=config.data.stride,
    )
    
    # Create dataloader
    from torch.utils.data import DataLoader
    from src.data.dataset import create_dataloader
    
    dataloader = create_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    
    return {"dataset": dataset, "dataloader": dataloader}


def run_perplexity_evaluation(model, eval_data, args, config):
    """Run perplexity evaluation."""
    logger = logging.getLogger(__name__)
    
    if not eval_data:
        logger.info("Skipping perplexity evaluation (no evaluation data)")
        return None
    
    logger.info("Running perplexity evaluation...")
    
    metrics = TextGenerationMetrics(
        tokenizer=None,  # Will be passed if needed
        device=config.training.device
    )
    
    try:
        perplexity = metrics.calculate_perplexity(
            model, 
            eval_data["dataloader"], 
            max_batches=args.max_eval_batches
        )
        
        logger.info(f"Perplexity: {perplexity:.2f}")
        return perplexity
    except Exception as e:
        logger.error(f"Perplexity evaluation failed: {e}")
        return None


def run_generation_evaluation(model, tokenizer, args, config):
    """Run text generation evaluation."""
    logger = logging.getLogger(__name__)
    
    if not tokenizer:
        logger.info("Skipping generation evaluation (no tokenizer)")
        return None
    
    logger.info("Running generation evaluation...")
    
    model.eval()
    device = torch.device(config.training.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Generate sample texts
    prompts = [
        "The future of artificial intelligence",
        "Machine learning is important because",
        "Natural language processing enables",
        "Deep learning has revolutionized",
        "Transformers are powerful because"
    ]
    
    generated_texts = []
    reference_texts = []  # Would come from actual references
    
    with torch.no_grad():
        for prompt in prompts[:args.generate_samples]:
            # Encode prompt
            encoded = tokenizer.encode(prompt)
            input_ids = torch.tensor([encoded.ids], dtype=torch.long).to(device)
            
            # Generate
            try:
                generated = model.generate(
                    input_ids,
                    max_new_tokens=50,
                    temperature=0.8,
                    do_sample=True
                )
                
                # Decode
                generated_tokens = generated[0].tolist()
                decoded = tokenizer.decode(generated_tokens)
                generated_texts.append(decoded)
                
                # For reference (would be actual ground truth)
                reference_texts.append(prompt + " [GROUND_TRUTH]")
                
            except Exception as e:
                logger.warning(f"Generation failed for prompt '{prompt}': {e}")
                continue
    
    if not generated_texts:
        logger.warning("No texts generated successfully")
        return None
    
    logger.info(f"Generated {len(generated_texts)} samples")
    
    # Evaluate quality
    metrics = TextGenerationMetrics(tokenizer=tokenizer, device=device)
    
    try:
        quality_results = metrics.evaluate_generation_quality(
            reference_texts[:len(generated_texts)], 
            generated_texts,
            calculate_all=False  # Faster evaluation
        )
        
        return {
            "generated_texts": generated_texts,
            "quality_metrics": quality_results
        }
    except Exception as e:
        logger.error(f"Quality evaluation failed: {e}")
        return None


def run_comprehensive_benchmark(model, tokenizer, args, config):
    """Run comprehensive model benchmarking."""
    logger = logging.getLogger(__name__)
    
    if not args.run_benchmarks:
        logger.info("Skipping comprehensive benchmarks")
        return None
    
    logger.info("Running comprehensive benchmarks...")
    
    benchmark = ComprehensiveBenchmark(
        model=model,
        tokenizer=tokenizer,
        device=config.training.device
    )
    
    try:
        results = benchmark.run_complete_benchmark(
            test_data=None,  # Would pass actual test data
            reference_texts=None,  # Would pass actual references
            candidate_texts=None,  # Would pass actual candidates
            run_all_tests=args.benchmark_all,
            output_path=None  # Will save separately if requested
        )
        
        return results
    except Exception as e:
        logger.error(f"Benchmarking failed: {e}")
        return None


def save_evaluation_results(results, args, config):
    """Save evaluation results to files."""
    if not args.save_results:
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = Path(args.model_path).stem
    base_filename = f"evaluation_{timestamp}"
    
    # Save main results
    results_file = output_dir / f"{base_filename}_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"Evaluation results saved to {results_file}")
    
    # Save benchmark report if available
    if 'benchmark_results' in results and results['benchmark_results']:
        report_file = output_dir / f"{base_filename}_report.md"
        with open(report_file, 'w') as f:
            from evaluation.benchmark import BenchmarkReporter
            reporter = BenchmarkReporter()
            report = reporter.generate_report(results['benchmark_results'])
            f.write(report)
        print(f"Benchmark report saved to {report_file}")


def main():
    """Main evaluation function."""
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    logger = setup_logging(
        log_level="INFO",
        experiment_name="model_evaluation"
    )
    
    logger.info("Starting model evaluation...")
    
    try:
        # Load configuration
        config = get_config()  # Use default config, or load from file if needed
        
        # Override device if specified
        if args.device:
            config.training.device = args.device
        
        # Load model and tokenizer
        model, tokenizer = load_model_and_tokenizer(args, config)
        
        # Prepare evaluation data
        eval_data = prepare_evaluation_data(args, config, tokenizer)
        
        # Initialize results dictionary
        results = {
            "model_path": args.model_path,
            "evaluation_settings": {
                "batch_size": args.batch_size,
                "max_eval_batches": args.max_eval_batches,
                "generate_samples": args.generate_samples,
                "run_benchmarks": args.run_benchmarks,
                "benchmark_all": args.benchmark_all
            },
            "model_info": {
                "parameters": model.get_num_parameters() if hasattr(model, 'get_num_parameters') else 'unknown',
                "device": config.training.device
            }
        }
        
        # Run evaluations
        logger.info("Running evaluations...")
        
        # Perplexity evaluation
        perplexity = run_perplexity_evaluation(model, eval_data, args, config)
        if perplexity is not None:
            results["perplexity"] = perplexity
        
        # Generation evaluation
        generation_results = run_generation_evaluation(model, tokenizer, args, config)
        if generation_results is not None:
            results["generation_evaluation"] = generation_results
        
        # Comprehensive benchmarking
        benchmark_results = run_comprehensive_benchmark(model, tokenizer, args, config)
        if benchmark_results is not None:
            results["benchmark_results"] = benchmark_results
        
        # Display results
        print("\n" + "="*60)
        print("EVALUATION RESULTS SUMMARY")
        print("="*60)
        
        if "perplexity" in results:
            print(f"Perplexity: {results['perplexity']:.2f}")
        
        if "generation_evaluation" in results:
            quality_metrics = results["generation_evaluation"]["quality_metrics"]
            if "type_token_ratio" in quality_metrics.get("diversity", {}):
                print(f"Diversity (TTR): {quality_metrics['diversity']['type_token_ratio']:.4f}")
            
            if "avg_length" in quality_metrics.get("coherence", {}):
                print(f"Avg Generated Length: {quality_metrics['coherence']['avg_length']:.1f}")
        
        if "benchmark_results" in results and results["benchmark_results"]:
            scores = results["benchmark_results"].get("overall_scores", {})
            for category, score in scores.items():
                print(f"{category.title()} Score: {score:.2f}/100")
        
        print("="*60)
        
        # Print detailed benchmark report if available
        if "benchmark_results" in results and results["benchmark_results"]:
            print("\nDetailed Benchmark Report:")
            print_benchmark_report(results["benchmark_results"])
        
        # Save results
        save_evaluation_results(results, args, config)
        
        logger.info("Evaluation completed successfully!")
        
    except Exception as e:
        logger.exception(f"Evaluation failed with error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()