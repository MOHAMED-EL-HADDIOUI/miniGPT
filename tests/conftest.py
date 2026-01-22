"""
Test configuration and fixtures for MiniGPT tests.
"""

import pytest
import torch
import tempfile
import os
from pathlib import Path


@pytest.fixture(scope="session")
def temp_dir():
    """Create temporary directory for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_text_data():
    """Sample text data for testing."""
    return [
        "This is a sample text for testing the tokenizer.",
        "Another example sentence with different words.",
        "Machine learning and artificial intelligence are fascinating topics.",
        "The quick brown fox jumps over the lazy dog.",
        "Natural language processing enables computers to understand human language."
    ]


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "model": {
            "vocab_size": 1000,
            "embed_dim": 128,
            "num_heads": 4,
            "num_layers": 2,
            "max_seq_len": 64,
            "dropout": 0.1,
        },
        "training": {
            "batch_size": 4,
            "epochs": 2,
            "learning_rate": 1e-4,
            "device": "cpu",
        },
        "data": {
            "tokenizer_vocab_size": 1000,
            "max_seq_length": 64,
        }
    }


@pytest.fixture
def cuda_available():
    """Check if CUDA is available."""
    return torch.cuda.is_available()


@pytest.fixture
def device(cuda_available):
    """Get appropriate device for testing."""
    return torch.device("cuda" if cuda_available else "cpu")


# Pytest configuration
def pytest_configure(config):
    """Configure pytest settings."""
    # Add custom markers
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "gpu: marks tests that require GPU (deselect with '-m \"not gpu\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks integration tests"
    )


# Test cleanup
@pytest.fixture(autouse=True)
def cleanup():
    """Cleanup after each test."""
    # Clear CUDA cache if available
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    yield
    
    # Cleanup after test
    if torch.cuda.is_available():
        torch.cuda.empty_cache()