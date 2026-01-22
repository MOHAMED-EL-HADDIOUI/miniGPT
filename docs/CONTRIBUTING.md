# Contributing to MiniGPT

Thank you for your interest in contributing to MiniGPT! This document provides guidelines for contributing to the project.

## 🎯 How to Contribute

### Ways to Contribute

1. **Code Contributions**
   - Bug fixes
   - New features
   - Performance improvements
   - Documentation improvements

2. **Research Contributions**
   - New model architectures
   - Improved training techniques
   - Novel evaluation metrics
   - Experimental results

3. **Community Contributions**
   - Tutorials and examples
   - Issue triaging
   - Answering questions
   - Spreading the word

## 🛠️ Development Setup

### 1. Fork and Clone
```bash
git clone https://github.com/yourusername/minigpt.git
cd minigpt
git remote add upstream https://github.com/original/minigpt.git
```

### 2. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Development Dependencies
```bash
pip install -r requirements/dev.txt
```

### 4. Install Pre-commit Hooks
```bash
pre-commit install
```

## 📝 Coding Standards

### Code Style
- Follow PEP 8 guidelines
- Use type hints where possible
- Write descriptive docstrings using Google style
- Keep functions focused and modular

### Example Code Style
```python
def calculate_accuracy(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Calculate accuracy between predictions and targets.
    
    Args:
        predictions: Predicted class indices of shape (batch_size,)
        targets: Ground truth labels of shape (batch_size,)
        
    Returns:
        Accuracy as a float between 0 and 1
        
    Raises:
        ValueError: If input shapes don't match
    """
    if predictions.shape != targets.shape:
        raise ValueError("Prediction and target shapes must match")
    
    correct = (predictions == targets).sum().item()
    total = targets.numel()
    
    return correct / total
```

### Testing
- Write unit tests for new functionality
- Ensure existing tests pass
- Aim for good test coverage (>80%)

```bash
# Run tests
pytest tests/

# Run tests with coverage
pytest --cov=src tests/

# Run specific test categories
pytest tests/unit/
pytest tests/integration/
```

### Documentation
- Update docstrings for modified functions
- Add examples for new features
- Update README.md if needed
- Create tutorial documentation for major features

## 🔄 Development Workflow

### 1. Create Feature Branch
```bash
git checkout -b feature/your-feature-name
```

### 2. Make Changes
- Write clean, well-documented code
- Add tests for new functionality
- Update documentation as needed

### 3. Run Checks
```bash
# Format code
black src/ tests/ scripts/

# Sort imports
isort src/ tests/ scripts/

# Run linter
flake8 src/ tests/ scripts/

# Run type checker
mypy src/

# Run tests
pytest tests/
```

### 4. Commit Changes
```bash
git add .
git commit -m "feat: add your feature description"
```

Use conventional commits:
- `feat:` for new features
- `fix:` for bug fixes
- `docs:` for documentation changes
- `test:` for test additions/modifications
- `refactor:` for code refactoring
- `chore:` for maintenance tasks

### 5. Push and Create Pull Request
```bash
git push origin feature/your-feature-name
```

## 🧪 Testing Guidelines

### Unit Tests
- Test individual functions and classes
- Mock external dependencies
- Cover edge cases
- Test error conditions

### Integration Tests
- Test interactions between components
- Test end-to-end workflows
- Verify system behavior

### Performance Tests
- Benchmark critical operations
- Compare against baselines
- Monitor memory usage

## 📚 Documentation Guidelines

### API Documentation
- Document all public APIs
- Include parameter and return value descriptions
- Provide usage examples
- Mention exceptions and error conditions

### Tutorials
- Start with simple examples
- Progress to advanced usage
- Include practical use cases
- Provide troubleshooting tips

### Examples
- Include runnable code snippets
- Show expected outputs
- Explain key concepts
- Link to related documentation

## 🎯 Pull Request Process

### PR Requirements
1. **Description**: Clear explanation of changes
2. **Tests**: All tests must pass
3. **Documentation**: Updated if needed
4. **Code Review**: At least one approval required
5. **CI**: All continuous integration checks must pass

### PR Template
```markdown
## Description
Brief description of changes and motivation.

## Changes
- [ ] Feature 1
- [ ] Bug fix 2
- [ ] Documentation update

## Testing
- [ ] Unit tests added/updated
- [ ] Integration tests passed
- [ ] Manual testing completed

## Documentation
- [ ] Docstrings updated
- [ ] README updated if needed
- [ ] Tutorial/examples added

## Checklist
- [ ] Code follows style guidelines
- [ ] Tests pass locally
- [ ] No new warnings
- [ ] Documentation is clear
```

## 🐛 Reporting Issues

### Bug Reports
Include:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, etc.)
- Error messages and stack traces

### Feature Requests
Include:
- Clear description of desired functionality
- Use cases and motivation
- Potential implementation approaches
- Alternative solutions considered

## 🤝 Community Guidelines

### Code of Conduct
- Be respectful and inclusive
- Provide constructive feedback
- Help others learn and grow
- Welcome newcomers
- Focus on technical merit

### Communication
- Use clear, professional language
- Be patient with questions
- Provide helpful explanations
- Stay positive and encouraging

## 🎉 Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md
- Acknowledged in release notes
- Given credit for their contributions
- Welcome to join maintainer discussions

## 📞 Getting Help

Need help with contributing?
- Check existing documentation
- Browse open issues and PRs
- Ask questions in discussions
- Contact maintainers directly

---

Thank you for contributing to making AI accessible to everyone! 🚀