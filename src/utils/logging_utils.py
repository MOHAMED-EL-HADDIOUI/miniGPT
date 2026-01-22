"""
Professional logging utilities for MiniGPT project.
Implements structured logging, experiment tracking, and monitoring.
"""

import logging
import logging.handlers
import sys
import os
from datetime import datetime
from typing import Dict, Any, Optional, Union
from pathlib import Path
import json
import traceback
from functools import wraps

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False


class StructuredLogger:
    """
    Structured logger that outputs JSON-formatted logs for better parsing and analysis.
    """
    
    def __init__(self, name: str, log_file: Optional[str] = None, level: str = "INFO"):
        self.name = name
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, level.upper()))
        
        # Prevent duplicate handlers
        if not self.logger.handlers:
            # Console handler with colored output
            console_handler = ColoredConsoleHandler(sys.stdout)
            console_formatter = ColoredFormatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
            
            # File handler for structured logging
            if log_file:
                file_handler = logging.handlers.RotatingFileHandler(
                    log_file, maxBytes=10*1024*1024, backupCount=5
                )
                file_formatter = JsonFormatter()
                file_handler.setFormatter(file_formatter)
                self.logger.addHandler(file_handler)
    
    def info(self, message: str, **kwargs):
        """Log info message with structured data."""
        self._log_with_extra(logging.INFO, message, **kwargs)
    
    def warning(self, message: str, **kwargs):
        """Log warning message with structured data."""
        self._log_with_extra(logging.WARNING, message, **kwargs)
    
    def error(self, message: str, **kwargs):
        """Log error message with structured data."""
        self._log_with_extra(logging.ERROR, message, **kwargs)
    
    def debug(self, message: str, **kwargs):
        """Log debug message with structured data."""
        self._log_with_extra(logging.DEBUG, message, **kwargs)
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        kwargs['traceback'] = traceback.format_exc()
        self._log_with_extra(logging.ERROR, message, **kwargs)
    
    def _log_with_extra(self, level: int, message: str, **kwargs):
        """Log message with extra structured data."""
        extra = {'structured_data': kwargs} if kwargs else {}
        self.logger.log(level, message, extra=extra)


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add structured data if present
        if hasattr(record, 'structured_data'):
            log_entry.update(record.structured_data)
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_entry, ensure_ascii=False)


class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output."""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m', # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, '')
        record.levelname = f"{color}{record.levelname}{self.RESET}"
        return super().format(record)


class ColoredConsoleHandler(logging.StreamHandler):
    """Console handler with coloring support."""
    pass


class ExperimentTracker:
    """
    Experiment tracking wrapper that integrates with multiple tracking backends.
    """
    
    def __init__(
        self,
        experiment_name: str,
        project_name: str = "minigpt",
        config: Optional[Dict[str, Any]] = None,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
        log_dir: str = "artifacts/logs",
    ):
        self.experiment_name = experiment_name
        self.project_name = project_name
        self.config = config or {}
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        self.log_dir = Path(log_dir)
        
        # Initialize trackers
        self.wandb_run = None
        self.tensorboard_writer = None
        
        self._setup_trackers()
    
    def _setup_trackers(self):
        """Setup experiment tracking backends."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{self.experiment_name}_{timestamp}"
        
        # Setup Weights & Biases
        if self.use_wandb:
            try:
                self.wandb_run = wandb.init(
                    project=self.project_name,
                    name=run_name,
                    config=self.config,
                    dir=str(self.log_dir),
                )
                logging.info("Weights & Biases tracking initialized")
            except Exception as e:
                logging.warning(f"Failed to initialize W&B: {e}")
                self.use_wandb = False
        
        # Setup TensorBoard
        if self.use_tensorboard:
            try:
                tb_log_dir = self.log_dir / "tensorboard" / run_name
                self.tensorboard_writer = SummaryWriter(str(tb_log_dir))
                logging.info(f"TensorBoard logging initialized at {tb_log_dir}")
            except Exception as e:
                logging.warning(f"Failed to initialize TensorBoard: {e}")
                self.use_tensorboard = False
    
    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics to all active trackers."""
        # Log to Weights & Biases
        if self.use_wandb and self.wandb_run:
            try:
                self.wandb_run.log(metrics, step=step)
            except Exception as e:
                logging.warning(f"W&B logging failed: {e}")
        
        # Log to TensorBoard
        if self.use_tensorboard and self.tensorboard_writer:
            try:
                for key, value in metrics.items():
                    self.tensorboard_writer.add_scalar(key, value, step or 0)
            except Exception as e:
                logging.warning(f"TensorBoard logging failed: {e}")
    
    def log_config(self, config: Dict[str, Any]):
        """Log configuration to trackers."""
        if self.use_wandb and self.wandb_run:
            try:
                self.wandb_run.config.update(config)
            except Exception as e:
                logging.warning(f"W&B config logging failed: {e}")
    
    def log_artifact(self, artifact_path: str, artifact_type: str = "model"):
        """Log artifact to trackers."""
        if self.use_wandb and self.wandb_run:
            try:
                artifact = wandb.Artifact(name=os.path.basename(artifact_path), type=artifact_type)
                artifact.add_file(artifact_path)
                self.wandb_run.log_artifact(artifact)
            except Exception as e:
                logging.warning(f"W&B artifact logging failed: {e}")
    
    def finish(self):
        """Finish experiment tracking."""
        if self.use_wandb and self.wandb_run:
            try:
                self.wandb_run.finish()
            except Exception as e:
                logging.warning(f"W&B finish failed: {e}")
        
        if self.use_tensorboard and self.tensorboard_writer:
            try:
                self.tensorboard_writer.close()
            except Exception as e:
                logging.warning(f"TensorBoard close failed: {e}")


class TrainingLogger:
    """
    Specialized logger for training monitoring and progress tracking.
    """
    
    def __init__(
        self,
        experiment_name: str,
        config: Optional[Dict[str, Any]] = None,
        log_every: int = 100,
        use_wandb: bool = False,
        use_tensorboard: bool = False,
    ):
        self.experiment_name = experiment_name
        self.log_every = log_every
        self.step_count = 0
        
        # Setup structured logger
        self.logger = StructuredLogger(
            name=f"training.{experiment_name}",
            log_file=f"artifacts/logs/{experiment_name}_training.log"
        )
        
        # Setup experiment tracker
        self.tracker = ExperimentTracker(
            experiment_name=experiment_name,
            config=config,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
        )
        
        # Store recent metrics for averaging
        self.metrics_buffer = {}
    
    def log_step(
        self,
        loss: float,
        metrics: Optional[Dict[str, float]] = None,
        step: Optional[int] = None,
        **kwargs
    ):
        """Log training step."""
        current_step = step or self.step_count
        self.step_count = current_step + 1
        
        # Prepare metrics
        log_metrics = {"loss": loss}
        if metrics:
            log_metrics.update(metrics)
        log_metrics.update(kwargs)
        
        # Buffer metrics for periodic logging
        for key, value in log_metrics.items():
            if key not in self.metrics_buffer:
                self.metrics_buffer[key] = []
            self.metrics_buffer[key].append(value)
        
        # Log every N steps
        if current_step % self.log_every == 0:
            # Compute averages
            avg_metrics = {}
            for key, values in self.metrics_buffer.items():
                if values:
                    avg_metrics[f"avg_{key}"] = sum(values) / len(values)
            
            # Log to all systems
            self.logger.info(
                f"Step {current_step}: Loss = {loss:.4f}",
                step=current_step,
                **avg_metrics
            )
            
            # Log to trackers
            self.tracker.log_metrics(avg_metrics, step=current_step)
            
            # Clear buffer
            self.metrics_buffer.clear()
    
    def log_epoch(
        self,
        epoch: int,
        train_metrics: Dict[str, float],
        val_metrics: Optional[Dict[str, float]] = None,
    ):
        """Log epoch results."""
        log_data = {"epoch": epoch, **train_metrics}
        if val_metrics:
            log_data.update({f"val_{k}": v for k, v in val_metrics.items()})
        
        self.logger.info(
            f"Epoch {epoch} completed",
            **log_data
        )
        
        # Log to trackers
        self.tracker.log_metrics(log_data, step=epoch)
    
    def log_model_checkpoint(self, checkpoint_path: str, metrics: Dict[str, float]):
        """Log model checkpoint."""
        self.logger.info(
            f"Model checkpoint saved: {checkpoint_path}",
            checkpoint_path=checkpoint_path,
            **metrics
        )
        
        # Log artifact
        self.tracker.log_artifact(checkpoint_path, "model_checkpoint")
    
    def finish(self):
        """Finish logging session."""
        self.tracker.finish()


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    experiment_name: Optional[str] = None,
) -> StructuredLogger:
    """
    Setup global logging configuration.
    
    Args:
        log_level: Logging level
        log_file: Path to log file
        experiment_name: Experiment name for log file naming
        
    Returns:
        Configured logger instance
    """
    # Create log directory
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
    elif experiment_name:
        log_dir = Path("artifacts/logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        log_file = str(log_dir / f"{experiment_name}.log")
    
    # Setup root logger
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )
    
    # Create structured logger
    logger_name = experiment_name or "minigpt"
    return StructuredLogger(logger_name, log_file, log_level)


def log_execution_time(func):
    """
    Decorator to log function execution time.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = StructuredLogger(func.__module__)
        start_time = datetime.now()
        
        try:
            result = func(*args, **kwargs)
            execution_time = (datetime.now() - start_time).total_seconds()
            
            logger.info(
                f"Function {func.__name__} completed",
                function=func.__name__,
                execution_time=execution_time,
                status="success"
            )
            return result
        except Exception as e:
            execution_time = (datetime.now() - start_time).total_seconds()
            logger.error(
                f"Function {func.__name__} failed",
                function=func.__name__,
                execution_time=execution_time,
                error=str(e),
                status="failed"
            )
            raise
    
    return wrapper


# Global logging utilities
_global_logger: Optional[StructuredLogger] = None
_global_tracker: Optional[ExperimentTracker] = None


def get_logger(name: Optional[str] = None) -> StructuredLogger:
    """Get global logger instance."""
    global _global_logger
    if _global_logger is None:
        _global_logger = setup_logging()
    if name:
        return StructuredLogger(name)
    return _global_logger


def get_tracker() -> Optional[ExperimentTracker]:
    """Get global experiment tracker."""
    global _global_tracker
    return _global_tracker


def init_tracking(
    experiment_name: str,
    config: Optional[Dict[str, Any]] = None,
    use_wandb: bool = False,
    use_tensorboard: bool = False,
):
    """Initialize global experiment tracking."""
    global _global_tracker
    _global_tracker = ExperimentTracker(
        experiment_name=experiment_name,
        config=config,
        use_wandb=use_wandb,
        use_tensorboard=use_tensorboard,
    )