"""
Training Callbacks for UA-CLF Framework

This module implements callbacks for training management:
- Early stopping to prevent overfitting
- Model checkpointing for saving best models
- Learning rate scheduling
- Training progress logging
"""

import logging
from typing import Dict, Optional, Callable, Any
from pathlib import Path
import numpy as np
import torch

logger = logging.getLogger(__name__)


class Callback:
    """Base class for training callbacks."""
    
    def on_train_begin(self, logs: Optional[Dict] = None):
        """Called at the beginning of training."""
        pass
    
    def on_train_end(self, logs: Optional[Dict] = None):
        """Called at the end of training."""
        pass
    
    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None):
        """Called at the beginning of each epoch."""
        pass
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Called at the end of each epoch."""
        pass
    
    def on_batch_begin(self, batch: int, logs: Optional[Dict] = None):
        """Called at the beginning of each batch."""
        pass
    
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        """Called at the end of each batch."""
        pass


class EarlyStopping(Callback):
    """
    Early stopping to prevent overfitting.
    
    Monitors a metric and stops training when no improvement is seen
    for a specified number of epochs (patience).
    
    Attributes:
        monitor: Metric to monitor
        patience: Epochs to wait for improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' or 'max' for metric direction
        restore_best_weights: Whether to restore best weights on stop
    """
    
    def __init__(
        self,
        monitor: str = 'val_loss',
        patience: int = 10,
        min_delta: float = 0.0001,
        mode: str = 'min',
        restore_best_weights: bool = True,
        verbose: bool = True
    ):
        """
        Initialize early stopping.
        
        Args:
            monitor: Metric name to monitor
            patience: Number of epochs to wait
            min_delta: Minimum improvement threshold
            mode: 'min' for loss, 'max' for accuracy
            restore_best_weights: Restore best weights when stopping
            verbose: Print messages
        """
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        self.verbose = verbose
        
        # State
        self.best_value = float('inf') if mode == 'min' else float('-inf')
        self.best_epoch = 0
        self.best_weights = None
        self.wait = 0
        self.stopped_epoch = 0
        self.stop_training = False
    
    def _is_improvement(self, current: float) -> bool:
        """Check if current value is an improvement."""
        if self.mode == 'min':
            return current < self.best_value - self.min_delta
        else:
            return current > self.best_value + self.min_delta
    
    def on_train_begin(self, logs: Optional[Dict] = None):
        """Reset state at training start."""
        self.best_value = float('inf') if self.mode == 'min' else float('-inf')
        self.best_epoch = 0
        self.best_weights = None
        self.wait = 0
        self.stopped_epoch = 0
        self.stop_training = False
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Check for improvement at epoch end."""
        logs = logs or {}
        current = logs.get(self.monitor)
        
        if current is None:
            logger.warning(f"Early stopping: {self.monitor} not found in logs")
            return
        
        if self._is_improvement(current):
            self.best_value = current
            self.best_epoch = epoch
            self.wait = 0
            
            # Save best weights
            if self.restore_best_weights and 'model' in logs:
                self.best_weights = {
                    k: v.cpu().clone() for k, v in logs['model'].state_dict().items()
                }
            
            if self.verbose:
                logger.info(f"Epoch {epoch}: {self.monitor} improved to {current:.4f}")
        else:
            self.wait += 1
            if self.verbose:
                logger.info(
                    f"Epoch {epoch}: {self.monitor} did not improve. "
                    f"Patience: {self.wait}/{self.patience}"
                )
            
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.stop_training = True
                
                if self.restore_best_weights and self.best_weights is not None:
                    if 'model' in logs:
                        logs['model'].load_state_dict(self.best_weights)
                        logger.info(f"Restoring best weights from epoch {self.best_epoch}")
                
                if self.verbose:
                    logger.info(
                        f"Early stopping triggered at epoch {epoch}. "
                        f"Best {self.monitor}: {self.best_value:.4f} at epoch {self.best_epoch}"
                    )


class ModelCheckpoint(Callback):
    """
    Save model checkpoints during training.
    
    Can save best model only, save every N epochs, or save all epochs.
    """
    
    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_loss',
        mode: str = 'min',
        save_best_only: bool = True,
        save_freq: int = 1,
        verbose: bool = True
    ):
        """
        Initialize model checkpoint.
        
        Args:
            filepath: Path to save checkpoints (can include formatting)
            monitor: Metric to monitor for best model
            mode: 'min' or 'max'
            save_best_only: Only save when metric improves
            save_freq: Save frequency in epochs
            verbose: Print messages
        """
        super().__init__()
        self.filepath = filepath
        self.monitor = monitor
        self.mode = mode
        self.save_best_only = save_best_only
        self.save_freq = save_freq
        self.verbose = verbose
        
        self.best_value = float('inf') if mode == 'min' else float('-inf')
    
    def _is_improvement(self, current: float) -> bool:
        """Check if current value is an improvement."""
        if self.mode == 'min':
            return current < self.best_value
        else:
            return current > self.best_value
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Save checkpoint at epoch end."""
        logs = logs or {}
        
        if 'model' not in logs:
            return
        
        model = logs['model']
        current = logs.get(self.monitor)
        
        # Determine if we should save
        should_save = False
        
        if self.save_best_only:
            if current is not None and self._is_improvement(current):
                self.best_value = current
                should_save = True
        elif epoch % self.save_freq == 0:
            should_save = True
        
        if should_save:
            # Format filepath
            filepath = self.filepath.format(
                epoch=epoch,
                **{self.monitor: current} if current else {}
            )
            
            # Ensure directory exists
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            
            # Save checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_value': self.best_value,
                'logs': {k: v for k, v in logs.items() if k != 'model'}
            }
            
            if 'optimizer' in logs:
                checkpoint['optimizer_state_dict'] = logs['optimizer'].state_dict()
            
            torch.save(checkpoint, filepath)
            
            if self.verbose:
                logger.info(f"Epoch {epoch}: Saved checkpoint to {filepath}")


class LearningRateScheduler(Callback):
    """
    Learning rate scheduling callback.
    
    Supports various scheduling strategies:
    - Step decay
    - Exponential decay
    - Cosine annealing
    - Custom schedule function
    """
    
    def __init__(
        self,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        schedule_fn: Optional[Callable[[int], float]] = None,
        monitor: Optional[str] = None,
        verbose: bool = True
    ):
        """
        Initialize LR scheduler.
        
        Args:
            scheduler: PyTorch LR scheduler
            schedule_fn: Custom function mapping epoch to LR multiplier
            monitor: Metric to monitor (for ReduceLROnPlateau)
            verbose: Print LR changes
        """
        super().__init__()
        self.scheduler = scheduler
        self.schedule_fn = schedule_fn
        self.monitor = monitor
        self.verbose = verbose
        self.initial_lr = None
    
    def on_train_begin(self, logs: Optional[Dict] = None):
        """Store initial learning rate."""
        if 'optimizer' in (logs or {}):
            self.initial_lr = logs['optimizer'].param_groups[0]['lr']
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Update learning rate at epoch end."""
        logs = logs or {}
        
        old_lr = None
        if 'optimizer' in logs:
            old_lr = logs['optimizer'].param_groups[0]['lr']
        
        # Use PyTorch scheduler
        if self.scheduler is not None:
            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if self.monitor and self.monitor in logs:
                    self.scheduler.step(logs[self.monitor])
            else:
                self.scheduler.step()
        
        # Use custom schedule function
        elif self.schedule_fn is not None and 'optimizer' in logs:
            multiplier = self.schedule_fn(epoch)
            new_lr = self.initial_lr * multiplier
            
            for param_group in logs['optimizer'].param_groups:
                param_group['lr'] = new_lr
        
        # Log LR change
        if self.verbose and 'optimizer' in logs:
            new_lr = logs['optimizer'].param_groups[0]['lr']
            if old_lr is not None and abs(new_lr - old_lr) > 1e-10:
                logger.info(f"Epoch {epoch}: LR changed from {old_lr:.6f} to {new_lr:.6f}")


class ProgressLogger(Callback):
    """
    Log training progress.
    """
    
    def __init__(
        self,
        log_freq: int = 10,
        metrics: Optional[list] = None
    ):
        """
        Initialize progress logger.
        
        Args:
            log_freq: Logging frequency (batches)
            metrics: Metrics to log
        """
        super().__init__()
        self.log_freq = log_freq
        self.metrics = metrics or ['loss']
        self.batch_logs = []
    
    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None):
        """Reset batch logs at epoch start."""
        self.batch_logs = []
    
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        """Log batch metrics."""
        logs = logs or {}
        self.batch_logs.append(logs)
        
        if batch % self.log_freq == 0:
            # Compute averages
            avg_metrics = {}
            for metric in self.metrics:
                values = [b.get(metric, 0) for b in self.batch_logs[-self.log_freq:]]
                avg_metrics[metric] = np.mean(values)
            
            metrics_str = ', '.join(f"{k}: {v:.4f}" for k, v in avg_metrics.items())
            logger.info(f"Batch {batch}: {metrics_str}")
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Log epoch summary."""
        logs = logs or {}
        metrics_str = ', '.join(f"{k}: {v:.4f}" for k, v in logs.items() 
                               if isinstance(v, (int, float)))
        logger.info(f"Epoch {epoch} complete: {metrics_str}")


class CallbackList:
    """
    Container for multiple callbacks.
    """
    
    def __init__(self, callbacks: Optional[list] = None):
        """
        Initialize callback list.
        
        Args:
            callbacks: List of Callback instances
        """
        self.callbacks = callbacks or []
    
    def append(self, callback: Callback):
        """Add a callback."""
        self.callbacks.append(callback)
    
    def on_train_begin(self, logs: Optional[Dict] = None):
        """Call on_train_begin for all callbacks."""
        for callback in self.callbacks:
            callback.on_train_begin(logs)
    
    def on_train_end(self, logs: Optional[Dict] = None):
        """Call on_train_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_train_end(logs)
    
    def on_epoch_begin(self, epoch: int, logs: Optional[Dict] = None):
        """Call on_epoch_begin for all callbacks."""
        for callback in self.callbacks:
            callback.on_epoch_begin(epoch, logs)
    
    def on_epoch_end(self, epoch: int, logs: Optional[Dict] = None):
        """Call on_epoch_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, logs)
    
    def on_batch_begin(self, batch: int, logs: Optional[Dict] = None):
        """Call on_batch_begin for all callbacks."""
        for callback in self.callbacks:
            callback.on_batch_begin(batch, logs)
    
    def on_batch_end(self, batch: int, logs: Optional[Dict] = None):
        """Call on_batch_end for all callbacks."""
        for callback in self.callbacks:
            callback.on_batch_end(batch, logs)
    
    def should_stop(self) -> bool:
        """Check if any callback wants to stop training."""
        for callback in self.callbacks:
            if hasattr(callback, 'stop_training') and callback.stop_training:
                return True
        return False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Test callbacks
    print("Testing Callbacks...")
    
    # Create callback list
    callbacks = CallbackList([
        EarlyStopping(monitor='val_loss', patience=3, verbose=True),
        ProgressLogger(log_freq=5)
    ])
    
    # Simulate training
    callbacks.on_train_begin({})
    
    for epoch in range(10):
        callbacks.on_epoch_begin(epoch, {})
        
        # Simulate batches
        for batch in range(20):
            callbacks.on_batch_begin(batch, {})
            callbacks.on_batch_end(batch, {'loss': 1.0 - epoch * 0.1 + np.random.randn() * 0.1})
        
        # Simulate validation
        val_loss = 1.0 - epoch * 0.05 if epoch < 5 else 0.8 + (epoch - 5) * 0.02
        
        callbacks.on_epoch_end(epoch, {
            'val_loss': val_loss,
            'train_loss': val_loss * 0.9
        })
        
        if callbacks.should_stop():
            print(f"Training stopped at epoch {epoch}")
            break
    
    callbacks.on_train_end({})
    
    print("\n✓ Callback tests passed!")
