"""
UA-CLF Training Pipeline

This module implements the comprehensive training pipeline for the
Uncertainty-Aware Continual Learning Framework including:
- Offline pre-training phase
- Online continual learning phase
- Uncertainty calibration
- Drift-aware adaptation
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import time
from datetime import datetime
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm

from .callbacks import (
    Callback, CallbackList, EarlyStopping, 
    ModelCheckpoint, LearningRateScheduler, ProgressLogger
)
from .losses import CombinedLoss, ELBOLoss

logger = logging.getLogger(__name__)


class TrainingConfig:
    """Configuration for training pipeline."""
    
    def __init__(
        self,
        # General
        device: str = 'auto',
        seed: int = 42,
        
        # Offline training
        offline_epochs: int = 100,
        offline_batch_size: int = 32,
        offline_lr: float = 0.001,
        offline_weight_decay: float = 1e-5,
        
        # Online training
        online_lr: float = 0.0001,
        online_batch_size: int = 16,
        replay_buffer_size: int = 1000,
        
        # Continual learning
        ewc_lambda: float = 5000.0,
        si_lambda: float = 1.0,
        continual_method: str = 'ewc',
        
        # Uncertainty
        mc_samples: int = 20,
        kl_weight: float = 1e-4,
        uncertainty_weight: float = 0.1,
        
        # Early stopping
        early_stopping_patience: int = 15,
        early_stopping_min_delta: float = 0.0001,
        
        # Checkpointing
        checkpoint_dir: str = 'checkpoints',
        save_best_only: bool = True,
        
        # Logging
        log_interval: int = 10,
        eval_interval: int = 1
    ):
        """Initialize training configuration."""
        self.device = device
        self.seed = seed
        
        self.offline_epochs = offline_epochs
        self.offline_batch_size = offline_batch_size
        self.offline_lr = offline_lr
        self.offline_weight_decay = offline_weight_decay
        
        self.online_lr = online_lr
        self.online_batch_size = online_batch_size
        self.replay_buffer_size = replay_buffer_size
        
        self.ewc_lambda = ewc_lambda
        self.si_lambda = si_lambda
        self.continual_method = continual_method
        
        self.mc_samples = mc_samples
        self.kl_weight = kl_weight
        self.uncertainty_weight = uncertainty_weight
        
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        
        self.checkpoint_dir = checkpoint_dir
        self.save_best_only = save_best_only
        
        self.log_interval = log_interval
        self.eval_interval = eval_interval
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return vars(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict) -> 'TrainingConfig':
        """Create from dictionary."""
        return cls(**config_dict)


class Trainer:
    """
    Main trainer class for UA-CLF framework.
    
    Handles both offline pre-training and online continual learning
    with uncertainty estimation and drift detection.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Optional[TrainingConfig] = None,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None,
        loss_fn: Optional[nn.Module] = None,
        callbacks: Optional[List[Callback]] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: UA-CLF model
            config: Training configuration
            optimizer: PyTorch optimizer (created if None)
            scheduler: LR scheduler (optional)
            loss_fn: Loss function (created if None)
            callbacks: List of callbacks
        """
        self.config = config or TrainingConfig()
        
        # Set device
        if self.config.device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(self.config.device)
        
        # Set random seeds
        self._set_seed(self.config.seed)
        
        # Model
        self.model = model.to(self.device)
        
        # Optimizer
        self.optimizer = optimizer or torch.optim.AdamW(
            model.parameters(),
            lr=self.config.offline_lr,
            weight_decay=self.config.offline_weight_decay
        )
        
        # Scheduler
        self.scheduler = scheduler
        
        # Loss function
        self.loss_fn = loss_fn or CombinedLoss(
            lambda_kl=self.config.kl_weight,
            lambda_nll=self.config.uncertainty_weight
        )
        
        # Callbacks
        self.callbacks = CallbackList(callbacks or [])
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.training_history = []
        
        # Metrics
        self.train_metrics = {}
        self.val_metrics = {}
        
        logger.info(f"Trainer initialized on {self.device}")
    
    def _set_seed(self, seed: int):
        """Set random seeds for reproducibility."""
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    
    def _setup_default_callbacks(self):
        """Setup default callbacks if none provided."""
        if len(self.callbacks.callbacks) == 0:
            # Early stopping
            self.callbacks.append(EarlyStopping(
                monitor='val_loss',
                patience=self.config.early_stopping_patience,
                min_delta=self.config.early_stopping_min_delta,
                restore_best_weights=True
            ))
            
            # Model checkpointing
            checkpoint_path = Path(self.config.checkpoint_dir)
            checkpoint_path.mkdir(parents=True, exist_ok=True)
            self.callbacks.append(ModelCheckpoint(
                filepath=str(checkpoint_path / 'model_epoch_{epoch}.pt'),
                monitor='val_loss',
                save_best_only=self.config.save_best_only
            ))
            
            # Progress logging
            self.callbacks.append(ProgressLogger(
                log_freq=self.config.log_interval
            ))
    
    def _prepare_batch(self, batch: Tuple) -> Tuple[torch.Tensor, ...]:
        """Move batch to device."""
        return tuple(b.to(self.device) if isinstance(b, torch.Tensor) else b 
                    for b in batch)
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        epoch_loss = 0.0
        epoch_mse_loss = 0.0
        epoch_uncertainty_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(progress_bar):
            self.callbacks.on_batch_begin(batch_idx, {})
            
            # Prepare batch
            if len(batch) == 2:
                x, y = self._prepare_batch(batch)
                project_features = None
            else:
                x, project_features, y = self._prepare_batch(batch)
            
            # Forward pass with uncertainty
            self.optimizer.zero_grad()
            
            if hasattr(self.model, 'forward_with_uncertainty'):
                output = self.model.forward_with_uncertainty(
                    x, 
                    project_features=project_features,
                    n_samples=self.config.mc_samples
                )
                
                # Compute loss
                loss, loss_components = self.loss_fn(
                    output['mean'], y,
                    uncertainty=output.get('total_uncertainty'),
                    aleatoric=output.get('aleatoric_uncertainty'),
                    epistemic=output.get('epistemic_uncertainty'),
                    model=self.model
                )
            else:
                # Standard forward pass
                predictions = self.model(x, project_features=project_features)
                loss, loss_components = self.loss_fn(predictions, y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.optimizer.step()
            
            # Update metrics
            epoch_loss += loss.item()
            epoch_mse_loss += loss_components.get('mse_loss', loss.item())
            epoch_uncertainty_loss += loss_components.get('uncertainty_loss', 0.0)
            num_batches += 1
            self.global_step += 1
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': loss.item(),
                'mse': loss_components.get('mse_loss', loss.item())
            })
            
            self.callbacks.on_batch_end(batch_idx, {
                'loss': loss.item(),
                **loss_components
            })
        
        # Compute averages
        metrics = {
            'train_loss': epoch_loss / num_batches,
            'train_mse': epoch_mse_loss / num_batches,
            'train_uncertainty_loss': epoch_uncertainty_loss / num_batches
        }
        
        return metrics
    
    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        epoch: int
    ) -> Dict[str, float]:
        """
        Validate model.
        
        Args:
            val_loader: Validation data loader
            epoch: Current epoch number
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        total_mse = 0.0
        all_predictions = []
        all_targets = []
        all_uncertainties = []
        num_batches = 0
        
        for batch in val_loader:
            # Prepare batch
            if len(batch) == 2:
                x, y = self._prepare_batch(batch)
                project_features = None
            else:
                x, project_features, y = self._prepare_batch(batch)
            
            # Forward pass with uncertainty
            if hasattr(self.model, 'forward_with_uncertainty'):
                output = self.model.forward_with_uncertainty(
                    x,
                    project_features=project_features,
                    n_samples=self.config.mc_samples
                )
                
                predictions = output['mean']
                uncertainty = output.get('total_uncertainty', torch.zeros_like(predictions))
                
                loss, loss_components = self.loss_fn(
                    predictions, y,
                    uncertainty=uncertainty,
                    model=self.model
                )
            else:
                predictions = self.model(x, project_features=project_features)
                loss, loss_components = self.loss_fn(predictions, y)
                uncertainty = torch.zeros_like(predictions)
            
            total_loss += loss.item()
            total_mse += loss_components.get('mse_loss', loss.item())
            num_batches += 1
            
            all_predictions.append(predictions.cpu())
            all_targets.append(y.cpu())
            all_uncertainties.append(uncertainty.cpu())
        
        # Concatenate all predictions
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_targets = torch.cat(all_targets, dim=0).numpy()
        all_uncertainties = torch.cat(all_uncertainties, dim=0).numpy()
        
        # Compute metrics
        mse = np.mean((all_predictions - all_targets) ** 2)
        mae = np.mean(np.abs(all_predictions - all_targets))
        rmse = np.sqrt(mse)
        
        # MAPE (avoiding division by zero)
        non_zero_mask = np.abs(all_targets) > 1e-8
        if np.any(non_zero_mask):
            mape = np.mean(np.abs((all_predictions[non_zero_mask] - all_targets[non_zero_mask]) / all_targets[non_zero_mask])) * 100
        else:
            mape = 0.0
        
        # Uncertainty metrics
        mean_uncertainty = np.mean(all_uncertainties)
        
        # Calibration: Prediction Interval Coverage Probability (PICP)
        # Check if true values fall within 1.96*uncertainty (95% interval)
        lower_bound = all_predictions - 1.96 * np.sqrt(all_uncertainties + 1e-8)
        upper_bound = all_predictions + 1.96 * np.sqrt(all_uncertainties + 1e-8)
        coverage = np.mean((all_targets >= lower_bound.flatten()) & (all_targets <= upper_bound.flatten()))
        
        metrics = {
            'val_loss': total_loss / num_batches,
            'val_mse': mse,
            'val_mae': mae,
            'val_rmse': rmse,
            'val_mape': mape,
            'val_uncertainty': mean_uncertainty,
            'val_picp': coverage
        }
        
        return metrics
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None
    ) -> Dict[str, List[float]]:
        """
        Train the model (offline pre-training phase).
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader (optional)
            epochs: Number of epochs (uses config if None)
            
        Returns:
            Training history
        """
        epochs = epochs or self.config.offline_epochs
        
        # Setup callbacks
        self._setup_default_callbacks()
        
        logger.info(f"Starting offline training for {epochs} epochs")
        logger.info(f"Training samples: {len(train_loader.dataset)}")
        if val_loader:
            logger.info(f"Validation samples: {len(val_loader.dataset)}")
        
        # Training start
        self.callbacks.on_train_begin({'model': self.model, 'optimizer': self.optimizer})
        
        history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': [],
            'val_rmse': [],
            'val_mape': [],
            'val_picp': []
        }
        
        start_time = time.time()
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Epoch callbacks
            self.callbacks.on_epoch_begin(epoch, {})
            
            # Training
            train_metrics = self.train_epoch(train_loader, epoch)
            history['train_loss'].append(train_metrics['train_loss'])
            
            # Validation
            if val_loader and (epoch % self.config.eval_interval == 0):
                val_metrics = self.validate(val_loader, epoch)
                
                history['val_loss'].append(val_metrics['val_loss'])
                history['val_mae'].append(val_metrics['val_mae'])
                history['val_rmse'].append(val_metrics['val_rmse'])
                history['val_mape'].append(val_metrics['val_mape'])
                history['val_picp'].append(val_metrics['val_picp'])
                
                # Update best validation loss
                if val_metrics['val_loss'] < self.best_val_loss:
                    self.best_val_loss = val_metrics['val_loss']
                
                # Log metrics
                logger.info(
                    f"Epoch {epoch}/{epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.4f}, "
                    f"Val Loss: {val_metrics['val_loss']:.4f}, "
                    f"Val MAE: {val_metrics['val_mae']:.4f}, "
                    f"Val RMSE: {val_metrics['val_rmse']:.4f}, "
                    f"PICP: {val_metrics['val_picp']:.4f}"
                )
            else:
                logger.info(
                    f"Epoch {epoch}/{epochs} - "
                    f"Train Loss: {train_metrics['train_loss']:.4f}"
                )
            
            # LR scheduler step
            if self.scheduler is not None:
                if val_loader and isinstance(
                    self.scheduler, 
                    torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    self.scheduler.step(val_metrics['val_loss'])
                else:
                    self.scheduler.step()
            
            # Epoch end callbacks
            epoch_logs = {
                'model': self.model,
                'optimizer': self.optimizer,
                **train_metrics
            }
            if val_loader:
                epoch_logs.update(val_metrics)
            
            self.callbacks.on_epoch_end(epoch, epoch_logs)
            
            # Check for early stopping
            if self.callbacks.should_stop():
                logger.info(f"Early stopping at epoch {epoch}")
                break
        
        # Training end
        total_time = time.time() - start_time
        self.callbacks.on_train_end({'model': self.model})
        
        logger.info(f"Training completed in {total_time:.2f} seconds")
        logger.info(f"Best validation loss: {self.best_val_loss:.4f}")
        
        self.training_history = history
        return history
    
    def online_update(
        self,
        new_data: Union[DataLoader, Tuple[torch.Tensor, torch.Tensor]],
        n_iterations: int = 10
    ) -> Dict[str, float]:
        """
        Online continual learning update with new data.
        
        Args:
            new_data: New data for online learning
            n_iterations: Number of update iterations
            
        Returns:
            Update metrics
        """
        logger.info("Starting online continual learning update")
        
        # Convert to DataLoader if needed
        if isinstance(new_data, tuple):
            x, y = new_data
            dataset = TensorDataset(
                torch.tensor(x, dtype=torch.float32),
                torch.tensor(y, dtype=torch.float32)
            )
            new_data = DataLoader(
                dataset, 
                batch_size=self.config.online_batch_size,
                shuffle=True
            )
        
        # Create online optimizer with lower learning rate
        online_optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.online_lr
        )
        
        self.model.train()
        
        total_loss = 0.0
        num_updates = 0
        
        for iteration in range(n_iterations):
            for batch in new_data:
                # Prepare batch
                if len(batch) == 2:
                    x, y = self._prepare_batch(batch)
                    project_features = None
                else:
                    x, project_features, y = self._prepare_batch(batch)
                
                online_optimizer.zero_grad()
                
                # Forward pass
                if hasattr(self.model, 'online_update'):
                    # Use model's built-in online update
                    loss = self.model.online_update(x, y, project_features)
                else:
                    # Standard online update with regularization
                    output = self.model.forward_with_uncertainty(
                        x, project_features=project_features
                    )
                    
                    loss, _ = self.loss_fn(
                        output['mean'], y,
                        uncertainty=output.get('total_uncertainty'),
                        model=self.model
                    )
                    
                    loss.backward()
                    online_optimizer.step()
                
                total_loss += loss.item() if isinstance(loss, torch.Tensor) else loss
                num_updates += 1
        
        avg_loss = total_loss / max(num_updates, 1)
        
        logger.info(f"Online update complete. Average loss: {avg_loss:.4f}")
        
        return {'online_loss': avg_loss, 'num_updates': num_updates}
    
    def predict(
        self,
        data: Union[DataLoader, torch.Tensor],
        return_uncertainty: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Make predictions with uncertainty estimates.
        
        Args:
            data: Input data (DataLoader or tensor)
            return_uncertainty: Whether to return uncertainty estimates
            
        Returns:
            Dictionary with predictions and uncertainties
        """
        self.model.eval()
        
        all_predictions = []
        all_aleatoric = []
        all_epistemic = []
        all_total = []
        
        # Convert to DataLoader if needed
        if isinstance(data, torch.Tensor):
            data = DataLoader(
                TensorDataset(data),
                batch_size=self.config.offline_batch_size,
                shuffle=False
            )
        
        with torch.no_grad():
            for batch in data:
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                    project_features = batch[1].to(self.device) if len(batch) > 2 else None
                else:
                    x = batch.to(self.device)
                    project_features = None
                
                if return_uncertainty and hasattr(self.model, 'forward_with_uncertainty'):
                    output = self.model.forward_with_uncertainty(
                        x,
                        project_features=project_features,
                        n_samples=self.config.mc_samples
                    )
                    
                    all_predictions.append(output['mean'].cpu())
                    all_aleatoric.append(output.get('aleatoric_uncertainty', torch.zeros(1)).cpu())
                    all_epistemic.append(output.get('epistemic_uncertainty', torch.zeros(1)).cpu())
                    all_total.append(output.get('total_uncertainty', torch.zeros(1)).cpu())
                else:
                    predictions = self.model(x, project_features=project_features)
                    all_predictions.append(predictions.cpu())
        
        result = {
            'predictions': torch.cat(all_predictions, dim=0).numpy()
        }
        
        if return_uncertainty and all_aleatoric:
            result['aleatoric_uncertainty'] = torch.cat(all_aleatoric, dim=0).numpy()
            result['epistemic_uncertainty'] = torch.cat(all_epistemic, dim=0).numpy()
            result['total_uncertainty'] = torch.cat(all_total, dim=0).numpy()
        
        return result
    
    def save_checkpoint(self, filepath: str, include_optimizer: bool = True):
        """
        Save model checkpoint.
        
        Args:
            filepath: Path to save checkpoint
            include_optimizer: Whether to include optimizer state
        """
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config.to_dict(),
            'training_history': self.training_history
        }
        
        if include_optimizer:
            checkpoint['optimizer_state_dict'] = self.optimizer.state_dict()
            if self.scheduler is not None:
                checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    def load_checkpoint(self, filepath: str, load_optimizer: bool = True):
        """
        Load model checkpoint.
        
        Args:
            filepath: Path to checkpoint
            load_optimizer: Whether to load optimizer state
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.training_history = checkpoint.get('training_history', [])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        logger.info(f"Checkpoint loaded from {filepath}")
        logger.info(f"Resuming from epoch {self.current_epoch}")


def create_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    batch_size: int = 32,
    project_features_train: Optional[np.ndarray] = None,
    project_features_val: Optional[np.ndarray] = None
) -> Tuple[DataLoader, Optional[DataLoader]]:
    """
    Create PyTorch DataLoaders from numpy arrays.
    
    Args:
        X_train: Training features (sequences)
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        batch_size: Batch size
        project_features_train: Project-level features for training
        project_features_val: Project-level features for validation
        
    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    
    if project_features_train is not None:
        pf_train_t = torch.tensor(project_features_train, dtype=torch.float32)
        train_dataset = TensorDataset(X_train_t, pf_train_t, y_train_t)
    else:
        train_dataset = TensorDataset(X_train_t, y_train_t)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    
    val_loader = None
    if X_val is not None and y_val is not None:
        X_val_t = torch.tensor(X_val, dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32)
        
        if project_features_val is not None:
            pf_val_t = torch.tensor(project_features_val, dtype=torch.float32)
            val_dataset = TensorDataset(X_val_t, pf_val_t, y_val_t)
        else:
            val_dataset = TensorDataset(X_val_t, y_val_t)
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False
        )
    
    return train_loader, val_loader


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing Trainer...")
    
    # Create dummy data
    batch_size = 32
    seq_length = 10
    input_dim = 15
    n_samples = 500
    
    # Generate synthetic sequential data
    X = np.random.randn(n_samples, seq_length, input_dim).astype(np.float32)
    y = np.random.randn(n_samples, 1).astype(np.float32)
    
    # Split into train/val
    split_idx = int(0.8 * n_samples)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        X_train, y_train, X_val, y_val, batch_size=batch_size
    )
    
    # Create simple test model
    class SimpleModel(nn.Module):
        def __init__(self, input_dim, hidden_dim=64):
            super().__init__()
            self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, 1)
        
        def forward(self, x, project_features=None):
            output, (h_n, _) = self.lstm(x)
            return self.fc(h_n[-1])
        
        def forward_with_uncertainty(self, x, project_features=None, n_samples=10):
            pred = self.forward(x, project_features)
            return {
                'mean': pred,
                'total_uncertainty': torch.ones_like(pred) * 0.1,
                'aleatoric_uncertainty': torch.ones_like(pred) * 0.05,
                'epistemic_uncertainty': torch.ones_like(pred) * 0.05
            }
    
    model = SimpleModel(input_dim)
    
    # Create trainer
    config = TrainingConfig(
        offline_epochs=5,
        offline_batch_size=batch_size,
        early_stopping_patience=3
    )
    
    trainer = Trainer(model, config=config)
    
    # Train
    history = trainer.fit(train_loader, val_loader, epochs=5)
    
    print("\nTraining History:")
    for key, values in history.items():
        if values:
            print(f"  {key}: {values[-1]:.4f}")
    
    # Test prediction
    predictions = trainer.predict(torch.tensor(X_val[:10]))
    print(f"\nPrediction shape: {predictions['predictions'].shape}")
    
    print("\n✓ Trainer tests passed!")
