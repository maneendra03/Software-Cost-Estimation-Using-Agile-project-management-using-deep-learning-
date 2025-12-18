"""
Continual Learning Module for UA-CLF Framework

This module implements continual learning mechanisms that allow the model
to update incrementally after each sprint without catastrophic forgetting.

Key Methods Implemented:
1. Elastic Weight Consolidation (EWC) - Kirkpatrick et al., 2017
2. Synaptic Intelligence (SI) - Zenke et al., 2017
3. Experience Replay - Simple replay buffer approach

Mathematical Foundation:
-----------------------
The core challenge is to update θ for new task T_n while preserving
performance on previous tasks T_1, ..., T_{n-1}.

EWC addresses this by adding a regularization term:
L(θ) = L_n(θ) + (λ/2) Σ_i F_i (θ_i - θ*_i)²

Where:
- L_n(θ): Loss on new task
- F_i: Fisher information (importance) of parameter i
- θ*: Parameters after training on previous tasks
- λ: Regularization strength

SI uses online estimation of parameter importance:
ω_i = Σ_t (∂L/∂θ_i × Δθ_i) / ((Δθ_i)² + ξ)

These methods enable the model to:
1. Learn from new sprint data incrementally
2. Preserve knowledge from historical sprints
3. Adapt to project-specific patterns
4. Handle concept drift in cost estimation
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Iterator
from collections import deque
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

logger = logging.getLogger(__name__)


class EWC:
    """
    Elastic Weight Consolidation for preventing catastrophic forgetting.
    
    EWC slows down learning on weights that are important for previous tasks
    by using the Fisher information matrix as a measure of importance.
    
    The Fisher information F_i for parameter θ_i is approximated as:
    F_i ≈ E[(∂log p(D|θ)/∂θ_i)²]
    
    Which can be estimated from the squared gradients of the log-likelihood.
    
    Attributes:
        model: The neural network model
        lambda_ewc: Regularization strength
        fisher: Dictionary of Fisher information values
        optimal_params: Saved optimal parameters after training
    """
    
    def __init__(
        self,
        model: nn.Module,
        lambda_ewc: float = 5000,
        sample_size: int = 200
    ):
        """
        Initialize EWC.
        
        Args:
            model: The model to apply EWC to
            lambda_ewc: Regularization strength (higher = more preservation)
            sample_size: Number of samples to estimate Fisher information
        """
        self.model = model
        self.lambda_ewc = lambda_ewc
        self.sample_size = sample_size
        
        self.fisher: Dict[str, Tensor] = {}
        self.optimal_params: Dict[str, Tensor] = {}
        self.n_tasks = 0
    
    def compute_fisher(self, dataloader: DataLoader, device: torch.device):
        """
        Compute Fisher information matrix from data.
        
        Uses the empirical Fisher approximation:
        F_i ≈ (1/N) Σ_n (∂L_n/∂θ_i)²
        
        Args:
            dataloader: DataLoader with training data
            device: Computation device
        """
        logger.info("Computing Fisher information matrix")
        
        # Initialize Fisher dict
        fisher = {n: torch.zeros_like(p) for n, p in self.model.named_parameters() 
                 if p.requires_grad}
        
        self.model.eval()
        n_samples = 0
        
        for batch in dataloader:
            if n_samples >= self.sample_size:
                break
            
            # Unpack batch
            if len(batch) == 3:
                inputs, targets, masks = batch
                inputs = inputs.to(device)
                targets = targets.to(device)
                masks = masks.to(device)
            else:
                inputs, targets = batch[:2]
                inputs = inputs.to(device)
                targets = targets.to(device)
                masks = None
            
            self.model.zero_grad()
            
            # Forward pass
            if hasattr(self.model, 'forward_with_uncertainty'):
                output = self.model.forward_with_uncertainty(inputs, mask=masks)
                mean, var = output['mean'], output['variance']
                # Use log-likelihood as objective
                loss = -torch.distributions.Normal(mean, var.sqrt()).log_prob(targets).mean()
            else:
                output = self.model(inputs, mask=masks)
                if isinstance(output, dict):
                    mean = output.get('output', output.get('mean'))
                else:
                    mean = output
                loss = F.mse_loss(mean.squeeze(), targets.squeeze())
            
            loss.backward()
            
            # Accumulate squared gradients
            for n, p in self.model.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.data.pow(2)
            
            n_samples += inputs.size(0)
        
        # Normalize
        for n in fisher:
            fisher[n] = fisher[n] / n_samples
        
        # Merge with existing Fisher (for multiple tasks)
        if self.n_tasks > 0:
            for n in fisher:
                self.fisher[n] = (self.fisher[n] * self.n_tasks + fisher[n]) / (self.n_tasks + 1)
        else:
            self.fisher = fisher
        
        # Save optimal parameters
        self.optimal_params = {n: p.data.clone() for n, p in self.model.named_parameters()
                              if p.requires_grad}
        
        self.n_tasks += 1
        logger.info(f"Fisher computation complete. Total tasks: {self.n_tasks}")
    
    def penalty(self) -> Tensor:
        """
        Compute EWC penalty term.
        
        Returns:
            Scalar tensor with EWC regularization loss
        """
        if not self.fisher:
            return torch.tensor(0.0, device=next(self.model.parameters()).device)
        
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        
        for n, p in self.model.named_parameters():
            if p.requires_grad and n in self.fisher:
                # Quadratic penalty weighted by Fisher information
                loss += (self.fisher[n] * (p - self.optimal_params[n]).pow(2)).sum()
        
        return (self.lambda_ewc / 2) * loss
    
    def update_model_reference(self, model: nn.Module):
        """Update the model reference (e.g., after model modification)."""
        self.model = model


class SynapticIntelligence:
    """
    Synaptic Intelligence for online importance estimation.
    
    SI tracks the contribution of each parameter to the loss reduction
    during training, using this as a measure of importance.
    
    Importance is computed as:
    ω_i = Σ_t (∂L/∂θ_i × Δθ_i) / ((Δθ_i)² + ξ)
    
    Where:
    - ∂L/∂θ_i: Gradient
    - Δθ_i: Parameter change
    - ξ: Damping factor for numerical stability
    
    Attributes:
        model: The neural network model
        c: Regularization strength
        xi: Damping factor
        omega: Parameter importance scores
    """
    
    def __init__(
        self,
        model: nn.Module,
        c: float = 0.1,
        xi: float = 1e-3
    ):
        """
        Initialize Synaptic Intelligence.
        
        Args:
            model: The model to apply SI to
            c: Regularization strength
            xi: Damping factor for numerical stability
        """
        self.model = model
        self.c = c
        self.xi = xi
        
        # Initialize tracking variables
        self.omega: Dict[str, Tensor] = {}
        self.prev_params: Dict[str, Tensor] = {}
        self.W: Dict[str, Tensor] = {}  # Accumulated path integral
        
        self._init_tracking()
    
    def _init_tracking(self):
        """Initialize parameter tracking."""
        for n, p in self.model.named_parameters():
            if p.requires_grad:
                self.prev_params[n] = p.data.clone()
                self.W[n] = torch.zeros_like(p)
                if n not in self.omega:
                    self.omega[n] = torch.zeros_like(p)
    
    def update_omega(self):
        """
        Update importance scores after task completion.
        
        Call this after training on each task/sprint to consolidate
        the accumulated importance scores.
        """
        for n, p in self.model.named_parameters():
            if p.requires_grad and n in self.W:
                # Compute parameter change
                delta = p.data - self.prev_params[n]
                
                # Update omega
                self.omega[n] += self.W[n] / (delta.pow(2) + self.xi)
                
                # Reset for next task
                self.W[n] = torch.zeros_like(p)
                self.prev_params[n] = p.data.clone()
    
    def accumulate_gradients(self):
        """
        Accumulate gradient-parameter product during training.
        
        Call this after each backward pass to track parameter contributions.
        """
        for n, p in self.model.named_parameters():
            if p.requires_grad and p.grad is not None:
                # Accumulate: gradient × (current - previous)
                self.W[n] += -p.grad.data * (p.data - self.prev_params[n])
    
    def penalty(self) -> Tensor:
        """
        Compute SI penalty term.
        
        Returns:
            Scalar tensor with SI regularization loss
        """
        loss = torch.tensor(0.0, device=next(self.model.parameters()).device)
        
        for n, p in self.model.named_parameters():
            if p.requires_grad and n in self.omega:
                loss += (self.omega[n] * (p - self.prev_params[n]).pow(2)).sum()
        
        return self.c * loss
    
    def update_model_reference(self, model: nn.Module):
        """Update the model reference."""
        self.model = model
        self._init_tracking()


class ExperienceReplay:
    """
    Experience Replay buffer for rehearsal-based continual learning.
    
    Maintains a buffer of past experiences (sprints) that are replayed
    during training to prevent forgetting.
    
    Uses reservoir sampling to maintain a representative sample
    of all past data with bounded memory.
    
    Attributes:
        capacity: Maximum buffer size
        buffer: Stored experiences
        count: Total number of experiences seen
    """
    
    def __init__(self, capacity: int = 1000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
        """
        self.capacity = capacity
        self.buffer: List[Tuple[Tensor, Tensor, Optional[Tensor]]] = []
        self.count = 0
    
    def add(self, x: Tensor, y: Tensor, mask: Optional[Tensor] = None):
        """
        Add experience to buffer using reservoir sampling.
        
        Args:
            x: Input features
            y: Target values
            mask: Optional mask
        """
        experience = (x.detach().cpu(), y.detach().cpu(), 
                     mask.detach().cpu() if mask is not None else None)
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
        else:
            # Reservoir sampling
            idx = np.random.randint(0, self.count + 1)
            if idx < self.capacity:
                self.buffer[idx] = experience
        
        self.count += 1
    
    def sample(self, batch_size: int) -> Tuple[Tensor, Tensor, Optional[Tensor]]:
        """
        Sample a batch from the buffer.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (inputs, targets, masks)
        """
        if len(self.buffer) == 0:
            raise ValueError("Cannot sample from empty buffer")
        
        batch_size = min(batch_size, len(self.buffer))
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        
        x_batch = torch.stack([self.buffer[i][0] for i in indices])
        y_batch = torch.stack([self.buffer[i][1] for i in indices])
        
        if self.buffer[0][2] is not None:
            mask_batch = torch.stack([self.buffer[i][2] for i in indices])
        else:
            mask_batch = None
        
        return x_batch, y_batch, mask_batch
    
    def __len__(self) -> int:
        return len(self.buffer)
    
    def clear(self):
        """Clear the buffer."""
        self.buffer = []
        self.count = 0


class ContinualLearner:
    """
    Unified continual learning manager for the UA-CLF framework.
    
    Integrates multiple continual learning strategies and provides
    a simple interface for online model updates.
    
    Supports:
    - EWC: For preventing forgetting through Fisher regularization
    - SI: For online importance estimation
    - Replay: For rehearsal-based learning
    - Combined: Use multiple methods together
    
    Usage:
    ```python
    learner = ContinualLearner(model, method='ewc')
    
    # Initial training
    learner.train_task(train_loader, optimizer, epochs=100)
    learner.consolidate()  # Save important weights
    
    # Incremental update
    learner.train_task(new_data_loader, optimizer, epochs=10)
    learner.consolidate()
    ```
    
    Attributes:
        model: The neural network model
        method: Continual learning method(s) to use
        ewc: EWC instance
        si: SI instance
        replay: Experience replay buffer
    """
    
    def __init__(
        self,
        model: nn.Module,
        method: str = 'ewc',  # 'ewc', 'si', 'replay', 'ewc+replay'
        ewc_lambda: float = 5000,
        si_c: float = 0.1,
        replay_capacity: int = 1000,
        device: torch.device = torch.device('cpu')
    ):
        """
        Initialize the continual learner.
        
        Args:
            model: The model to apply continual learning to
            method: Learning method(s) to use
            ewc_lambda: EWC regularization strength
            si_c: SI regularization strength
            replay_capacity: Replay buffer capacity
            device: Computation device
        """
        self.model = model
        self.method = method.lower()
        self.device = device
        
        # Initialize methods based on selection
        self.ewc = None
        self.si = None
        self.replay = None
        
        if 'ewc' in self.method:
            self.ewc = EWC(model, lambda_ewc=ewc_lambda)
        
        if 'si' in self.method:
            self.si = SynapticIntelligence(model, c=si_c)
        
        if 'replay' in self.method:
            self.replay = ExperienceReplay(capacity=replay_capacity)
        
        self.task_count = 0
        self.training_history: List[Dict] = []
    
    def compute_loss(
        self,
        base_loss: Tensor,
        add_regularization: bool = True
    ) -> Tensor:
        """
        Compute total loss including continual learning penalties.
        
        Args:
            base_loss: The task-specific loss
            add_regularization: Whether to add CL regularization
            
        Returns:
            Total loss tensor
        """
        total_loss = base_loss
        
        if add_regularization and self.task_count > 0:
            if self.ewc is not None:
                ewc_penalty = self.ewc.penalty()
                total_loss = total_loss + ewc_penalty
            
            if self.si is not None:
                si_penalty = self.si.penalty()
                total_loss = total_loss + si_penalty
        
        return total_loss
    
    def train_step(
        self,
        inputs: Tensor,
        targets: Tensor,
        masks: Optional[Tensor],
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module
    ) -> Dict[str, float]:
        """
        Perform a single training step with continual learning.
        
        Args:
            inputs: Input batch
            targets: Target batch
            masks: Optional mask batch
            optimizer: Optimizer
            criterion: Loss criterion
            
        Returns:
            Dictionary of loss values
        """
        self.model.train()
        optimizer.zero_grad()
        
        # Forward pass
        if hasattr(self.model, 'forward_with_uncertainty'):
            output = self.model.forward_with_uncertainty(inputs, mask=masks)
            predictions = output['mean']
        else:
            output = self.model(inputs, mask=masks)
            predictions = output if isinstance(output, Tensor) else output.get('output')
        
        # Compute base loss
        base_loss = criterion(predictions.squeeze(), targets.squeeze())
        
        # Add regularization
        total_loss = self.compute_loss(base_loss)
        
        # Backward pass
        total_loss.backward()
        
        # Track gradients for SI
        if self.si is not None:
            self.si.accumulate_gradients()
        
        optimizer.step()
        
        # Add to replay buffer
        if self.replay is not None:
            self.replay.add(inputs, targets, masks)
        
        return {
            'total_loss': total_loss.item(),
            'base_loss': base_loss.item()
        }
    
    def train_task(
        self,
        dataloader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        epochs: int = 10,
        replay_batch_size: int = 32,
        replay_frequency: int = 1
    ) -> List[Dict]:
        """
        Train on a new task/sprint data.
        
        Args:
            dataloader: DataLoader with task data
            optimizer: Optimizer
            criterion: Loss criterion
            epochs: Number of epochs
            replay_batch_size: Batch size for replay
            replay_frequency: How often to do replay (every N batches)
            
        Returns:
            Training history for this task
        """
        logger.info(f"Training task {self.task_count + 1}")
        
        history = []
        
        for epoch in range(epochs):
            epoch_losses = []
            
            for batch_idx, batch in enumerate(dataloader):
                # Unpack batch
                if len(batch) == 3:
                    inputs, targets, masks = batch
                else:
                    inputs, targets = batch[:2]
                    masks = None
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                if masks is not None:
                    masks = masks.to(self.device)
                
                # Training step
                losses = self.train_step(inputs, targets, masks, optimizer, criterion)
                epoch_losses.append(losses['total_loss'])
                
                # Replay from buffer
                if (self.replay is not None and 
                    len(self.replay) > 0 and 
                    batch_idx % replay_frequency == 0):
                    
                    replay_x, replay_y, replay_m = self.replay.sample(replay_batch_size)
                    replay_x = replay_x.to(self.device)
                    replay_y = replay_y.to(self.device)
                    if replay_m is not None:
                        replay_m = replay_m.to(self.device)
                    
                    self.train_step(replay_x, replay_y, replay_m, optimizer, criterion)
            
            avg_loss = np.mean(epoch_losses)
            history.append({'epoch': epoch + 1, 'loss': avg_loss})
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")
        
        self.training_history.extend(history)
        return history
    
    def consolidate(self, dataloader: Optional[DataLoader] = None):
        """
        Consolidate learning after task completion.
        
        For EWC: Computes Fisher information
        For SI: Updates importance scores
        
        Args:
            dataloader: DataLoader for Fisher computation (EWC only)
        """
        logger.info("Consolidating learned knowledge")
        
        if self.ewc is not None and dataloader is not None:
            self.ewc.compute_fisher(dataloader, self.device)
        
        if self.si is not None:
            self.si.update_omega()
        
        self.task_count += 1
    
    def update_single_sample(
        self,
        x: Tensor,
        y: Tensor,
        mask: Optional[Tensor],
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        n_updates: int = 5
    ) -> float:
        """
        Update model with a single new sample (online learning).
        
        Useful for updating after each new sprint observation.
        
        Args:
            x: Single input sample
            y: Single target
            mask: Optional mask
            optimizer: Optimizer
            criterion: Loss criterion
            n_updates: Number of gradient updates
            
        Returns:
            Final loss value
        """
        # Add batch dimension if needed
        if x.dim() == 2:
            x = x.unsqueeze(0)
        if y.dim() == 0:
            y = y.unsqueeze(0)
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)
        
        x = x.to(self.device)
        y = y.to(self.device)
        if mask is not None:
            mask = mask.to(self.device)
        
        final_loss = 0.0
        
        for _ in range(n_updates):
            losses = self.train_step(x, y, mask, optimizer, criterion)
            final_loss = losses['total_loss']
        
        return final_loss
    
    def get_state_dict(self) -> Dict:
        """Get state for saving."""
        state = {
            'task_count': self.task_count,
            'method': self.method,
            'training_history': self.training_history
        }
        
        if self.ewc is not None:
            state['ewc_fisher'] = {k: v.cpu() for k, v in self.ewc.fisher.items()}
            state['ewc_optimal'] = {k: v.cpu() for k, v in self.ewc.optimal_params.items()}
        
        if self.si is not None:
            state['si_omega'] = {k: v.cpu() for k, v in self.si.omega.items()}
        
        return state
    
    def load_state_dict(self, state: Dict):
        """Load state from checkpoint."""
        self.task_count = state['task_count']
        self.training_history = state.get('training_history', [])
        
        if self.ewc is not None and 'ewc_fisher' in state:
            device = next(self.model.parameters()).device
            self.ewc.fisher = {k: v.to(device) for k, v in state['ewc_fisher'].items()}
            self.ewc.optimal_params = {k: v.to(device) for k, v in state['ewc_optimal'].items()}
            self.ewc.n_tasks = self.task_count
        
        if self.si is not None and 'si_omega' in state:
            device = next(self.model.parameters()).device
            self.si.omega = {k: v.to(device) for k, v in state['si_omega'].items()}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create a simple model for testing
    class SimpleModel(nn.Module):
        def __init__(self, input_size, hidden_size, output_size):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, output_size)
            )
        
        def forward(self, x, mask=None):
            return self.net(x)
    
    # Test EWC
    print("Testing EWC...")
    model = SimpleModel(10, 20, 1)
    ewc = EWC(model, lambda_ewc=1000)
    
    # Create dummy data
    x = torch.randn(100, 10)
    y = torch.randn(100, 1)
    dataset = TensorDataset(x, y)
    loader = DataLoader(dataset, batch_size=32)
    
    # Compute Fisher
    ewc.compute_fisher(loader, torch.device('cpu'))
    
    penalty = ewc.penalty()
    print(f"  EWC penalty: {penalty.item():.4f}")
    
    # Test SI
    print("\nTesting Synaptic Intelligence...")
    si = SynapticIntelligence(model, c=0.1)
    
    # Simulate training
    optimizer = torch.optim.Adam(model.parameters())
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        output = model(batch_x)
        loss = F.mse_loss(output, batch_y)
        loss.backward()
        si.accumulate_gradients()
        optimizer.step()
    
    si.update_omega()
    penalty = si.penalty()
    print(f"  SI penalty: {penalty.item():.4f}")
    
    # Test ContinualLearner
    print("\nTesting ContinualLearner...")
    model = SimpleModel(10, 20, 1)
    learner = ContinualLearner(model, method='ewc+replay', ewc_lambda=1000)
    
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.MSELoss()
    
    # Train on task 1
    history = learner.train_task(loader, optimizer, criterion, epochs=5)
    learner.consolidate(loader)
    print(f"  Task 1 final loss: {history[-1]['loss']:.4f}")
    
    # Train on task 2
    x2 = torch.randn(100, 10)
    y2 = torch.randn(100, 1)
    loader2 = DataLoader(TensorDataset(x2, y2), batch_size=32)
    
    history = learner.train_task(loader2, optimizer, criterion, epochs=5)
    learner.consolidate(loader2)
    print(f"  Task 2 final loss: {history[-1]['loss']:.4f}")
    
    print(f"\nTotal tasks learned: {learner.task_count}")
    print(f"Replay buffer size: {len(learner.replay)}")
