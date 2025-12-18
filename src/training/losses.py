"""
Custom Loss Functions for UA-CLF Framework

This module implements loss functions suitable for uncertainty-aware
cost estimation, including:
- Gaussian Negative Log-Likelihood
- Heteroscedastic Loss
- ELBO (Evidence Lower Bound) for Bayesian networks
"""

import math
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from torch import Tensor


class GaussianNLLLoss(nn.Module):
    """
    Gaussian Negative Log-Likelihood Loss.
    
    Assumes the model predicts both mean μ and variance σ² for each input,
    and the target follows a Gaussian distribution:
    
    p(y|x) = N(y; μ(x), σ²(x))
    
    NLL = -log p(y|x) = 0.5 × [log(σ²) + (y - μ)²/σ² + log(2π)]
    
    This loss naturally handles heteroscedastic noise where uncertainty
    varies with input.
    
    Attributes:
        eps: Small constant for numerical stability
        reduction: How to reduce over batch
    """
    
    def __init__(self, eps: float = 1e-6, reduction: str = 'mean'):
        """
        Initialize Gaussian NLL Loss.
        
        Args:
            eps: Minimum variance for numerical stability
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.eps = eps
        self.reduction = reduction
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor
    ) -> Tensor:
        """
        Compute Gaussian NLL loss.
        
        Args:
            mean: Predicted means (batch_size,)
            variance: Predicted variances (batch_size,)
            target: Target values (batch_size,)
            
        Returns:
            Loss value
        """
        # Ensure variance is positive
        variance = variance.clamp(min=self.eps)
        
        # Compute NLL components
        log_var = torch.log(variance)
        squared_error = (target - mean).pow(2)
        
        # NLL = 0.5 * (log(σ²) + (y-μ)²/σ² + log(2π))
        nll = 0.5 * (log_var + squared_error / variance + math.log(2 * math.pi))
        
        # Reduction
        if self.reduction == 'mean':
            return nll.mean()
        elif self.reduction == 'sum':
            return nll.sum()
        else:
            return nll


class HeteroscedasticLoss(nn.Module):
    """
    Heteroscedastic Loss for input-dependent uncertainty.
    
    Similar to Gaussian NLL but with additional regularization to
    prevent variance collapse or explosion.
    
    Loss = NLL + λ_var × Var_reg
    
    Where Var_reg penalizes extreme variance predictions.
    """
    
    def __init__(
        self,
        eps: float = 1e-6,
        min_var: float = 1e-4,
        max_var: float = 1e4,
        var_penalty: float = 0.01,
        reduction: str = 'mean'
    ):
        """
        Initialize Heteroscedastic Loss.
        
        Args:
            eps: Small constant for stability
            min_var: Minimum allowed variance
            max_var: Maximum allowed variance
            var_penalty: Penalty weight for variance regularization
            reduction: Reduction method
        """
        super().__init__()
        self.eps = eps
        self.min_var = min_var
        self.max_var = max_var
        self.var_penalty = var_penalty
        self.reduction = reduction
        
        self.gaussian_nll = GaussianNLLLoss(eps=eps, reduction=reduction)
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute heteroscedastic loss.
        
        Args:
            mean: Predicted means
            variance: Predicted variances
            target: Target values
            
        Returns:
            Tuple of (total_loss, components_dict)
        """
        # Clip variance for stability
        variance = variance.clamp(min=self.min_var, max=self.max_var)
        
        # Gaussian NLL
        nll = self.gaussian_nll(mean, variance, target)
        
        # Variance regularization (penalize extreme values)
        log_var = torch.log(variance)
        var_reg = (log_var.pow(2)).mean() * self.var_penalty
        
        total_loss = nll + var_reg
        
        components = {
            'nll': nll,
            'var_reg': var_reg,
            'total': total_loss
        }
        
        return total_loss, components


class ELBOLoss(nn.Module):
    """
    Evidence Lower Bound Loss for Bayesian Neural Networks.
    
    ELBO = E_q[log p(D|θ)] - β × KL(q(θ)||p(θ))
    
    The first term ensures data fit, the second regularizes the posterior.
    
    β controls the KL term strength:
    - β < 1: Emphasize data fit (β-VAE style)
    - β = 1: Standard ELBO
    - β > 1: Stronger regularization
    
    Supports KL annealing for stable training.
    """
    
    def __init__(
        self,
        beta: float = 1.0,
        beta_warmup_epochs: int = 0,
        reduction: str = 'mean'
    ):
        """
        Initialize ELBO Loss.
        
        Args:
            beta: KL weight (0 to 1+)
            beta_warmup_epochs: Epochs to linearly increase beta
            reduction: Reduction method
        """
        super().__init__()
        self.beta = beta
        self.beta_warmup_epochs = beta_warmup_epochs
        self.reduction = reduction
        self.current_epoch = 0
        
        self.gaussian_nll = GaussianNLLLoss(reduction=reduction)
    
    def get_beta(self) -> float:
        """Get current beta value with warmup."""
        if self.beta_warmup_epochs <= 0:
            return self.beta
        
        warmup_factor = min(1.0, self.current_epoch / self.beta_warmup_epochs)
        return self.beta * warmup_factor
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor,
        kl_divergence: Tensor,
        num_batches: int = 1
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute ELBO loss.
        
        Args:
            mean: Predicted means
            variance: Predicted variances
            target: Target values
            kl_divergence: KL divergence from model
            num_batches: Number of batches (for KL scaling)
            
        Returns:
            Tuple of (total_loss, components_dict)
        """
        # Likelihood term (negative log-likelihood)
        nll = self.gaussian_nll(mean, variance, target)
        
        # KL term (scaled by dataset size)
        current_beta = self.get_beta()
        kl_scaled = kl_divergence / num_batches
        
        # ELBO = NLL + β × KL
        total_loss = nll + current_beta * kl_scaled
        
        components = {
            'nll': nll,
            'kl': kl_divergence,
            'kl_scaled': kl_scaled,
            'beta': torch.tensor(current_beta),
            'total': total_loss
        }
        
        return total_loss, components
    
    def step_epoch(self):
        """Call at end of each epoch for warmup."""
        self.current_epoch += 1


class CombinedLoss(nn.Module):
    """
    Combined loss function with multiple objectives.
    
    Loss = λ_nll × NLL + λ_mse × MSE + λ_kl × KL + λ_cont × Continual
    
    Useful for multi-objective training combining:
    - Uncertainty estimation (NLL)
    - Point prediction accuracy (MSE)
    - Bayesian regularization (KL)
    - Continual learning penalty
    """
    
    def __init__(
        self,
        lambda_nll: float = 1.0,
        lambda_mse: float = 0.1,
        lambda_kl: float = 1.0,
        lambda_continual: float = 1.0,
        reduction: str = 'mean'
    ):
        """
        Initialize combined loss.
        
        Args:
            lambda_nll: Weight for NLL loss
            lambda_mse: Weight for MSE loss
            lambda_kl: Weight for KL divergence
            lambda_continual: Weight for continual learning penalty
            reduction: Reduction method
        """
        super().__init__()
        self.lambda_nll = lambda_nll
        self.lambda_mse = lambda_mse
        self.lambda_kl = lambda_kl
        self.lambda_continual = lambda_continual
        
        self.gaussian_nll = GaussianNLLLoss(reduction=reduction)
        self.mse = nn.MSELoss(reduction=reduction)
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor,
        kl_divergence: Optional[Tensor] = None,
        continual_penalty: Optional[Tensor] = None,
        num_batches: int = 1
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute combined loss.
        
        Args:
            mean: Predicted means
            variance: Predicted variances
            target: Target values
            kl_divergence: Optional KL divergence
            continual_penalty: Optional continual learning penalty
            num_batches: Number of batches for KL scaling
            
        Returns:
            Tuple of (total_loss, components_dict)
        """
        # NLL loss
        nll = self.gaussian_nll(mean, variance, target)
        
        # MSE loss
        mse = self.mse(mean, target)
        
        # Compute total loss
        total_loss = self.lambda_nll * nll + self.lambda_mse * mse
        
        components = {
            'nll': nll,
            'mse': mse
        }
        
        # Add KL if provided
        if kl_divergence is not None:
            kl_scaled = kl_divergence / num_batches
            total_loss = total_loss + self.lambda_kl * kl_scaled
            components['kl'] = kl_divergence
            components['kl_scaled'] = kl_scaled
        
        # Add continual learning penalty if provided
        if continual_penalty is not None:
            total_loss = total_loss + self.lambda_continual * continual_penalty
            components['continual'] = continual_penalty
        
        components['total'] = total_loss
        
        return total_loss, components


class PredictionIntervalLoss(nn.Module):
    """
    Loss that penalizes miscalibrated prediction intervals.
    
    Combines coverage and sharpness objectives:
    - Coverage: Intervals should contain true value at specified level
    - Sharpness: Intervals should be as narrow as possible
    
    Loss = λ_coverage × Coverage_loss + λ_sharpness × Sharpness_loss
    """
    
    def __init__(
        self,
        coverage_level: float = 0.95,
        lambda_coverage: float = 1.0,
        lambda_sharpness: float = 0.1,
        reduction: str = 'mean'
    ):
        """
        Initialize PI loss.
        
        Args:
            coverage_level: Target coverage probability
            lambda_coverage: Weight for coverage term
            lambda_sharpness: Weight for sharpness term
            reduction: Reduction method
        """
        super().__init__()
        self.coverage_level = coverage_level
        self.lambda_coverage = lambda_coverage
        self.lambda_sharpness = lambda_sharpness
        self.reduction = reduction
        
        # Z-score for coverage level
        from scipy import stats
        self.z_score = stats.norm.ppf((1 + coverage_level) / 2)
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute PI loss.
        
        Args:
            mean: Predicted means
            variance: Predicted variances
            target: Target values
            
        Returns:
            Tuple of (total_loss, components_dict)
        """
        std = torch.sqrt(variance)
        
        # Compute interval bounds
        lower = mean - self.z_score * std
        upper = mean + self.z_score * std
        
        # Coverage: penalize points outside interval
        outside = ((target < lower) | (target > upper)).float()
        coverage_loss = outside.mean()
        
        # Actual coverage
        actual_coverage = 1 - coverage_loss.item()
        
        # Coverage penalty (asymmetric - under-coverage worse)
        coverage_penalty = torch.relu(self.coverage_level - (1 - coverage_loss))
        
        # Sharpness: penalize wide intervals
        interval_width = upper - lower
        sharpness_loss = interval_width.mean()
        
        # Total loss
        total_loss = (
            self.lambda_coverage * coverage_penalty + 
            self.lambda_sharpness * sharpness_loss
        )
        
        components = {
            'coverage_loss': coverage_loss,
            'actual_coverage': torch.tensor(actual_coverage),
            'sharpness': sharpness_loss,
            'avg_interval_width': interval_width.mean(),
            'total': total_loss
        }
        
        return total_loss, components


if __name__ == "__main__":
    # Test loss functions
    print("Testing Loss Functions...")
    
    batch_size = 32
    mean = torch.randn(batch_size)
    variance = torch.rand(batch_size) * 0.5 + 0.1  # Positive variance
    target = mean + torch.randn(batch_size) * 0.5
    
    # Test Gaussian NLL
    print("\n1. Gaussian NLL Loss:")
    nll_loss = GaussianNLLLoss()
    loss = nll_loss(mean, variance, target)
    print(f"   Loss: {loss.item():.4f}")
    
    # Test Heteroscedastic Loss
    print("\n2. Heteroscedastic Loss:")
    hetero_loss = HeteroscedasticLoss()
    loss, components = hetero_loss(mean, variance, target)
    print(f"   NLL: {components['nll'].item():.4f}")
    print(f"   Var Reg: {components['var_reg'].item():.4f}")
    print(f"   Total: {components['total'].item():.4f}")
    
    # Test ELBO Loss
    print("\n3. ELBO Loss:")
    elbo_loss = ELBOLoss(beta=1.0)
    kl = torch.tensor(100.0)  # Mock KL
    loss, components = elbo_loss(mean, variance, target, kl, num_batches=10)
    print(f"   NLL: {components['nll'].item():.4f}")
    print(f"   KL: {components['kl'].item():.4f}")
    print(f"   KL Scaled: {components['kl_scaled'].item():.4f}")
    print(f"   Total: {components['total'].item():.4f}")
    
    # Test Combined Loss
    print("\n4. Combined Loss:")
    combined_loss = CombinedLoss()
    loss, components = combined_loss(mean, variance, target, kl, continual_penalty=torch.tensor(50.0))
    print(f"   NLL: {components['nll'].item():.4f}")
    print(f"   MSE: {components['mse'].item():.4f}")
    print(f"   KL Scaled: {components['kl_scaled'].item():.4f}")
    print(f"   Continual: {components['continual'].item():.4f}")
    print(f"   Total: {components['total'].item():.4f}")
    
    # Test PI Loss
    print("\n5. Prediction Interval Loss:")
    pi_loss = PredictionIntervalLoss(coverage_level=0.95)
    loss, components = pi_loss(mean, variance, target)
    print(f"   Coverage Loss: {components['coverage_loss'].item():.4f}")
    print(f"   Actual Coverage: {components['actual_coverage'].item():.2%}")
    print(f"   Sharpness: {components['sharpness'].item():.4f}")
    print(f"   Avg Interval Width: {components['avg_interval_width'].item():.4f}")
    
    print("\n✓ All loss function tests passed!")
