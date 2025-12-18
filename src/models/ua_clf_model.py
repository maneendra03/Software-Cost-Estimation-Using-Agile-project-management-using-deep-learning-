"""
UA-CLF: Uncertainty-Aware Continual Learning Framework

This is the main integrated model that combines all components:
1. Temporal Model (LSTM-based sprint sequence learning)
2. Bayesian Uncertainty Estimation (confidence intervals)
3. Continual Learning (incremental updates without forgetting)
4. Cost Drift Detection (anomaly and drift monitoring)

Architecture Diagram (Textual):
==============================

┌─────────────────────────────────────────────────────────────────────┐
│                         UA-CLF Framework                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Sprint Sequence: [S₁, S₂, ..., Sₜ]                                │
│         │                                                           │
│         ▼                                                           │
│  ┌──────────────────┐                                              │
│  │  Input Projection │                                              │
│  │  + Positional Enc │                                              │
│  └────────┬─────────┘                                              │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────┐    ┌────────────────────┐                    │
│  │  Temporal Model   │    │  Continual Learner │                    │
│  │  (LSTM Encoder)   │◄───┤  (EWC/SI/Replay)   │                    │
│  └────────┬─────────┘    └────────────────────┘                    │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────┐                                              │
│  │ Attention Layer   │                                              │
│  └────────┬─────────┘                                              │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────┐                                              │
│  │  Bayesian Head    │                                              │
│  │  (Uncertainty)    │                                              │
│  └────────┬─────────┘                                              │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────┐    ┌────────────────────┐                    │
│  │  Output Layer     │───►│  Drift Detector    │                    │
│  │  (μ, σ²)          │    │  (ADWIN/PH)        │                    │
│  └────────┬─────────┘    └────────────────────┘                    │
│           │                                                         │
│           ▼                                                         │
│  ┌──────────────────────────────────────┐                          │
│  │  Predictions with Confidence Intervals│                          │
│  │  Cost: μ ± z×σ                        │                          │
│  │  Risk Score: [0-1]                    │                          │
│  │  Drift Alert: Yes/No                  │                          │
│  └──────────────────────────────────────┘                          │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

Mathematical Formulation:
========================
Given sprint sequence X = {x₁, x₂, ..., xₜ}, we compute:

1. Temporal encoding: h = LSTM(X)
2. Context with attention: c = Attention(h)
3. Bayesian prediction: 
   - μ = f_μ(c; W_μ), W_μ ~ q(W_μ)
   - σ² = softplus(f_σ(c; W_σ))
4. Confidence interval: [μ - z_{α/2}×σ, μ + z_{α/2}×σ]

Loss function (ELBO):
L = E_q[log p(y|x,W)] - β×KL(q(W)||p(W))

Where:
- q(W): Variational posterior over weights
- p(W): Prior over weights (N(0, σ²I))
- β: KL annealing factor
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
import numpy as np

from .temporal_model import TemporalCostModel
from .bayesian_layer import BayesianLinear, UncertaintyHead, compute_prediction_interval
from .continual_learner import ContinualLearner, EWC, SynapticIntelligence
from .drift_detector import CostDriftDetector, DriftAlert

logger = logging.getLogger(__name__)


class UACLF(nn.Module):
    """
    Uncertainty-Aware Continual Learning Framework for Agile Cost Estimation.
    
    This model integrates:
    - Temporal learning for capturing sprint-wise cost evolution
    - Bayesian uncertainty estimation for confidence intervals
    - Continual learning for incremental updates
    - Drift detection for risk monitoring
    
    The model can operate in two modes:
    1. Offline: Standard batch training on historical data
    2. Online: Incremental updates after each sprint
    
    Attributes:
        temporal_model: LSTM-based sequence encoder
        uncertainty_head: Bayesian output layer
        continual_learner: EWC/SI/Replay learning manager
        drift_detector: Cost drift and anomaly detector
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        output_size: int = 32,
        dropout: float = 0.2,
        bidirectional: bool = False,
        use_attention: bool = True,
        # Bayesian parameters
        bayesian: bool = True,
        prior_sigma: float = 0.1,
        num_mc_samples: int = 50,
        # Continual learning parameters
        continual_method: str = 'ewc',
        ewc_lambda: float = 5000,
        si_c: float = 0.1,
        replay_capacity: int = 1000,
        # Drift detection parameters
        drift_delta: float = 0.05,
        drift_sensitivity: float = 0.1
    ):
        """
        Initialize UA-CLF model.
        
        Args:
            input_size: Number of input features per sprint
            hidden_size: Hidden size for temporal model
            num_layers: Number of LSTM layers
            output_size: Output size of temporal encoder
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
            use_attention: Use attention mechanism
            bayesian: Use Bayesian uncertainty estimation
            prior_sigma: Prior sigma for Bayesian layers
            num_mc_samples: Monte Carlo samples for uncertainty
            continual_method: Continual learning method
            ewc_lambda: EWC regularization strength
            si_c: SI regularization strength
            replay_capacity: Replay buffer capacity
            drift_delta: Drift detection sensitivity
            drift_sensitivity: Alert threshold sensitivity
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.bayesian = bayesian
        self.num_mc_samples = num_mc_samples
        
        # Temporal model for sequence encoding
        self.temporal_model = TemporalCostModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            output_size=output_size,
            dropout=dropout,
            bidirectional=bidirectional,
            use_attention=use_attention
        )
        
        # Uncertainty estimation head
        self.uncertainty_head = UncertaintyHead(
            input_size=output_size,
            hidden_sizes=(32, 16),
            bayesian=bayesian,
            prior_sigma=prior_sigma
        )
        
        # Drift detector (not a nn.Module, just a utility)
        self.drift_detector = CostDriftDetector(
            delta=drift_delta,
            sensitivity=drift_sensitivity,
            metrics=['prediction_error', 'effort_variance', 'velocity']
        )
        
        # Store continual learning config (learner is created separately)
        self.continual_config = {
            'method': continual_method,
            'ewc_lambda': ewc_lambda,
            'si_c': si_c,
            'replay_capacity': replay_capacity
        }
        
        self._continual_learner: Optional[ContinualLearner] = None
        
        # Training state
        self.training_mode = 'offline'  # 'offline' or 'online'
        self.sprint_count = 0
    
    @property
    def continual_learner(self) -> ContinualLearner:
        """Get or create continual learner."""
        if self._continual_learner is None:
            device = next(self.parameters()).device
            self._continual_learner = ContinualLearner(
                model=self,
                method=self.continual_config['method'],
                ewc_lambda=self.continual_config['ewc_lambda'],
                si_c=self.continual_config['si_c'],
                replay_capacity=self.continual_config['replay_capacity'],
                device=device
            )
        return self._continual_learner
    
    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        sample: bool = True
    ) -> Dict[str, Tensor]:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_size)
            mask: Boolean mask (batch_size, seq_len)
            sample: Whether to sample from Bayesian layers
            
        Returns:
            Dictionary containing:
            - 'mean': Predicted cost mean
            - 'variance': Predicted variance
            - 'hidden': Hidden representations
        """
        # Temporal encoding
        temporal_output = self.temporal_model(x, mask=mask)
        context = temporal_output['output']
        
        # Uncertainty estimation
        mean, variance = self.uncertainty_head(context, sample=sample)
        
        return {
            'mean': mean,
            'variance': variance,
            'context': context,
            'hidden': temporal_output.get('hidden')
        }
    
    def forward_with_uncertainty(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        n_samples: Optional[int] = None
    ) -> Dict[str, Tensor]:
        """
        Forward pass with Monte Carlo uncertainty estimation.
        
        Performs multiple forward passes with different weight samples
        to estimate both aleatoric and epistemic uncertainty.
        
        Total uncertainty = Aleatoric + Epistemic
        - Aleatoric: Predicted variance (inherent data uncertainty)
        - Epistemic: Variance of means (model uncertainty)
        
        Args:
            x: Input tensor
            mask: Optional mask
            n_samples: Number of MC samples (default: self.num_mc_samples)
            
        Returns:
            Dictionary with mean, aleatoric, epistemic, and total variance
        """
        n_samples = n_samples or self.num_mc_samples
        
        if not self.bayesian:
            # Deterministic forward
            output = self.forward(x, mask=mask, sample=False)
            return {
                'mean': output['mean'],
                'variance': output['variance'],
                'aleatoric': output['variance'],
                'epistemic': torch.zeros_like(output['variance']),
                'context': output['context']
            }
        
        # Collect MC samples
        means = []
        variances = []
        
        for _ in range(n_samples):
            output = self.forward(x, mask=mask, sample=True)
            means.append(output['mean'])
            variances.append(output['variance'])
        
        means = torch.stack(means)  # (n_samples, batch_size)
        variances = torch.stack(variances)
        
        # Compute uncertainty decomposition
        # Mean prediction
        mean_pred = means.mean(dim=0)
        
        # Aleatoric uncertainty: E[σ²] (average predicted variance)
        aleatoric = variances.mean(dim=0)
        
        # Epistemic uncertainty: Var[μ] (variance of means)
        epistemic = means.var(dim=0)
        
        # Total uncertainty
        total_variance = aleatoric + epistemic
        
        return {
            'mean': mean_pred,
            'variance': total_variance,
            'aleatoric': aleatoric,
            'epistemic': epistemic,
            'context': output['context']
        }
    
    def predict(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        confidence: float = 0.95,
        return_components: bool = False
    ) -> Dict[str, Any]:
        """
        Make predictions with confidence intervals.
        
        Args:
            x: Input tensor
            mask: Optional mask
            confidence: Confidence level for intervals
            return_components: Return uncertainty components
            
        Returns:
            Dictionary with predictions, intervals, and optional components
        """
        self.eval()
        
        with torch.no_grad():
            output = self.forward_with_uncertainty(x, mask=mask)
            
            mean = output['mean']
            variance = output['variance']
            
            # Compute confidence intervals
            lower, upper = compute_prediction_interval(mean, variance, confidence)
            
            result = {
                'prediction': mean,
                'confidence_interval': (lower, upper),
                'uncertainty': torch.sqrt(variance),
                'confidence_level': confidence
            }
            
            if return_components:
                result['aleatoric'] = torch.sqrt(output['aleatoric'])
                result['epistemic'] = torch.sqrt(output['epistemic'])
            
            return result
    
    def kl_divergence(self) -> Tensor:
        """
        Compute total KL divergence for all Bayesian layers.
        
        Returns:
            Scalar KL divergence
        """
        if not self.bayesian:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        
        kl = self.uncertainty_head.kl_divergence()
        
        return kl
    
    def update_drift_detector(
        self,
        predicted: Tensor,
        actual: Tensor,
        sprint_data: Optional[Dict] = None
    ) -> List[DriftAlert]:
        """
        Update drift detector with new observations.
        
        Args:
            predicted: Predicted values
            actual: Actual values
            sprint_data: Optional additional sprint metrics
            
        Returns:
            List of any drift alerts generated
        """
        alerts = []
        
        # Process prediction errors
        predicted_np = predicted.detach().cpu().numpy()
        actual_np = actual.detach().cpu().numpy()
        
        for pred, act in zip(predicted_np.flatten(), actual_np.flatten()):
            alert = self.drift_detector.add_prediction_error(pred, act)
            if alert:
                alerts.append(alert)
        
        # Process sprint data if provided
        if sprint_data:
            sprint_alerts = self.drift_detector.add_sprint_data(sprint_data)
            alerts.extend(sprint_alerts)
        
        self.sprint_count += len(predicted_np.flatten())
        
        return alerts
    
    def online_update(
        self,
        x: Tensor,
        y: Tensor,
        mask: Optional[Tensor] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        criterion: Optional[nn.Module] = None,
        n_updates: int = 5
    ) -> Dict[str, Any]:
        """
        Perform online update with new sprint data.
        
        This is the main interface for continual learning updates.
        
        Args:
            x: New sprint features
            y: Actual cost
            mask: Optional mask
            optimizer: Optimizer (created if None)
            criterion: Loss criterion (created if None)
            n_updates: Number of gradient updates
            
        Returns:
            Dictionary with update results
        """
        self.training_mode = 'online'
        device = next(self.parameters()).device
        
        x = x.to(device)
        y = y.to(device)
        if mask is not None:
            mask = mask.to(device)
        
        # Create optimizer if needed
        if optimizer is None:
            optimizer = torch.optim.Adam(self.parameters(), lr=0.0001)
        
        # Create criterion if needed
        if criterion is None:
            criterion = nn.MSELoss()
        
        # Get prediction before update (for drift detection)
        with torch.no_grad():
            pre_update_pred = self.forward(x, mask=mask, sample=False)['mean']
        
        # Perform continual learning update
        loss = self.continual_learner.update_single_sample(
            x, y, mask, optimizer, criterion, n_updates
        )
        
        # Get prediction after update
        with torch.no_grad():
            post_update_pred = self.forward(x, mask=mask, sample=False)['mean']
        
        # Update drift detector
        alerts = self.update_drift_detector(post_update_pred, y)
        
        return {
            'loss': loss,
            'pre_update_prediction': pre_update_pred,
            'post_update_prediction': post_update_pred,
            'actual': y,
            'drift_alerts': alerts,
            'risk_score': self.drift_detector.compute_risk_score()
        }
    
    def get_risk_assessment(self) -> Dict[str, Any]:
        """
        Get current risk assessment.
        
        Returns:
            Dictionary with risk metrics and alerts
        """
        summary = self.drift_detector.get_drift_summary()
        
        risk_level = 'low'
        if summary['risk_score'] > 0.7:
            risk_level = 'critical'
        elif summary['risk_score'] > 0.5:
            risk_level = 'high'
        elif summary['risk_score'] > 0.3:
            risk_level = 'medium'
        
        return {
            'risk_score': summary['risk_score'],
            'risk_level': risk_level,
            'total_alerts': summary['total_alerts'],
            'sprints_processed': self.sprint_count,
            'recent_alerts': summary['recent_alerts'],
            'metrics_status': summary['metrics_status']
        }
    
    def consolidate_knowledge(self, dataloader: Optional[Any] = None):
        """
        Consolidate learned knowledge after a training phase.
        
        For EWC: Computes Fisher information
        For SI: Updates importance scores
        
        Args:
            dataloader: Optional dataloader for Fisher computation
        """
        self.continual_learner.consolidate(dataloader)
        logger.info(f"Knowledge consolidated. Total tasks: {self.continual_learner.task_count}")
    
    def save_checkpoint(self, filepath: str):
        """
        Save model checkpoint including continual learning state.
        
        Args:
            filepath: Path to save checkpoint
        """
        checkpoint = {
            'model_state_dict': self.state_dict(),
            'config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'bayesian': self.bayesian,
                'num_mc_samples': self.num_mc_samples,
                'continual_config': self.continual_config
            },
            'sprint_count': self.sprint_count,
            'training_mode': self.training_mode
        }
        
        if self._continual_learner is not None:
            checkpoint['continual_learner_state'] = self.continual_learner.get_state_dict()
        
        torch.save(checkpoint, filepath)
        logger.info(f"Checkpoint saved to {filepath}")
    
    @classmethod
    def load_checkpoint(cls, filepath: str, device: torch.device = None) -> 'UACLF':
        """
        Load model from checkpoint.
        
        Args:
            filepath: Path to checkpoint
            device: Device to load model to
            
        Returns:
            Loaded UACLF model
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        checkpoint = torch.load(filepath, map_location=device)
        config = checkpoint['config']
        
        model = cls(
            input_size=config['input_size'],
            hidden_size=config['hidden_size'],
            bayesian=config['bayesian'],
            num_mc_samples=config['num_mc_samples'],
            **config['continual_config']
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.sprint_count = checkpoint['sprint_count']
        model.training_mode = checkpoint['training_mode']
        
        if 'continual_learner_state' in checkpoint:
            model.continual_learner.load_state_dict(checkpoint['continual_learner_state'])
        
        model.to(device)
        logger.info(f"Model loaded from {filepath}")
        
        return model


class ELBOLoss(nn.Module):
    """
    Evidence Lower Bound loss for Bayesian neural networks.
    
    ELBO = E_q[log p(D|θ)] - β×KL(q(θ)||p(θ))
    
    Where:
    - First term: Data likelihood (reconstruction)
    - Second term: KL divergence (regularization)
    - β: Annealing factor for KL term
    
    For regression with Gaussian likelihood:
    log p(y|x,θ) = -0.5 × [(y-μ)²/σ² + log(σ²) + log(2π)]
    """
    
    def __init__(
        self,
        model: UACLF,
        beta: float = 1.0,
        reduction: str = 'mean'
    ):
        """
        Initialize ELBO loss.
        
        Args:
            model: The UACLF model
            beta: KL annealing factor
            reduction: Loss reduction method
        """
        super().__init__()
        self.model = model
        self.beta = beta
        self.reduction = reduction
    
    def forward(
        self,
        mean: Tensor,
        variance: Tensor,
        target: Tensor,
        num_batches: int = 1
    ) -> Tuple[Tensor, Dict[str, Tensor]]:
        """
        Compute ELBO loss.
        
        Args:
            mean: Predicted means
            variance: Predicted variances
            target: Target values
            num_batches: Number of batches (for KL scaling)
            
        Returns:
            Total loss and dictionary of components
        """
        # Gaussian negative log-likelihood
        nll = 0.5 * (
            torch.log(variance) + 
            (target - mean).pow(2) / variance + 
            math.log(2 * math.pi)
        )
        
        if self.reduction == 'mean':
            nll = nll.mean()
        elif self.reduction == 'sum':
            nll = nll.sum()
        
        # KL divergence
        kl = self.model.kl_divergence()
        
        # Scale KL by number of batches (following weight by dataset size)
        kl_scaled = kl / num_batches
        
        # Total loss
        total_loss = nll + self.beta * kl_scaled
        
        return total_loss, {
            'nll': nll,
            'kl': kl,
            'kl_scaled': kl_scaled,
            'total': total_loss
        }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    print("Testing UACLF Model...")
    
    # Model configuration
    input_size = 20
    batch_size = 16
    seq_len = 10
    
    # Create model
    model = UACLF(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=32,
        bayesian=True,
        continual_method='ewc'
    )
    
    print(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test forward pass
    x = torch.randn(batch_size, seq_len, input_size)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    
    # Vary sequence lengths
    for i in range(batch_size):
        valid_len = torch.randint(5, seq_len + 1, (1,)).item()
        mask[i, valid_len:] = False
    
    # Forward pass
    output = model(x, mask=mask)
    print(f"\nForward pass:")
    print(f"  Mean shape: {output['mean'].shape}")
    print(f"  Variance shape: {output['variance'].shape}")
    
    # Forward with uncertainty
    output_unc = model.forward_with_uncertainty(x, mask=mask, n_samples=20)
    print(f"\nForward with uncertainty (20 MC samples):")
    print(f"  Mean: {output_unc['mean'].mean():.3f}")
    print(f"  Aleatoric uncertainty: {output_unc['aleatoric'].mean():.4f}")
    print(f"  Epistemic uncertainty: {output_unc['epistemic'].mean():.4f}")
    
    # Prediction with confidence intervals
    pred = model.predict(x, mask=mask, confidence=0.95, return_components=True)
    print(f"\nPrediction with 95% CI:")
    print(f"  Prediction mean: {pred['prediction'].mean():.3f}")
    ci_lower, ci_upper = pred['confidence_interval']
    print(f"  CI width (avg): {(ci_upper - ci_lower).mean():.3f}")
    
    # Test ELBO loss
    target = torch.randn(batch_size)
    elbo_loss = ELBOLoss(model, beta=1.0)
    loss, components = elbo_loss(output['mean'], output['variance'], target)
    print(f"\nELBO Loss:")
    print(f"  NLL: {components['nll']:.4f}")
    print(f"  KL: {components['kl']:.4f}")
    print(f"  Total: {components['total']:.4f}")
    
    # Test online update
    print("\nTesting online update...")
    x_new = torch.randn(1, seq_len, input_size)
    y_new = torch.tensor([100.0])
    mask_new = torch.ones(1, seq_len, dtype=torch.bool)
    
    update_result = model.online_update(x_new, y_new, mask_new, n_updates=3)
    print(f"  Update loss: {update_result['loss']:.4f}")
    print(f"  Risk score: {update_result['risk_score']:.3f}")
    
    # Risk assessment
    risk = model.get_risk_assessment()
    print(f"\nRisk Assessment:")
    print(f"  Risk level: {risk['risk_level']}")
    print(f"  Risk score: {risk['risk_score']:.3f}")
    print(f"  Sprints processed: {risk['sprints_processed']}")
    
    # Test checkpoint save/load
    print("\nTesting checkpoint...")
    model.save_checkpoint('/tmp/uaclf_test.pt')
    loaded_model = UACLF.load_checkpoint('/tmp/uaclf_test.pt')
    print("  Checkpoint save/load successful!")
    
    print("\n✓ All UACLF tests passed!")
