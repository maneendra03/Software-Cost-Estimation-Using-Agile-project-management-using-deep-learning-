"""
Bayesian Neural Network Layers for UA-CLF Framework

This module implements Bayesian neural network layers that provide
uncertainty quantification for cost predictions. Instead of point
estimates for weights, Bayesian layers maintain probability distributions,
enabling principled uncertainty estimation.

Mathematical Foundation:
-----------------------
Standard neural network: y = Wx + b (deterministic)
Bayesian neural network: y ~ p(y|x, θ), θ ~ p(θ|D)

We use variational inference to approximate the posterior p(θ|D):
- Prior: p(θ) = N(0, σ²I)
- Variational posterior: q(θ) = N(μ, diag(σ²))
- Evidence Lower Bound (ELBO): E_q[log p(D|θ)] - KL(q(θ)||p(θ))

The KL divergence term acts as a regularizer, preventing overfitting
while the expectation term ensures good fit to data.

Key Benefits for Cost Estimation:
- Provides confidence intervals, not just point estimates
- Captures epistemic uncertainty (model uncertainty)
- Naturally handles out-of-distribution inputs
- Enables risk-aware decision making
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class BayesianLinear(nn.Module):
    """
    Bayesian Linear Layer using local reparameterization trick.
    
    This layer maintains a distribution over weights rather than
    point estimates. During forward pass, weights are sampled from
    the variational posterior, enabling uncertainty propagation.
    
    Weight parameterization:
    - μ_w: Mean of weight distribution
    - ρ_w: Unconstrained parameter, σ_w = log(1 + exp(ρ_w))
    
    The local reparameterization trick samples activations directly
    rather than weights, reducing gradient variance:
    
    h = μ_W x + ε ⊙ sqrt(σ²_W x²), ε ~ N(0, I)
    
    Attributes:
        in_features: Size of input features
        out_features: Size of output features
        prior_mu: Prior mean (typically 0)
        prior_sigma: Prior standard deviation
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        prior_mu: float = 0.0,
        prior_sigma: float = 0.1,
        posterior_mu_init: float = 0.0,
        posterior_rho_init: float = -3.0,
        bias: bool = True
    ):
        """
        Initialize Bayesian Linear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features
            prior_mu: Prior mean for weights
            prior_sigma: Prior standard deviation for weights
            posterior_mu_init: Initial mean for posterior
            posterior_rho_init: Initial rho for posterior (determines initial uncertainty)
            bias: Whether to include bias term
        """
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self.prior_mu = prior_mu
        self.prior_sigma = prior_sigma
        self.use_bias = bias
        
        # Weight parameters (mean and rho for variance)
        self.weight_mu = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        self.weight_rho = nn.Parameter(
            torch.empty(out_features, in_features)
        )
        
        # Bias parameters
        if bias:
            self.bias_mu = nn.Parameter(torch.empty(out_features))
            self.bias_rho = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias_mu', None)
            self.register_parameter('bias_rho', None)
        
        # Initialize parameters
        self._init_parameters(posterior_mu_init, posterior_rho_init)
        
        # Register buffer for prior parameters (not trainable)
        self.register_buffer('prior_weight_mu', torch.full((out_features, in_features), prior_mu))
        self.register_buffer('prior_weight_sigma', torch.full((out_features, in_features), prior_sigma))
        
    def _init_parameters(self, mu_init: float, rho_init: float):
        """Initialize weight parameters."""
        # Xavier-like initialization for means
        std = 1.0 / math.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-std, std)
        self.weight_rho.data.fill_(rho_init)
        
        if self.use_bias:
            self.bias_mu.data.uniform_(-std, std)
            self.bias_rho.data.fill_(rho_init)
    
    def _rho_to_sigma(self, rho: Tensor) -> Tensor:
        """Convert rho to sigma using softplus: σ = log(1 + exp(ρ))"""
        return F.softplus(rho)
    
    def forward(self, x: Tensor, sample: bool = True) -> Tensor:
        """
        Forward pass with weight sampling.
        
        Args:
            x: Input tensor of shape (batch_size, in_features)
            sample: If True, sample weights; if False, use mean weights
            
        Returns:
            Output tensor of shape (batch_size, out_features)
        """
        if sample:
            # Sample weights using reparameterization trick
            weight_sigma = self._rho_to_sigma(self.weight_rho)
            weight = self.weight_mu + weight_sigma * torch.randn_like(weight_sigma)
            
            if self.use_bias:
                bias_sigma = self._rho_to_sigma(self.bias_rho)
                bias = self.bias_mu + bias_sigma * torch.randn_like(bias_sigma)
            else:
                bias = None
        else:
            # Use mean weights (deterministic)
            weight = self.weight_mu
            bias = self.bias_mu if self.use_bias else None
        
        return F.linear(x, weight, bias)
    
    def kl_divergence(self) -> Tensor:
        """
        Compute KL divergence between posterior and prior.
        
        KL(q||p) = ∫ q(θ) log(q(θ)/p(θ)) dθ
        
        For Gaussians:
        KL(N(μ₁,σ₁²)||N(μ₂,σ₂²)) = log(σ₂/σ₁) + (σ₁² + (μ₁-μ₂)²)/(2σ₂²) - 1/2
        
        Returns:
            Scalar tensor with KL divergence
        """
        weight_sigma = self._rho_to_sigma(self.weight_rho)
        
        # KL for weights
        kl_weight = self._kl_gaussian(
            self.weight_mu, weight_sigma,
            self.prior_weight_mu, self.prior_weight_sigma
        )
        
        kl = kl_weight.sum()
        
        # KL for bias
        if self.use_bias:
            bias_sigma = self._rho_to_sigma(self.bias_rho)
            kl_bias = self._kl_gaussian(
                self.bias_mu, bias_sigma,
                torch.zeros_like(self.bias_mu), 
                torch.full_like(self.bias_mu, self.prior_sigma)
            )
            kl = kl + kl_bias.sum()
        
        return kl
    
    def _kl_gaussian(
        self, 
        mu_q: Tensor, sigma_q: Tensor,
        mu_p: Tensor, sigma_p: Tensor
    ) -> Tensor:
        """Compute KL divergence between two Gaussians."""
        var_ratio = (sigma_q / sigma_p).pow(2)
        diff = (mu_q - mu_p).pow(2) / sigma_p.pow(2)
        return 0.5 * (var_ratio + diff - 1 - var_ratio.log())
    
    def extra_repr(self) -> str:
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.use_bias}'


class BayesianLSTM(nn.Module):
    """
    Bayesian LSTM layer with uncertainty estimation.
    
    This implements an LSTM where the weights are treated as random
    variables with learned distributions. This enables capturing
    epistemic uncertainty in sequential predictions.
    
    The LSTM equations with Bayesian weights:
    - i_t = σ(W_ii·x_t + W_hi·h_{t-1} + b_i)  [input gate]
    - f_t = σ(W_if·x_t + W_hf·h_{t-1} + b_f)  [forget gate]
    - g_t = tanh(W_ig·x_t + W_hg·h_{t-1} + b_g)  [cell candidate]
    - o_t = σ(W_io·x_t + W_ho·h_{t-1} + b_o)  [output gate]
    - c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t  [cell state]
    - h_t = o_t ⊙ tanh(c_t)  [hidden state]
    
    Where all W matrices are sampled from variational posteriors.
    
    Attributes:
        input_size: Size of input at each timestep
        hidden_size: Size of hidden state
        num_layers: Number of stacked LSTM layers
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        dropout: float = 0.0,
        bidirectional: bool = False,
        prior_sigma: float = 0.1
    ):
        """
        Initialize Bayesian LSTM.
        
        Args:
            input_size: Number of input features per timestep
            hidden_size: Number of hidden units
            num_layers: Number of stacked LSTM layers
            bias: Whether to use bias
            dropout: Dropout probability between layers
            bidirectional: Whether to use bidirectional LSTM
            prior_sigma: Prior standard deviation for weights
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.prior_sigma = prior_sigma
        
        # Create Bayesian linear layers for each LSTM layer
        self.bayesian_layers = nn.ModuleList()
        
        for layer in range(num_layers):
            for direction in range(self.num_directions):
                layer_input_size = input_size if layer == 0 else hidden_size * self.num_directions
                
                # Input-hidden weights (for all 4 gates: i, f, g, o)
                ih = BayesianLinear(
                    layer_input_size, 4 * hidden_size,
                    prior_sigma=prior_sigma, bias=bias
                )
                # Hidden-hidden weights
                hh = BayesianLinear(
                    hidden_size, 4 * hidden_size,
                    prior_sigma=prior_sigma, bias=bias
                )
                
                self.bayesian_layers.append(ih)
                self.bayesian_layers.append(hh)
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
    def forward(
        self, 
        x: Tensor,
        hx: Optional[Tuple[Tensor, Tensor]] = None,
        sample: bool = True
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Forward pass through Bayesian LSTM.
        
        Args:
            x: Input tensor of shape (seq_len, batch_size, input_size)
            hx: Initial hidden state tuple (h_0, c_0)
            sample: Whether to sample weights
            
        Returns:
            output: Tensor of shape (seq_len, batch_size, hidden_size * num_directions)
            (h_n, c_n): Final hidden state tuple
        """
        batch_size = x.size(1)
        seq_len = x.size(0)
        
        # Initialize hidden state if not provided
        if hx is None:
            h_0 = torch.zeros(
                self.num_layers * self.num_directions,
                batch_size, self.hidden_size,
                device=x.device, dtype=x.dtype
            )
            c_0 = torch.zeros_like(h_0)
            hx = (h_0, c_0)
        
        h_n_list = []
        c_n_list = []
        
        layer_input = x
        
        for layer in range(self.num_layers):
            outputs_forward = []
            outputs_backward = []
            
            for direction in range(self.num_directions):
                layer_idx = layer * self.num_directions * 2 + direction * 2
                ih = self.bayesian_layers[layer_idx]
                hh = self.bayesian_layers[layer_idx + 1]
                
                # Get initial hidden state for this layer/direction
                state_idx = layer * self.num_directions + direction
                h_t = hx[0][state_idx]
                c_t = hx[1][state_idx]
                
                # Process sequence
                if direction == 0:
                    time_steps = range(seq_len)
                else:
                    time_steps = range(seq_len - 1, -1, -1)
                
                outputs = []
                for t in time_steps:
                    x_t = layer_input[t]
                    
                    # Compute all gates at once
                    gates_ih = ih(x_t, sample=sample)
                    gates_hh = hh(h_t, sample=sample)
                    gates = gates_ih + gates_hh
                    
                    # Split into individual gates
                    i_t = torch.sigmoid(gates[:, :self.hidden_size])
                    f_t = torch.sigmoid(gates[:, self.hidden_size:2*self.hidden_size])
                    g_t = torch.tanh(gates[:, 2*self.hidden_size:3*self.hidden_size])
                    o_t = torch.sigmoid(gates[:, 3*self.hidden_size:])
                    
                    # Update cell and hidden state
                    c_t = f_t * c_t + i_t * g_t
                    h_t = o_t * torch.tanh(c_t)
                    
                    outputs.append(h_t)
                
                # Reverse outputs for backward direction
                if direction == 1:
                    outputs = outputs[::-1]
                
                if direction == 0:
                    outputs_forward = outputs
                else:
                    outputs_backward = outputs
                
                h_n_list.append(h_t)
                c_n_list.append(c_t)
            
            # Combine forward and backward outputs
            if self.bidirectional:
                layer_output = torch.stack([
                    torch.cat([outputs_forward[t], outputs_backward[t]], dim=-1)
                    for t in range(seq_len)
                ])
            else:
                layer_output = torch.stack(outputs_forward)
            
            # Apply dropout between layers (not after last layer)
            if layer < self.num_layers - 1:
                layer_output = self.dropout(layer_output)
            
            layer_input = layer_output
        
        # Stack hidden states
        h_n = torch.stack(h_n_list)
        c_n = torch.stack(c_n_list)
        
        return layer_output, (h_n, c_n)
    
    def kl_divergence(self) -> Tensor:
        """Compute total KL divergence for all Bayesian layers."""
        kl = torch.tensor(0.0, device=next(self.parameters()).device)
        for layer in self.bayesian_layers:
            kl = kl + layer.kl_divergence()
        return kl


class UncertaintyHead(nn.Module):
    """
    Output head for uncertainty estimation.
    
    Produces both mean prediction and variance (uncertainty) estimate.
    Implements heteroscedastic uncertainty where the model learns to
    predict different uncertainty levels for different inputs.
    
    Output: (μ, σ²) where:
    - μ: Predicted mean cost
    - σ²: Predicted variance (uncertainty)
    
    This enables:
    1. Input-dependent uncertainty (heteroscedastic)
    2. Calibrated confidence intervals
    3. Risk-aware decision making
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_sizes: Tuple[int, ...] = (32, 16),
        activation: str = 'relu',
        min_variance: float = 1e-6,
        bayesian: bool = True,
        prior_sigma: float = 0.1
    ):
        """
        Initialize uncertainty head.
        
        Args:
            input_size: Size of input features
            hidden_sizes: Sizes of hidden layers
            activation: Activation function ('relu', 'tanh', 'elu')
            min_variance: Minimum variance to ensure numerical stability
            bayesian: Whether to use Bayesian layers
            prior_sigma: Prior sigma for Bayesian layers
        """
        super().__init__()
        
        self.min_variance = min_variance
        self.bayesian = bayesian
        
        # Select activation
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'elu': nn.ELU(),
            'gelu': nn.GELU()
        }
        self.activation = activations.get(activation, nn.ReLU())
        
        # Build hidden layers
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            if bayesian:
                layers.append(BayesianLinear(prev_size, hidden_size, prior_sigma=prior_sigma))
            else:
                layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(self.activation)
            prev_size = hidden_size
        
        self.hidden = nn.Sequential(*layers)
        
        # Output layers for mean and variance
        if bayesian:
            self.mean_layer = BayesianLinear(prev_size, 1, prior_sigma=prior_sigma)
            self.var_layer = BayesianLinear(prev_size, 1, prior_sigma=prior_sigma)
        else:
            self.mean_layer = nn.Linear(prev_size, 1)
            self.var_layer = nn.Linear(prev_size, 1)
    
    def forward(self, x: Tensor, sample: bool = True) -> Tuple[Tensor, Tensor]:
        """
        Forward pass producing mean and variance.
        
        Args:
            x: Input tensor
            sample: Whether to sample from Bayesian layers
            
        Returns:
            mean: Predicted mean (batch_size, 1)
            variance: Predicted variance (batch_size, 1)
        """
        if self.bayesian:
            # Apply hidden layers with sampling
            h = x
            for layer in self.hidden:
                if isinstance(layer, BayesianLinear):
                    h = layer(h, sample=sample)
                else:
                    h = layer(h)
            
            mean = self.mean_layer(h, sample=sample)
            log_var = self.var_layer(h, sample=sample)
        else:
            h = self.hidden(x)
            mean = self.mean_layer(h)
            log_var = self.var_layer(h)
        
        # Ensure positive variance using softplus
        variance = F.softplus(log_var) + self.min_variance
        
        return mean.squeeze(-1), variance.squeeze(-1)
    
    def kl_divergence(self) -> Tensor:
        """Compute KL divergence for Bayesian layers."""
        if not self.bayesian:
            return torch.tensor(0.0)
        
        kl = torch.tensor(0.0, device=next(self.parameters()).device)
        
        for layer in self.hidden:
            if isinstance(layer, BayesianLinear):
                kl = kl + layer.kl_divergence()
        
        kl = kl + self.mean_layer.kl_divergence()
        kl = kl + self.var_layer.kl_divergence()
        
        return kl


def compute_prediction_interval(
    mean: Tensor,
    variance: Tensor,
    confidence: float = 0.95
) -> Tuple[Tensor, Tensor]:
    """
    Compute prediction intervals from mean and variance.
    
    Args:
        mean: Predicted means
        variance: Predicted variances
        confidence: Confidence level (default 95%)
        
    Returns:
        lower: Lower bound of interval
        upper: Upper bound of interval
    """
    from scipy import stats as scipy_stats
    import numpy as np
    
    # Z-score for the confidence level
    z = scipy_stats.norm.ppf((1 + confidence) / 2)
    
    std = torch.sqrt(variance)
    lower = mean - z * std
    upper = mean + z * std
    
    return lower, upper


if __name__ == "__main__":
    # Test Bayesian Linear
    print("Testing BayesianLinear...")
    bl = BayesianLinear(10, 5)
    x = torch.randn(32, 10)
    
    # Multiple forward passes should give different results (sampling)
    y1 = bl(x, sample=True)
    y2 = bl(x, sample=True)
    print(f"  Outputs differ (sampling): {not torch.allclose(y1, y2)}")
    
    # Deterministic forward pass
    y3 = bl(x, sample=False)
    y4 = bl(x, sample=False)
    print(f"  Outputs same (no sampling): {torch.allclose(y3, y4)}")
    
    # KL divergence
    kl = bl.kl_divergence()
    print(f"  KL divergence: {kl.item():.4f}")
    
    # Test Bayesian LSTM
    print("\nTesting BayesianLSTM...")
    blstm = BayesianLSTM(10, 20, num_layers=2)
    seq = torch.randn(5, 32, 10)  # (seq_len, batch, features)
    
    out, (hn, cn) = blstm(seq, sample=True)
    print(f"  Output shape: {out.shape}")
    print(f"  Hidden state shape: {hn.shape}")
    print(f"  KL divergence: {blstm.kl_divergence().item():.4f}")
    
    # Test Uncertainty Head
    print("\nTesting UncertaintyHead...")
    uh = UncertaintyHead(20, hidden_sizes=(32, 16))
    h = torch.randn(32, 20)
    
    mean, var = uh(h, sample=True)
    print(f"  Mean shape: {mean.shape}")
    print(f"  Variance shape: {var.shape}")
    print(f"  Mean range: [{mean.min():.2f}, {mean.max():.2f}]")
    print(f"  Variance range: [{var.min():.4f}, {var.max():.4f}]")
    
    # Compute intervals
    lower, upper = compute_prediction_interval(mean, var, confidence=0.95)
    print(f"  95% CI width (avg): {(upper - lower).mean():.4f}")
