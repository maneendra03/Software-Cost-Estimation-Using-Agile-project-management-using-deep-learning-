"""
Temporal Cost Model for UA-CLF Framework

This module implements the core temporal learning component that captures
sprint-wise cost evolution patterns using LSTM-based architecture.

The model processes sequences of sprint features and learns to predict
costs based on historical patterns within each project.

Architecture Overview:
---------------------
Input (Sprint Features) → LSTM Encoder → Context Vector → Attention → Prediction Head

Key Features:
- Multi-layer LSTM for capturing long-range dependencies
- Optional attention mechanism for important sprint focus
- Residual connections for gradient flow
- Support for variable-length sequences via masking
"""

import math
from typing import Dict, Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PositionalEncoding(nn.Module):
    """
    Positional encoding to provide sequence position information.
    
    While LSTMs inherently capture position through recurrence,
    explicit positional encoding can improve performance by providing
    direct position information.
    
    Uses sinusoidal encoding:
    PE(pos, 2i) = sin(pos / 10000^(2i/d))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
    """
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        pe = pe.unsqueeze(0).transpose(0, 1)  # (max_len, 1, d_model)
        self.register_buffer('pe', pe)
    
    def forward(self, x: Tensor) -> Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (seq_len, batch_size, d_model)
            
        Returns:
            Tensor with positional encoding added
        """
        x = x + self.pe[:x.size(0)]
        return self.dropout(x)


class TemporalAttention(nn.Module):
    """
    Attention mechanism for focusing on important sprints.
    
    Computes attention weights over the sequence to identify which
    sprints are most relevant for the current prediction.
    
    This is particularly useful for cost estimation as:
    - Recent sprints may be more relevant for near-term predictions
    - Sprints with unusual patterns may indicate risk
    - Not all sprints contribute equally to final cost
    
    Implements scaled dot-product attention:
    Attention(Q, K, V) = softmax(QK^T / √d_k) V
    """
    
    def __init__(
        self,
        hidden_size: int,
        attention_size: int = 64,
        num_heads: int = 1,
        dropout: float = 0.1
    ):
        """
        Initialize attention module.
        
        Args:
            hidden_size: Size of hidden representations
            attention_size: Size of attention intermediate layer
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.attention_size = attention_size
        self.num_heads = num_heads
        
        # Query, Key, Value projections
        self.query = nn.Linear(hidden_size, attention_size * num_heads)
        self.key = nn.Linear(hidden_size, attention_size * num_heads)
        self.value = nn.Linear(hidden_size, attention_size * num_heads)
        
        # Output projection
        self.output_proj = nn.Linear(attention_size * num_heads, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(attention_size)
    
    def forward(
        self,
        hidden_states: Tensor,
        mask: Optional[Tensor] = None,
        return_attention: bool = False
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Apply attention over sequence of hidden states.
        
        Args:
            hidden_states: (seq_len, batch_size, hidden_size)
            mask: (batch_size, seq_len) boolean mask (True = valid)
            return_attention: Whether to return attention weights
            
        Returns:
            context: (batch_size, hidden_size) weighted context vector
            attention_weights: Optional attention weights
        """
        seq_len, batch_size, _ = hidden_states.size()
        
        # Transpose for easier processing
        h = hidden_states.transpose(0, 1)  # (batch, seq_len, hidden)
        
        # Compute Q, K, V
        Q = self.query(h[:, -1:, :])  # Query from last hidden state
        K = self.key(h)
        V = self.value(h)
        
        # Compute attention scores
        scores = torch.bmm(Q, K.transpose(1, 2)) / self.scale  # (batch, 1, seq_len)
        
        # Apply mask if provided
        if mask is not None:
            mask = mask.unsqueeze(1)  # (batch, 1, seq_len)
            scores = scores.masked_fill(~mask, float('-inf'))
        
        # Softmax and dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.bmm(attention_weights, V)  # (batch, 1, attention_size)
        context = self.output_proj(context).squeeze(1)  # (batch, hidden_size)
        
        if return_attention:
            return context, attention_weights.squeeze(1)
        return context, None


class TemporalCostModel(nn.Module):
    """
    LSTM-based temporal model for cost estimation.
    
    This model processes sequences of sprint features and learns to predict
    sprint-level costs by capturing temporal patterns and dependencies.
    
    Architecture:
    1. Input Projection: Project raw features to hidden dimension
    2. Positional Encoding: Add position information
    3. LSTM Encoder: Process sequence with multi-layer LSTM
    4. Attention: Focus on relevant sprints
    5. Output: Produce hidden representation for prediction
    
    The model outputs a context vector that can be fed to the uncertainty
    head for final prediction with confidence intervals.
    
    Attributes:
        input_size: Number of input features per sprint
        hidden_size: LSTM hidden dimension
        num_layers: Number of LSTM layers
        output_size: Output dimension for downstream use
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
        use_residual: bool = True
    ):
        """
        Initialize the temporal cost model.
        
        Args:
            input_size: Number of input features per timestep
            hidden_size: LSTM hidden state size
            num_layers: Number of LSTM layers
            output_size: Output dimension
            dropout: Dropout probability
            bidirectional: Use bidirectional LSTM
            use_attention: Use attention mechanism
            use_residual: Use residual connections
        """
        super().__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.bidirectional = bidirectional
        self.use_attention = use_attention
        self.use_residual = use_residual
        self.num_directions = 2 if bidirectional else 1
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(hidden_size, dropout=dropout)
        
        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=False
        )
        
        # Layer normalization after LSTM
        lstm_output_size = hidden_size * self.num_directions
        self.lstm_norm = nn.LayerNorm(lstm_output_size)
        
        # Attention mechanism
        if use_attention:
            self.attention = TemporalAttention(
                hidden_size=lstm_output_size,
                attention_size=hidden_size,
                dropout=dropout
            )
        
        # Residual projection (if input and output dimensions differ)
        if use_residual and input_size != lstm_output_size:
            self.residual_proj = nn.Linear(input_size, lstm_output_size)
        else:
            self.residual_proj = None
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(lstm_output_size, output_size),
            nn.LayerNorm(output_size),
            nn.ReLU()
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.lstm.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
                # Set forget gate bias to 1 for better gradient flow
                n = param.size(0)
                param.data[n//4:n//2].fill_(1.0)
    
    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        return_sequence: bool = False,
        return_attention: bool = False
    ) -> Dict[str, Tensor]:
        """
        Forward pass through temporal model.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_size)
            mask: Boolean mask (batch_size, seq_len), True = valid
            return_sequence: Return full sequence output
            return_attention: Return attention weights
            
        Returns:
            Dictionary containing:
            - 'output': Context vector (batch_size, output_size)
            - 'hidden': Final hidden state
            - 'sequence': Full sequence output (if return_sequence)
            - 'attention': Attention weights (if return_attention)
        """
        batch_size, seq_len, _ = x.size()
        
        # Store original input for residual
        x_original = x
        
        # Project input features
        x = self.input_proj(x)  # (batch, seq_len, hidden_size)
        
        # Transpose for LSTM (seq_len, batch, hidden)
        x = x.transpose(0, 1)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Pack sequence if mask provided
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            x = nn.utils.rnn.pack_padded_sequence(
                x, lengths, enforce_sorted=False
            )
        
        # LSTM forward pass
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Unpack if needed
        if mask is not None:
            lstm_out, _ = nn.utils.rnn.pad_packed_sequence(lstm_out)
        
        # Apply layer normalization
        lstm_out = self.lstm_norm(lstm_out)
        
        # Apply attention or use last hidden state
        if self.use_attention:
            context, attention_weights = self.attention(
                lstm_out, mask=mask, return_attention=return_attention
            )
        else:
            # Use last valid hidden state for each sequence
            if mask is not None:
                # Get indices of last valid timestep
                lengths = mask.sum(dim=1) - 1
                context = lstm_out[lengths, torch.arange(batch_size)]
            else:
                context = lstm_out[-1]
            attention_weights = None
        
        # Add residual connection
        if self.use_residual:
            # Average pool original input as residual
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).float()
                residual = (x_original * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
            else:
                residual = x_original.mean(dim=1)
            
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
            
            context = context + residual
        
        # Project to output size
        output = self.output_proj(context)
        
        # Prepare result dictionary
        result = {
            'output': output,
            'hidden': (h_n, c_n),
            'context': context
        }
        
        if return_sequence:
            result['sequence'] = lstm_out.transpose(0, 1)
        
        if return_attention and attention_weights is not None:
            result['attention'] = attention_weights
        
        return result
    
    def get_sequence_embeddings(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None
    ) -> Tensor:
        """
        Get embeddings for each timestep in the sequence.
        
        Args:
            x: Input tensor (batch_size, seq_len, input_size)
            mask: Boolean mask
            
        Returns:
            Sequence embeddings (batch_size, seq_len, output_size)
        """
        result = self.forward(x, mask=mask, return_sequence=True)
        return self.output_proj(result['sequence'])
    
    def predict_step(
        self,
        x: Tensor,
        hidden: Optional[Tuple[Tensor, Tensor]] = None
    ) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """
        Process a single step (for online/incremental prediction).
        
        Args:
            x: Single timestep input (batch_size, input_size)
            hidden: Previous hidden state
            
        Returns:
            output: Step output (batch_size, output_size)
            hidden: Updated hidden state
        """
        # Add sequence dimension
        x = x.unsqueeze(0)  # (1, batch, input_size)
        
        # Project input
        x = self.input_proj(x.squeeze(0)).unsqueeze(0)
        
        # LSTM step
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Layer norm
        lstm_out = self.lstm_norm(lstm_out.squeeze(0))
        
        # Output projection
        output = self.output_proj(lstm_out)
        
        return output, hidden


class TemporalEncoder(nn.Module):
    """
    Encoder variant for encoding sprint sequences into fixed representations.
    
    Useful for transfer learning or when sprint sequences need to be
    compared across projects.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        encoding_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2
    ):
        super().__init__()
        
        self.temporal_model = TemporalCostModel(
            input_size=input_size,
            hidden_size=hidden_size,
            output_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        )
        
        self.encoding_head = nn.Sequential(
            nn.Linear(hidden_size, encoding_size),
            nn.Tanh()  # Bounded output for encoding
        )
    
    def forward(self, x: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """
        Encode sprint sequence to fixed-size vector.
        
        Args:
            x: Sprint sequence (batch_size, seq_len, input_size)
            mask: Optional mask
            
        Returns:
            Encoding vector (batch_size, encoding_size)
        """
        result = self.temporal_model(x, mask=mask)
        return self.encoding_head(result['output'])


if __name__ == "__main__":
    # Test the temporal model
    print("Testing TemporalCostModel...")
    
    batch_size = 16
    seq_len = 10
    input_size = 20
    hidden_size = 64
    output_size = 32
    
    model = TemporalCostModel(
        input_size=input_size,
        hidden_size=hidden_size,
        output_size=output_size,
        num_layers=2,
        use_attention=True
    )
    
    # Create sample data
    x = torch.randn(batch_size, seq_len, input_size)
    mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    # Vary sequence lengths
    for i in range(batch_size):
        valid_len = torch.randint(5, seq_len + 1, (1,)).item()
        mask[i, valid_len:] = False
    
    # Forward pass
    result = model(x, mask=mask, return_attention=True)
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {result['output'].shape}")
    print(f"  Hidden state shapes: h={result['hidden'][0].shape}, c={result['hidden'][1].shape}")
    if 'attention' in result:
        print(f"  Attention weights shape: {result['attention'].shape}")
    
    # Test incremental prediction
    print("\nTesting incremental prediction...")
    hidden = None
    for t in range(3):
        x_t = torch.randn(batch_size, input_size)
        output, hidden = model.predict_step(x_t, hidden)
        print(f"  Step {t}: output shape = {output.shape}")
    
    # Test encoder
    print("\nTesting TemporalEncoder...")
    encoder = TemporalEncoder(input_size=input_size, hidden_size=64, encoding_size=16)
    encoding = encoder(x, mask=mask)
    print(f"  Encoding shape: {encoding.shape}")
    print(f"  Encoding range: [{encoding.min():.3f}, {encoding.max():.3f}]")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,} total, {trainable_params:,} trainable")
