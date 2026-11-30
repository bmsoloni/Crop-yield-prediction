"""
Sub-Task 4: Temporal Encoder
Two interchangeable architectures:
  - BiLSTMEncoder: Bidirectional LSTM, 2 layers, D=256 output
  - TemporalTransformerEncoder: Positional encoding + self-attention + CLS token
Config flag: temporal_encoder: bilstm | transformer
"""

import math
import torch
import torch.nn as nn
from typing import Optional


# ------------------------------------------------------------------ #
# Base class
# ------------------------------------------------------------------ #

class TemporalEncoderBase(nn.Module):
    """Abstract base; subclasses must implement forward()."""
    out_dim: int = 256

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> (B, out_dim)"""
        raise NotImplementedError


# ------------------------------------------------------------------ #
# Sub-Task 4A: BiLSTM Encoder
# ------------------------------------------------------------------ #

class BiLSTMEncoder(TemporalEncoderBase):
    """
    Bidirectional LSTM temporal encoder.
    Input : (B, T, F_temporal)
    Output: (B, out_dim)
    """

    def __init__(
        self,
        input_size:  int = 7,
        hidden_size: int = 128,
        num_layers:  int = 2,
        dropout:     float = 0.3,
        out_dim:     int = 256,
    ):
        super().__init__()
        self.out_dim = out_dim
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2  # bidirectional
        self.proj = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Dropout(dropout),
            nn.Linear(lstm_out_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> (B, out_dim)"""
        out, (h, _) = self.lstm(x)
        # Concat last-layer forward and backward hidden states
        h_fwd = h[-2]           # (B, hidden_size)
        h_bwd = h[-1]           # (B, hidden_size)
        h_cat = torch.cat([h_fwd, h_bwd], dim=-1)  # (B, hidden_size*2)
        return self.proj(h_cat)                     # (B, out_dim)


# ------------------------------------------------------------------ #
# Sub-Task 4B: Temporal Transformer Encoder
# ------------------------------------------------------------------ #

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence dimension."""

    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)   # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TemporalTransformerEncoder(TemporalEncoderBase):
    """
    Temporal Transformer with CLS token pooling.
    Input : (B, T, F_temporal)
    Output: (B, out_dim)
    """

    def __init__(
        self,
        input_size:   int = 7,
        d_model:      int = 128,
        n_heads:      int = 4,
        num_layers:   int = 2,
        dim_feedforward: int = 256,
        dropout:      float = 0.3,
        out_dim:      int = 256,
    ):
        super().__init__()
        self.out_dim = out_dim

        self.input_proj = nn.Linear(input_size, d_model)
        self.cls_token  = nn.Parameter(torch.randn(1, 1, d_model))
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Sequential(
            nn.Linear(d_model, out_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, F) -> (B, out_dim)"""
        B = x.size(0)
        x = self.input_proj(x)                                 # (B, T, d_model)
        cls = self.cls_token.expand(B, -1, -1)                 # (B, 1, d_model)
        x   = torch.cat([cls, x], dim=1)                       # (B, T+1, d_model)
        x   = self.pos_enc(x)
        x   = self.transformer(x)                              # (B, T+1, d_model)
        cls_out = self.norm(x[:, 0, :])                        # CLS token output (B, d_model)
        return self.proj(cls_out)                              # (B, out_dim)


# ------------------------------------------------------------------ #
# Factory
# ------------------------------------------------------------------ #

def build_temporal_encoder(
    encoder_type: str = "bilstm",
    input_size:   int = 7,
    out_dim:      int = 256,
    **kwargs,
) -> TemporalEncoderBase:
    """Factory: returns BiLSTMEncoder or TemporalTransformerEncoder."""
    if encoder_type == "bilstm":
        return BiLSTMEncoder(input_size=input_size, out_dim=out_dim, **kwargs)
    elif encoder_type == "transformer":
        return TemporalTransformerEncoder(input_size=input_size, out_dim=out_dim, **kwargs)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}. Choose 'bilstm' or 'transformer'.")
