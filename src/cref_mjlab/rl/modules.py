"""PyTorch neural modules implementing CReF Section II.B (Eq. 6-16 & Fig. 2)."""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthTokenizer(nn.Module):
  """Lightweight CNN depth tokenizer T_theta(D_t) -> Z_t in R^{N x d} (Eq. 6)."""

  def __init__(self, in_channels: int = 1, token_dim: int = 64, height: int = 48, width: int = 64):
    super().__init__()
    self.conv = nn.Sequential(
      nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
      nn.ELU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(64, token_dim, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
    )
    with torch.no_grad():
      dummy = torch.zeros(1, in_channels, height, width)
      feat = self.conv(dummy)
      self.grid_h, self.grid_w = feat.shape[2], feat.shape[3]
    self.num_tokens = self.grid_h * self.grid_w
    self.token_dim = token_dim
    self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, token_dim))
    nn.init.trunc_normal_(self.pos_embed, std=0.02)

  def forward(self, depth: torch.Tensor) -> torch.Tensor:
    """Encode depth [B, 1, H, W] into local tokens [B, N, d]."""
    feat = self.conv(depth)  # [B, d, Gh, Gw]
    tokens = feat.flatten(2).transpose(1, 2)  # [B, N, d]
    return tokens + self.pos_embed


class DepthCompressor(nn.Module):
  """Lightweight depth compression C_psi(D_t) for the velocity estimator (Eq. 7)."""

  def __init__(self, in_channels: int = 1, out_dim: int = 32):
    super().__init__()
    self.net = nn.Sequential(
      nn.Conv2d(in_channels, 16, kernel_size=5, stride=2, padding=2),
      nn.ELU(),
      nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
      nn.ELU(),
      nn.AdaptiveAvgPool2d((2, 2)),
      nn.Flatten(),
      nn.Linear(64 * 4, out_dim),
      nn.ELU(),
    )
    self.out_dim = out_dim

  def forward(self, depth: torch.Tensor) -> torch.Tensor:
    return self.net(depth)


class VelocityEstimator(nn.Module):
  """Auxiliary LSTM base-velocity estimator v_hat_t = LSTM([o_t^p; C_psi(D_t)]) (Eq. 7)."""

  def __init__(self, proprio_dim: int, depth_feat_dim: int = 32, hidden_dim: int = 128):
    super().__init__()
    self.hidden_dim = hidden_dim
    self.lstm = nn.LSTM(proprio_dim + depth_feat_dim, hidden_dim, num_layers=1)
    self.head = nn.Linear(hidden_dim, 3)

  def forward_step(
    self,
    proprio: torch.Tensor,
    depth_feat: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor] | None,
  ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Single-step rollout forward: inputs [B, D], state each [1, B, H]."""
    x = torch.cat([proprio, depth_feat], dim=-1).unsqueeze(0)  # [1, B, D]
    out, next_state = self.lstm(x, state)
    v_hat = self.head(out.squeeze(0))
    return v_hat, next_state

  def forward_sequence(
    self,
    proprio_seq: torch.Tensor,
    depth_feat_seq: torch.Tensor,
    state: tuple[torch.Tensor, torch.Tensor],
  ) -> torch.Tensor:
    """Batched padded sequence forward: inputs [T, N_traj, D], state each [1, N_traj, H]."""
    x = torch.cat([proprio_seq, depth_feat_seq], dim=-1)
    out, _ = self.lstm(x, state)
    return self.head(out)


class ProprioTokenizer(nn.Module):
  """Proprioceptive tokenizer P_phi([o_t^p; v_hat_t]) -> e_t^p in R^d (Eq. 8)."""

  def __init__(self, proprio_dim: int, hidden_dim: int = 128, token_dim: int = 64):
    super().__init__()
    self.net = nn.Sequential(
      nn.Linear(proprio_dim + 3, hidden_dim),
      nn.ELU(),
      nn.Linear(hidden_dim, token_dim),
    )

  def forward(self, proprio: torch.Tensor, vel_est: torch.Tensor) -> torch.Tensor:
    return self.net(torch.cat([proprio, vel_est], dim=-1))


class CrossModalAttention(nn.Module):
  """Proprioception-queried cross-modal multi-head attention (Eq. 8-11)."""

  def __init__(self, token_dim: int = 64, num_heads: int = 4):
    super().__init__()
    self.ln_depth = nn.LayerNorm(token_dim)
    self.ln_proprio = nn.LayerNorm(token_dim)
    self.attn = nn.MultiheadAttention(
      embed_dim=token_dim, num_heads=num_heads, bias=False, batch_first=True
    )

  def forward(self, e_p: torch.Tensor, z_d: torch.Tensor) -> torch.Tensor:
    """Compute x_t = [e_p; MHA(Q, K, V)] of shape [B, 2*d]."""
    q = self.ln_proprio(e_p).unsqueeze(1)  # [B, 1, d]
    e_d = self.ln_depth(z_d)  # [B, N, d]
    e_bar, _ = self.attn(q, e_d, e_d, need_weights=False)  # [B, 1, d]
    return torch.cat([e_p, e_bar.squeeze(1)], dim=-1)


class GatedResidualFusion(nn.Module):
  """Gated Residual Fusion (GRF) block (Eq. 12-14)."""

  def __init__(self, dim: int = 128):
    super().__init__()
    self.ln = nn.LayerNorm(dim)
    self.fc1 = nn.Linear(dim, dim)
    self.act = nn.ELU()
    self.fc2 = nn.Linear(dim, 2 * dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x_tilde = self.act(self.fc1(self.ln(x)))
    c, g = self.fc2(x_tilde).chunk(2, dim=-1)
    return x + c * torch.sigmoid(g)


class ResidualMLPBlock(nn.Module):
  """Matched-depth/width residual MLP block for 'w/o GRF' ablation (Section III.A)."""

  def __init__(self, dim: int = 128):
    super().__init__()
    self.ln = nn.LayerNorm(dim)
    self.fc1 = nn.Linear(dim, dim)
    self.act = nn.ELU()
    self.fc2 = nn.Linear(dim, dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x + self.fc2(self.act(self.fc1(self.ln(x))))


class RecurrentFusion(nn.Module):
  """GRU temporal integration + highway output gate beta_t (Eq. 15-16)."""

  def __init__(
    self,
    feature_dim: int = 128,
    gru_hidden_dim: int = 256,
    use_highway_gate: bool = True,
  ):
    super().__init__()
    self.feature_dim = feature_dim
    self.gru_hidden_dim = gru_hidden_dim
    self.use_highway_gate = use_highway_gate
    self.gru = nn.GRU(feature_dim, gru_hidden_dim, num_layers=1)
    self.proj = nn.Linear(gru_hidden_dim, feature_dim, bias=False)
    if use_highway_gate:
      self.gate = nn.Linear(2 * feature_dim, feature_dim)
    else:
      self.gate = None

  def forward_step(
    self,
    f_t: torch.Tensor,
    h_prev: torch.Tensor | None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-step rollout forward: f_t [B, 2d], h_prev [1, B, H] or None."""
    out, h_next = self.gru(f_t.unsqueeze(0), h_prev)
    z_rec = self.proj(out.squeeze(0))
    if self.gate is not None:
      beta = torch.sigmoid(self.gate(torch.cat([z_rec, f_t], dim=-1)))
      y_t = beta * z_rec + (1.0 - beta) * f_t
    else:
      beta = torch.ones_like(z_rec)
      y_t = z_rec
    return y_t, h_next, beta

  def forward_sequence(
    self,
    f_seq: torch.Tensor,
    h_0: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched padded sequence forward: f_seq [T, N_traj, 2d], h_0 [1, N_traj, H]."""
    out, _ = self.gru(f_seq, h_0)
    z_rec = self.proj(out)
    if self.gate is not None:
      beta = torch.sigmoid(self.gate(torch.cat([z_rec, f_seq], dim=-1)))
      y_seq = beta * z_rec + (1.0 - beta) * f_seq
    else:
      beta = torch.ones_like(z_rec)
      y_seq = z_rec
    return y_seq, beta
