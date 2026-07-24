"""Transformer encoder (trunk dùng chung cho Actor và Critic) + hàm dựng context động."""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """Nhúng đặc trưng node qua Transformer self-attention -> embedding h_i."""

    def __init__(self, feat_dim: int, d_model: int = 64, heads: int = 4, layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(feat_dim, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=4 * d_model,
            dropout=0.0, batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, N, F) -> h: (B, N, d)
        return self.transformer(self.embed(feats))


def build_context(h, cur, veh, load_frac, pending_mask):
    """Dựng vector context động z-thô (B, 4d+1) cho cả Actor lẫn Critic.

    h: (B, N, d); cur, veh: (B,) chỉ số node hiện tại / node xuất phát xe hoạt động;
    load_frac: (B, 1); pending_mask: (B, N) bool (node còn phải phục vụ).
    """
    B, N, d = h.shape
    ar = torch.arange(B, device=h.device)
    graph_mean = h.mean(dim=1)                       # (B, d)
    h_cur = h[ar, cur]                               # (B, d)
    h_veh = h[ar, veh]                               # (B, d)
    pm = pending_mask.float().unsqueeze(-1)          # (B, N, 1)
    pending_mean = (h * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)  # (B, d)
    return torch.cat([graph_mean, h_cur, h_veh, pending_mean, load_frac], dim=-1)
