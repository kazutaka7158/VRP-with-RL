"""Critic: đầu giá trị V_φ(s_t) trên cùng context động (trunk encoder dùng chung)."""

import torch
import torch.nn as nn

from .encoder import build_context


class Critic(nn.Module):
    def __init__(self, d_model: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d_model + 1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, h, cur, veh, load_frac, pending_mask):
        """Trả V (B,) — ước lượng return kỳ vọng còn lại từ trạng thái hiện tại."""
        ctx = build_context(h, cur, veh, load_frac, pending_mask)
        return self.net(ctx).squeeze(-1)
