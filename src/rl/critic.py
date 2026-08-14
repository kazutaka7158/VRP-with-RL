"""Critic: đầu giá trị V_φ(s_t) trên cùng context động (trunk encoder dùng chung)."""

import torch
import torch.nn as nn

from .encoder import build_context


class Critic(nn.Module):
    def __init__(self, d_model: int = 64, ctx_extra: int = 0):
        super().__init__()
        self.ctx_extra = ctx_extra
        self.net = nn.Sequential(
            nn.Linear(4 * d_model + 1 + ctx_extra, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, h, cur, veh, load_frac, pending_mask, state=None):
        """Trả V (B,) — ước lượng return kỳ vọng còn lại từ trạng thái hiện tại."""
        extra = state if self.ctx_extra > 0 else None
        ctx = build_context(h, cur, veh, load_frac, pending_mask, extra)
        return self.net(ctx).squeeze(-1)
