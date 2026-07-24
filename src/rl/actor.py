"""Actor: pointer/attention decoder xuất phân phối trên các node khả thi (+ hành động đóng xe)."""

import math

import torch
import torch.nn as nn

from .encoder import build_context


class Actor(nn.Module):
    def __init__(self, d_model: int = 64, clip: float = 10.0):
        super().__init__()
        self.d = d_model
        self.clip = clip
        self.proj = nn.Linear(4 * d_model + 1, d_model)   # context -> z
        self.wq = nn.Linear(d_model, d_model)             # query
        self.wk = nn.Linear(d_model, d_model)             # key trên node embedding
        self.wclose = nn.Linear(d_model, 1)               # logit hành động "đóng xe"

    def forward(self, h, cur, veh, load_frac, pending_mask, action_mask):
        """Trả logits (B, N+1) đã mask (N node + 1 hành động đóng xe)."""
        z = torch.relu(self.proj(build_context(h, cur, veh, load_frac, pending_mask)))
        q = self.wq(z)                                    # (B, d)
        k = self.wk(h)                                    # (B, N, d)
        node_logits = self.clip * torch.tanh(
            (q.unsqueeze(1) * k).sum(-1) / math.sqrt(self.d))  # (B, N)
        close_logit = self.wclose(z)                      # (B, 1)
        logits = torch.cat([node_logits, close_logit], dim=-1)  # (B, N+1)
        return logits.masked_fill(~action_mask, -1e9)
