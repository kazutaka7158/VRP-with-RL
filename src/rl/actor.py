"""Actor: pointer/attention decoder xuất phân phối trên các node khả thi (+ hành động đóng xe)."""

import math

import torch
import torch.nn as nn
    
from .encoder import build_context


class Actor(nn.Module):
    def __init__(self, d_model: int = 64, clip: float = 10.0, ctx_extra: int = 0):
        super().__init__()
        self.d = d_model
        self.clip = clip
        self.ctx_extra = ctx_extra                        # số đặc trưng trạng thái thêm vào context
        self.proj = nn.Linear(4 * d_model + 1 + ctx_extra, d_model)   # context -> z
        self.wq = nn.Linear(d_model, d_model)             # query
        self.wk = nn.Linear(d_model, d_model)             # key trên node embedding
        self.wclose = nn.Linear(d_model, 1)               # logit hành động "đóng xe"
        # Nhánh KHOẢNG CÁCH (edge-feature): cự ly node hiện tại -> ứng viên vào logit,
        # giúp policy "nhìn" được đường bộ OSRM thay vì chỉ toạ độ.
        self.w_dist = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1))
        # Nhánh THỜI GIAN (edge-feature): slack thời gian tới mỗi ứng viên -> policy né trễ hạn.
        self.w_tw = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1))

    def forward(self, h, cur, veh, load_frac, pending_mask, action_mask, dist_row, tw_row,
                state=None):
        """Trả logits (B, N+1) đã mask.

        ``dist_row`` (B, N) = cự ly chuẩn hoá từ node hiện tại;
        ``tw_row`` (B, N) = slack thời gian (b_j − giờ đến dự kiến) chuẩn hoá (0 nếu tắt TW);
        ``state`` (B, ctx_extra) = đặc trưng trạng thái tuyến (chỉ dùng khi ctx_extra > 0).
        """
        extra = state if self.ctx_extra > 0 else None
        z = torch.relu(self.proj(build_context(h, cur, veh, load_frac, pending_mask, extra)))
        q = self.wq(z)                                    # (B, d)
        k = self.wk(h)                                    # (B, N, d)
        comp = self.clip * torch.tanh(
            (q.unsqueeze(1) * k).sum(-1) / math.sqrt(self.d))  # (B, N) tương hợp attention
        dist_term = self.w_dist(dist_row.unsqueeze(-1)).squeeze(-1)  # (B, N) bias theo cự ly
        tw_term = self.w_tw(tw_row.unsqueeze(-1)).squeeze(-1)        # (B, N) bias theo slack thời gian
        node_logits = comp + dist_term + tw_term
        close_logit = self.wclose(z)                      # (B, 1)
        logits = torch.cat([node_logits, close_logit], dim=-1)  # (B, N+1)
        return logits.masked_fill(~action_mask, -1e9)
