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


class LSTMEncoder(nn.Module):
    """Encoder kiểu POINTER NETWORK (Vinyals 2015): BiLSTM trên chuỗi node -> embedding h_i.

    Khác Transformer: LSTM xử lý node như MỘT CHUỖI (nhạy thứ tự [p0,d0,p1,d1,...]), không bất
    biến hoán vị. Giữ nguyên interface (B,N,F)->(B,N,d) để cắm thẳng vào Actor/Critic pointer decoder.
    """

    def __init__(self, feat_dim: int, d_model: int = 64, layers: int = 2):
        super().__init__()
        self.embed = nn.Linear(feat_dim, d_model)
        self.lstm = nn.LSTM(d_model, d_model // 2, num_layers=layers,
                            bidirectional=True, batch_first=True)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(self.embed(feats))       # (B, N, d) do bidirectional d//2*2 = d
        return h


def build_context(h, cur, veh, load_frac, pending_mask, extra=None):
    """Dựng vector context động z-thô (B, 4d+1[+E]) cho cả Actor lẫn Critic.

    h: (B, N, d); cur, veh: (B,) chỉ số node hiện tại / node xuất phát xe hoạt động;
    load_frac: (B, 1); pending_mask: (B, N) bool (node còn phải phục vụ);
    ``extra``: (B, E) đặc trưng trạng thái tuyến tuỳ chọn (vd tỉ lệ đơn/quãng đường đã dùng).
    """
    B, N, d = h.shape
    ar = torch.arange(B, device=h.device)
    graph_mean = h.mean(dim=1)                       # (B, d)
    # cur/veh = -1 (tuyến RỖNG ở chế độ động) -> dùng graph_mean thay cho embedding node.
    h_cur = torch.where((cur >= 0).unsqueeze(-1), h[ar, cur.clamp(min=0)], graph_mean)  # (B, d)
    h_veh = torch.where((veh >= 0).unsqueeze(-1), h[ar, veh.clamp(min=0)], graph_mean)  # (B, d)
    pm = pending_mask.float().unsqueeze(-1)          # (B, N, 1)
    pending_mean = (h * pm).sum(dim=1) / pm.sum(dim=1).clamp(min=1.0)  # (B, d)
    ctx = torch.cat([graph_mean, h_cur, h_veh, pending_mean, load_frac], dim=-1)
    if extra is not None:
        ctx = torch.cat([ctx, extra], dim=-1)        # (B, 4d+1+E)
    return ctx
