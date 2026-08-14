"""Policy RL cho DYNAMIC INSERTION: học chọn CHÈN vào tuyến nào / HOÃN cho mỗi request lẻ.

MDP: mỗi request đến = một bước; ứng viên = chèn rẻ nhất vào từng tuyến khả thi (từ ``OnlineState.candidates``)
+ 1 lựa chọn HOÃN. Policy chấm điểm từng ứng viên bằng đặc trưng [Δkm, tải, ngân sách quãng đường, gần không
gian, lệch thời gian]; đầu HOÃN từ đặc trưng tổng hợp. Reward cuối = −(km + w_veh·số_xe + λ·đơn_mất).
"""

import numpy as np
import torch
import torch.nn as nn

from ..dynamic_insertion import OnlineState, _sub_instance
from ..cluster_solver import cluster_solve
from ..lns import lns

W_VEH, LOST_PEN = 15000.0, 30000.0
MD, CAP, SPEED = 40000.0, 5, 25.0


class InsertionPolicy(nn.Module):
    """Chấm điểm mỗi tuyến-ứng-viên (6 đặc trưng) + logit HOÃN (3 đặc trưng tổng hợp)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.route = nn.Sequential(nn.Linear(6, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.defer = nn.Sequential(nn.Linear(3, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def logits(self, rf, df):
        # rf: (n,5) đặc trưng tuyến; df: (3,) đặc trưng hoãn. Trả logits (n+1,).
        rl = self.route(rf).squeeze(-1) if len(rf) else torch.zeros(0)
        dl = self.defer(df.unsqueeze(0)).squeeze(0)
        return torch.cat([rl, dl])


class Critic(nn.Module):
    """Ước lượng giá trị (baseline) từ đặc trưng trạng thái tổng hợp (5 chiều) cho PPO."""

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, sf):
        return self.net(sf).squeeze(-1)


def state_feats(state, cands, n_remaining, online_total):
    deliv = {dd for _, dd in state.inst.pairs}
    routes = [r for r in state.routes if r]
    loads = [sum(1 for nd in r if nd in deliv) / CAP for r in routes]
    return torch.tensor([len(routes) / 15.0, float(np.mean(loads)) if loads else 0.0,
                         len(state.stack) / 5.0, n_remaining / max(online_total, 1),
                         len(cands) / max(len(routes), 1)], dtype=torch.float32)


def theta_action(cands, theta):
    """Hành động của quy tắc θ: chèn rẻ nhất nếu Δ ≤ θ, ngược lại HOÃN (index = len(cands))."""
    if not cands:
        return 0
    bi = min(range(len(cands)), key=lambda i: cands[i]["delta"])
    return bi if cands[bi]["delta"] <= theta else len(cands)


def _route_feats(state, cands, p, d):
    """(rf tuyến (n,5), df hoãn (3,)) cho request (p,d) tại trạng thái hiện tại."""
    coords = np.asarray(state.inst.coords, float)
    tw = state.tw
    e_req = tw[p][0]
    deliv = {dd for _, dd in state.inst.pairs}
    rows = []
    for c in cands:
        r = state.routes[c["ridx"]]
        n_ord = sum(1 for nd in r if nd in deliv)
        spatial = min(np.hypot(*(coords[p] - coords[nd])) for nd in r)     # độ (xấp xỉ), chuẩn hoá thô
        rtime = np.mean([tw[nd][0] for nd in r if nd not in deliv]) if any(nd not in deliv for nd in r) else e_req
        rows.append([min(c["delta"] / 10000.0, 3.0), n_ord / CAP, c["old"] / MD,
                     min(spatial / 0.1, 3.0), abs(e_req - rtime) / 120.0,
                     min(c.get("slack", 60.0) / 60.0, 2.0)])       # biên thời gian sau chèn
    rf = torch.tensor(rows, dtype=torch.float32) if rows else torch.zeros(0, 5)
    K = max(len(state.routes), 1)
    min_delta = min((c["delta"] for c in cands), default=MD) / 10000.0
    mean_load = np.mean([sum(1 for nd in state.routes[c["ridx"]] if nd in deliv) for c in cands]) / CAP if cands else 1.0
    df = torch.tensor([len(cands) / K, min(min_delta, 3.0), mean_load], dtype=torch.float32)
    return rf, df


def _cost(m):
    return m["km"] * 1000 + W_VEH * m["vehicles"] + LOST_PEN * m["lost"]


def rollout(inst, r0, online, policy, greedy=False, batch_n=5, batch_iters=100):
    """Episode dùng policy RL (r0 = batch-init đã dựng sẵn). Trả (cost, logps, metrics)."""
    state = OnlineState(inst, [list(r) for r in r0], cap=CAP, max_distance=MD, speed_kmh=SPEED)
    tw = state.tw
    logps, ents = [], []
    for k in online:
        p, d = inst.pairs[k]; t_now = tw[p][0]
        cands = state.candidates(p, d, t_now)
        rf, df = _route_feats(state, cands, p, d)
        logits = policy.logits(rf, df)
        dist = torch.distributions.Categorical(logits=logits)
        a = int(torch.argmax(logits)) if greedy else int(dist.sample())
        logps.append(dist.log_prob(torch.tensor(a))); ents.append(dist.entropy())
        if a < len(cands):
            state.apply_insert(cands[a]["ridx"], cands[a]["cand"], cands[a]["delta"])
        else:
            state.defer(p, d)
        if state.should_batch(t_now, batch_n):
            state.batch_reopt(t_now, iters=batch_iters)
    state.batch_reopt(float(tw[:, 1].max()), iters=batch_iters)
    m = state.metrics()
    return _cost(m), logps, ents, m


def greedy_rollout(inst, r0, online, theta, batch_n=5, batch_iters=100):
    """Baseline: quy tắc ngưỡng θ (chèn rẻ nhất nếu Δ ≤ θ). Trả (cost, metrics)."""
    state = OnlineState(inst, [list(r) for r in r0], cap=CAP, max_distance=MD, speed_kmh=SPEED)
    tw = state.tw
    for k in online:
        p, d = inst.pairs[k]
        state.insert_or_defer(p, d, theta, tw[p][0])
        if state.should_batch(tw[p][0], batch_n):
            state.batch_reopt(tw[p][0], iters=batch_iters)
    state.batch_reopt(float(tw[:, 1].max()), iters=batch_iters)
    return _cost(state.metrics()), state.metrics()


def solve_batch(inst, pairs, iters=100):
    sub = _sub_instance(inst, pairs)
    r0 = cluster_solve(sub, cap=CAP, max_distance=MD, enforce_tw=True, tw_weight=1.0).routes
    return lns(sub, r0, w_veh=W_VEH, cap=CAP, max_distance=MD, closed=False, iters=iters, seed=1, enforce_tw=True)
