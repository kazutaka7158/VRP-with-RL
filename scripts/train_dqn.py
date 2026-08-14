"""Deep Q-Learning (Double DQN) cho chế độ tài xế ĐỘNG — biến thể RL để đối chiếu với PPO.

Tái dùng Encoder (Transformer) + Actor (diễn giải output là Q-value/action). Replay buffer +
target network + ε-greedy. Lưu ý (đã cảnh báo): value-based khó ổn định hơn policy-gradient cho
routing; đây là bản để SO SÁNH, không kỳ vọng vượt PPO.

  uv run python scripts/train_dqn.py --pool data/rl/pool_dynamic_road --iters 1000
"""

import argparse
import copy
import random
import sys
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.config import ROOT
from src.rl.data import RLPool, FEATURE_DIM, node_features
from src.rl.encoder import Encoder
from src.rl.actor import Actor
from src.rl.env_static import StaticPDPEnv

ENV_KW = dict(dynamic_start=True, lambda_bal=0.0, w_veh=15000.0, dist_scale=1000.0)


def episode_transitions(pool_idx, inst, enc, qnet, feats_t, norm_dist, eps, device):
    """Chạy một episode ε-greedy, trả list transition (chỉ số nhỏ; feats tra theo pool_idx)."""
    with torch.no_grad():
        h = enc(feats_t)
    env = StaticPDPEnv(inst, **ENV_KW)
    obs = env.reset()
    trans, done = [], False

    def q_of(o):
        cur = torch.tensor([o["cur"]], device=device)
        veh = torch.tensor([o["veh"]], device=device)
        lf = torch.tensor([[o["load_frac"]]], dtype=torch.float32, device=device)
        pm = torch.tensor(o["pending_mask"], device=device).unsqueeze(0)
        am = torch.tensor(o["action_mask"], device=device).unsqueeze(0)
        dr_np = norm_dist[o["cur"]] if o["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        dr = torch.tensor(dr_np, device=device).unsqueeze(0)
        twr = torch.zeros(1, env.N, device=device)
        st = torch.tensor(o["state"], device=device).unsqueeze(0)
        return qnet(h, cur, veh, lf, pm, am, dr, twr, st), dr_np

    while not done:
        with torch.no_grad():
            q, dr_np = q_of(obs)
        valid = np.where(obs["action_mask"])[0]
        a = int(random.choice(valid)) if random.random() < eps \
            else int(torch.argmax(q, dim=-1).item())
        nobs, r, done = env.step(a)
        ndr = norm_dist[nobs["cur"]] if nobs["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        trans.append(dict(idx=pool_idx, cur=obs["cur"], veh=obs["veh"], lf=obs["load_frac"],
                          pm=obs["pending_mask"], st=obs["state"], dr=dr_np, action=a, reward=r,
                          n_cur=nobs["cur"], n_veh=nobs["veh"], n_lf=nobs["load_frac"],
                          n_pm=nobs["pending_mask"], n_am=nobs["action_mask"], n_st=nobs["state"],
                          n_dr=ndr, done=done))
        obs = nobs
    return trans, env.cost()


def learn(batch, enc, qnet, tgt_enc, tgt_q, feats_all, opt, gamma, device):
    idx = [b["idx"] for b in batch]
    feats = feats_all[idx]                                   # (B, N, F) — s và s' cùng instance
    h = enc(feats)
    with torch.no_grad():
        h_t = tgt_enc(feats)

    def stack(key, dtype=torch.float32):
        return torch.tensor(np.array([b[key] for b in batch]), dtype=dtype, device=device)

    cur = stack("cur", torch.long); veh = stack("veh", torch.long)
    lf = stack("lf").unsqueeze(-1); pm = stack("pm", torch.bool)
    st = stack("st"); dr = stack("dr"); twr = torch.zeros_like(dr)
    N = pm.shape[1]
    am_full = torch.ones(len(batch), N + 1, dtype=torch.bool, device=device)  # s: mọi action (đã chọn hợp lệ)
    act = stack("action", torch.long); rew = stack("reward"); done = stack("done")
    n_cur = stack("n_cur", torch.long); n_veh = stack("n_veh", torch.long)
    n_lf = stack("n_lf").unsqueeze(-1); n_pm = stack("n_pm", torch.bool)
    n_am = stack("n_am", torch.bool); n_st = stack("n_st"); n_dr = stack("n_dr")

    q = qnet(h, cur, veh, lf, pm, am_full, dr, twr, st)      # (B, N+1)
    q_sa = q.gather(1, act.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        # Double DQN: chọn argmax bằng online, đánh giá bằng target.
        q_next_online = qnet(h, n_cur, n_veh, n_lf, n_pm, n_am, n_dr, twr, n_st)
        a_star = q_next_online.argmax(dim=-1, keepdim=True)
        q_next_tgt = tgt_q(h_t, n_cur, n_veh, n_lf, n_pm, n_am, n_dr, twr, n_st)
        q_next = q_next_tgt.gather(1, a_star).squeeze(1)
        target = rew + gamma * q_next * (1.0 - done)

    loss = torch.nn.functional.smooth_l1_loss(q_sa, target)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(qnet.parameters()), 1.0)
    opt.step()
    return float(loss.item())


def greedy_cost(pool, idxs, enc, qnet, feats_all, norm_dists, device):
    costs = []
    for i in idxs:
        _, c = episode_transitions(i, pool[i], enc, qnet, feats_all[i:i + 1], norm_dists[i], 0.0, device)
        costs.append(c)
    return float(np.mean(costs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "rl" / "pool_dynamic_road"))
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=20000)
    ap.add_argument("--target-update", type=int, default=200)
    ap.add_argument("--eps-start", type=float, default=1.0)
    ap.add_argument("--eps-end", type=float, default=0.05)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "batch_dynamic" / "dqn_dynamic.pt"))
    args = ap.parse_args()

    device = "cpu"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    pool = RLPool(args.pool)
    feats_np = [node_features(pool[i]) for i in range(len(pool))]
    feats_all = torch.tensor(np.array(feats_np), device=device)     # (P, N, F)
    norm_dists = []
    for i in range(len(pool)):
        dm = np.asarray(pool[i].distance_matrix, dtype=np.float32)
        norm_dists.append(dm / (dm.max() + 1e-9))
    print(f"[pool] {len(pool)} instance | DQN Double, buffer={args.buffer}, batch={args.batch}")

    enc = Encoder(FEATURE_DIM, d_model=args.d_model).to(device)
    qnet = Actor(d_model=args.d_model, ctx_extra=2).to(device)
    tgt_enc = copy.deepcopy(enc); tgt_q = copy.deepcopy(qnet)
    opt = torch.optim.Adam(list(enc.parameters()) + list(qnet.parameters()), lr=args.lr)
    buf = deque(maxlen=args.buffer)
    rng = np.random.default_rng(0)
    eval_idx = list(range(min(8, len(pool))))
    history = []

    for it in range(args.iters):
        eps = args.eps_end + (args.eps_start - args.eps_end) * max(0.0, 1 - it / (0.6 * args.iters))
        i = int(rng.integers(0, len(pool)))
        trans, _ = episode_transitions(i, pool[i], enc, qnet, feats_all[i:i + 1], norm_dists[i], eps, device)
        buf.extend(trans)
        if len(buf) >= args.batch:
            for _ in range(2):
                learn(random.sample(buf, args.batch), enc, qnet, tgt_enc, tgt_q, feats_all,
                      opt, args.gamma, device)
        if (it + 1) % args.target_update == 0:
            tgt_enc.load_state_dict(enc.state_dict()); tgt_q.load_state_dict(qnet.state_dict())
        if (it + 1) % 200 == 0 or it == 0:
            gc = greedy_cost(pool, eval_idx, enc, qnet, feats_all, norm_dists, device)
            history.append({"iter": it + 1, "greedy": gc})
            print(f"iter {it + 1:4d} | eps {eps:.2f} | GREEDY J {gc:12.0f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": {"d_model": args.d_model, "feature_dim": FEATURE_DIM,
                           "dynamic_start": True, "ctx_extra": 2, "w_veh": 15000.0},
                "encoder": enc.state_dict(), "actor": qnet.state_dict(), "history": history}, out)
    print(f"[done] DQN GREEDY J: {history[0]['greedy']:.0f} -> {history[-1]['greedy']:.0f} | {out}")


if __name__ == "__main__":
    main()
