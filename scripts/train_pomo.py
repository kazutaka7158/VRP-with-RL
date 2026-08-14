"""POMO (Kwon 2020) cho MS-OPDP động — multi-start + shared baseline, không cần critic.

Mỗi instance: N rollout, rollout thứ i ÉP pickup i làm hành động đầu (khai thác đối xứng "mọi node
có thể là điểm bắt đầu"). Baseline = TRUNG BÌNH cost của N rollout -> advantage = cost_i − mean.
REINFORCE: loss = mean_i (cost_i − mean)/std · Σ_t logπ. Variance thấp hơn nhiều vanilla PPO.

  uv run python scripts/train_pomo.py --pool data/rl/pool_dynamic_road --iters 1000
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from torch.distributions import Categorical

from src.config import ROOT
from src.rl.data import RLPool, FEATURE_DIM, node_features
from src.rl.encoder import Encoder
from src.rl.actor import Actor
from src.rl.env_static import StaticPDPEnv

ENV_KW = dict(dynamic_start=True, lambda_bal=0.0, w_veh=15000.0, dist_scale=1000.0)  # TW bổ sung ở main


def rollout(inst, h, norm_dist, first_pickup, act, device):
    """Một rollout ÉP hành động đầu = first_pickup, còn lại sample. Trả (Σ logπ, cost)."""
    env = StaticPDPEnv(inst, **ENV_KW)
    obs = env.reset()
    logps, done, first = [], False, True
    while not done:
        cur = torch.tensor([obs["cur"]], device=device)
        veh = torch.tensor([obs["veh"]], device=device)
        lf = torch.tensor([[obs["load_frac"]]], dtype=torch.float32, device=device)
        pm = torch.tensor(obs["pending_mask"], device=device).unsqueeze(0)
        am = torch.tensor(obs["action_mask"], device=device).unsqueeze(0)
        dr_np = norm_dist[obs["cur"]] if obs["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        dr = torch.tensor(dr_np, device=device).unsqueeze(0)
        st = torch.tensor(obs["state"], device=device).unsqueeze(0)
        twr = torch.tensor(env.tw_slack_row(), device=device).unsqueeze(0)
        logits = act(h, cur, veh, lf, pm, am, dr, twr, st)
        dist = Categorical(logits=logits)
        if first:
            a = first_pickup; first = False
        else:
            a = int(dist.sample().item())
        logps.append(dist.log_prob(torch.tensor([a], device=device)))
        obs, _, done = env.step(a)
    return torch.stack(logps).sum(), env.cost()


def greedy_cost(inst, h, norm_dist, act, device):
    env = StaticPDPEnv(inst, **ENV_KW); obs = env.reset(); done = False
    while not done:
        cur = torch.tensor([obs["cur"]], device=device); veh = torch.tensor([obs["veh"]], device=device)
        lf = torch.tensor([[obs["load_frac"]]], dtype=torch.float32, device=device)
        pm = torch.tensor(obs["pending_mask"], device=device).unsqueeze(0)
        am = torch.tensor(obs["action_mask"], device=device).unsqueeze(0)
        dr_np = norm_dist[obs["cur"]] if obs["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        dr = torch.tensor(dr_np, device=device).unsqueeze(0)
        st = torch.tensor(obs["state"], device=device).unsqueeze(0)
        twr = torch.tensor(env.tw_slack_row(), device=device).unsqueeze(0)
        logits = act(h, cur, veh, lf, pm, am, dr, twr, st)
        obs, _, done = env.step(int(torch.argmax(logits, -1).item()))
    return env.cost()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "rl" / "pool_dynamic_road"))
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--inst-per-iter", type=int, default=2)
    ap.add_argument("--n-start", type=int, default=20, help="số pickup khởi đầu / instance (POMO)")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--init", default=None, help="warm-start (vd BC checkpoint)")
    ap.add_argument("--use-tw", action="store_true", help="bật cửa sổ thời gian (mask cứng + phạt trễ)")
    ap.add_argument("--w-late", type=float, default=100.0, help="trọng số phạt trễ (mét/phút)")
    ap.add_argument("--speed", type=float, default=25.0, help="tốc độ km/h (đồng hồ TW)")
    ap.add_argument("--max-orders", type=int, default=5, help="trần số đơn/tuyến")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "batch_dynamic" / "pomo_dynamic.pt"))
    args = ap.parse_args()
    if args.use_tw:
        ENV_KW.update(use_tw=True, w_late=args.w_late, speed_kmh=args.speed, max_orders=args.max_orders)

    device = "cpu"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    pool = RLPool(args.pool)
    feats = [torch.tensor(node_features(pool[i]), device=device).unsqueeze(0) for i in range(len(pool))]
    norm = []
    for i in range(len(pool)):
        dm = np.asarray(pool[i].distance_matrix, np.float32)
        norm.append((dm / (dm.max() + 1e-9)).astype(np.float32))
    pickups = [sorted({p for p, _ in pool[i].pairs}) for i in range(len(pool))]

    enc = Encoder(FEATURE_DIM, d_model=args.d_model).to(device)
    act = Actor(d_model=args.d_model, ctx_extra=2).to(device)
    if args.init:
        ck = torch.load(args.init, map_location=device, weights_only=False)
        enc.load_state_dict(ck["encoder"]); act.load_state_dict(ck["actor"])
        print(f"[warm-start] {args.init}")
    opt = torch.optim.Adam(list(enc.parameters()) + list(act.parameters()), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(0)
    history = []

    for it in range(args.iters):
        opt.zero_grad(); batch_loss = 0.0
        for _ in range(args.inst_per_iter):
            i = int(rng.integers(0, len(pool)))
            h = enc(feats[i])                                # (1,N,d) — chia sẻ cho N rollout
            starts = random.sample(pickups[i], min(args.n_start, len(pickups[i])))
            logps, costs = [], []
            for sp in starts:
                lp, c = rollout(pool[i], h, norm[i], sp, act, device)
                logps.append(lp); costs.append(c)
            costs_t = torch.tensor(costs, dtype=torch.float32, device=device)
            adv = (costs_t - costs_t.mean()) / (costs_t.std() + 1e-6)   # shared baseline
            loss = (adv * torch.stack(logps)).mean()          # REINFORCE (minimise cost)
            (loss / args.inst_per_iter).backward()
            batch_loss += loss.item() / args.inst_per_iter
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(act.parameters()), 1.0)
        opt.step(); sched.step()
        if (it + 1) % 200 == 0 or it == 0:
            gc = float(np.mean([greedy_cost(pool[j], enc(feats[j]), norm[j], act, device)
                                for j in range(min(8, len(pool)))]))
            history.append({"iter": it + 1, "greedy": gc})
            print(f"iter {it+1:4d} | loss {batch_loss:+.3f} | GREEDY J {gc:12.0f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": {"d_model": args.d_model, "feature_dim": FEATURE_DIM, "dynamic_start": True,
                           "ctx_extra": 2, "encoder_type": "transformer", "w_veh": 15000.0,
                           "use_tw": args.use_tw, "speed_kmh": args.speed, "max_orders": args.max_orders},
                "encoder": enc.state_dict(), "actor": act.state_dict(), "history": history}, out)
    print(f"[done] POMO GREEDY J: {history[0]['greedy']:.0f} -> {history[-1]['greedy']:.0f} | {out}")


if __name__ == "__main__":
    main()
