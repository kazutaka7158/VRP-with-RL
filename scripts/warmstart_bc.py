"""Warm-start bằng Behavior Cloning từ OR-Tools động, rồi PPO fine-tune (chạy riêng).

Pha BC: giải OR-Tools động mỗi instance -> REPLAY tuyến qua env (dynamic_start) để lấy chuỗi
(state, action) -> train Encoder+Actor bằng cross-entropy bắt chước hành động OR-Tools. Lưu checkpoint
để `train_rl.py --init <ckpt>` fine-tune bằng PPO.

  uv run python scripts/warmstart_bc.py --n-demo 64 --bc-epochs 40 --out outputs/rl/batch_dynamic/bc_dynamic.pt
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.config import ROOT
from src.rl.data import RLPool, FEATURE_DIM, node_features
from src.rl.encoder import Encoder
from src.rl.actor import Actor
from src.rl.critic import Critic
from src.rl.env_static import StaticPDPEnv
from src.solver import solve_dynamic
from src.cluster_solver import cluster_solve
from src.lns import lns

W_VEH = 15000.0


def replay(inst, routes, idx, norm_dist, use_tw=False, speed=25.0):
    """Replay tuyến chuyên gia qua env động -> list (state, action). None nếu env mask không cho (bỏ)."""
    env = StaticPDPEnv(inst, dynamic_start=True, max_orders=inst.vehicle_capacity, w_veh=W_VEH,
                       lambda_bal=0.0, use_tw=use_tw, speed_kmh=speed)
    obs = env.reset()
    steps, nonempty = [], [r for r in routes if r]

    def rec(o, a):
        dr = norm_dist[o["cur"]] if o["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        return dict(idx=idx, cur=o["cur"], veh=o["veh"], lf=o["load_frac"], pm=o["pending_mask"],
                    am=o["action_mask"], st=o["state"], dr=dr, tw=env.tw_slack_row(), action=a)

    for ri, route in enumerate(nonempty):
        for node in route:
            if not obs["action_mask"][node]:
                return None
            steps.append(rec(obs, node))
            obs, _, _ = env.step(node)
        if ri < len(nonempty) - 1:                 # CLOSE giữa các tuyến
            if not obs["action_mask"][env.CLOSE]:
                return None
            steps.append(rec(obs, env.CLOSE))
            obs, _, _ = env.step(env.CLOSE)
    return steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "rl" / "pool_dynamic_road"))
    ap.add_argument("--n-demo", type=int, default=64, help="số instance sinh nhãn")
    ap.add_argument("--expert", choices=["ortools", "lns"], default="lns",
                    help="nguồn nhãn: OR-Tools (depot ảo) hoặc LNS (cluster+LNS, chất lượng cao hơn)")
    ap.add_argument("--lns-iters", type=int, default=1500, help="số iter LNS khi sinh nhãn (expert=lns)")
    ap.add_argument("--or-time", type=int, default=5)
    ap.add_argument("--bc-epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--use-tw", action="store_true", help="cửa sổ thời gian: chuyên gia + env replay enforce TW")
    ap.add_argument("--speed", type=float, default=25.0, help="tốc độ km/h (đồng hồ TW)")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "batch_dynamic" / "bc_dynamic.pt"))
    args = ap.parse_args()

    device = "cpu"
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    pool = RLPool(args.pool)
    feats_all = torch.tensor(np.array([node_features(pool[i]) for i in range(len(pool))]),
                             device=device)
    norm = []
    for i in range(len(pool)):
        dm = np.asarray(pool[i].distance_matrix, dtype=np.float32)
        norm.append(dm / (dm.max() + 1e-9))

    # --- 1. Sinh nhãn OR-Tools + replay ---
    data, ok, fail = [], 0, 0
    for i in range(min(args.n_demo, len(pool))):
        inst = pool[i]
        md = inst.max_distance or 40000.0
        if args.expert == "lns":
            init = cluster_solve(inst, cap=inst.vehicle_capacity, max_distance=md,
                                 enforce_tw=args.use_tw, tw_weight=1.0 if args.use_tw else 0.0).routes
            routes = lns(inst, init, w_veh=W_VEH, cap=inst.vehicle_capacity, max_distance=md,
                         closed=False, time_scale=1.0, iters=args.lns_iters, seed=1,
                         enforce_tw=args.use_tw, speed_kmh=args.speed)
        else:
            s = solve_dynamic(inst, time_limit=args.or_time, max_distance_m=md,
                              capacity=inst.vehicle_capacity, use_time_windows=args.use_tw,
                              speed_kmh=args.speed)
            routes = s.routes if s else None
        steps = replay(inst, routes, i, norm[i], use_tw=args.use_tw, speed=args.speed) if routes else None
        if steps:
            data.extend(steps); ok += 1
        else:
            fail += 1
        if (i + 1) % 16 == 0:
            print(f"  demo {i+1}: ok={ok} fail={fail} steps={len(data)}", flush=True)
    print(f"[demo] {ok} instance khả thi, {fail} bỏ, {len(data)} (state,action)")

    # --- 2. BC pretrain (cross-entropy) ---
    enc = Encoder(FEATURE_DIM, d_model=args.d_model).to(device)
    act = Actor(d_model=args.d_model, ctx_extra=2).to(device)
    opt = torch.optim.Adam(list(enc.parameters()) + list(act.parameters()), lr=args.lr)

    def batch_tensors(bs):
        idx = [b["idx"] for b in bs]
        h = enc(feats_all[idx])
        st = lambda k, dt=torch.float32: torch.tensor(np.array([b[k] for b in bs]), dtype=dt, device=device)
        tw_row = st("tw") if args.use_tw else torch.zeros(len(bs), h.shape[1], device=device)
        logits = act(h, st("cur", torch.long), st("veh", torch.long), st("lf").unsqueeze(-1),
                     st("pm", torch.bool), st("am", torch.bool), st("dr"),
                     tw_row, st("st"))
        return logits, st("action", torch.long)

    for ep in range(args.bc_epochs):
        random.shuffle(data)
        tot, correct, lsum = 0, 0, 0.0
        for s in range(0, len(data), args.batch):
            logits, y = batch_tensors(data[s:s + args.batch])
            loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(act.parameters()), 1.0)
            opt.step()
            lsum += loss.item() * len(y); tot += len(y)
            correct += (logits.argmax(-1) == y).sum().item()
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"BC epoch {ep+1:3d} | loss {lsum/tot:.3f} | acc {correct/tot:.3f}", flush=True)

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": {"d_model": args.d_model, "feature_dim": FEATURE_DIM,
                           "dynamic_start": True, "ctx_extra": 2, "encoder_type": "transformer",
                           "w_veh": W_VEH, "lambda_bal": 0.0, "dist_scale": 1000.0,
                           "use_tw": args.use_tw, "speed_kmh": args.speed},
                "encoder": enc.state_dict(), "actor": act.state_dict(),
                "critic": Critic(d_model=args.d_model, ctx_extra=2).state_dict()}, out)
    print(f"[done] BC -> {out}")


if __name__ == "__main__":
    main()
