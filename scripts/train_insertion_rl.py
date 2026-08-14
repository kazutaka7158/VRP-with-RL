"""Huấn luyện policy RL cho DYNAMIC INSERTION (chọn chèn tuyến nào / hoãn).

REINFORCE với baseline = quy tắc ngưỡng θ (advantage = cost_RL − cost_θ). Batch-init dựng sẵn 1 lần/instance
để tăng tốc. Đánh giá trên seed held-out: RL (argmax) vs θ-rule.

  uv run python scripts/train_insertion_rl.py --iters 150
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.rl.insertion_policy import (InsertionPolicy, rollout, greedy_rollout, solve_batch)

CAP, MD = 5, 40000.0
THETA = 8000.0
SCALE = 15000.0                                        # chuẩn hoá advantage (~1 xe)


def make_episode(seed, n=30, split_min=40.0, batch_iters=80):
    p, d = generate_hanoi_data(seed=seed)
    inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=seed, delivery_deadline_min=60)
    tw = np.asarray(inst.time_windows)
    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
    init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + split_min]
    online = [k for k in orders if k not in init]
    r0 = solve_batch(inst, [inst.pairs[k] for k in init], iters=batch_iters)
    gc, gm = greedy_rollout(inst, r0, online, THETA, batch_iters=batch_iters)
    return dict(inst=inst, r0=r0, online=online, gc=gc, gm=gm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-iters", type=int, default=80)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "dynamic_insertion" / "insertion_policy.pt"))
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    print(f"[precompute] dựng {args.n_train} episode train (batch-init + baseline θ)...", flush=True)
    data = []
    for s in range(args.n_train):
        try:
            data.append(make_episode(s, batch_iters=args.batch_iters))
        except Exception as e:
            print(f"  seed {s} bỏ ({e})", flush=True)
    print(f"[precompute] {len(data)} episode. baseline θ cost TB = {np.mean([e['gc'] for e in data]):.0f}", flush=True)

    policy = InsertionPolicy()
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    rng = np.random.default_rng(0)
    hist = []
    run_std = 1.0
    for it in range(args.iters):
        e = data[int(rng.integers(0, len(data)))]
        rl_cost, logps, ents, m = rollout(e["inst"], e["r0"], e["online"], policy, batch_iters=args.batch_iters)
        raw = (rl_cost - e["gc"]) / SCALE
        run_std = 0.95 * run_std + 0.05 * abs(raw)                 # chuẩn hoá scale gradient
        adv = raw / (run_std + 1e-6)
        loss = adv * torch.stack(logps).sum() - 0.02 * torch.stack(ents).sum()   # + entropy khuyến khích khám phá
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        hist.append(rl_cost - e["gc"])
        if (it + 1) % 25 == 0 or it == 0:
            print(f"iter {it+1:4d} | adv(rl−θ) TB50 = {np.mean(hist[-50:]):+.0f} "
                  f"(âm = RL tốt hơn θ)", flush=True)

    torch.save({"state": policy.state_dict()}, args.out)
    print(f"[done] -> {args.out}")

    # --- Đánh giá held-out ---
    print("\n=== Đánh giá held-out (seed 200–203): RL(argmax) vs θ-rule ===")
    for s in [200, 201, 202, 203]:
        e = make_episode(s, batch_iters=args.batch_iters)
        rl_cost, _, _, rm = rollout(e["inst"], e["r0"], e["online"], policy, greedy=True, batch_iters=args.batch_iters)
        print(f"seed {s}: θ-rule {e['gm']['vehicles']}xe/{e['gm']['km']:.1f}km/mất{e['gm']['lost']} (cost {e['gc']:.0f}) | "
              f"RL {rm['vehicles']}xe/{rm['km']:.1f}km/mất{rm['lost']} (cost {rl_cost:.0f}) | "
              f"{'RL THẮNG' if rl_cost < e['gc'] else 'θ thắng'}")


if __name__ == "__main__":
    main()
