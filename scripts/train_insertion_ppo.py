"""PPO cho DYNAMIC INSERTION với WARM-START từ quy tắc θ.

Pha 1 (BC): bắt chước hành động của quy tắc θ -> policy khởi đầu NGANG θ (không tệ hơn).
Pha 2 (PPO): fine-tune với critic (baseline) + clip để cố VƯỢT θ. So sánh held-out RL vs θ.

  uv run python scripts/train_insertion_ppo.py --ppo-iters 120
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
from src.dynamic_insertion import OnlineState
from src.rl.insertion_policy import (InsertionPolicy, Critic, _route_feats, state_feats,
                                     theta_action, greedy_rollout, solve_batch, _cost)

CAP, MD, SPEED = 5, 40000.0, 25.0
THETA, SCALE = 8000.0, 15000.0
BATCH_N = 5


def make_episode(seed, n=30, split_min=40.0, bi=80):
    p, d = generate_hanoi_data(seed=seed)
    inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=seed, delivery_deadline_min=60)
    tw = np.asarray(inst.time_windows)
    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
    init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + split_min]
    online = [k for k in orders if k not in init]
    r0 = solve_batch(inst, [inst.pairs[k] for k in init], iters=bi)
    gc, gm = greedy_rollout(inst, r0, online, THETA, batch_iters=bi)
    return dict(inst=inst, r0=r0, online=online, gc=gc, gm=gm, bi=bi)


def run_episode(e, policy, mode, theta=THETA):
    """mode='bc' -> trả list (rf,df,target θ); 'ppo' -> trả (steps, cost) với steps=(rf,df,sf,action,logp)."""
    inst, r0, online, bi = e["inst"], e["r0"], e["online"], e["bi"]
    state = OnlineState(inst, [list(r) for r in r0], cap=CAP, max_distance=MD, speed_kmh=SPEED)
    tw = state.tw
    rec = []
    for t, k in enumerate(online):
        p, d = inst.pairs[k]; t_now = tw[p][0]
        cands = state.candidates(p, d, t_now)
        rf, df = _route_feats(state, cands, p, d)
        if mode == "bc":
            a = theta_action(cands, theta)
            rec.append((rf, df, a))
        else:
            sf = state_feats(state, cands, len(online) - t, len(online))
            logits = policy.logits(rf, df)
            dist = torch.distributions.Categorical(logits=logits)
            a = int(dist.sample())
            rec.append((rf, df, sf, a, dist.log_prob(torch.tensor(a)).detach()))
        if a < len(cands):
            state.apply_insert(cands[a]["ridx"], cands[a]["cand"], cands[a]["delta"])
        else:
            state.defer(p, d)
        if state.should_batch(t_now, BATCH_N):
            state.batch_reopt(t_now, iters=bi)
    state.batch_reopt(float(tw[:, 1].max()), iters=bi)
    return (rec, _cost(state.metrics())) if mode == "ppo" else rec


def eval_rl(e, policy):
    inst, r0, online, bi = e["inst"], e["r0"], e["online"], e["bi"]
    state = OnlineState(inst, [list(r) for r in r0], cap=CAP, max_distance=MD, speed_kmh=SPEED)
    tw = state.tw
    for t, k in enumerate(online):
        p, d = inst.pairs[k]; t_now = tw[p][0]
        cands = state.candidates(p, d, t_now)
        rf, df = _route_feats(state, cands, p, d)
        a = int(torch.argmax(policy.logits(rf, df)))
        if a < len(cands):
            state.apply_insert(cands[a]["ridx"], cands[a]["cand"], cands[a]["delta"])
        else:
            state.defer(p, d)
        if state.should_batch(t_now, BATCH_N):
            state.batch_reopt(t_now, iters=bi)
    state.batch_reopt(float(tw[:, 1].max()), iters=bi)
    return _cost(state.metrics()), state.metrics()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=20)
    ap.add_argument("--bc-epochs", type=int, default=15)
    ap.add_argument("--ppo-iters", type=int, default=120)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "dynamic_insertion" / "insertion_ppo.pt"))
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)

    print(f"[precompute] {args.n_train} episode...", flush=True)
    data = [make_episode(s) for s in range(args.n_train)]
    print(f"[precompute] baseline θ cost TB = {np.mean([e['gc'] for e in data]):.0f}", flush=True)

    policy, critic = InsertionPolicy(), Critic()
    optp = torch.optim.Adam(policy.parameters(), lr=args.lr)
    optc = torch.optim.Adam(critic.parameters(), lr=1e-3)

    # --- Pha 1: BC bắt chước θ ---
    bc = [s for e in data for s in run_episode(e, policy, "bc")]
    for ep in range(args.bc_epochs):
        random.shuffle(bc); tot = correct = 0; lsum = 0.0
        for rf, df, a in bc:
            logits = policy.logits(rf, df).unsqueeze(0)
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor([a]))
            optp.zero_grad(); loss.backward(); optp.step()
            lsum += loss.item(); tot += 1; correct += int(torch.argmax(logits) == a)
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"BC epoch {ep+1:2d} | loss {lsum/tot:.3f} | acc {correct/tot:.3f}", flush=True)
    bc_wins = sum(eval_rl(e, policy)[0] < e["gc"] for e in data)
    print(f"[BC xong] RL(argmax) thắng θ trên {bc_wins}/{len(data)} train (kỳ vọng ~hoà)", flush=True)

    # --- Pha 2: PPO fine-tune ---
    rng = np.random.default_rng(0); hist = []
    for it in range(args.ppo_iters):
        traj, costs = [], []
        for _ in range(3):
            e = data[int(rng.integers(0, len(data)))]
            steps, cost = run_episode(e, policy, "ppo")
            ret = -(cost - e["gc"]) / SCALE                 # advantage-to-go so với baseline θ
            for (rf, df, sf, a, lp) in steps:
                traj.append((rf, df, sf, a, lp, ret))
            costs.append(cost)
        rets = torch.tensor([t[5] for t in traj]); rets = (rets - rets.mean()) / (rets.std() + 1e-6)
        for _ in range(args.ppo_epochs):
            ploss = vloss = ent = 0.0
            for (rf, df, sf, a, old_lp, _), R in zip(traj, rets):
                logits = policy.logits(rf, df)
                dist = torch.distributions.Categorical(logits=logits)
                new_lp = dist.log_prob(torch.tensor(a))
                v = critic(sf)
                adv = (R - v).detach()
                ratio = torch.exp(new_lp - old_lp)
                ploss = ploss - torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv)
                vloss = vloss + (v - R) ** 2
                ent = ent + dist.entropy()
            n = len(traj)
            loss = ploss / n + 0.5 * vloss / n - 0.01 * ent / n
            optp.zero_grad(); optc.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(list(policy.parameters()) + list(critic.parameters()), 1.0)
            optp.step(); optc.step()
        hist.append(np.mean(costs) - np.mean([e["gc"] for e in data]))
        if (it + 1) % 20 == 0 or it == 0:
            print(f"PPO iter {it+1:3d} | cost−θ TB (sample) = {np.mean(hist[-20:]):+.0f}", flush=True)

    torch.save({"policy": policy.state_dict(), "critic": critic.state_dict()}, args.out)
    print(f"[done] -> {args.out}")

    print("\n=== Held-out (seed 200–203): RL(argmax) vs θ ===")
    for s in [200, 201, 202, 203]:
        e = make_episode(s)
        rc, rm = eval_rl(e, policy)
        print(f"seed {s}: θ {e['gm']['vehicles']}xe/{e['gm']['km']:.1f}km/mất{e['gm']['lost']} ({e['gc']:.0f}) | "
              f"RL {rm['vehicles']}xe/{rm['km']:.1f}km/mất{rm['lost']} ({rc:.0f}) | "
              f"{'RL THẮNG' if rc < e['gc'] else 'θ' if rc > e['gc'] else 'HOÀ'}")


if __name__ == "__main__":
    main()
