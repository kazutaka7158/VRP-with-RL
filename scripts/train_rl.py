"""CLI huấn luyện Actor-Critic (PPO) trên pool instance đã cache. Lưu mô hình .pt.

Ví dụ:
  uv run python scripts/build_rl_pool.py --n 12 --vehicles 3 --count 128 --distance haversine
  uv run python scripts/train_rl.py --pool data/rl/pool_haversine --iters 200
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.config import ROOT
from src.rl.data import RLPool, FEATURE_DIM
from src.rl.encoder import Encoder
from src.rl.actor import Actor
from src.rl.critic import Critic
from src.rl.ppo import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=str(ROOT / "data" / "rl" / "pool_road"))
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--instances-per-iter", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lambda-bal", type=float, default=1.0, help="trọng số cân bằng mềm")
    ap.add_argument("--dist-scale", type=float, default=1000.0, help="chuẩn hoá khoảng cách (reward)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "actor_critic.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    pool = RLPool(args.pool)
    print(f"[pool] {len(pool)} instance từ {args.pool} | device={device}")

    encoder = Encoder(FEATURE_DIM, d_model=args.d_model).to(device)
    actor = Actor(d_model=args.d_model).to(device)
    critic = Critic(d_model=args.d_model).to(device)

    history = train(pool, encoder, actor, critic,
                    iters=args.iters, instances_per_iter=args.instances_per_iter,
                    epochs=args.epochs, lr=args.lr, lambda_bal=args.lambda_bal,
                    dist_scale=args.dist_scale, device=device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": {"d_model": args.d_model, "feature_dim": FEATURE_DIM,
                   "lambda_bal": args.lambda_bal, "dist_scale": args.dist_scale},
        "encoder": encoder.state_dict(),
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "history": history,
    }, out)
    print(f"[done] chi phí J TB: {history[0]:.1f} -> {history[-1]:.1f} | model -> {out}")


if __name__ == "__main__":
    main()
