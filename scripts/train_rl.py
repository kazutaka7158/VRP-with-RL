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
from src.rl.encoder import Encoder, LSTMEncoder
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
    ap.add_argument("--lambda-bal", type=float, default=1.0, help="trọng số makespan (cân bằng cũ)")
    ap.add_argument("--max-orders", type=int, default=None,
                    help="trần số đơn mỗi xe (ràng buộc cứng, ép chia nhiều xe)")
    ap.add_argument("--w-veh", type=float, default=0.0, help="phạt số xe (mét/xe)")
    ap.add_argument("--w-bal-dist", type=float, default=0.0, help="phạt std quãng đường")
    ap.add_argument("--w-bal-orders", type=float, default=0.0, help="phạt std số đơn (mét/đơn-std)")
    ap.add_argument("--mb-trajs", type=int, default=1,
                    help="số trajectory/bước gradient (1=nhiều update như cũ; >1=minibatch ổn định hơn nhưng ít update)")
    ap.add_argument("--target-kl", type=float, default=0.03, help="ngưỡng KL early-stop mỗi epoch")
    ap.add_argument("--lr-decay", choices=["cosine", "linear", "none"], default="cosine",
                    help="lịch giảm learning rate")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="hệ số entropy (khám phá) ban đầu")
    ap.add_argument("--ent-final", type=float, default=None,
                    help="nếu đặt: anneal entropy ent-coef -> ent-final theo iteration")
    ap.add_argument("--dist-scale", type=float, default=1000.0, help="chuẩn hoá khoảng cách (reward)")
    ap.add_argument("--encoder", choices=["transformer", "lstm"], default="transformer",
                    help="transformer (mặc định) | lstm (Pointer Network kiểu Vinyals)")
    ap.add_argument("--dynamic-start", action="store_true",
                    help="chế độ tài xế ĐỘNG: tuyến bắt đầu tại pickup đầu, số xe phát sinh (min #tài xế)")
    ap.add_argument("--use-tw", action="store_true", help="bật ràng buộc cửa sổ thời gian (phạt mềm)")
    ap.add_argument("--speed", type=float, default=25.0, help="tốc độ di chuyển km/h (cho đồng hồ TW)")
    ap.add_argument("--w-late", type=float, default=0.0, help="trọng số phạt độ trễ (mét/phút-trễ)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "rl" / "legacy" / "actor_critic.pt"))
    ap.add_argument("--init", default=None,
                    help="checkpoint khởi tạo encoder/actor/critic (warm-start từ BC)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    torch.manual_seed(args.seed)
    pool = RLPool(args.pool)
    print(f"[pool] {len(pool)} instance từ {args.pool} | device={device}")

    ctx_extra = 2 if args.dynamic_start else 0   # đặc trưng trạng thái tuyến (orders/dist đã dùng)
    EncCls = LSTMEncoder if args.encoder == "lstm" else Encoder
    encoder = EncCls(FEATURE_DIM, d_model=args.d_model).to(device)
    actor = Actor(d_model=args.d_model, ctx_extra=ctx_extra).to(device)
    critic = Critic(d_model=args.d_model, ctx_extra=ctx_extra).to(device)

    if args.init:                                # warm-start: nạp trọng số BC pretrain
        ck = torch.load(args.init, map_location=device, weights_only=False)
        encoder.load_state_dict(ck["encoder"]); actor.load_state_dict(ck["actor"])
        if "critic" in ck:
            critic.load_state_dict(ck["critic"])
        print(f"[warm-start] nạp trọng số từ {args.init}")

    history = train(pool, encoder, actor, critic,
                    iters=args.iters, instances_per_iter=args.instances_per_iter,
                    epochs=args.epochs, lr=args.lr, lambda_bal=args.lambda_bal,
                    max_orders=args.max_orders, w_veh=args.w_veh,
                    w_bal_dist=args.w_bal_dist, w_bal_orders=args.w_bal_orders,
                    c2=args.ent_coef, c2_final=args.ent_final,
                    use_tw=args.use_tw, speed_kmh=args.speed, w_late=args.w_late,
                    dynamic_start=args.dynamic_start, mb_trajs=args.mb_trajs,
                    target_kl=args.target_kl,
                    lr_decay=args.lr_decay, dist_scale=args.dist_scale, device=device)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "config": {"d_model": args.d_model, "feature_dim": FEATURE_DIM,
                   "lambda_bal": args.lambda_bal, "dist_scale": args.dist_scale,
                   "use_tw": args.use_tw, "speed_kmh": args.speed,
                   "dynamic_start": args.dynamic_start, "max_orders": args.max_orders,
                   "w_veh": args.w_veh, "ctx_extra": ctx_extra, "encoder_type": args.encoder},
        "encoder": encoder.state_dict(),
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "history": history,
    }, out)
    print(f"[done] GREEDY J: {history[0]['greedy']:.0f} -> {history[-1]['greedy']:.0f} "
          f"| model -> {out}")


if __name__ == "__main__":
    main()
