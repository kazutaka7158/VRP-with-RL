"""CLI: dựng pool instance offline cho huấn luyện RL (cache ma trận khoảng cách).

Ví dụ:
  uv run python scripts/build_rl_pool.py --n 15 --vehicles 3 --count 64 --distance road
  uv run python scripts/build_rl_pool.py --n 10 --vehicles 3 --count 32 --distance haversine
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.rl.data import save_instance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15, help="số request mỗi instance")
    ap.add_argument("--vehicles", type=int, default=3)
    ap.add_argument("--count", type=int, default=64, help="số instance trong pool")
    ap.add_argument("--distance", choices=["road", "haversine"], default="road",
                    help="road = OSRM (cache), haversine = nhanh (test pipeline)")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--deadline", type=int, default=None,
                    help="hạn giao (phút) sau khi mở cửa sổ pickup — sinh TW cho pool")
    ap.add_argument("--dynamic-start", action="store_true",
                    help="chế độ tài xế động: không sinh node xuất phát, thêm max_distance")
    ap.add_argument("--max-distance", type=float, default=40.0, help="trần km/tuyến (dynamic)")
    ap.add_argument("--capacity", type=int, default=5, help="trần số đơn/tuyến (dynamic)")
    ap.add_argument("--out", default=None, help="thư mục pool (mặc định data/rl/pool_<distance>)")
    args = ap.parse_args()

    out = Path(args.out) if args.out else ROOT / "data" / "rl" / f"pool_{args.distance}"
    out.mkdir(parents=True, exist_ok=True)

    for i in range(args.count):
        seed = args.seed_start + i
        p, d = generate_hanoi_data(num_pickup=max(500, args.n * 4),
                                   num_delivery=max(500, args.n * 4), seed=seed)
        inst = build_instance(p, d, num_requests=args.n, num_vehicles=args.vehicles,
                              distance=args.distance, delivery_deadline_min=args.deadline,
                              dynamic_start=args.dynamic_start, max_distance_km=args.max_distance,
                              capacity=args.capacity, seed=seed)
        save_instance(inst, out / f"inst_{i:05d}.npz")
        if (i + 1) % 10 == 0 or i + 1 == args.count:
            print(f"  {i + 1}/{args.count} instance", flush=True)

    print(f"[pool] {args.count} instance -> {out}")


if __name__ == "__main__":
    main()
