"""CLI: giải một instance bằng mô hình RL đã huấn luyện và vẽ bản đồ tuyến.

Ví dụ:
  uv run python scripts/solve_rl.py --model outputs/rl/actor_critic.pt \
      --source hanoi --n 12 --vehicles 3 --roads
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data import generate_hanoi_data, load_lade
from src.instance import build_instance, haversine_matrix
from src.viz import solution_map
from src.osrm import osrm_route
from src.rl.solver import load_model, rl_solve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(config.OUTPUTS / "rl" / "actor_critic.pt"))
    ap.add_argument("--source", choices=["hanoi", "lade"], default="hanoi")
    ap.add_argument("--city", default="yt")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--vehicles", type=int, default=3)
    ap.add_argument("--distance", choices=["haversine", "road"], default="haversine",
                    help="khớp với metric của pool đã train")
    ap.add_argument("--roads", action="store_true", help="vẽ đường bám OSRM")
    ap.add_argument("--lambda-bal", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    if args.source == "hanoi":
        p, d = generate_hanoi_data(num_pickup=max(500, args.n * 4),
                                   num_delivery=max(500, args.n * 4), seed=args.seed)
    else:
        p = load_lade("pickup", args.city)
        d = load_lade("delivery", args.city)
    inst = build_instance(p, d, num_requests=args.n, num_vehicles=args.vehicles,
                          distance=args.distance, seed=args.seed)

    encoder, actor, cfg = load_model(args.model)
    sol = rl_solve(inst, encoder, actor, lambda_bal=args.lambda_bal)

    print(f"[RL] {inst.num_nodes} node, {len(inst.pairs)} request, "
          f"dùng {sol.used_vehicles}/{inst.num_vehicles} tài xế, "
          f"tổng ({args.distance}): {sol.total_distance / 1000:.1f} km")
    for k, (rt, dist_k) in enumerate(zip(sol.routes, sol.route_distances)):
        if len(rt) > 1:
            print(f"  tài xế {k}: {len(rt) - 1} điểm, {dist_k / 1000:.1f} km")

    road_info = None
    if args.roads:
        road_info = [
            osrm_route([(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt])
            if len(rt) > 1 else None
            for rt in sol.routes
        ]

    name = f"pdptw_rl_{args.source}_n{args.n}"
    map_path = solution_map(inst, sol, name=name, road_info=road_info)
    print(f"[map] {map_path}")


if __name__ == "__main__":
    main()
