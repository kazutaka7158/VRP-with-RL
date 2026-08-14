"""CLI: giải một instance bằng mô hình RL đã huấn luyện và vẽ bản đồ tuyến.

Ví dụ:
  uv run python scripts/solve_rl.py --model outputs/rl/legacy/actor_critic.pt \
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
    ap.add_argument("--model", default=str(config.OUTPUTS / "rl" / "legacy" / "actor_critic.pt"))
    ap.add_argument("--source", choices=["hanoi", "lade"], default="hanoi")
    ap.add_argument("--city", default="yt")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--vehicles", type=int, default=3)
    ap.add_argument("--distance", choices=["haversine", "road"], default="haversine",
                    help="khớp với metric của pool đã train")
    ap.add_argument("--roads", action="store_true", help="vẽ đường bám OSRM")
    ap.add_argument("--lambda-bal", type=float, default=1.0)
    ap.add_argument("--max-orders", type=int, default=None,
                    help="trần số đơn/xe (phải khớp lúc train để áp ràng buộc lúc suy luận)")
    ap.add_argument("--map-name", default=None, help="tên file HTML riêng (mặc định pdptw_rl_<source>_n<n>)")
    ap.add_argument("--samples", type=int, default=1,
                    help=">1: lấy mẫu N lời giải, giữ tốt nhất (thoát local optimum của greedy)")
    ap.add_argument("--local-search", action="store_true",
                    help="tinh chỉnh output bằng relocate cặp p→d (≈ chất lượng OR-Tools, ~0.5s)")
    ap.add_argument("--ls-w-late", type=float, default=300.0,
                    help="trọng số phạt trễ trong local-search (cao -> ưu tiên đúng giờ)")
    ap.add_argument("--use-tw", action="store_true", help="bật ràng buộc cửa sổ thời gian (khớp lúc train)")
    ap.add_argument("--speed", type=float, default=25.0, help="tốc độ km/h (đồng hồ TW)")
    ap.add_argument("--deadline", type=int, default=None,
                    help="hạn giao (phút) sau khi mở cửa sổ pickup — cho TW")
    ap.add_argument("--dynamic-start", action="store_true",
                    help="chế độ tài xế động (tuyến bắt đầu tại pickup đầu, số xe phát sinh)")
    ap.add_argument("--max-distance", type=float, default=40.0, help="trần km/tuyến (dynamic)")
    ap.add_argument("--capacity", type=int, default=5, help="trần số đơn/tuyến (dynamic)")
    ap.add_argument("--profit-rate", type=float, default=5000.0, help="thu nhập đ/km (báo cáo)")
    ap.add_argument("--w-veh", type=float, default=8000.0, help="phạt số xe (khớp lúc train)")
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()

    if args.source == "hanoi":
        p, d = generate_hanoi_data(num_pickup=max(500, args.n * 4),
                                   num_delivery=max(500, args.n * 4), seed=args.seed)
    else:
        p = load_lade("pickup", args.city)
        d = load_lade("delivery", args.city)
    inst = build_instance(p, d, num_requests=args.n, num_vehicles=args.vehicles,
                          distance=args.distance, delivery_deadline_min=args.deadline,
                          dynamic_start=args.dynamic_start, max_distance_km=args.max_distance,
                          capacity=args.capacity, seed=args.seed)

    encoder, actor, cfg = load_model(args.model)
    use_tw = args.use_tw or bool(cfg.get("use_tw", False))
    speed = cfg.get("speed_kmh", args.speed)
    dyn = args.dynamic_start or bool(cfg.get("dynamic_start", False))
    sol = rl_solve(inst, encoder, actor, lambda_bal=args.lambda_bal, max_orders=args.max_orders,
                   use_tw=use_tw, speed_kmh=speed, samples=args.samples,
                   greedy=(args.samples <= 1), dynamic_start=dyn, w_veh=args.w_veh)

    if dyn:
        from src.viz import dynamic_solution_map
        road_info = None
        if args.roads:
            road_info = [
                osrm_route([(sol.driver_starts[k][0], sol.driver_starts[k][1])]
                           + [(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt])
                if rt else None for k, rt in enumerate(sol.routes)]
        name = args.map_name or f"pdptw_dynamic_{args.source}_n{args.n}"
        print(f"[RL động] {len(sol.routes)} tài xế | {sol.total_distance/1000:.1f} km | "
              f"thu nhập {args.profit_rate * sol.total_distance/1000:,.0f}đ")
        for k, (rt, dk) in enumerate(zip(sol.routes, sol.route_distances)):
            n_ord = sum(1 for nd in rt if nd in {pp for pp, _ in inst.pairs})
            print(f"  tài xế {k}: {n_ord} đơn, {dk/1000:.1f} km, {args.profit_rate*dk/1000:,.0f}đ")
        mp = dynamic_solution_map(inst, sol, profit_rate=args.profit_rate, name=name,
                                  road_info=road_info)
        print(f"[map] {mp}")
        return

    if args.local_search:
        import numpy as np
        from src.local_search import local_search
        from src.solver import Solution
        routes = local_search(inst, sol.routes, w_late=args.ls_w_late, speed_kmh=speed,
                              max_orders=args.max_orders)
        dm = np.asarray(inst.distance_matrix, dtype=float)
        rd = [float(sum(dm[rt[i]][rt[i + 1]] for i in range(len(rt) - 1))) for rt in routes]
        starts = set(inst.starts)
        used = sum(1 for rt in routes if any(nd not in starts for nd in rt))
        sol = Solution(routes=routes, route_distances=rd,
                       total_distance=float(sum(rd)), used_vehicles=used)
        print("[local-search] đã tinh chỉnh output RL")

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

    name = args.map_name or f"pdptw_rl_{args.source}_n{args.n}"
    map_path = solution_map(inst, sol, name=name, road_info=road_info)
    print(f"[map] {map_path}")


if __name__ == "__main__":
    main()
