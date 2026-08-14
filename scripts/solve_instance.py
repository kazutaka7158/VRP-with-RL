"""CLI: dựng instance PDPTW nhiều tài xế rồi giải, vẽ tuyến cho từng tài xế.

Ví dụ: uv run python scripts/solve_instance.py --city yt --n 20 --vehicles 4
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data import load_lade, generate_hanoi_data
from src.instance import build_instance, haversine_matrix
from src.solver import solve
from src.viz import instance_map, solution_map
from src.osrm import osrm_route


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["lade", "hanoi"], default="lade",
                    help="lade = dữ liệu LaDe thật; hanoi = synthetic ở Hà Nội")
    ap.add_argument("--city", default="yt")
    ap.add_argument("--n", type=int, default=config.DEFAULT_NUM_REQUESTS, help="số cặp request")
    ap.add_argument("--vehicles", type=int, default=config.DEFAULT_NUM_VEHICLES)
    ap.add_argument("--capacity", type=int, default=config.DEFAULT_VEHICLE_CAPACITY)
    ap.add_argument("--strategy", choices=["region", "nearest"], default=config.PAIRING_STRATEGY)
    ap.add_argument("--mode", choices=["multi_start", "centroid"], default="multi_start")
    ap.add_argument("--closed", action="store_true", help="tuyến đóng (quay về xuất phát)")
    ap.add_argument("--time-limit", type=int, default=10, help="giới hạn thời gian giải (giây)")
    ap.add_argument("--span-coeff", type=int, default=100,
                    help="hệ số cân bằng tải giữa tài xế (0 = chỉ tối thiểu tổng quãng đường)")
    ap.add_argument("--roads", action="store_true",
                    help="vẽ đường đi bám road thật qua OSRM (cần mạng)")
    ap.add_argument("--distance", choices=["haversine", "road"], default="haversine",
                    help="ma trận solver tối ưu: haversine (chim bay) hoặc road (OSRM đường bộ)")
    ap.add_argument("--tw", action="store_true", help="bật ràng buộc cửa sổ thời gian (TW)")
    ap.add_argument("--deadline", type=int, default=None,
                    help="hạn giao (phút sau khi mở cửa sổ lấy) cho điểm giao khi bật --tw")
    ap.add_argument("--speed", type=float, default=25.0, help="tốc độ km/h để quy đổi thời gian")
    ap.add_argument("--solution-limit", type=int, default=None,
                    help="dừng sau N lời giải đầu (1 = chỉ PCI khởi tạo, bỏ qua GLS)")
    ap.add_argument("--map-name", default=None, help="tên file HTML riêng (mặc định pdptw_<label>_n<n>_<mode>)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.source == "hanoi":
        pickup_df, delivery_df = generate_hanoi_data(seed=args.seed)
    else:
        pickup_df = load_lade("pickup", args.city)
        delivery_df = load_lade("delivery", args.city)

    inst = build_instance(
        pickup_df, delivery_df,
        num_requests=args.n, num_vehicles=args.vehicles, vehicle_capacity=args.capacity,
        strategy=args.strategy, mode=args.mode, open_route=not args.closed,
        distance=args.distance, delivery_deadline_min=args.deadline, seed=args.seed,
    )
    optimized = "đường bộ" if args.distance == "road" else "đường chim bay"
    print(f"[instance] {inst.num_nodes} node, {len(inst.pairs)} request, "
          f"{inst.num_vehicles} tài xế, mode={args.mode}, "
          f"{'mở' if inst.open_route else 'đóng'}, tối ưu theo {optimized}"
          + (f", TW bật (speed={args.speed}km/h)" if args.tw else ""))

    sol = solve(inst, time_limit=args.time_limit, span_coefficient=args.span_coeff,
                use_time_windows=args.tw, speed_kmh=args.speed,
                solution_limit=args.solution_limit)
    if sol is None:
        print("[solver] KHÔNG tìm được lời giải khả thi.")
        return

    # Hình học đường bộ (OSRM /route) theo từng tuyến — chỉ khi bật --roads (để vẽ + đo).
    road_info = None
    if args.roads:
        road_info = [
            osrm_route([(inst.coords[n][0], inst.coords[n][1]) for n in route])
            if len(route) > 1 else None
            for route in sol.routes
        ]

    # Cự ly chim bay (haversine) tính độc lập để luôn hiển thị song song với đường bộ.
    crow_mat = haversine_matrix(inst.coords)

    def crow_len(route):
        return sum(crow_mat[route[i]][route[i + 1]] for i in range(len(route) - 1))

    def road_len(k, route):
        if road_info and road_info[k]:
            return road_info[k]["distance"]
        if args.distance == "road":
            return sol.route_distances[k]
        return None

    active = [(k, r) for k, r in enumerate(sol.routes) if len(r) > 1]
    crow_total = sum(crow_len(r) for _, r in active) / 1000
    road_each = [road_len(k, r) for k, r in active]
    road_total = (sum(v for v in road_each if v is not None) / 1000
                  if any(v is not None for v in road_each) else None)

    head = f"[solver] (tối ưu theo {optimized}) tổng chim bay: {crow_total:.1f} km"
    if road_total is not None:
        head += f" | tổng đường bộ: {road_total:.1f} km"
    print(head + f", dùng {sol.used_vehicles}/{inst.num_vehicles} tài xế")

    for k, route in active:
        line = f"  tài xế {k}: {len(route) - 1} điểm, chim bay {crow_len(route) / 1000:.1f} km"
        road = road_len(k, route)
        if road is not None:
            line += f", đường bộ {road / 1000:.1f} km"
        print(line)

    label = "hanoi" if args.source == "hanoi" else args.city
    name = args.map_name or f"pdptw_{label}_n{args.n}_{args.mode}"
    inst.to_json(config.INSTANCE_DIR / f"{name}.json")
    instance_map(inst, name=f"{name}_instance")
    map_path = solution_map(inst, sol, name=f"{name}_solution", road_info=road_info)
    print(f"[map] {map_path}")


if __name__ == "__main__":
    main()
