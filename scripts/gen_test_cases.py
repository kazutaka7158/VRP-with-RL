"""Sinh bộ test-case maps instance synthetic Hà Nội với các bộ tham số khác nhau.

Mỗi test case = một cấu hình (số đơn / số xe / độ phân tán / cửa sổ thời gian / mode / tải trọng).
Xuất instance map (.html) vào outputs/maps/test_cases/ để mắt thường kiểm tra dữ liệu sinh.

Ví dụ:
  uv run python scripts/gen_test_cases.py
  uv run python scripts/gen_test_cases.py --distance road   # bám đường (chậm, giới hạn ~100 node)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import generate_hanoi_data
from src.instance import build_instance
from src.viz import instance_map

# (label, jitter_km, params build_instance). Seed cố định -> khác biệt thuần do tham số.
TEST_CASES = [
    ("baseline_n40_v8",     1.5, dict(num_requests=40, num_vehicles=8)),
    ("small_n15_v3",        1.5, dict(num_requests=15, num_vehicles=3)),
    ("large_n60_v12",       1.5, dict(num_requests=60, num_vehicles=12)),
    ("tight_cluster_j0.5",  0.5, dict(num_requests=40, num_vehicles=8)),
    ("spread_j3.0",         3.0, dict(num_requests=40, num_vehicles=8)),
    ("many_veh_n20_v10",    1.5, dict(num_requests=20, num_vehicles=10)),
    ("centroid_mode",       1.5, dict(num_requests=40, num_vehicles=8, mode="centroid")),
    ("low_capacity_q2",     1.5, dict(num_requests=40, num_vehicles=8, vehicle_capacity=2)),
    ("tight_tw_deadline60", 1.5, dict(num_requests=40, num_vehicles=8, delivery_deadline_min=60)),
    ("loose_tw_deadline480", 1.5, dict(num_requests=40, num_vehicles=8, delivery_deadline_min=480)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--distance", choices=["haversine", "road"], default="haversine")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out-dir", default="test_cases", help="thư mục con trong outputs/maps")
    args = ap.parse_args()

    for label, jitter, params in TEST_CASES:
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, jitter_km=jitter,
                                   seed=args.seed)
        inst = build_instance(p, d, distance=args.distance, seed=args.seed, **params)
        path = instance_map(inst, name=f"{args.out_dir}/{label}")
        print(f"[{label:22s}] {inst.num_nodes:3d} node, {len(inst.pairs)} đơn, "
              f"{inst.num_vehicles} xe -> {path}")


if __name__ == "__main__":
    main()
