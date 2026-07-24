"""CLI: sinh một instance PDPTW từ LaDe và vẽ bản đồ các cặp (pickup -> delivery).

Ví dụ: uv run python scripts/build_instance.py --city yt --n 20
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data import load_lade
from src.instance import build_instance
from src.viz import instance_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="yt")
    ap.add_argument("--n", type=int, default=config.DEFAULT_NUM_REQUESTS, help="số cặp request")
    ap.add_argument("--vehicles", type=int, default=config.DEFAULT_NUM_VEHICLES)
    ap.add_argument("--capacity", type=int, default=config.DEFAULT_VEHICLE_CAPACITY)
    ap.add_argument("--strategy", choices=["region", "nearest"], default=config.PAIRING_STRATEGY)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pickup_df = load_lade("pickup", args.city)
    delivery_df = load_lade("delivery", args.city)

    inst = build_instance(
        pickup_df,
        delivery_df,
        num_requests=args.n,
        num_vehicles=args.vehicles,
        vehicle_capacity=args.capacity,
        strategy=args.strategy,
        seed=args.seed,
    )

    name = f"pdptw_{args.city}_n{args.n}_{args.strategy}"
    json_path = inst.to_json(config.INSTANCE_DIR / f"{name}.json")
    map_path = instance_map(inst, name=name)

    print(f"[instance] {inst.num_nodes} node, {len(inst.pairs)} request, "
          f"{inst.num_vehicles} xe, tải trọng {inst.vehicle_capacity}")
    print(f"[json] {json_path}")
    print(f"[map]  {map_path}")


if __name__ == "__main__":
    main()
