"""Vẽ bản đồ lời giải theo cấu hình Mục 3 (synthetic Hà Nội, construction + LNS@300, đường bộ OSRM).

Mỗi phương pháp -> 1 HTML trong outputs/maps/section3/. Tài xế tại pickup đầu, tuyến bám đường OSRM,
tooltip số đơn/km/thu nhập (5000đ/km).

  uv run python scripts/draw_section3_maps.py --seed 200
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.rl.solver import load_model, rl_solve
from src.cluster_solver import cluster_solve
from src.solver import solve_dynamic, Solution
from src.lns import lns
from src.local_search import _route_dist_late
from src.viz import dynamic_solution_map
from src.osrm import osrm_route

MD, CAP, ITERS = 40000.0, 5, 300
RL = [("ppo", "actor_critic_dynamic.pt"), ("bc", "bc_dynamic.pt"),
      ("bcft", "actor_critic_dynamic_bcft.pt"), ("pomo", "pomo_dynamic.pt"),
      ("dqn", "dqn_dynamic.pt")]


def to_sol(inst, routes):
    routes = [r for r in routes if r]
    rd = [_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                           1.0, closed=False)[0] for rt in routes]
    s = Solution(routes=routes, route_distances=rd, total_distance=float(sum(rd)),
                 used_vehicles=len(routes))
    s.driver_starts = [inst.coords[rt[0]] for rt in routes]
    return s


def road_geo(inst, sol, tries=5):
    out = []
    for st, rt in zip(sol.driver_starts, sol.routes):
        c = [(st[0], st[1])] + [(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt]
        g = None
        for _ in range(tries):
            g = osrm_route(c)
            if g is not None:
                break
        out.append(g)
    return out


def draw(inst, sol, name):
    mp = dynamic_solution_map(inst, sol, profit_rate=5000, name=f"section3/{name}",
                              road_info=road_geo(inst, sol))
    print(f"  {name:14s} {sol.used_vehicles}xe / {sol.total_distance/1000:.1f}km -> {mp.name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()
    p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, seed=args.seed)
    inst = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40,
                          capacity=CAP, distance="road", seed=args.seed)
    print(f"[seed {args.seed}] n=40, đường bộ OSRM, LNS@{ITERS}")

    def LNS(routes):
        return lns(inst, routes, w_veh=15000, cap=CAP, max_distance=MD, closed=False,
                   time_scale=1.0, iters=ITERS, seed=1)

    # OR-Tools (tham chiếu)
    draw(inst, solve_dynamic(inst, time_limit=20, max_distance_m=MD, capacity=CAP), "ortools")
    # Cluster + LNS
    draw(inst, to_sol(inst, LNS(cluster_solve(inst, cap=CAP, max_distance=MD).routes)), "cluster_lns")
    # RL + LNS
    for tag, fn in RL:
        enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / fn))
        g = rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000).routes
        draw(inst, to_sol(inst, LNS(g)), f"{tag}_lns")


if __name__ == "__main__":
    main()
