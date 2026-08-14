"""Chạy các thuật toán trên instance land_constrained, vẽ map vào 2 folder (no_tw / tw).

- no_tw/: ortools_pci, ortools_pci_gls, ppo_edge, ppo_balanced
- tw/:    ortools_pci, ortools_pci_gls, ppo_ls_w100, ppo_ls_w300
Cùng instance seed=100, n=40, v=8, đường bộ OSRM. Tuyến vẽ bám đường thật.

  uv run python scripts/draw_land_constrained.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.solver import solve, Solution
from src.rl.solver import load_model, rl_solve
from src.local_search import local_search, _route_dist_late
from src.viz import solution_map
from src.osrm import osrm_route
import src.rl.env_static as E

SEED, N, V = 100, 40, 8


def road_geometry(inst, routes):
    geo = []
    for rt in routes:
        if len(rt) <= 1:
            geo.append(None); continue
        try:
            geo.append(osrm_route([(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt]))
        except Exception:
            geo.append(None)
    return geo


def to_solution(inst, routes):
    dm = np.asarray(inst.distance_matrix, float)
    rd = [float(sum(dm[rt[i]][rt[i + 1]] for i in range(len(rt) - 1))) for rt in routes]
    starts = set(inst.starts)
    used = sum(1 for rt in routes if any(nd not in starts for nd in rt))
    return Solution(routes=routes, route_distances=rd, total_distance=float(sum(rd)),
                    used_vehicles=used)


def lateness(inst, routes):
    dist = np.asarray(inst.distance_matrix, float); tw = np.asarray(inst.time_windows, float)
    svc = np.asarray(inst.service_times, float); mpm = 60.0 / (25.0 * 1000.0)
    return sum(_route_dist_late(rt, dist, tw, svc, mpm)[1] for rt in routes)


def draw(inst, routes, folder, name):
    sol = to_solution(inst, routes)
    path = solution_map(inst, sol, name=f"land_constrained/{folder}/{name}",
                        road_info=road_geometry(inst, routes))
    la = lateness(inst, routes)
    print(f"  [{folder}/{name:16s}] {sol.total_distance/1000:6.1f} km | trễ {la:5.0f}′ | "
          f"{sol.used_vehicles}/{inst.num_vehicles} xe -> {path.name}")


def main():
    p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, seed=SEED)
    inst_notw = build_instance(p, d, num_requests=N, num_vehicles=V, distance="road", seed=SEED)
    inst_tw = build_instance(p, d, num_requests=N, num_vehicles=V, distance="road",
                             delivery_deadline_min=180, seed=SEED)

    # ---- Tác vụ KHÔNG time window ----
    print("=== no_tw ===")
    draw(inst_notw, solve(inst_notw, 15, solution_limit=1).routes, "no_tw", "ortools_pci")
    draw(inst_notw, solve(inst_notw, 30).routes, "no_tw", "ortools_pci_gls")
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "legacy" / "ppo_edge_curr.pt"))
    draw(inst_notw, rl_solve(inst_notw, enc, act, lambda_bal=1).routes, "no_tw", "ppo_edge")
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "legacy" / "ppo_balanced_curr.pt"))
    draw(inst_notw, rl_solve(inst_notw, enc, act, lambda_bal=0, max_orders=12).routes,
         "no_tw", "ppo_balanced")

    # ---- Tác vụ CÓ time window ----
    print("=== tw ===")
    draw(inst_tw, solve(inst_tw, 15, use_time_windows=True, speed_kmh=25.0, solution_limit=1).routes,
         "tw", "ortools_pci")
    draw(inst_tw, solve(inst_tw, 30, use_time_windows=True, speed_kmh=25.0).routes,
         "tw", "ortools_pci_gls")
    E._TW_SLACK_SCALE = 120.0
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "legacy" / "actor_critic_tw_v2.pt"))
    base = rl_solve(inst_tw, enc, act, max_orders=6, use_tw=True, speed_kmh=25.0).routes
    draw(inst_tw, local_search(inst_tw, base, w_late=100, speed_kmh=25.0, max_orders=6),
         "tw", "ppo_ls_w100")
    draw(inst_tw, local_search(inst_tw, base, w_late=300, speed_kmh=25.0, max_orders=6),
         "tw", "ppo_ls_w300")


if __name__ == "__main__":
    main()
