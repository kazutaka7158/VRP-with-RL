"""Chạy OR-Tools / Cluster+LNS / RL+LNS trên bài toán động CÓ cửa sổ thời gian (batch 120p, hoàn thành 60p)
và vẽ bản đồ vào outputs/maps/constrained_map/ (bám đường OSRM, tooltip số đơn/km/thu nhập).

  uv run python scripts/draw_constrained_tw.py --seed 200
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.solver import solve_dynamic, Solution
from src.rl.solver import load_model, rl_solve
from src.local_search import _route_dist_late
from src.viz import instance_map, dynamic_solution_map
from src.osrm import osrm_route, osrm_matrix, osrm_nearest

MD, CAP, ITERS, SPEED = 40000.0, 5, 300, 25.0
MPM = 60.0 / (SPEED * 1000.0)


def metrics(inst, routes):
    routes = [r for r in routes if r]
    tw, svc = np.asarray(inst.time_windows), np.asarray(inst.service_times)
    dl = [_route_dist_late(rt, inst.distance_matrix, tw, svc, MPM, closed=False) for rt in routes]
    km = sum(x[0] for x in dl) / 1000
    late = sum(x[1] for x in dl)
    return len(routes), km, late


def to_sol(inst, routes):
    routes = [r for r in routes if r]
    rd = [_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                           1.0, closed=False)[0] for rt in routes]
    s = Solution(routes=routes, route_distances=rd, total_distance=float(sum(rd)),
                 used_vehicles=len(routes))
    s.driver_starts = [inst.coords[rt[0]] for rt in routes]
    return s


def road_geo(inst, sol, tries=4):
    out = []
    for st, rt in zip(sol.driver_starts, sol.routes):
        if not rt:
            out.append(None); continue
        c = [(st[0], st[1])] + [(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt]
        g = None
        for _ in range(tries):
            g = osrm_route(c)
            if g is not None:
                break
        out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()
    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    # SNAP mọi điểm về đường bộ gần nhất (tránh pickup/delivery rơi xuống sông/hồ) rồi dựng lại ma trận.
    snapped = osrm_nearest([(c[0], c[1]) for c in inst.coords])
    inst.coords = np.asarray(snapped, dtype=float)
    m = osrm_matrix(snapped)
    if m is not None:
        inst.distance_matrix = m
    print(f"[seed {args.seed}] n=40, đường bộ OSRM (điểm đã snap lên đường), TW: batch 120p / 60p", flush=True)
    instance_map(inst, name="constrained_map/instance_n40")

    def LNS(routes):
        return lns(inst, routes, w_veh=15000, cap=CAP, max_distance=MD, closed=False,
                   iters=ITERS, seed=1, enforce_tw=True, speed_kmh=SPEED)

    # OR-Tools động + TW cứng
    ot = solve_dynamic(inst, time_limit=30, max_distance_m=MD, capacity=CAP, use_time_windows=True,
                       speed_kmh=SPEED)
    # Cluster (không gian + thời gian) + LNS enforce_tw
    cl = LNS(cluster_solve(inst, cap=CAP, max_distance=MD, enforce_tw=True, tw_weight=1.0).routes)
    outs = [("ortools_tw_n40", ot.routes), ("cluster_lns_tw_n40", cl)]
    # RL-TW (đã huấn luyện lại có nhận thức TW) greedy + LNS enforce_tw — mỗi model 1 file
    for tag, fp in [("ppo_tw_lns_n40", "actor_critic_dynamic_tw.pt"),
                    ("pomo_tw_lns_n40", "pomo_dynamic_tw.pt")]:
        fpath = ROOT / "outputs" / "rl" / "batch_dynamic_tw" / fp
        if not fpath.exists():
            continue
        enc, act, _ = load_model(str(fpath))
        g = rl_solve(inst, enc, act, dynamic_start=True, use_tw=True, speed_kmh=SPEED, w_veh=15000,
                     max_orders=CAP).routes
        outs.append((tag, LNS(g)))
    print(f"{'phương pháp':22s} | xe / km / trễ(phút)", flush=True)
    for name, routes in outs:
        v, km, late = metrics(inst, routes)
        sol = to_sol(inst, routes)
        dynamic_solution_map(inst, sol, profit_rate=5000, name=f"constrained_map/{name}",
                             road_info=road_geo(inst, sol))
        print(f"{name:22s} | {v} xe / {km:.1f} km / trễ {late:.0f}p", flush=True)


if __name__ == "__main__":
    main()
