"""Vẽ bộ test-case động dưới dạng HTML folium (bản đồ thật OpenStreetMap).

- Instance (điểm pickup/delivery) -> outputs/maps/test_cases_dynamic/{case}.html (giống instance_n40.html).
- Chạy 3 thuật toán, vẽ ĐƯỜNG ĐI bám đường OSRM -> outputs/maps/test_cases_dynamic_solution/{case}__{method}.html
  (tài xế xuất hiện tại pickup đầu; tooltip số đơn / km / thu nhập).

  uv run python scripts/draw_test_cases_dynamic.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))            # để import bench_test_cases_dynamic

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.solver import solve_dynamic, Solution
from src.rl.solver import load_model, rl_solve
from src.local_search import _route_dist_late
from src.viz import instance_map, dynamic_solution_map
from src.osrm import osrm_route
from bench_test_cases_dynamic import TEST_CASES, SEED, ITERS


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
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "bc_lns_dynamic.pt"))
    print(f"[test_cases_dynamic] {len(TEST_CASES)} test-case -> HTML instance + solution (OSRM)")

    for label, desc, jit, n, cap, mdkm in TEST_CASES:
        md = mdkm * 1000.0
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, jitter_km=jit, seed=SEED)
        inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=mdkm,
                              capacity=cap, distance="road", seed=SEED)
        instance_map(inst, name=f"test_cases_dynamic/{label}")       # bản đồ instance (điểm)

        def LNS(routes):
            return lns(inst, routes, w_veh=15000, cap=cap, max_distance=md, closed=False,
                       time_scale=1.0, iters=ITERS, seed=1)

        ot = solve_dynamic(inst, time_limit=15, max_distance_m=md, capacity=cap)
        cl = to_sol(inst, LNS(cluster_solve(inst, cap=cap, max_distance=md).routes))
        rl = to_sol(inst, LNS(rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000).routes))
        for mname, sol in [("ortools", ot), ("cluster_lns", cl), ("bclns_lns", rl)]:
            dynamic_solution_map(inst, sol, profit_rate=5000,
                                 name=f"test_cases_dynamic_solution/{label}__{mname}",
                                 road_info=road_geo(inst, sol))
        print(f"  {label}: OR {ot.used_vehicles}xe | Cl {sol_nv(cl)}xe | RL {sol_nv(rl)}xe", flush=True)


def sol_nv(sol):
    return len([r for r in sol.routes if r])


if __name__ == "__main__":
    main()
