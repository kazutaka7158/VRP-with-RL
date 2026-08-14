"""Đánh giá các RL model đã huấn luyện + LNS trên synthetic Hà Nội và Li & Lim (ràng buộc động).

Mỗi model: dựng tuyến (greedy) -> LNS. Đo số xe / km (Hà Nội), số xe (Li & Lim). Thêm Cluster (ref)
và OR-Tools. Ghi CSV + in bảng. Xác nhận "LNS là bộ cân bằng" (mọi construction hội tụ ~tối ưu).

  uv run python scripts/bench_rl_lns.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance, Instance
from src.rl.solver import load_model, rl_solve
from src.cluster_solver import cluster_solve
from src.solver import solve_dynamic
from src.lns import lns
from src.local_search import _route_dist_late
from src.benchmark import load_lilim

LILIM = ["lc101", "lc102", "lr101", "lr102", "lrc101", "lrc102"]
MODELS = [("PPO scratch", "actor_critic_dynamic.pt"), ("BC only", "bc_dynamic.pt"),
          ("BCft", "actor_critic_dynamic_bcft.pt"), ("POMO", "pomo_dynamic.pt"),
          ("DQN", "dqn_dynamic.pt")]
LNS_ITERS = 1000


def km(inst, r):
    return sum(_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                                1.0, closed=False)[0] for rt in r) / 1000


def nv(r):
    return len([x for x in r if x])


def do_lns(inst, routes, md):
    return lns(inst, routes, w_veh=15000, cap=5, max_distance=md, closed=False,
               time_scale=1.0, iters=LNS_ITERS, seed=1)


def lilim_dynamic(name):
    b = load_lilim(name, 100, with_best_known=False)
    dem = np.zeros(b.num_nodes, int)
    for p, d in b.pairs:
        dem[p], dem[d] = 1, -1
    return Instance(coords=b.coords, demands=dem, time_windows=b.time_windows, pairs=b.pairs,
                    starts=[], vehicle_capacity=5, open_route=True,
                    distance_matrix=b.distance_matrix, service_times=b.service_times, max_distance=100.0)


def main():
    p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, seed=100)
    H = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40,
                       capacity=5, distance="road", seed=100)
    LL = {n: lilim_dynamic(n) for n in LILIM}
    rows = []

    def record(name, hanoi_routes, ll_routes, t):
        hv, hk = nv(hanoi_routes), km(H, hanoi_routes)
        lv = [nv(r) for r in ll_routes]
        rows.append(dict(method=name, h_veh=hv, h_km=round(hk, 1), ll=lv,
                         ll_avg=round(np.mean(lv), 2), t=round(t, 1)))
        print(f"{name:16s} | Hà Nội {hv}xe/{hk:5.1f}km | Li&Lim {lv} TB={np.mean(lv):.2f} | {t:.0f}s",
              flush=True)

    for name, fn in MODELS:
        enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / fn))
        t0 = time.perf_counter()
        h = do_lns(H, rl_solve(H, enc, act, dynamic_start=True, w_veh=15000).routes, 40000.0)
        ll = [do_lns(LL[n], rl_solve(LL[n], enc, act, dynamic_start=True, w_veh=15000,
                                     start_radius_km=0.0).routes, 100.0) for n in LILIM]
        record(name + " + LNS", h, ll, time.perf_counter() - t0)

    # Cluster + LNS (tham chiếu)
    t0 = time.perf_counter()
    h = do_lns(H, cluster_solve(H, cap=5, max_distance=40000.0).routes, 40000.0)
    ll = [do_lns(LL[n], cluster_solve(LL[n], cap=5, max_distance=100.0).routes, 100.0) for n in LILIM]
    record("Cluster + LNS", h, ll, time.perf_counter() - t0)

    # OR-Tools (tham chiếu)
    hv = solve_dynamic(H, time_limit=20, max_distance_m=40000, capacity=5)
    llv = [solve_dynamic(LL[n], time_limit=15, max_distance_m=100, capacity=5).used_vehicles for n in LILIM]
    rows.append(dict(method="OR-Tools (ref)", h_veh=hv.used_vehicles, h_km=round(hv.total_distance / 1000, 1),
                     ll=llv, ll_avg=round(np.mean(llv), 2), t=None))
    print(f"{'OR-Tools (ref)':16s} | Hà Nội {hv.used_vehicles}xe/{hv.total_distance/1000:.1f}km | "
          f"Li&Lim {llv} TB={np.mean(llv):.2f}")

    csv = ROOT / "outputs" / "benchmark" / "rl_lns_results.csv"
    lines = ["method,hanoi_vehicles,hanoi_km," + ",".join(LILIM) + ",lilim_avg_veh,runtime_s"]
    for r in rows:
        lines.append(f"{r['method']},{r['h_veh']},{r['h_km']}," + ",".join(map(str, r['ll'])) +
                     f",{r['ll_avg']},{r['t']}")
    csv.write_text("\n".join(lines) + "\n")
    print(f"\n[csv] {csv}")


if __name__ == "__main__":
    main()
