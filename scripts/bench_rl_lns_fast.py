"""So sánh RL model + LNS ở NGÂN SÁCH THẤP (iters=50 & 300) — khôi phục ưu thế tốc độ.

Mỗi model: dựng tuyến -> LNS@50 và LNS@300, trên Hà Nội (km) và Li & Lim (số xe). Đo thời gian.
Xác nhận LNS ít iter vẫn đạt/vượt OR-Tools mà nhanh hơn nhiều. Ghi CSV + in bảng.

  uv run python scripts/bench_rl_lns_fast.py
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
from src.lns import lns
from src.local_search import _route_dist_late
from src.benchmark import load_lilim

LILIM = ["lc101", "lr101", "lrc101"]
MODELS = [("PPO", "actor_critic_dynamic.pt"), ("BCft", "actor_critic_dynamic_bcft.pt"),
          ("POMO", "pomo_dynamic.pt"), ("DQN", "dqn_dynamic.pt")]
ITERS = [50, 300]


def km(inst, r):
    return sum(_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                                1.0, closed=False)[0] for rt in r) / 1000


def nv(r):
    return len([x for x in r if x])


def L(inst, routes, md, it):
    return lns(inst, routes, w_veh=15000, cap=5, max_distance=md, closed=False,
               time_scale=1.0, iters=it, seed=1)


def lilim_dyn(name):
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
    LL = {n: lilim_dyn(n) for n in LILIM}
    rows = []

    def eval_model(name, hanoi_init, ll_inits):
        for it in ITERS:
            t0 = time.perf_counter()
            h = L(H, hanoi_init, 40000.0, it)
            llv = [nv(L(LL[n], ll_inits[n], 100.0, it)) for n in LILIM]
            dt = time.perf_counter() - t0
            rows.append(dict(method=name, iters=it, h_veh=nv(h), h_km=round(km(H, h), 1),
                             ll=llv, ll_avg=round(np.mean(llv), 2), t=round(dt, 1)))
            print(f"{name:10s} LNS@{it:<4d} | Hà Nội {nv(h)}xe/{km(H,h):5.1f}km | "
                  f"Li&Lim {llv} TB={np.mean(llv):.2f} | {dt:.1f}s", flush=True)

    for name, fn in MODELS:
        enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / fn))
        hi = rl_solve(H, enc, act, dynamic_start=True, w_veh=15000).routes
        lli = {n: rl_solve(LL[n], enc, act, dynamic_start=True, w_veh=15000,
                           start_radius_km=0.0).routes for n in LILIM}
        eval_model(name, hi, lli)
    eval_model("Cluster", cluster_solve(H, cap=5, max_distance=40000.0).routes,
               {n: cluster_solve(LL[n], cap=5, max_distance=100.0).routes for n in LILIM})

    csv = ROOT / "outputs" / "benchmark" / "rl_lns_fast_results.csv"
    lines = ["method,iters,hanoi_vehicles,hanoi_km," + ",".join(LILIM) + ",lilim_avg_veh,runtime_s"]
    for r in rows:
        lines.append(f"{r['method']},{r['iters']},{r['h_veh']},{r['h_km']}," +
                     ",".join(map(str, r['ll'])) + f",{r['ll_avg']},{r['t']}")
    csv.write_text("\n".join(lines) + "\n")
    print(f"\n[csv] {csv}  (OR-Tools: Hà Nội 8/155.4 | Li&Lim 11 mỗi instance)")


if __name__ == "__main__":
    main()
