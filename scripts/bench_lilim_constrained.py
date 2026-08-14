"""Benchmark Li & Lim với RÀNG BUỘC CỨNG chế độ động (≤cap đơn/tuyến, ≤max_distance/tuyến).

KHÔNG so best-known (ràng buộc đã đổi bài toán). So các phương pháp động với nhau:
OR-Tools động (depot ảo), Cluster-first+LS, PPO+LS (transfer), DQN+LS (transfer).
RL transfer dùng start_radius=0 (tránh lệch scale km/lat-lng của Li&Lim). Ghi CSV + markdown.

  uv run python scripts/bench_lilim_constrained.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.benchmark import load_lilim
from src.instance import Instance
from src.solver import solve_dynamic
from src.cluster_solver import cluster_solve
from src.rl.solver import load_model, rl_solve
from src.lns import lns
from src.local_search import local_search, _route_dist_late

INSTANCES = ["lc101", "lc102", "lr101", "lr102", "lrc101", "lrc102"]
CAP, MD, SAMPLES = 5, 100.0, 8


def to_dynamic(base):
    dem = np.zeros(base.num_nodes, dtype=int)
    for p, d in base.pairs:
        dem[p], dem[d] = 1, -1                       # ±1 khớp phân phối train (Hà Nội)
    return Instance(coords=base.coords, demands=dem, time_windows=base.time_windows,
                    pairs=base.pairs, starts=[], vehicle_capacity=CAP, open_route=True,
                    distance_matrix=base.distance_matrix, service_times=base.service_times,
                    max_distance=MD)


def evaluate(inst, routes):
    dm = np.asarray(inst.distance_matrix, float)
    lens = [_route_dist_late(rt, dm, inst.time_windows, inst.service_times, 1.0, closed=False)[0]
            for rt in routes if rt]
    pk = {p for p, _ in inst.pairs}
    served = sum(1 for rt in routes for x in rt if x in pk)
    nmax = max((sum(1 for x in rt if x in pk) for rt in routes if rt), default=0)
    feas = served == len(inst.pairs) and nmax <= CAP and (max(lens) <= MD + 1e-6 if lens else True)
    return dict(veh=len([r for r in routes if r]), dist=round(sum(lens), 1),
                maxrt=round(max(lens), 1) if lens else 0, nmax=nmax, feas=feas)


def ls(inst, routes):
    return local_search(inst, routes, w_late=0.0, time_scale=1.0, max_orders=CAP,
                        max_distance=MD, closed=False, max_passes=40)


def rl_best(inst, enc, act):
    best = None
    for s in range(SAMPLES):
        r = rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000, start_radius_km=0.0,
                     greedy=(s == 0), samples=1).routes
        r = ls(inst, r)
        m = evaluate(inst, r)
        key = (0 if m["feas"] else 1, m["veh"], m["dist"])
        if best is None or key < best[0]:
            best = (key, r)
    return best[1]


def main():
    enc_p, act_p, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "actor_critic_dynamic.pt"))
    enc_d, act_d, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "dqn_dynamic.pt"))
    enc_b, act_b, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "actor_critic_dynamic_bcft.pt"))
    enc_o, act_o, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "pomo_dynamic.pt"))
    rows = []
    for name in INSTANCES:
        inst = to_dynamic(load_lilim(name, 100, with_best_known=False))
        res = {}
        t = time.perf_counter(); res["OR-Tools"] = evaluate(inst, solve_dynamic(
            inst, time_limit=15, max_distance_m=MD, capacity=CAP).routes); res["OR-Tools"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["Cluster+LS"] = evaluate(inst, ls(inst, cluster_solve(
            inst, cap=CAP, max_distance=MD).routes)); res["Cluster+LS"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["Cluster+LNS"] = evaluate(inst, lns(inst, cluster_solve(
            inst, cap=CAP, max_distance=MD).routes, w_veh=15000, cap=CAP, max_distance=MD,
            closed=False, time_scale=1.0, iters=1000, seed=1)); res["Cluster+LNS"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["PPO+LS"] = evaluate(inst, rl_best(inst, enc_p, act_p)); res["PPO+LS"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["BCft+LS"] = evaluate(inst, rl_best(inst, enc_b, act_b)); res["BCft+LS"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["POMO+LS"] = evaluate(inst, rl_best(inst, enc_o, act_o)); res["POMO+LS"]["t"] = time.perf_counter() - t
        t = time.perf_counter(); res["DQN+LS"] = evaluate(inst, rl_best(inst, enc_d, act_d)); res["DQN+LS"]["t"] = time.perf_counter() - t
        for m, r in res.items():
            rows.append(dict(inst=name, method=m, **r))
            print(f"  {name:7s} {m:11s} xe={r['veh']:2d} dist={r['dist']:7.1f} maxrt={r['maxrt']:5.1f} "
                  f"{'OK' if r['feas'] else 'X'} ({r['t']:.1f}s)", flush=True)

    csv = ROOT / "outputs" / "benchmark" / "lilim_constrained_results.csv"
    lines = ["instance,method,vehicles,distance,max_route,max_orders,feasible,runtime_s"]
    for r in rows:
        lines.append(f"{r['inst']},{r['method']},{r['veh']},{r['dist']},{r['maxrt']},"
                     f"{r['nmax']},{r['feas']},{round(r['t'],2)}")
    csv.write_text("\n".join(lines) + "\n")
    print(f"\n[csv] {csv}")


if __name__ == "__main__":
    main()
