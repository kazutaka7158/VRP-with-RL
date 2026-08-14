"""So sánh các thuật toán RL trên bộ SYNTHETIC (Hà Nội) — greedy vs +LS vs +LNS.

Trung bình nhiều seed (out-of-distribution) để tránh nhiễu. Mỗi model: dựng greedy -> +LS -> +LNS@300.
Đo số xe / km. Thêm Cluster & OR-Tools tham chiếu. Ghi CSV + in bảng.

  uv run python scripts/bench_rl_synthetic.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.rl.solver import load_model, rl_solve
from src.cluster_solver import cluster_solve
from src.solver import solve_dynamic
from src.lns import lns
from src.local_search import local_search, _route_dist_late

SEEDS = [200, 201, 202, 203]          # out-of-distribution (pool train seeds 0–127)
MD, CAP = 40000.0, 5
MODELS = [("PPO scratch", "actor_critic_dynamic.pt"), ("BC only", "bc_dynamic.pt"),
          ("BCft", "actor_critic_dynamic_bcft.pt"), ("POMO", "pomo_dynamic.pt")]


def km(inst, r):
    return sum(_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                                1.0, closed=False)[0] for rt in r) / 1000


def nv(r):
    return len([x for x in r if x])


def LS(inst, r):
    return local_search(inst, r, w_late=0, time_scale=1.0, max_orders=CAP, max_distance=MD,
                        closed=False, max_passes=40)


def LNS(inst, r):
    return lns(inst, r, w_veh=15000, cap=CAP, max_distance=MD, closed=False, time_scale=1.0,
              iters=300, seed=1)


def main():
    insts = []
    for s in SEEDS:
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, seed=s)
        insts.append(build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40,
                                    capacity=CAP, distance="road", seed=s))
    print(f"[data] {len(insts)} instance synthetic (seed {SEEDS})", flush=True)
    rows = []

    def summarize(name, per_inst):
        # per_inst = list các (greedy, ls, lns) tuple (xe, km)
        def avg(key, idx):
            return np.mean([r[key][idx] for r in per_inst])
        row = dict(method=name,
                   g_xe=round(avg("g", 0), 1), g_km=round(avg("g", 1), 1),
                   ls_xe=round(avg("ls", 0), 1), ls_km=round(avg("ls", 1), 1),
                   ln_xe=round(avg("ln", 0), 1), ln_km=round(avg("ln", 1), 1))
        rows.append(row)
        print(f"{name:12s} | greedy {row['g_xe']:.1f}xe/{row['g_km']:5.1f} | "
              f"+LS {row['ls_xe']:.1f}xe/{row['ls_km']:5.1f} | +LNS@300 {row['ln_xe']:.1f}xe/{row['ln_km']:5.1f}",
              flush=True)

    for name, fn in MODELS:
        enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / fn))
        per = []
        for inst in insts:
            g = rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000).routes
            ls, ln = LS(inst, g), LNS(inst, g)
            per.append(dict(g=(nv(g), km(inst, g)), ls=(nv(ls), km(inst, ls)), ln=(nv(ln), km(inst, ln))))
        summarize(name + " (RL)", per)

    # Cluster tham chiếu
    per = []
    for inst in insts:
        g = cluster_solve(inst, cap=CAP, max_distance=MD).routes
        per.append(dict(g=(nv(g), km(inst, g)), ls=(nv(LS(inst, g)), km(inst, LS(inst, g))),
                        ln=(nv(LNS(inst, g)), km(inst, LNS(inst, g)))))
    summarize("Cluster (ref)", per)

    # OR-Tools tham chiếu
    ot = [solve_dynamic(inst, time_limit=20, max_distance_m=MD, capacity=CAP) for inst in insts]
    print(f"{'OR-Tools':12s} | {np.mean([s.used_vehicles for s in ot]):.1f}xe / "
          f"{np.mean([s.total_distance/1000 for s in ot]):.1f}km (baseline)")

    csv = ROOT / "outputs" / "benchmark" / "rl_synthetic_results.csv"
    hdr = "method,greedy_xe,greedy_km,ls_xe,ls_km,lns_xe,lns_km"
    lines = [hdr] + [f"{r['method']},{r['g_xe']},{r['g_km']},{r['ls_xe']},{r['ls_km']},{r['ln_xe']},{r['ln_km']}"
                     for r in rows]
    csv.write_text("\n".join(lines) + "\n")
    print(f"[csv] {csv}")


if __name__ == "__main__":
    main()
