"""Chạy các thuật toán trên Li & Lim (ràng buộc ≤5 đơn & ≤MAX_DIST unit, drop đơn p→d>MAX_DIST) và
vẽ ĐƯỜNG ĐI lời giải.

Mỗi instance -> 1 PNG (3 subplot: OR-Tools | Cluster+LNS | BC(LNS)+LNS) trong outputs/maps/lilim_solution/.
Mỗi tuyến 1 màu; tài xế "xuất hiện" tại pickup đầu (chấm sao); pickup tròn, delivery vuông.

  uv run python scripts/draw_lilim_solution.py --max-dist 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT
from src.benchmark import load_lilim
from src.instance import Instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.solver import solve_dynamic
from src.rl.solver import load_model, rl_solve
from src.local_search import _route_dist_late

INSTANCES = sorted(p.stem for p in (ROOT / "data" / "benchmark" / "lilim" / "100").glob("*.txt"))


def dyn_instance(name, max_dist):
    b = load_lilim(name, 100, with_best_known=False)
    dm = b.distance_matrix
    pairs = [(p, d) for p, d in b.pairs if dm[p][d] <= max_dist]      # drop đơn bất khả thi
    dem = np.zeros(b.num_nodes, int)
    for p, d in pairs:
        dem[p], dem[d] = 1, -1
    inst = Instance(coords=b.coords, demands=dem, time_windows=b.time_windows, pairs=pairs, starts=[],
                    vehicle_capacity=5, open_route=True, distance_matrix=dm,
                    service_times=b.service_times, max_distance=max_dist)
    return inst, len(pairs)


def dist(inst, routes):
    return sum(_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                                1.0, closed=False)[0] for rt in routes if rt)


def plot_routes(ax, inst, routes, title):
    routes = [r for r in routes if r]
    deliv = {d for _, d in inst.pairs}
    cmap = plt.colormaps["hsv"].resampled(max(len(routes), 1))
    for ri, rt in enumerate(routes):
        xy = np.array([inst.coords[n] for n in rt])
        c = cmap(ri)
        ax.plot(xy[:, 0], xy[:, 1], "-", color=c, lw=1.2, alpha=0.8, zorder=2)
        ax.scatter(*inst.coords[rt[0]], marker="*", s=140, color=c,
                   edgecolor="k", lw=0.5, zorder=4)               # tài xế xuất hiện tại pickup đầu
        for n in rt:
            m = "s" if n in deliv else "o"
            ax.scatter(*inst.coords[n], marker=m, s=22, color=c, edgecolor="k", lw=0.3, zorder=3)
    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal"); ax.grid(True, ls=":", alpha=0.35)
    ax.tick_params(labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dist", type=float, default=40.0)
    ap.add_argument("--iters", type=int, default=300)
    args = ap.parse_args()
    MD = args.max_dist
    outdir = ROOT / "outputs" / "maps" / "lilim_solution"
    outdir.mkdir(parents=True, exist_ok=True)
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "bc_lns_dynamic.pt"))
    print(f"[lilim_solution] {len(INSTANCES)} instance, ràng buộc ≤5 & ≤{MD:g} unit (drop p→d>{MD:g}), LNS@{args.iters}")

    for name in INSTANCES:
        inst, n = dyn_instance(name, MD)

        def LNS(routes):
            return lns(inst, routes, w_veh=15000, cap=5, max_distance=MD, closed=False,
                       time_scale=1.0, iters=args.iters, seed=1)

        ot = solve_dynamic(inst, time_limit=15, max_distance_m=MD, capacity=5)
        cl = LNS(cluster_solve(inst, cap=5, max_distance=MD).routes)
        rl = LNS(rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000, start_radius_km=0.0).routes)

        sols = [("OR-Tools", ot.routes, ot.total_distance, ot.used_vehicles),
                ("Cluster+LNS", cl, dist(inst, cl), len([r for r in cl if r])),
                ("BC(LNS)+LNS", rl, dist(inst, rl), len([r for r in rl if r]))]
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
        fig.suptitle(f"{name} — {n} đơn (sau drop p→d>{MD:g}), ≤5 đơn & ≤{MD:g} unit/tuyến", fontsize=13)
        for ax, (mname, routes, td, nv) in zip(axes, sols):
            plot_routes(ax, inst, routes, f"{mname}: {nv} xe / {td:.0f} unit")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out = outdir / f"{name}.png"
        fig.savefig(out, dpi=105); plt.close(fig)
        print(f"  {name}: OR {sols[0][3]}xe/{sols[0][2]:.0f} | Cl {sols[1][3]}xe/{sols[1][2]:.0f} | "
              f"RL {sols[2][3]}xe/{sols[2][2]:.0f} -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
