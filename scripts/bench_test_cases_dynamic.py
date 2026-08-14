"""Đánh giá các phương pháp (BÀI TOÁN ĐỘNG) trên bộ test-case synthetic Hà Nội đa cấu hình.

Mỗi test-case = một cấu hình khác nhau về kích thước / mật độ (jitter) / sức chứa / ngưỡng quãng đường.
Phương pháp: OR-Tools động · Cluster+LNS@300 · BC(LNS)+LNS@300. Đo số xe / km / thời gian.
Ghi CSV + markdown vào outputs/benchmark/.

  uv run python scripts/bench_test_cases_dynamic.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.solver import solve_dynamic
from src.rl.solver import load_model, rl_solve
from src.local_search import _route_dist_late

SEED, ITERS = 7, 300

# (label, mô tả, jitter_km, num_requests, capacity, max_distance_km)
TEST_CASES = [
    ("baseline_n40",     "chuẩn: 40 đơn, mật độ vừa, ≤5 & ≤40km", 1.5, 40, 5, 40),
    ("small_n20",        "ít đơn (20)",                           1.5, 20, 5, 40),
    ("large_n50",        "nhiều đơn (50)",                        1.5, 50, 5, 40),
    ("tight_cluster_j05","điểm gom cụm chặt (jitter 0.5km)",      0.5, 40, 5, 40),
    ("spread_j30",       "điểm phân tán rộng (jitter 3.0km)",     3.0, 40, 5, 40),
    ("low_cap_q3",       "sức chứa thấp (≤3 đơn/tuyến)",          1.5, 40, 3, 40),
    ("high_cap_q8",      "sức chứa cao (≤8 đơn/tuyến)",           1.5, 40, 8, 40),
    ("tight_dist_md20",  "ngưỡng quãng đường chặt (≤20km)",       1.5, 40, 5, 20),
]


def km(inst, r):
    return sum(_route_dist_late(rt, inst.distance_matrix, inst.time_windows, inst.service_times,
                                1.0, closed=False)[0] for rt in r if rt) / 1000


def nv(r):
    return len([x for x in r if x])


def main():
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "batch_dynamic" / "bc_lns_dynamic.pt"))
    rows = []
    for label, desc, jit, n, cap, mdkm in TEST_CASES:
        md = mdkm * 1000.0
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, jitter_km=jit, seed=SEED)
        inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=mdkm,
                              capacity=cap, distance="road", seed=SEED)
        lb = -(-n // cap)                                        # cận dưới số xe = ceil(n/cap)

        def LNS(routes):
            return lns(inst, routes, w_veh=15000, cap=cap, max_distance=md, closed=False,
                       time_scale=1.0, iters=ITERS, seed=1)

        t0 = time.perf_counter()
        ot = solve_dynamic(inst, time_limit=15, max_distance_m=md, capacity=cap)
        t_ot = time.perf_counter() - t0
        t0 = time.perf_counter()
        cl = LNS(cluster_solve(inst, cap=cap, max_distance=md).routes)
        t_cl = time.perf_counter() - t0
        t0 = time.perf_counter()
        rl = LNS(rl_solve(inst, enc, act, dynamic_start=True, w_veh=15000).routes)
        t_rl = time.perf_counter() - t0

        r = dict(case=label, desc=desc, n=n, cap=cap, md=mdkm, lb=lb,
                 ot=(ot.used_vehicles, ot.total_distance / 1000, t_ot),
                 cl=(nv(cl), km(inst, cl), t_cl), rl=(nv(rl), km(inst, rl), t_rl))
        rows.append(r)
        print(f"[{label:17s}] cận dưới {lb}xe | OR {r['ot'][0]}xe/{r['ot'][1]:.1f} | "
              f"Cl {r['cl'][0]}xe/{r['cl'][1]:.1f} | RL {r['rl'][0]}xe/{r['rl'][1]:.1f}", flush=True)

    # --- ghi report ---
    out_md = ROOT / "outputs" / "benchmark" / "test_cases_dynamic_report.md"
    out_csv = ROOT / "outputs" / "benchmark" / "test_cases_dynamic_results.csv"
    md = ["# Đánh giá phương pháp trên test-case (bài toán tài xế động)\n",
          "Synthetic Hà Nội, khoảng cách đường bộ OSRM, seed=7. Mỗi ô = **số xe / km / thời gian**. "
          f"LNS@{ITERS}; OR-Tools TL=15s.\n",
          "| Test case | Mô tả | Đơn | OR-Tools | Cluster+LNS | BC(LNS)+LNS |",
          "|---|---|---:|---|---|---|"]
    for r in rows:
        md.append(f"| {r['case']} | {r['desc']} | {r['n']} | "
                  f"{r['ot'][0]}xe/{r['ot'][1]:.1f}/{r['ot'][2]:.0f}s | "
                  f"{r['cl'][0]}xe/{r['cl'][1]:.1f}/{r['cl'][2]:.1f}s | "
                  f"{r['rl'][0]}xe/{r['rl'][1]:.1f}/{r['rl'][2]:.1f}s |")
    md.append("\n*(Sinh bởi `scripts/bench_test_cases_dynamic.py`.)*")
    out_md.write_text("\n".join(md) + "\n")
    lines = ["case,n,cap,max_dist_km,lb_veh,method,vehicles,km,time_s"]
    for r in rows:
        for m in ("ot", "cl", "rl"):
            nm = {"ot": "OR-Tools", "cl": "Cluster+LNS", "rl": "BC(LNS)+LNS"}[m]
            v, k, t = r[m]
            lines.append(f"{r['case']},{r['n']},{r['cap']},{r['md']},{r['lb']},{nm},{v},{k:.1f},{t:.2f}")
    out_csv.write_text("\n".join(lines) + "\n")
    print(f"\n[report] {out_md}\n[csv]    {out_csv}")


if __name__ == "__main__":
    main()
