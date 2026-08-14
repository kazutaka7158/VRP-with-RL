"""Chạy inference các phương pháp trên bộ test case (scripts/gen_test_cases.py) và xuất báo cáo.

Phương pháp: OR-Tools PCI+GLS (baseline), RL v2 greedy, RL v2 + local-search (w_late 100 & 300).
Đo: km, tổng độ trễ (phút), số xe, thời gian. Xuất markdown + CSV vào outputs/benchmark/.

  uv run python scripts/bench_test_cases.py
"""

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))          # để import gen_test_cases

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.solver import solve
from src.rl.solver import load_model, rl_solve
from src.local_search import local_search, _route_dist_late
import src.rl.env_static as E
from gen_test_cases import TEST_CASES

OR_TIME = 15          # ngân sách OR-Tools mỗi instance (giây)
MODEL = ROOT / "outputs" / "rl" / "legacy" / "actor_critic_tw_v2.pt"


def metrics(inst, routes):
    dist = np.asarray(inst.distance_matrix, float); tw = np.asarray(inst.time_windows, float)
    svc = np.asarray(inst.service_times, float); mpm = 60.0 / (25.0 * 1000.0)
    D = La = 0.0
    for rt in routes:
        d, l = _route_dist_late(rt, dist, tw, svc, mpm); D += d; La += l
    return D / 1000, La, sum(1 for rt in routes if len(rt) > 1)


def main():
    E._TW_SLACK_SCALE = 120.0
    enc, act, _ = load_model(str(MODEL))
    rows = []

    for label, jitter, params in TEST_CASES:
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, jitter_km=jitter, seed=7)
        inst = build_instance(p, d, distance="road", seed=7, **params)
        n, v = len(inst.pairs), inst.num_vehicles
        fallback = inst.num_nodes > 100   # >100 node: OSRM matrix fallback haversine
        mo = 6

        def rl(samples=1, ls_w=None):
            t0 = time.perf_counter()
            sol = rl_solve(inst, enc, act, max_orders=mo, use_tw=True, speed_kmh=25.0,
                           samples=samples, greedy=(samples <= 1))
            routes = sol.routes
            if ls_w is not None:
                routes = local_search(inst, routes, w_late=ls_w, speed_kmh=25.0, max_orders=mo)
            return routes, time.perf_counter() - t0

        # OR-Tools GLS (TW cứng) — có thể vô nghiệm nếu TW quá gấp
        t0 = time.perf_counter()
        so = solve(inst, OR_TIME, use_time_windows=True, speed_kmh=25.0)
        or_t = time.perf_counter() - t0
        if so is None:
            or_km = or_la = or_xe = None
        else:
            or_km, or_la, or_xe = metrics(inst, so.routes)

        methods = {"OR-Tools GLS": (or_km, or_la, or_xe, or_t)}
        for name, (sm, lw) in {"RL v2 greedy": (1, None), "RL v2+LS(w100)": (1, 100),
                               "RL v2+LS(w300)": (1, 300)}.items():
            routes, dt = rl(samples=sm, ls_w=lw)
            km, la, xe = metrics(inst, routes)
            methods[name] = (km, la, xe, dt)

        base = or_km
        for name, (km, la, xe, dt) in methods.items():
            gap = None if (base is None or km is None) else (km - base) / base * 100
            rows.append(dict(case=label, n=n, v=v, method=name, km=km, late=la,
                             xe=xe, t=dt, gap=gap, fallback=fallback))
        print(f"[{label}] xong (OR={'INFEASIBLE' if or_km is None else f'{or_km:.1f}km'})", flush=True)

    _write_reports(rows)


def _fmt(km, la):
    if km is None:
        return "vô nghiệm"
    return f"{km:.1f} / {la:.0f}′"


def _write_reports(rows):
    out_md = ROOT / "outputs" / "benchmark" / "test_cases_report.md"
    out_csv = ROOT / "outputs" / "benchmark" / "test_cases_results.csv"

    # CSV long-format
    lines = ["case,n,v,method,km,late_min,xe,infer_s,gap_pct"]
    for r in rows:
        km = "" if r["km"] is None else f"{r['km']:.1f}"
        la = "" if r["late"] is None else f"{r['late']:.1f}"
        xe = "" if r["xe"] is None else f"{r['xe']}"
        gap = "" if r["gap"] is None else f"{r['gap']:.1f}"
        lines.append(f"{r['case']},{r['n']},{r['v']},{r['method']},{km},{la},{xe},{r['t']:.3f},{gap}")
    out_csv.write_text("\n".join(lines) + "\n")

    # Markdown: bảng km/trễ theo test case × phương pháp
    cases = []
    for r in rows:
        if r["case"] not in [c[0] for c in cases]:
            cases.append((r["case"], r["n"], r["v"], r["fallback"]))
    by = {(r["case"], r["method"]): r for r in rows}
    methods = ["OR-Tools GLS", "RL v2 greedy", "RL v2+LS(w100)", "RL v2+LS(w300)"]

    md = ["# Báo cáo: Inference các phương pháp trên test cases\n",
          "Bộ test case sinh bởi `scripts/gen_test_cases.py` (synthetic Hà Nội, đã lọc vùng nước).",
          "Ô = **km / tổng độ trễ (phút)**. Khoảng cách **đường bộ OSRM** (khớp map trong",
          "`outputs/maps/test_cases_outputs/`); OR-Tools TW cứng, ngân sách "
          f"{OR_TIME}s; RL v2 dùng `use_tw`, `max_orders=6`.",
          "**⚠ = case >100 node** vượt giới hạn OSRM public -> matrix fallback haversine.\n",
          "| Test case | n/v | " + " | ".join(methods) + " |",
          "|---|---|" + "|".join(["---"] * len(methods)) + "|"]
    for case, n, v, fb in cases:
        cells = [_fmt(by[(case, m)]["km"], by[(case, m)]["late"]) for m in methods]
        tag = " ⚠" if fb else ""
        md.append(f"| {case}{tag} | {n}/{v} | " + " | ".join(cells) + " |")

    md.append("\n## Gap km vs OR-Tools (%) — RL v2 + LS")
    md.append("| Test case | RL+LS(w100) | RL+LS(w300) | Trễ w300 (phút) |")
    md.append("|---|---|---|---|")
    for case, n, v, fb in cases:
        r1, r3 = by[(case, "RL v2+LS(w100)")], by[(case, "RL v2+LS(w300)")]
        g1 = "—" if r1["gap"] is None else f"{r1['gap']:+.1f}%"
        g3 = "—" if r3["gap"] is None else f"{r3['gap']:+.1f}%"
        md.append(f"| {case} | {g1} | {g3} | {r3['late']:.0f} |")

    md.append("\n*(Sinh tự động bởi `scripts/bench_test_cases.py`.)*")
    out_md.write_text("\n".join(md) + "\n")
    print(f"\n[report] {out_md}\n[csv]    {out_csv}")


if __name__ == "__main__":
    main()
