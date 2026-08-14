"""Vẽ solution map (có tuyến) cho từng test case bằng pipeline RL v2 + local-search.

Xuất vào outputs/maps/test_cases_outputs/. Khoảng cách **đường bộ OSRM** (matrix + tuyến vẽ bám
đường thật). Case >100 node (large_n60_v12) vượt giới hạn OSRM -> matrix tự fallback haversine.
Di chuột vào điểm hiện cửa sổ thời gian.

  uv run python scripts/draw_test_cases.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.solver import Solution
from src.rl.solver import load_model, rl_solve
from src.local_search import local_search
from src.viz import solution_map
from src.osrm import osrm_route
import src.rl.env_static as E
from gen_test_cases import TEST_CASES

LS_W_LATE = 300
OUT_DIR = "test_cases_outputs"


def _road_geometry(inst, routes):
    """Hình học đường bộ OSRM cho từng tuyến (None nếu tuyến rỗng hoặc OSRM lỗi)."""
    geo = []
    for rt in routes:
        if len(rt) <= 1:
            geo.append(None); continue
        try:
            geo.append(osrm_route([(inst.coords[nd][0], inst.coords[nd][1]) for nd in rt]))
        except Exception:
            geo.append(None)   # lỗi OSRM -> viz tự vẽ đường thẳng cho tuyến này
    return geo


def main():
    E._TW_SLACK_SCALE = 120.0
    enc, act, _ = load_model(str(ROOT / "outputs" / "rl" / "legacy" / "actor_critic_tw_v2.pt"))

    for label, jitter, params in TEST_CASES:
        p, d = generate_hanoi_data(num_pickup=500, num_delivery=500, jitter_km=jitter, seed=7)
        inst = build_instance(p, d, distance="road", seed=7, **params)
        sol = rl_solve(inst, enc, act, max_orders=6, use_tw=True, speed_kmh=25.0)
        routes = local_search(inst, sol.routes, w_late=LS_W_LATE, speed_kmh=25.0, max_orders=6)

        dm = np.asarray(inst.distance_matrix, dtype=float)
        rd = [float(sum(dm[rt[i]][rt[i + 1]] for i in range(len(rt) - 1))) for rt in routes]
        starts = set(inst.starts)
        used = sum(1 for rt in routes if any(nd not in starts for nd in rt))
        sol = Solution(routes=routes, route_distances=rd,
                       total_distance=float(sum(rd)), used_vehicles=used)

        road_info = _road_geometry(inst, routes)
        path = solution_map(inst, sol, name=f"{OUT_DIR}/{label}", road_info=road_info)
        print(f"[{label:22s}] {sol.total_distance/1000:6.1f} km, {used}/{inst.num_vehicles} xe -> {path}")


if __name__ == "__main__":
    main()
