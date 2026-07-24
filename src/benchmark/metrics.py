"""Đánh giá lời giải PDPTW: kiểm tra khả thi và tính các chỉ số (gap, số xe, quãng đường)."""

import numpy as np


def check_feasible(instance, solution, check_tw: bool = False, time_scale: float = 1.0):
    """Kiểm tra lời giải: tải trọng, precedence (lấy trước giao, cùng xe), và TW (nếu bật).

    Trả về (feasible: bool, reason: str).
    """
    dist = instance.distance_matrix
    service = instance.service_times
    cap = instance.vehicle_capacity

    # Vị trí node trong tuyến để kiểm precedence.
    pos = {}
    for k, route in enumerate(solution.routes):
        for i, node in enumerate(route):
            pos[node] = (k, i)

    for p, d in instance.pairs:
        if p not in pos or d not in pos:
            return False, f"request ({p},{d}) chưa được phục vụ"
        if pos[p][0] != pos[d][0]:
            return False, f"lấy {p} và giao {d} khác xe"
        if pos[p][1] >= pos[d][1]:
            return False, f"giao {d} trước khi lấy {p}"

    for k, route in enumerate(solution.routes):
        load = 0
        for node in route:
            load += instance.demands[node]
            if load < 0 or load > cap:
                return False, f"xe {k} vượt tải trọng (load={load})"
        if check_tw:
            t = instance.time_windows[route[0]][0]
            for i in range(1, len(route)):
                a, b = route[i - 1], route[i]
                t += service[a] + dist[a][b] * time_scale
                lo, hi = instance.time_windows[b]
                if t > hi + 1e-6:
                    return False, f"xe {k} trễ cửa sổ tại node {b}"
                t = max(t, lo)  # đến sớm thì chờ
    return True, "ok"


def evaluate(instance, solution, name: str = "", runtime: float = None,
             check_tw: bool = False, time_scale: float = 1.0) -> dict:
    """Tính chỉ số cho một lời giải. ``gap_distance`` chỉ có khi instance có ``best_known``."""
    feasible, reason = (True, "ok")
    if solution is not None:
        feasible, reason = check_feasible(instance, solution, check_tw, time_scale)

    row = {
        "instance": name,
        "num_nodes": instance.num_nodes,
        "num_requests": len(instance.pairs),
        "num_vehicles": solution.used_vehicles if solution else None,
        "distance": round(solution.total_distance, 2) if solution else None,
        "best_known": round(instance.best_known, 2) if instance.best_known else None,
        "gap_distance_%": None,
        "feasible": feasible if solution else False,
        "reason": reason,
        "runtime_s": round(runtime, 3) if runtime is not None else None,
    }
    if solution and instance.best_known:
        row["gap_distance_%"] = round(
            (solution.total_distance - instance.best_known) / instance.best_known * 100, 2
        )
    return row
