"""Chạy một phương pháp trên nhiều instance, thu chỉ số (kèm thời gian suy luận)."""

import time

from .metrics import evaluate


def run_suite(cases, solver_fn, check_tw: bool = False, time_scale: float = 1.0):
    """Chạy ``solver_fn(instance) -> Solution`` trên danh sách ``cases`` = [(name, instance)].

    Đo thời gian suy luận từng instance. Trả về list[dict] các dòng chỉ số.
    """
    rows = []
    for name, inst in cases:
        t0 = time.perf_counter()
        sol = solver_fn(inst)
        runtime = time.perf_counter() - t0
        row = evaluate(inst, sol, name=name, runtime=runtime,
                       check_tw=check_tw, time_scale=time_scale)
        rows.append(row)
        gap = row["gap_distance_%"]
        print(f"  {name:12s} n={row['num_requests']:<4d} "
              f"xe={row['num_vehicles']} dist={row['distance']} "
              f"{'gap=' + str(gap) + '%' if gap is not None else ''} "
              f"{'OK' if row['feasible'] else 'X:' + row['reason']} "
              f"({runtime:.1f}s)")
    return rows
