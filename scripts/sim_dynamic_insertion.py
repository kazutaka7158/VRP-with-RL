"""Mô phỏng DYNAMIC INSERTION có cửa sổ thời gian trên synthetic Hà Nội.

Kịch bản: một phần đơn được gom BATCH ban đầu (tài xế chạy); phần còn lại đến LẺ theo thời gian (= thời điểm
mở cửa sổ pickup). Mỗi đơn lẻ -> chèn vào tuyến đang chạy nếu rẻ & hợp lệ TW, else hoãn; batch lại khi stack đủ
lớn hoặc có đơn sắp hết hạn. Đo: chèn / hoãn / mất / số xe / km / trễ. So với batch-thuần (giải cả 40 đơn).

  uv run python scripts/sim_dynamic_insertion.py --seed 200
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import generate_hanoi_data
from src.instance import build_instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.dynamic_insertion import OnlineState, _sub_instance
from src.local_search import _route_dist_late

MD, CAP, SPEED = 40000.0, 5, 25.0
MPM = 60.0 / (SPEED * 1000.0)


def solve_batch(inst, pairs, iters=300):
    sub = _sub_instance(inst, pairs)
    r0 = cluster_solve(sub, cap=CAP, max_distance=MD, enforce_tw=True, tw_weight=1.0).routes
    return lns(sub, r0, w_veh=15000, cap=CAP, max_distance=MD, closed=False, iters=iters, seed=1, enforce_tw=True)


def stat(inst, routes):
    routes = [r for r in routes if r]
    f = lambda rt: _route_dist_late(rt, inst.distance_matrix, np.asarray(inst.time_windows),
                                    np.asarray(inst.service_times), MPM, closed=False)
    return len(routes), sum(f(rt)[0] for rt in routes) / 1000, sum(f(rt)[1] for rt in routes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--theta-km", type=float, default=8.0, help="ngưỡng chèn: độ tăng quãng đường tối đa (km)")
    ap.add_argument("--batch-n", type=int, default=5, help="kích thước stack kích hoạt batch")
    ap.add_argument("--split-min", type=float, default=40.0, help="đơn có earliest ≤ start+split -> batch đầu")
    args = ap.parse_args()

    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    tw = np.asarray(inst.time_windows)
    theta = args.theta_km * 1000.0

    # Chia đơn: batch ban đầu (earliest sớm) vs đến lẻ (earliest muộn), sắp theo thời điểm mở cửa sổ.
    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
    init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + args.split_min]
    online = [k for k in orders if k not in init]
    print(f"[seed {args.seed}] 40 đơn: batch đầu {len(init)} | đến lẻ {len(online)} | θ={args.theta_km}km batch-N={args.batch_n}")

    # Batch khởi tạo
    routes0 = solve_batch(inst, [inst.pairs[k] for k in init])
    state = OnlineState(inst, routes0, cap=CAP, max_distance=MD, speed_kmh=SPEED)
    v, km, lt = stat(inst, state.routes)
    print(f"  batch đầu: {v} xe / {km:.1f} km / trễ {lt:.0f}p")

    # Vòng lặp online: mỗi đơn lẻ đến tại t = earliest của pickup
    for k in online:
        pk, dl = inst.pairs[k]
        t_now = tw[pk][0]
        ok = state.insert_or_defer(pk, dl, theta, t_now)
        if len(state.stack) >= args.batch_n:                 # trigger batch theo số lượng
            state.batch_reopt(t_now)
    # Batch cuối cho stack còn lại (t_now = cuối khung)
    state.batch_reopt(float(tw[:, 1].max()))

    m = state.metrics()
    print(f"\n=== ONLINE + BATCH ===")
    print(f"  chèn trực tiếp: {m['inserted']}/{len(online)} | hoãn(->batch): {m['deferred']} | MẤT: {m['lost']}")
    print(f"  Δkm/chèn TB: {state.insert_delta/max(state.n_insert,1)/1000:.2f} km")
    print(f"  KẾT QUẢ: {m['vehicles']} xe / {m['km']:.1f} km / trễ {m['late']:.0f}p")

    # Batch-thuần: giải cả 40 đơn một lần (mốc chất lượng)
    vb, kmb, ltb = stat(inst, solve_batch(inst, list(inst.pairs)))
    print(f"\n=== BATCH THUẦN (giải cả 40 đơn) ===")
    print(f"  {vb} xe / {kmb:.1f} km / trễ {ltb:.0f}p")
    print(f"\n[so sánh] online+batch {m['vehicles']}xe/{m['km']:.1f}km vs batch-thuần {vb}xe/{kmb:.1f}km "
          f"(online phản hồi TỨC THÌ cho đơn lẻ, batch-thuần phải giải lại toàn bộ)")


if __name__ == "__main__":
    main()
