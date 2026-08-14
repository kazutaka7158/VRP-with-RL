"""Large Neighborhood Search (ruin-and-recreate) cho MS-OPDP động — metaheuristic mạnh.

Lặp: PHÁ (gỡ k đơn khỏi lời giải) -> TÁI TẠO (chèn lại từng đơn ở vị trí rẻ nhất khả thi, kể cả
mở tuyến mới) -> nhận theo simulated annealing. Tổ chức lại TOÀN CỤC nên đóng được gap mà relocate
đơn lẻ (local_search) không làm được. Chi phí = tổng quãng đường + w_veh · số tuyến.

Áp lên output BẤT KỲ (Cluster / RL / OR-Tools). Tôn trọng ≤cap đơn/tuyến & ≤max_distance/tuyến.
"""

import math
import random

import numpy as np

from .local_search import _feasible_capacity, _route_dist_late


def lns(instance, routes, w_veh=15000.0, cap=5, max_distance=40000.0, closed=None,
        time_scale=1.0, speed_kmh=25.0, iters=1500, remove_frac=0.2, deliver_window=12, seed=0,
        regret=False, adaptive=False, enforce_tw=False):
    """Trả routes cải thiện. ``remove_frac``: tỉ lệ đơn bị gỡ mỗi lần phá.

    ``regret``: có sẵn (regret-2) nhưng THỰC NGHIỆM cho thấy **cheapest (False) tốt hơn per-wall-clock**
    ở quy mô này (regret O(k²)/iter đắt hơn mà không bù lại bằng chất lượng). Mặc định False.
    """
    dist = np.asarray(instance.distance_matrix, dtype=float)
    tw = np.asarray(instance.time_windows, dtype=float)
    svc = np.asarray(instance.service_times, dtype=float)
    demands = np.asarray(instance.demands)
    # enforce_tw: dùng mpm THẬT (phút/mét) để kiểm cửa sổ; nếu tắt, giữ time_scale cũ (TW bỏ qua).
    mpm = (60.0 / (speed_kmh * 1000.0)) if enforce_tw else \
        (time_scale if time_scale is not None else 60.0 / (speed_kmh * 1000.0))
    if closed is None:
        closed = not getattr(instance, "open_route", True)
    deliv_of = {p: d for p, d in instance.pairs}
    depot = 0
    md = max_distance if max_distance is not None else float("inf")
    rng = random.Random(seed)
    pairs = list(instance.pairs)

    def rdist(route):
        # Chế độ động KHÔNG có ràng buộc TW -> chỉ tính quãng đường (không loại theo cửa sổ).
        return _route_dist_late(route, dist, tw, svc, mpm, closed=closed)[0] if route else 0.0

    def n_ord(route):
        return sum(1 for nd in route if nd in deliv_of)

    def cost(rts):
        return sum(rdist(r) for r in rts) + w_veh * sum(1 for r in rts if r)

    def best_two(rts, p, d):
        """(best_delta, best_ridx, best_cand, second_delta) cho cặp (p,d). None nếu bất khả thi."""
        best = None                               # (delta, ridx, cand); ridx=-1 => tuyến mới
        second = float("inf")
        for ridx, route in list(enumerate(rts)) + [(-1, [])]:
            if ridx >= 0 and n_ord(route) >= cap:
                continue
            old = rdist(route)
            L = len(route)
            for a in range(L + 1):
                for b in range(a + 1, min(a + 1 + deliver_window, L + 2)):
                    cand = route[:a] + [p] + route[a:b - 1] + [d] + route[b - 1:]
                    if not _feasible_capacity(cand, dist, demands, cap):
                        continue
                    res = _route_dist_late(cand, dist, tw, svc, mpm, closed=closed)
                    nd = res[0]
                    if nd > md:
                        continue
                    if enforce_tw and res[1] > 1e-6:      # loại vị trí chèn gây TRỄ (TW cứng)
                        continue
                    delta = (nd - old) + (w_veh if ridx < 0 else 0.0)
                    if best is None or delta < best[0]:
                        second = best[0] if best is not None else second
                        best = (delta, ridx, cand)
                    elif delta < second:
                        second = delta
        if best is None:
            return None
        return best[0], best[1], best[2], second

    def recreate(trial, rem):
        """Chèn lại các đơn ``rem``. regret-2 (chọn đơn hối tiếc cao nhất) hoặc cheapest tuần tự."""
        if not regret:
            for p, d in rem:
                ins = best_two(trial, p, d)
                if ins is None:
                    return False
                _, ridx, cand, _ = ins
                trial.append(cand) if ridx < 0 else trial.__setitem__(ridx, cand)
            return True
        remaining = list(rem)
        while remaining:
            scored = []
            for req in remaining:
                ins = best_two(trial, *req)
                if ins is None:
                    return False
                scored.append((ins[3] - ins[0], req, ins))   # regret = 2nd_best − best
            _, req, ins = max(scored, key=lambda x: x[0])
            _, ridx, cand, _ = ins
            trial.append(cand) if ridx < 0 else trial.__setitem__(ridx, cand)
            remaining.remove(req)
        return True

    k = max(1, int(remove_frac * len(pairs)))

    # --- Các toán tử PHÁ (ALNS): random removal + worst-route removal ---
    def op_random(sol):                            # gỡ k đơn ngẫu nhiên
        present = [(p, d) for p, d in pairs if any(p in r for r in sol)]
        return rng.sample(present, min(k, len(present)))

    def op_worst_route(sol):                       # gỡ HẾT đơn của tuyến NHỎ nhất -> có cơ hội bỏ 1 xe
        ne = [r for r in sol if r]
        if len(ne) <= 1:
            return op_random(sol)
        small = min(ne, key=n_ord)
        return [(nd, deliv_of[nd]) for nd in small if nd in deliv_of]

    ops = [op_random, op_worst_route] if adaptive else [op_random]
    weights = [1.0] * len(ops)
    scores = [0.0] * len(ops)
    used = [0] * len(ops)

    cur = [list(r) for r in routes if r]

    # enforce_tw: SỬA seed bất khả thi (vd construction RL không biết TW) — gỡ hết đơn của tuyến bị TRỄ
    # rồi chèn lại ở vị trí khả thi (xấu nhất mỗi đơn 1 tuyến mới, luôn khả thi trong cửa sổ của nó).
    if enforce_tw:
        keep, rem0 = [], []
        for r in cur:
            if _route_dist_late(r, dist, tw, svc, mpm, closed=closed)[1] > 1e-6:
                rem0 += [(nd, deliv_of[nd]) for nd in r if nd in deliv_of]
            else:
                keep.append(r)
        cur = keep
        if rem0:
            recreate(cur, rem0)
        cur = [r for r in cur if r]

    cur_cost = cost(cur)
    best_routes, best_cost = [list(r) for r in cur], cur_cost
    t0 = 0.02 * best_cost + 1e-9                   # nhiệt độ SA ban đầu

    for it in range(iters):
        temp = t0 * (1.0 - it / iters)
        oi = 0 if len(ops) == 1 else rng.choices(range(len(ops)), weights=weights)[0]  # chọn toán tử
        rem = ops[oi](cur)
        if not rem:
            continue
        trial = [list(r) for r in cur]
        for p, d in rem:                           # PHÁ
            for r in trial:
                if p in r:
                    r.remove(p); r.remove(d); break
        trial = [r for r in trial if r]
        if not recreate(trial, rem):               # TÁI TẠO
            continue
        trial = [r for r in trial if r]
        c = cost(trial)
        used[oi] += 1
        if c < best_cost - 1e-9:                    # điểm thưởng ALNS: best > cải thiện > chấp nhận
            scores[oi] += 10
        elif c < cur_cost - 1e-9:
            scores[oi] += 4
        if c < cur_cost or rng.random() < math.exp(-(c - cur_cost) / max(temp, 1e-9)):
            if not (c < best_cost - 1e-9) and c < cur_cost + 1e-9:
                scores[oi] += 2
            cur, cur_cost = trial, c               # nhận (SA)
            if c < best_cost:
                best_routes, best_cost = [list(r) for r in trial], c
        if adaptive and (it + 1) % 50 == 0:        # cập nhật trọng số thích nghi mỗi 50 iter
            for j in range(len(ops)):
                weights[j] = 0.8 * weights[j] + 0.2 * (scores[j] / max(used[j], 1))
                weights[j] = max(weights[j], 0.05)
                scores[j], used[j] = 0.0, 0
    return best_routes
