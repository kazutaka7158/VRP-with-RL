"""Local-search hậu xử lý cho MS-OPDP (+TW): relocate cặp pickup→delivery giữa/trong các tuyến.

Dùng để tinh chỉnh lời giải dựng bởi RL (hoặc bất kỳ heuristic nào). Toán tử relocate luôn
đặt pickup TRƯỚC delivery và cùng một xe -> tự động tôn trọng precedence + same-vehicle.
Chấp nhận nước đi nếu giảm chi phí = tổng quãng đường + w_late · tổng độ trễ.
"""

import time

import numpy as np


def _route_dist_late(route, dist, tw, svc, mpm, closed=False):
    """(quãng đường, độ trễ) của MỘT tuyến; đến sớm thì chờ tới cận dưới cửa sổ.

    ``closed=True`` (Li & Lim): cộng leg quay VỀ depot (route[0]) vào quãng đường và kiểm trễ tại depot.
    """
    if len(route) < 2:
        return 0.0, 0.0
    d = late = 0.0
    t = tw[route[0]][0]
    cur = route[0]
    for nxt in route[1:]:
        leg = dist[cur][nxt]
        d += leg
        arr = t + svc[cur] + leg * mpm
        late += max(0.0, arr - tw[nxt][1])
        t = max(arr, tw[nxt][0])
        cur = nxt
    if closed:                                   # quay về depot
        dep = route[0]
        d += dist[cur][dep]
        arr = t + svc[cur] + dist[cur][dep] * mpm
        late += max(0.0, arr - tw[dep][1])
    return d, late


def _feasible_capacity(route, dist, demands, cap):
    """Kiểm tra tải trọng dọc tuyến ≤ cap (route đã chèn sẵn pickup/delivery)."""
    load = 0
    for nd in route:
        load += demands[nd]
        if load > cap:
            return False
    return True


def _dist_if_feasible(route, dist, tw, svc, mpm, closed, depot):
    """Trả **quãng đường** (kèm leg về depot nếu ``closed``) nếu tuyến thoả TW CỨNG, else None.

    Một lượt duyệt, **thoát sớm** ngay khi vượt cửa sổ -> rẻ hơn nhiều so với tính đủ rồi mới kiểm.
    """
    t = tw[route[0]][0]
    total = 0.0
    cur = route[0]
    for nxt in route[1:]:
        leg = dist[cur][nxt]
        total += leg
        arr = t + svc[cur] + leg * mpm
        if arr > tw[nxt][1] + 1e-6:
            return None
        t = arr if arr > tw[nxt][0] else tw[nxt][0]
        cur = nxt
    if closed:
        leg = dist[cur][depot]
        total += leg
        if t + svc[cur] + leg * mpm > tw[depot][1] + 1e-6:
            return None
    return total


def _prefix_start_times(route, dist, tw, svc, mpm):
    """Giờ bắt đầu phục vụ tại mỗi vị trí (để prune nhanh vị trí chèn pickup)."""
    if not route:
        return []
    T = [tw[route[0]][0]]
    for k in range(1, len(route)):
        arr = T[k - 1] + svc[route[k - 1]] + dist[route[k - 1]][route[k]] * mpm
        T.append(arr if arr > tw[route[k]][0] else tw[route[k]][0])
    return T


def local_search(instance, routes, w_late=30.0, speed_kmh=25.0, max_orders=None,
                 max_passes=30, closed=None, time_scale=None, max_distance=None):
    """Trả về (routes cải thiện). Relocate best-improvement từng request tới hết khi không giảm nữa.

    ``w_late``: PHẢI khớp objective lúc đánh giá (mét / phút-trễ). ``max_orders``: trần đơn/xe.
    ``max_distance``: nếu đặt, LOẠI nước đi làm tuyến đích vượt trần quãng đường (mét) — chế độ động.
    ``closed``: None -> suy từ ``instance.open_route`` (Li & Lim đóng -> cộng leg về depot).
    ``time_scale``: nếu đặt, dùng thẳng (phút/đơn-vị-khoảng-cách) thay cho quy đổi từ ``speed_kmh``
    (Li & Lim: thời gian = khoảng cách Euclid -> time_scale=1.0).
    """
    dist = np.asarray(instance.distance_matrix, dtype=float)
    tw = np.asarray(instance.time_windows, dtype=float)
    svc = np.asarray(instance.service_times, dtype=float)
    demands = np.asarray(instance.demands)
    cap = instance.vehicle_capacity
    mpm = time_scale if time_scale is not None else 60.0 / (speed_kmh * 1000.0)
    if closed is None:
        closed = not getattr(instance, "open_route", True)
    deliv_of = {p: d for p, d in instance.pairs}
    starts = set(instance.starts)

    routes = [list(r) for r in routes]
    m = len(routes)

    def route_cost(rt):
        d, late = _route_dist_late(rt, dist, tw, svc, mpm, closed=closed)
        return d + w_late * late

    def n_requests(rt):
        return sum(1 for nd in rt if nd in deliv_of)

    costs = [route_cost(r) for r in routes]

    for _ in range(max_passes):
        improved = False
        for p, d in instance.pairs:
            # tìm tuyến chứa request (p,d)
            src = next((k for k in range(m) if p in routes[k]), None)
            if src is None:
                continue
            base = list(routes[src])
            base.remove(p)
            base.remove(d)
            src_new_cost = route_cost(base)
            cur_pair_cost = costs[src] - src_new_cost   # phần chi phí request đang gánh ở tuyến src

            best = None  # (delta, dst, i, j, new_src, new_dst)
            for dst in range(m):
                target = base if dst == src else routes[dst]
                if dst != src and max_orders is not None and n_requests(target) >= max_orders:
                    continue
                L = len(target)
                for i in range(1, L + 1):          # vị trí chèn pickup (sau node xuất phát)
                    for j in range(i + 1, L + 2):  # delivery sau pickup
                        cand = target[:i] + [p] + target[i:j - 1] + [d] + target[j - 1:]
                        if not _feasible_capacity(cand, dist, demands, cap):
                            continue
                        if max_distance is not None and \
                                _route_dist_late(cand, dist, tw, svc, mpm, closed=closed)[0] > max_distance:
                            continue                     # loại nước đi vượt trần quãng đường
                        new_dst_cost = route_cost(cand)
                        if dst == src:
                            delta = new_dst_cost - costs[src]
                        else:
                            delta = (src_new_cost + new_dst_cost) - (costs[src] + costs[dst])
                        if best is None or delta < best[0]:
                            best = (delta, dst, cand, new_dst_cost)

            if best is not None and best[0] < -1e-6:
                _, dst, cand, new_dst_cost = best
                if dst == src:
                    routes[src] = cand
                    costs[src] = new_dst_cost
                else:
                    routes[src] = base
                    costs[src] = src_new_cost
                    routes[dst] = cand
                    costs[dst] = new_dst_cost
                improved = True
        if not improved:
            break

    return routes


def reduce_vehicles(instance, routes, w_late=1e4, speed_kmh=25.0, time_scale=None,
                    max_orders=None, closed=None, max_route_size=5, deliver_window=8,
                    time_budget=3.0, max_distance=None):
    """Giảm SỐ XE: làm rỗng các tuyến NHỎ (≤ ``max_route_size`` đơn) bằng cách dồn đơn sang xe khác.

    Nhắm mục tiêu Li & Lim "tối thiểu số xe". Chỉ thử tuyến nhỏ + chèn first-feasible (thoả TW cứng,
    tải trọng, trần) để giữ chi phí thấp; local-search polish quãng đường sau đó.
    ``deliver_window``: chỉ thử điểm giao trong ~W vị trí sau điểm lấy (cắt O(L²)→O(L·W) cho tuyến dài).
    ``time_budget`` (giây): trần thời gian — hết thì trả routes hiện tại (an toàn với tuyến dài class-2).
    """
    t_start = time.perf_counter()
    dist = np.asarray(instance.distance_matrix, dtype=float)
    tw = np.asarray(instance.time_windows, dtype=float)
    svc = np.asarray(instance.service_times, dtype=float)
    demands = np.asarray(instance.demands)
    cap = instance.vehicle_capacity
    mpm = time_scale if time_scale is not None else 60.0 / (speed_kmh * 1000.0)
    if closed is None:
        closed = not getattr(instance, "open_route", True)
    deliv_of = {p: d for p, d in instance.pairs}
    depot = routes[0][0] if routes else 0

    routes = [list(r) for r in routes]

    def n_req(rt):
        return sum(1 for nd in rt if nd in deliv_of)

    def try_insert(target, p, d):
        """Chèn cặp (p,d) vào ``target`` ở vị trí first-feasible (tải + TW cứng). None nếu không được.

        Tối ưu: precompute giờ tới -> **prune** vị trí pickup trễ hạn ngay; feasibility **thoát sớm**.
        """
        L = len(target)
        if L == 0:                              # tuyến rỗng (chế độ động) -> chèn thẳng [p, d]
            cand = [p, d]
            if _feasible_capacity(cand, dist, demands, cap):
                dd = _dist_if_feasible(cand, dist, tw, svc, mpm, closed, depot)
                if dd is not None and (max_distance is None or dd <= max_distance):
                    return cand
            return None
        T = _prefix_start_times(target, dist, tw, svc, mpm)
        b_p = tw[p][1]
        for i in range(1, L + 1):
            # Giờ tới p nếu chèn ngay sau target[i-1]; nếu đã trễ p thì bỏ mọi j ở vị trí này.
            if T[i - 1] + svc[target[i - 1]] + dist[target[i - 1]][p] * mpm > b_p + 1e-6:
                continue
            for j in range(i + 1, min(i + 1 + deliver_window, L + 2)):
                cand = target[:i] + [p] + target[i:j - 1] + [d] + target[j - 1:]
                if not _feasible_capacity(cand, dist, demands, cap):
                    continue
                dd = _dist_if_feasible(cand, dist, tw, svc, mpm, closed, depot)
                if dd is not None and (max_distance is None or dd <= max_distance):
                    return cand
        return None

    changed = True
    while changed:
        if time.perf_counter() - t_start > time_budget:
            break                                            # hết ngân sách -> trả routes hiện tại
        changed = False
        cand_src = [k for k in range(len(routes)) if 0 < n_req(routes[k]) <= max_route_size]
        cand_src.sort(key=lambda k: n_req(routes[k]))       # tuyến ít đơn nhất trước
        for src in cand_src:
            if time.perf_counter() - t_start > time_budget:
                break
            reqs = [(nd, deliv_of[nd]) for nd in routes[src] if nd in deliv_of]
            trial = [list(r) for r in routes]
            # Li&Lim (route[0]=depot) -> giữ depot; động (route[0]=pickup) -> rỗng hẳn.
            trial[src] = [] if routes[src][0] in deliv_of else [routes[src][0]]
            ok = True
            for p, d in reqs:
                placed = False
                for dst in range(len(routes)):
                    if dst == src:
                        continue
                    if max_orders is not None and n_req(trial[dst]) >= max_orders:
                        continue
                    cand = try_insert(trial[dst], p, d)
                    if cand is not None:
                        trial[dst] = cand
                        placed = True
                        break
                if not placed:
                    ok = False
                    break
            if ok:
                routes = trial
                changed = True
                break                                # đã bỏ 1 xe -> khởi động lại
    return routes
