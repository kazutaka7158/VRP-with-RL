"""Cluster-first, route-second cho chế độ tài xế ĐỘNG.

Ý tưởng: chia các đơn thành ⌈n/cap⌉ CỤM có sức chứa (≤ cap đơn/cụm, gọn địa lý) rồi định tuyến
từng cụm nhỏ (≤5 đơn) gần-tối-ưu. Số tuyến = số cụm = TỐI THIỂU. Mỗi tuyến tôn trọng ≤cap đơn;
đường kính cụm nhỏ nên tuyến thường ≤ max_distance.

- ``capacitated_kmeans``: k-means cân bằng, mỗi cụm ≤ cap điểm (gán greedy theo cự ly).
- ``_route_orders``: dựng tuyến PDP cho một cụm (nearest-neighbor, thử mọi pickup làm điểm đầu).
- ``cluster_solve``: ghép lại thành ``Solution`` (routes + driver_starts = pickup đầu mỗi tuyến).
"""

import math

import numpy as np

from .solver import Solution


def capacitated_kmeans(pts: np.ndarray, k: int, cap: int, iters: int = 30, seed: int = 0):
    """K-means có RÀNG BUỘC sức chứa: trả nhãn cụm (mỗi cụm ≤ cap điểm). Gán greedy theo cự ly."""
    rng = np.random.default_rng(seed)
    n = len(pts)
    centers = pts[rng.choice(n, k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        D = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=2)  # (n, k)
        labels = -np.ones(n, dtype=int)
        counts = np.zeros(k, dtype=int)
        # Ưu tiên gán điểm có cự ly nhỏ nhất trước; chọn cụm gần nhất CÒN chỗ.
        for i in np.argsort(D.min(axis=1)):
            for c in np.argsort(D[i]):
                if counts[c] < cap:
                    labels[i] = c
                    counts[c] += 1
                    break
        new_centers = np.array([pts[labels == c].mean(0) if (labels == c).any() else centers[c]
                                for c in range(k)])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return labels


def _route_orders(dist, orders_pd, tw=None, svc=None, mpm=None, enforce_tw=False):
    """Dựng tuyến PDP cho một cụm đơn ``orders_pd`` = [(pickup, delivery)]. Trả (route_nodes, km, phút_trễ).

    Nearest-neighbor tôn trọng precedence (lấy trước giao); thử MỌI pickup làm điểm đầu.
    ``enforce_tw``: nếu bật, ở mỗi bước ưu tiên ứng viên **không trễ** (đến ≤ latest) rồi mới gần nhất, và
    tính tổng độ trễ; chọn tuyến theo (ít trễ nhất, rồi ngắn nhất). Tắt (mặc định): thuần cự ly như cũ.
    """
    deliv_of = {p: d for p, d in orders_pd}
    picks = set(deliv_of)
    best = None                                       # (late, dist, route) — ưu tiên trễ nhỏ rồi ngắn
    for start in picks:
        route = [start]
        picked = {start}
        onboard = {start}
        cur = start
        total = 0.0
        t = tw[start][0] if enforce_tw else 0.0       # giờ khởi hành = cận dưới cửa sổ pickup đầu
        late = 0.0
        while len(picked) < len(picks) or onboard:
            cands = []
            if len(picked) < len(picks):
                cands += [(dist[cur][p], p, None) for p in picks - picked]
            cands += [(dist[cur][deliv_of[r]], deliv_of[r], r) for r in onboard]
            if enforce_tw:                            # ưu tiên (không trễ, gần nhất)
                leg, nxt, served = min(
                    cands, key=lambda c: (t + svc[cur] + c[0] * mpm - tw[c[1]][1] > 1e-6, c[0]))
                arr = t + svc[cur] + leg * mpm
                late += max(0.0, arr - tw[nxt][1])
                t = max(arr, tw[nxt][0])              # đến sớm thì chờ tới cận dưới
            else:
                leg, nxt, served = min(cands, key=lambda c: c[0])
            total += leg
            route.append(nxt)
            if served is None:            # là pickup
                picked.add(nxt)
                onboard.add(nxt)
            else:                          # là delivery
                onboard.discard(served)
            cur = nxt
        if best is None or (late, total) < (best[0], best[1]):
            best = (late, total, route)
    return best[2], best[1], best[0]


def cluster_solve(instance, cap: int = 5, max_distance: float = 40000.0, seed: int = 0,
                  enforce_tw: bool = False, speed_kmh: float = 25.0, tw_weight: float = 0.0):
    """Giải chế độ động bằng cluster-first, route-second. Trả ``Solution`` (kèm ``driver_starts``).

    TÔN TRỌNG ``max_distance``: bắt đầu với k = ⌈n/cap⌉ cụm; nếu còn tuyến vượt trần quãng đường
    thì TĂNG số cụm (chia nhỏ) tới khi mọi tuyến ≤ max_distance (hoặc hết ngân sách k).
    ``enforce_tw``: nếu bật, TĂNG số cụm tới khi mọi tuyến vừa cửa sổ thời gian (độ trễ = 0), song song
    với ràng buộc max_distance. Dùng ``speed_kmh`` để đổi quãng đường → thời gian di chuyển.
    ``tw_weight``: >0 thì GOM CỤM theo cả KHÔNG GIAN lẫn THỜI GIAN (thêm chiều pickup-earliest chuẩn hoá,
    trọng số ``tw_weight``) → đơn cùng cụm gần nhau cả vị trí lẫn thời gian → ÍT tuyến hơn dưới TW.
    """
    coords = np.asarray(instance.coords, dtype=float)
    dist = np.asarray(instance.distance_matrix, dtype=float)
    pairs = list(instance.pairs)
    n = len(pairs)
    mids = np.array([(coords[p] + coords[d]) / 2 for p, d in pairs])
    tw = np.asarray(instance.time_windows, dtype=float)
    svc = (np.asarray(instance.service_times, dtype=float) if instance.service_times is not None
           else np.zeros(len(coords)))
    mpm = 60.0 / (speed_kmh * 1000.0)                 # phút mỗi mét

    pts = mids                                        # điểm gom cụm (không gian; +thời gian nếu tw_weight>0)
    if tw_weight > 0:
        et = np.array([tw[p][0] for p, _ in pairs])   # pickup earliest mỗi đơn
        tnorm = (et - et.mean()) / (et.std() + 1e-9) * np.linalg.norm(mids.std(0)) * tw_weight
        pts = np.column_stack([mids, tnorm])

    best = None
    for k in range(math.ceil(n / cap), n + 1):
        labels = capacitated_kmeans(pts, k, cap, seed=seed)
        routes, route_d, route_late, starts = [], [], [], []
        for c in range(k):
            members = [pairs[i] for i in range(n) if labels[i] == c]
            if not members:
                continue
            route, dkm, late = _route_orders(dist, members, tw, svc, mpm, enforce_tw)
            routes.append(route)
            route_d.append(float(dkm))
            route_late.append(late)
            starts.append(coords[route[0]])
        best = (routes, route_d, starts)
        ok_dist = all(dkm <= max_distance for dkm in route_d)
        ok_tw = (not enforce_tw) or all(l <= 1e-6 for l in route_late)
        if ok_dist and ok_tw:                         # mọi tuyến đã thoả ràng buộc -> dừng
            break

    routes, route_d, starts = best
    sol = Solution(routes=routes, route_distances=route_d,
                   total_distance=float(sum(route_d)), used_vehicles=len(routes))
    sol.driver_starts = starts
    return sol
