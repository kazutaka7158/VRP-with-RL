"""Dynamic insertion (chèn đơn trực tuyến) có cửa sổ thời gian.

Sau batch, tài xế đang chạy các tuyến. Request lẻ đến theo thời gian -> CHÈN vào SUFFIX (phần chưa đi) của một
tuyến nếu vẫn ≤5 đơn & ≤40km & KHÔNG trễ; nếu không / đắt hơn ngưỡng -> HOÃN vào stack, batch sau gom lại.

Định nghĩa: docs/problems/dynamic-insertion.md. Tái dụng feasibility TW từ local_search/lns/cluster_solver.
"""

import numpy as np

from .instance import Instance
from .local_search import _feasible_capacity, _route_dist_late, _prefix_start_times
from .cluster_solver import cluster_solve
from .lns import lns


def insert_request(routes, p, d, dist, tw, svc, mpm, demands, cap=5, max_distance=40000.0,
                   frozen_len=None, deliver_window=12, closed=False):
    """Chèn cặp (p,d) vào SUFFIX (vị trí ≥ frozen_len[r]) của một tuyến, rẻ nhất & hợp lệ TW.

    Trả (ridx, cand_route, delta_dist) hoặc None. KHÔNG mở tuyến mới (online chỉ chèn vào tuyến đang chạy).
    Hợp lệ = ≤cap đơn & ≤max_distance & độ trễ = 0 (TW cứng, kiểm cả tuyến -> bắt trễ dây chuyền).
    """
    frozen_len = frozen_len or [0] * len(routes)
    best = None                                        # (delta, ridx, cand)
    for ridx, route in enumerate(routes):
        if not route:
            continue
        old = _route_dist_late(route, dist, tw, svc, mpm, closed=closed)[0]
        L, f = len(route), frozen_len[ridx]
        for a in range(f, L + 1):                      # pickup chỉ chèn từ suffix trở đi
            for b in range(a + 1, min(a + 1 + deliver_window, L + 2)):
                cand = route[:a] + [p] + route[a:b - 1] + [d] + route[b - 1:]
                if not _feasible_capacity(cand, dist, demands, cap):
                    continue
                nd, late = _route_dist_late(cand, dist, tw, svc, mpm, closed=closed)
                if nd > max_distance or late > 1e-6:   # ≤40km & không trễ
                    continue
                delta = nd - old
                if best is None or delta < best[0]:
                    best = (delta, ridx, cand)
    if best is None:
        return None
    return best[1], best[2], best[0]


def _sub_instance(inst, pairs):
    """Instance con chỉ gồm các đơn ``pairs`` (giữ nguyên chỉ số node / toạ độ / ma trận / TW)."""
    dem = np.zeros(len(inst.coords), int)
    for p, d in pairs:
        dem[p], dem[d] = 1, -1
    return Instance(coords=inst.coords, demands=dem, time_windows=inst.time_windows, pairs=list(pairs),
                    starts=[], vehicle_capacity=inst.vehicle_capacity, open_route=True,
                    distance_matrix=inst.distance_matrix, service_times=inst.service_times,
                    max_distance=inst.max_distance)


class OnlineState:
    """Trạng thái online: tuyến đang chạy + con trỏ frozen prefix + stack đơn hoãn + đơn mất."""

    def __init__(self, instance, routes, cap=5, max_distance=40000.0, speed_kmh=25.0, w_veh=15000.0):
        self.inst = instance
        self.routes = [list(r) for r in routes if r]
        self.cap, self.md, self.w_veh = cap, max_distance, w_veh
        self.dist = np.asarray(instance.distance_matrix, float)
        self.tw = np.asarray(instance.time_windows, float)
        self.svc = (np.asarray(instance.service_times, float)
                    if instance.service_times is not None else np.zeros(len(instance.coords)))
        self.demands = np.asarray(instance.demands)
        self._deliv = {dd for _, dd in instance.pairs}     # tập node giao (đếm TỔNG đơn/tuyến)
        self.mpm = 60.0 / (speed_kmh * 1000.0)
        self.frozen_len = [0] * len(self.routes)
        self.stack = []                                # [(p, d, expiry)]
        self.lost = []
        self.n_insert = self.n_defer = 0
        self.insert_delta = 0.0
        self.last_event = None                         # thông tin sự kiện cuối (cho trực quan hoá)

    def advance(self, t_now):
        """Cập nhật frozen prefix: node có thời điểm phục vụ ≤ t_now coi như đã xong (đóng băng)."""
        for ri, r in enumerate(self.routes):
            if not r:
                self.frozen_len[ri] = 0
                continue
            T = _prefix_start_times(r, self.dist, self.tw, self.svc, self.mpm)
            self.frozen_len[ri] = sum(1 for t in T if t <= t_now)

    def candidates(self, p, d, t_now, deliver_window=12):
        """Ứng viên chèn RẺ NHẤT mỗi tuyến cho (p,d) sau khi cập nhật frozen prefix.

        Trả list dict(ridx, cand, delta, old) — chỉ các tuyến CÓ vị trí khả thi (≤cap, ≤max_distance, TW 0 trễ).
        Dùng chung cho quy tắc θ và policy RL."""
        self.advance(t_now)
        out = []
        for ridx, route in enumerate(self.routes):
            if not route:
                continue
            if sum(1 for nd in route if nd in self._deliv) >= self.cap:   # đã đủ trần đơn -> không chèn thêm
                continue
            old = _route_dist_late(route, self.dist, self.tw, self.svc, self.mpm, closed=False)[0]
            L, f = len(route), self.frozen_len[ridx]
            best = None
            for a in range(f, L + 1):
                for b in range(a + 1, min(a + 1 + deliver_window, L + 2)):
                    cand = route[:a] + [p] + route[a:b - 1] + [d] + route[b - 1:]
                    if not _feasible_capacity(cand, self.dist, self.demands, self.cap):
                        continue
                    nd, late = _route_dist_late(cand, self.dist, self.tw, self.svc, self.mpm, closed=False)
                    if nd > self.md or late > 1e-6:
                        continue
                    if best is None or nd - old < best[0]:
                        best = (nd - old, cand)
            if best is not None:
                cand = best[1]
                T = _prefix_start_times(cand, self.dist, self.tw, self.svc, self.mpm)
                slack = min(self.tw[cand[j]][1] - T[j] for j in range(len(cand)))  # biên thời gian còn lại
                out.append(dict(ridx=ridx, cand=cand, delta=best[0], old=old, slack=float(slack)))
        return out

    def apply_insert(self, ridx, cand, delta):
        self.routes[ridx] = cand
        self.n_insert += 1
        self.insert_delta += delta
        self.last_event = dict(kind="insert", ridx=ridx, delta=delta)

    def defer(self, p, d):
        self.stack.append((int(p), int(d), float(self.tw[p][1])))   # expiry = pickup latest
        self.n_defer += 1
        self.last_event = dict(kind="defer", ridx=None, delta=None)

    def insert_or_defer(self, p, d, theta, t_now):
        """Quy tắc θ: chèn rẻ nhất nếu Δ ≤ θ, ngược lại hoãn. Trả True nếu chèn."""
        cands = self.candidates(p, d, t_now)
        best = min(cands, key=lambda c: c["delta"]) if cands else None
        if best is not None and best["delta"] <= theta:
            self.apply_insert(best["ridx"], best["cand"], best["delta"])
            return True
        self.defer(p, d)
        return False

    def should_batch(self, t_now, n_trigger=5, buffer=30.0):
        """Trigger batch: đủ N đơn HOẶC có đơn stack SẮP HẾT HẠN (expiry − t_now ≤ buffer)."""
        if len(self.stack) >= n_trigger:
            return True
        return bool(self.stack) and min(e for _, _, e in self.stack) - t_now <= buffer

    def emergency_serve(self, t_now):
        """(2) Mở tài xế MỚI khẩn cho đơn stack sắp hết hạn mà 1-đơn/tuyến vẫn khả thi TW → cứu khỏi MẤT.

        Với mỗi đơn stack có expiry gần: nếu tuyến [p,d] riêng không trễ thì tạo tài xế mới ngay; else để lại."""
        keep = []
        for p, d, exp in self.stack:
            route = [p, d]
            late = _route_dist_late(route, self.dist, self.tw, self.svc, self.mpm, closed=False)[1]
            if exp - t_now <= 5.0 and late <= 1e-6:      # rất gấp & phục vụ riêng được -> mở xe khẩn
                self.routes.append(route); self.frozen_len.append(0)
            else:
                keep.append((p, d, exp))
        self.stack = keep

    def drop_expired(self, t_now):
        keep = []
        for p, d, exp in self.stack:
            if t_now > exp:
                self.lost.append((p, d))
            else:
                keep.append((p, d, exp))
        self.stack = keep

    def batch_reopt(self, t_now, tw_weight=1.0, iters=300):
        """Gom stack -> tuyến/tài xế MỚI bằng cluster(kg+tg)+LNS enforce_tw. Đơn quá hạn -> mất."""
        self.emergency_serve(t_now)                  # (2) cứu đơn sắp hết hạn bằng tài xế khẩn
        self.drop_expired(t_now)
        if not self.stack:
            return
        pairs = [(p, d) for p, d, _ in self.stack]
        sub = _sub_instance(self.inst, pairs)
        r0 = cluster_solve(sub, cap=self.cap, max_distance=self.md, enforce_tw=True,
                           tw_weight=tw_weight).routes
        r1 = lns(sub, r0, w_veh=self.w_veh, cap=self.cap, max_distance=self.md, closed=False,
                 iters=iters, seed=1, enforce_tw=True)
        new = [r for r in r1 if r]
        self.routes += new
        self.frozen_len += [0] * len(new)
        self.stack = []

    # --- chỉ số ---
    def metrics(self):
        routes = [r for r in self.routes if r]
        f = lambda rt: _route_dist_late(rt, self.dist, self.tw, self.svc, self.mpm, closed=False)
        km = sum(f(rt)[0] for rt in routes) / 1000
        late = sum(f(rt)[1] for rt in routes)
        return dict(vehicles=len(routes), km=km, late=late,
                    inserted=self.n_insert, deferred=self.n_defer, lost=len(self.lost))
