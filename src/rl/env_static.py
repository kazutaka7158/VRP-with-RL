"""Môi trường dựng lời giải tuần tự cho MS-OPDP static.

Xử lý lần lượt từng xe; mỗi bước xe đang hoạt động chọn: một điểm lấy khả thi, một điểm giao
của request đang trên xe, hoặc ĐÓNG xe (chuyển sang xe kế). Action = chỉ số node trong [0, N),
hoặc N = đóng xe.

Objective (đơn vị gốc, tối thiểu):
    J = Σ_k L_k                       # tổng quãng đường (CHÍNH)
      + lambda_bal · max_k L_k        # (tuỳ chọn) makespan cũ
      + w_veh · (số xe dùng)          # tối thiểu số tài xế
      + w_bal_dist · std_k(L_k)       # cân bằng quãng đường (mượt)
      + w_bal_orders · std_k(orders_k)# cân bằng số đơn (mượt)
Ràng buộc cứng: số đơn mỗi xe ≤ max_orders (mask). Reward = −(quãng đường tăng thêm)/dist_scale
mỗi bước; cuối cùng trừ phần phạt còn lại /dist_scale.
"""

import numpy as np

# Chuẩn hoá slack thời gian cho edge-feature. Chia theo ~2h thay vì cả ngày (1440') để giá trị
# slack không bị nén về ~0 -> nhánh w_tw của Actor nhận tín hiệu đủ mạnh.
_TW_SLACK_SCALE = 120.0


class StaticPDPEnv:
    def __init__(self, inst, lambda_bal: float = 1.0, dist_scale: float = 1000.0,
                 max_orders: int = None, w_veh: float = 0.0,
                 w_bal_dist: float = 0.0, w_bal_orders: float = 0.0,
                 use_tw: bool = False, speed_kmh: float = 25.0, w_late: float = 0.0,
                 dynamic_start: bool = False, max_distance: float = None,
                 start_radius_km: float = 2.0, seed: int = 0):
        self.inst = inst
        self.N = inst.num_nodes
        self.dist = np.asarray(inst.distance_matrix, dtype=float)
        self.demands = np.asarray(inst.demands)
        self.starts = list(inst.starts)
        self.cap = inst.vehicle_capacity
        self.lambda_bal = lambda_bal
        self.dist_scale = dist_scale
        self.max_orders = max_orders          # trần số đơn mỗi xe (ràng buộc cứng)
        self.w_veh = w_veh                    # phạt số xe
        self.w_bal_dist = w_bal_dist          # phạt std quãng đường
        self.w_bal_orders = w_bal_orders      # phạt std số đơn
        # Cửa sổ thời gian (phạt MỀM): đồng hồ mỗi xe, phạt tổng độ trễ.
        self.use_tw = use_tw
        self.w_late = w_late
        self.tw = np.asarray(inst.time_windows, dtype=float)
        self.service = np.asarray(inst.service_times, dtype=float)
        self.min_per_m = 60.0 / (speed_kmh * 1000.0)   # phút / mét
        self.deliv_of = {p: d for p, d in inst.pairs}   # pickup node -> delivery node
        self.pick_of = {d: p for p, d in inst.pairs}    # delivery node -> pickup node
        self.pickups = set(self.deliv_of)
        self.deliveries = set(self.pick_of)
        # --- Chế độ tài xế ĐỘNG: không có node xuất phát; tuyến bắt đầu tại pickup đầu ---
        self.dynamic_start = dynamic_start
        self.max_distance = max_distance          # trần quãng đường mỗi tuyến (mét), None = vô hạn
        self.start_radius_km = start_radius_km    # bán kính sample vị trí tài xế quanh pickup đầu
        self.coords = np.asarray(inst.coords, dtype=float)
        self._seed = seed
        if dynamic_start:
            self.m = len(self.pickups)            # số xe tối đa = số đơn (thừa để không kẹt)
            if self.max_distance is None:
                self.max_distance = inst.max_distance   # lấy trần quãng đường từ instance
            if max_orders is None:
                self.max_orders = self.cap        # trần số đơn/tuyến = capacity (5)
        else:
            self.m = inst.num_vehicles
            # Trần quá nhỏ (m·K_max < số đơn) -> vô nghiệm -> bỏ trần để tránh deadlock.
            if self.max_orders is not None and self.m * self.max_orders < len(self.pickups):
                self.max_orders = None
        self.CLOSE = self.N
        self.reset()

    def reset(self):
        self.k = 0
        self.load = 0
        self.picked, self.delivered, self.onboard = set(), set(), set()
        self.L = [0.0] * self.m
        self.orders = [0] * self.m            # số đơn (request) mỗi xe đã nhận
        self.total_late = 0.0                 # tổng độ trễ (phút) cả đội
        self.done = False
        if self.dynamic_start:
            self.cur = -1                     # -1 = tuyến RỖNG (tài xế chưa xuất hiện)
            self.origin = -1                  # pickup đầu tiên (điểm gốc) của tuyến hiện tại
            self.driver_starts = [None] * self.m  # toạ độ xuất phát tài xế mỗi tuyến (cho viz)
            self.rng = np.random.default_rng(self._seed)
            self.time_cur = 0.0
        else:
            self.cur = self.starts[0]
            self.origin = self.starts[0]
            self.time_cur = self.tw[self.starts[0]][0] if self.use_tw else 0.0
        return self._obs()

    def _remaining(self) -> bool:
        return len(self.delivered) < len(self.deliveries)

    @property
    def num_routes(self) -> int:
        """Số tuyến (tài xế) thực sự dùng."""
        return sum(1 for k in range(self.m) if self.orders[k] > 0)

    def _pending_mask(self):
        mask = np.zeros(self.N, dtype=bool)
        for p in self.pickups:
            if p not in self.picked:
                mask[p] = True
        for d in self.deliveries:
            if d not in self.delivered:
                mask[d] = True
        return mask

    def _nn_complete(self, pos, onboard) -> float:
        """Cận trên quãng đường để giao HẾT ``onboard`` từ ``pos`` bằng nearest-neighbor (≥ tối ưu)."""
        dests = [self.deliv_of[r] for r in onboard]
        total, cur = 0.0, pos
        while dests:
            nxt = min(dests, key=lambda d: self.dist[cur][d])
            total += self.dist[cur][nxt]
            cur = nxt
            dests.remove(nxt)
        return total

    def _time_ok(self, pos, t, onboard) -> bool:
        """TW-feasible? Từ ``pos`` lúc ``t``, giao HẾT onboard theo earliest-deadline-first, không trễ."""
        dests = [self.deliv_of[r] for r in onboard]
        cur, tt = pos, t
        while dests:
            nxt = min(dests, key=lambda d: self.tw[d][1])     # earliest deadline first
            tt = tt + self.service[cur] + self.dist[cur][nxt] * self.min_per_m
            if tt > self.tw[nxt][1] + 1e-6:
                return False
            tt = max(tt, self.tw[nxt][0])
            cur = nxt; dests.remove(nxt)
        return True

    def _dynamic_mask(self):
        """Mask chế độ tài xế động: tôn trọng ≤cap đơn & ≤max_distance; nếu ``use_tw`` thêm TW CỨNG
        (đến ≤ latest + còn giao hết onboard đúng hạn theo EDF). Luôn có fallback tránh deadlock."""
        mask = np.zeros(self.N + 1, dtype=bool)
        route_d = self.L[self.k]
        md = self.max_distance if self.max_distance is not None else float("inf")
        start_m = self.start_radius_km * 1000.0
        tw_on = self.use_tw
        if self.cur < 0:                      # tuyến RỖNG -> mở bằng pickup (leg đầu ≤ bán kính)
            for p in self.pickups:
                if p in self.picked or start_m + self._nn_complete(p, {p}) > md:
                    continue
                if tw_on and not self._time_ok(p, self.tw[p][0], {p}):   # đơn đơn lẻ phải kịp hạn
                    continue
                mask[p] = True
            if not mask.any():                # fallback: không để kẹt -> cho mọi pickup chưa lấy
                for p in self.pickups:
                    if p not in self.picked:
                        mask[p] = True
            return mask
        at_cap = self.orders[self.k] >= self.max_orders
        for p in self.pickups:                # lấy thêm: còn giao HẾT được trong ngân sách (& đúng hạn)
            if p in self.picked or at_cap:
                continue
            nd = route_d + self.dist[self.cur][p]
            if nd + self._nn_complete(p, self.onboard | {p}) > md:
                continue
            if tw_on:
                arr = self.time_cur + self.service[self.cur] + self.dist[self.cur][p] * self.min_per_m
                if arr > self.tw[p][1] + 1e-6 or not self._time_ok(p, max(arr, self.tw[p][0]),
                                                                   self.onboard | {p}):
                    continue
            mask[p] = True
        best_deliv = None                     # giao đơn onboard: phần còn lại vẫn ≤ ngân sách (& đúng hạn)
        for r in self.onboard:
            d = self.deliv_of[r]
            nd = route_d + self.dist[self.cur][d]
            slack = md - (nd + self._nn_complete(d, self.onboard - {r}))
            ok = slack >= 0
            if ok and tw_on:
                arr = self.time_cur + self.service[self.cur] + self.dist[self.cur][d] * self.min_per_m
                if arr > self.tw[d][1] + 1e-6 or not self._time_ok(d, max(arr, self.tw[d][0]),
                                                                   self.onboard - {r}):
                    ok = False
            if ok:
                mask[d] = True
            if best_deliv is None or slack > best_deliv[1]:
                best_deliv = (d, slack)
        # An toàn: nếu onboard còn mà không giao nào lọt -> cho giao ÍT vi phạm nhất (tránh deadlock).
        if self.onboard and not any(mask[self.deliv_of[r]] for r in self.onboard) and best_deliv:
            mask[best_deliv[0]] = True
        # Đóng tuyến: onboard rỗng, tuyến có ≥1 đơn, còn đơn chưa phục vụ.
        if len(self.onboard) == 0 and self.orders[self.k] > 0 and self._remaining():
            mask[self.CLOSE] = True
        return mask

    def action_mask(self):
        if self.dynamic_start:
            return self._dynamic_mask()
        mask = np.zeros(self.N + 1, dtype=bool)
        # Trần số đơn áp cho MỌI xe (không miễn xe cuối).
        at_cap = self.max_orders is not None and self.orders[self.k] >= self.max_orders
        for p in self.pickups:
            if p not in self.picked and self.load + self.demands[p] <= self.cap and not at_cap:
                mask[p] = True
        for r in self.onboard:               # r là node lấy của request đang trên xe
            mask[self.deliv_of[r]] = True
        # Đóng xe: rỗng, còn xe kế, còn request, VÀ các xe SAU đủ chỗ nhận hết đơn chưa lấy
        # (bất biến khả thi -> không strand đơn; đảm bảo xe cuối không bao giờ vượt trần).
        if self.load == 0 and self.k < self.m - 1 and self._remaining():
            unpicked = len(self.pickups) - len(self.picked)
            future_cap = ((self.m - 1 - self.k) * self.max_orders
                          if self.max_orders is not None else unpicked)
            if unpicked <= future_cap:
                mask[self.CLOSE] = True
        return mask

    def _obs(self):
        veh = self.origin if self.dynamic_start else self.starts[self.k]
        denom = self.max_orders if self.max_orders else self.cap
        dist_frac = self.L[self.k] / self.max_distance if self.max_distance else 0.0
        return {
            "cur": self.cur,
            "veh": veh,
            "load_frac": (self.cap - self.load) / self.cap,
            "state": np.array([self.orders[self.k] / max(denom, 1), dist_frac], dtype=np.float32),
            "pending_mask": self._pending_mask(),
            "action_mask": self.action_mask(),
        }

    def tw_slack_row(self) -> np.ndarray:
        """Slack thời gian tới mỗi node = (b_j − giờ đến dự kiến) chuẩn hoá (0 nếu tắt TW).

        Dùng chung cho cả rollout (train) và suy luận -> scaling luôn khớp.
        """
        if not self.use_tw or self.cur < 0:       # tuyến rỗng (chưa có node hiện tại) -> slack trung tính
            return np.zeros(self.N, dtype=np.float32)
        proj = self.time_cur + self.service[self.cur] + self.dist[self.cur] * self.min_per_m
        return ((self.tw[:, 1] - proj) / _TW_SLACK_SCALE).astype(np.float32)

    def _penalty_balance(self) -> float:
        """Phần phạt cân bằng (KHÔNG gồm trễ): makespan + số xe + std quãng đường + std số đơn.

        Tách riêng vì phạt trễ được đưa vào reward THEO TỪNG BƯỚC (credit assignment tốt hơn),
        còn phần này chỉ tính được ở cuối episode.
        """
        used_L = [self.L[k] for k in range(self.m) if self.orders[k] > 0]
        used_O = [self.orders[k] for k in range(self.m) if self.orders[k] > 0]
        makespan = max(self.L) if self.L else 0.0
        std_L = float(np.std(used_L)) if len(used_L) > 1 else 0.0
        std_O = float(np.std(used_O)) if len(used_O) > 1 else 0.0
        return (self.lambda_bal * makespan + self.w_veh * len(used_L)
                + self.w_bal_dist * std_L + self.w_bal_orders * std_O)

    def _penalty(self) -> float:
        """Tổng phần phạt (đơn vị gốc), gồm cả trễ — dùng cho cost()/J báo cáo."""
        return self._penalty_balance() + self.w_late * self.total_late

    def _sample_start(self, p):
        """Sample toạ độ xuất phát tài xế trong đĩa bán kính ``start_radius_km`` quanh pickup ``p``.

        Trả về (toạ độ, khoảng cách mét từ đó tới p). Leg đầu tuyến = khoảng cách này.
        """
        lng, lat = self.coords[p]
        r_km = self.start_radius_km * np.sqrt(self.rng.random())  # đều trong đĩa
        theta = self.rng.random() * 2 * np.pi
        dlat = (r_km * np.sin(theta)) / 111.0
        dlng = (r_km * np.cos(theta)) / (111.0 * np.cos(np.radians(lat)))
        return np.array([lng + dlng, lat + dlat]), r_km * 1000.0

    def _step_dynamic(self, action):
        if action == self.CLOSE:
            self.k += 1
            self.cur = -1                      # tuyến mới -> rỗng
            self.origin = -1
            return self._obs(), 0.0, self.done
        j = action
        if self.cur < 0:                       # pickup ĐẦU tuyến: tài xế xuất hiện gần j
            start_coord, leg = self._sample_start(j)
            self.driver_starts[self.k] = start_coord
            self.origin = j
            if self.use_tw:
                self.time_cur = self.tw[j][0]   # tài xế xuất hiện đúng cửa sổ mở của pickup đầu
            reward = -(leg + self.w_veh) / self.dist_scale   # phạt w_veh NGAY khi mở tuyến mới
        else:
            leg = self.dist[self.cur][j]
            reward = -leg / self.dist_scale
            if self.use_tw:                     # cập nhật đồng hồ + phạt trễ (mềm, dự phòng ngoài mask)
                arrival = self.time_cur + self.service[self.cur] + leg * self.min_per_m
                late = max(0.0, arrival - self.tw[j][1])
                self.total_late += late
                reward += -self.w_late * late / self.dist_scale
                self.time_cur = max(arrival, self.tw[j][0])   # đến sớm thì chờ tới cận dưới
        self.L[self.k] += leg
        if j in self.pickups and j not in self.picked:
            self.picked.add(j); self.onboard.add(j)
            self.load += self.demands[j]; self.orders[self.k] += 1
        elif j in self.deliveries:
            r = self.pick_of[j]
            self.delivered.add(j); self.onboard.discard(r); self.load -= self.demands[r]
        self.cur = j
        if not self._remaining():
            self.done = True
            # w_veh đã cộng theo từng bước (mở tuyến) -> cuối chỉ trừ phần còn lại (makespan/std, =0 nếu tắt).
            extra = self._penalty_balance() - self.w_veh * self.num_routes
            reward += -extra / self.dist_scale
        return self._obs(), reward, self.done

    def step(self, action: int):
        if self.dynamic_start:
            return self._step_dynamic(action)
        if action == self.CLOSE:
            self.k += 1
            self.cur = self.starts[self.k]
            if self.use_tw:
                self.time_cur = self.tw[self.starts[self.k]][0]  # xe mới bắt đầu tại cửa sổ mở
            reward = 0.0
        else:
            j = action
            leg = self.dist[self.cur][j]
            self.L[self.k] += leg
            reward = -leg / self.dist_scale
            if self.use_tw:                       # cập nhật đồng hồ + độ trễ
                arrival = self.time_cur + self.service[self.cur] + leg * self.min_per_m
                a_j, b_j = self.tw[j]
                late = max(0.0, arrival - b_j)
                self.total_late += late
                reward += -self.w_late * late / self.dist_scale  # phạt trễ NGAY bước gây trễ
                self.time_cur = max(arrival, a_j)  # đến sớm thì chờ tới a_j
            if j in self.pickups and j not in self.picked:
                self.picked.add(j)
                self.onboard.add(j)
                self.load += self.demands[j]
                self.orders[self.k] += 1
            elif j in self.deliveries:
                r = self.pick_of[j]
                self.delivered.add(j)
                self.onboard.discard(r)
                self.load -= self.demands[r]
            self.cur = j

        if not self._remaining():
            self.done = True
            # Phạt trễ đã cộng theo từng bước -> cuối chỉ trừ phần cân bằng.
            reward += -self._penalty_balance() / self.dist_scale
        return self._obs(), reward, self.done

    def cost(self) -> float:
        """Chi phí J = tổng quãng đường + phần phạt (đơn vị gốc, chưa chuẩn hoá)."""
        return sum(self.L) + self._penalty()
