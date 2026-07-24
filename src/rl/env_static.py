"""Môi trường dựng lời giải tuần tự cho MS-OPDP static.

Xử lý lần lượt từng xe; mỗi bước xe đang hoạt động chọn: một điểm lấy khả thi, một điểm giao
của request đang trên xe, hoặc ĐÓNG xe (chuyển sang xe kế). Action = chỉ số node trong [0, N),
hoặc N = đóng xe. Reward = −quãng đường tăng thêm (chuẩn hoá); cuối cùng trừ phạt cân bằng mềm.
"""

import numpy as np


class StaticPDPEnv:
    def __init__(self, inst, lambda_bal: float = 1.0, dist_scale: float = 1000.0):
        self.inst = inst
        self.N = inst.num_nodes
        self.m = inst.num_vehicles
        self.dist = np.asarray(inst.distance_matrix, dtype=float)
        self.demands = np.asarray(inst.demands)
        self.starts = list(inst.starts)
        self.cap = inst.vehicle_capacity
        self.lambda_bal = lambda_bal
        self.dist_scale = dist_scale
        self.deliv_of = {p: d for p, d in inst.pairs}   # pickup node -> delivery node
        self.pick_of = {d: p for p, d in inst.pairs}    # delivery node -> pickup node
        self.pickups = set(self.deliv_of)
        self.deliveries = set(self.pick_of)
        self.CLOSE = self.N
        self.reset()

    def reset(self):
        self.k = 0
        self.cur = self.starts[0]
        self.load = 0
        self.picked, self.delivered, self.onboard = set(), set(), set()
        self.L = [0.0] * self.m
        self.done = False
        return self._obs()

    def _remaining(self) -> bool:
        return len(self.delivered) < len(self.deliveries)

    def _pending_mask(self):
        mask = np.zeros(self.N, dtype=bool)
        for p in self.pickups:
            if p not in self.picked:
                mask[p] = True
        for d in self.deliveries:
            if d not in self.delivered:
                mask[d] = True
        return mask

    def action_mask(self):
        mask = np.zeros(self.N + 1, dtype=bool)
        for p in self.pickups:
            if p not in self.picked and self.load + self.demands[p] <= self.cap:
                mask[p] = True
        for r in self.onboard:               # r là node lấy của request đang trên xe
            mask[self.deliv_of[r]] = True
        # Đóng xe: khi xe rỗng, còn xe kế, và vẫn còn request -> chuyển xe.
        if self.load == 0 and self.k < self.m - 1 and self._remaining():
            mask[self.CLOSE] = True
        return mask

    def _obs(self):
        return {
            "cur": self.cur,
            "veh": self.starts[self.k],
            "load_frac": (self.cap - self.load) / self.cap,
            "pending_mask": self._pending_mask(),
            "action_mask": self.action_mask(),
        }

    def step(self, action: int):
        if action == self.CLOSE:
            self.k += 1
            self.cur = self.starts[self.k]
            reward = 0.0
        else:
            j = action
            leg = self.dist[self.cur][j]
            self.L[self.k] += leg
            reward = -leg / self.dist_scale
            if j in self.pickups and j not in self.picked:
                self.picked.add(j)
                self.onboard.add(j)
                self.load += self.demands[j]
            elif j in self.deliveries:
                r = self.pick_of[j]
                self.delivered.add(j)
                self.onboard.discard(r)
                self.load -= self.demands[r]
            self.cur = j

        if not self._remaining():
            self.done = True
            reward += -self.lambda_bal * max(self.L) / self.dist_scale
        return self._obs(), reward, self.done

    def cost(self) -> float:
        """Chi phí J = tổng quãng đường + λ_bal · makespan (đơn vị gốc, chưa chuẩn hoá)."""
        return sum(self.L) + self.lambda_bal * max(self.L)
