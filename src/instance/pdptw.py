"""Định nghĩa instance PDPTW và tiện ích khoảng cách/serialize.

Quy ước node:
- Mỗi tài xế có một node xuất phát riêng (``starts``). Chế độ 1 depot chung ứng với
  mọi phần tử ``starts`` trỏ về cùng một node.
- Mỗi request k ứng với một cặp (pickup_idx, delivery_idx) trong ``pairs``.
- ``demands`` dương ở điểm lấy (+q), âm ở điểm giao (-q), 0 ở node xuất phát.
- ``time_windows`` là [start, end] tính bằng PHÚT kể từ 0h (bài toán trong một ngày).
- ``open_route`` = True: tài xế không phải quay về điểm xuất phát (tuyến mở).
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def haversine_matrix(coords: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách (mét) giữa các điểm. ``coords`` có shape (n, 2) theo (lng, lat)."""
    lng = np.radians(coords[:, 0])
    lat = np.radians(coords[:, 1])
    dlat = lat[:, None] - lat[None, :]
    dlng = lng[:, None] - lng[None, :]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlng / 2) ** 2
    return 2 * 6_371_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def euclidean_matrix(coords: np.ndarray) -> np.ndarray:
    """Ma trận khoảng cách Euclid trên toạ độ phẳng (x, y) — dùng cho Li & Lim."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


@dataclass
class Instance:
    coords: np.ndarray            # (n, 2) theo (lng, lat)
    demands: np.ndarray           # (n,)
    time_windows: np.ndarray      # (n, 2) phút kể từ 0h
    pairs: list                   # list[(pickup_idx, delivery_idx)]
    starts: list                  # list[int] — node xuất phát của từng tài xế
    vehicle_capacity: int
    open_route: bool = True
    distance_matrix: np.ndarray = field(default=None, repr=False)
    service_times: np.ndarray = field(default=None, repr=False)  # (n,) thời gian phục vụ tại node
    best_known: float = None      # quãng đường best-known (nếu có, ví dụ Li & Lim)
    max_distance: float = None    # trần quãng đường mỗi tuyến (mét) — chế độ tài xế động

    def __post_init__(self):
        self.coords = np.asarray(self.coords, dtype=float)
        self.demands = np.asarray(self.demands, dtype=int)
        self.time_windows = np.asarray(self.time_windows, dtype=float)
        self.starts = list(self.starts)
        if self.distance_matrix is None:
            self.distance_matrix = haversine_matrix(self.coords)
        if self.service_times is None:
            self.service_times = np.zeros(self.num_nodes)
        else:
            self.service_times = np.asarray(self.service_times, dtype=float)

    @property
    def num_nodes(self) -> int:
        return len(self.coords)

    @property
    def num_vehicles(self) -> int:
        return len(self.starts)

    def to_json(self, path: Path) -> Path:
        path = Path(path)
        payload = {
            "coords": self.coords.tolist(),
            "demands": self.demands.tolist(),
            "time_windows": self.time_windows.tolist(),
            "pairs": [list(p) for p in self.pairs],
            "starts": list(self.starts),
            "vehicle_capacity": self.vehicle_capacity,
            "open_route": self.open_route,
            "service_times": self.service_times.tolist(),
            "best_known": self.best_known,
        }
        path.write_text(json.dumps(payload))
        return path

    @classmethod
    def from_json(cls, path: Path) -> "Instance":
        d = json.loads(Path(path).read_text())
        return cls(
            coords=np.array(d["coords"]),
            demands=np.array(d["demands"]),
            time_windows=np.array(d["time_windows"]),
            pairs=[tuple(p) for p in d["pairs"]],
            starts=d["starts"],
            vehicle_capacity=d["vehicle_capacity"],
            open_route=d.get("open_route", True),
            service_times=np.array(d["service_times"]) if d.get("service_times") else None,
            best_known=d.get("best_known"),
        )
