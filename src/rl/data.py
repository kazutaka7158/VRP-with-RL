"""Dữ liệu huấn luyện RL: lưu/nạp instance (kèm ma trận OSRM) và trích đặc trưng node.

Xem docs/plans/rl-training-data.md. Instance được cache thành .npz (gồm cả distance_matrix)
để KHÔNG phải gọi OSRM trong vòng lặp huấn luyện.
"""

from pathlib import Path

import numpy as np

from ..instance import Instance

# Kích thước vector đặc trưng node: coord(2) + type onehot(3) + demand(1) + pair coord(2)
# + cửa sổ thời gian chuẩn hoá [a,b] (2).
FEATURE_DIM = 10
_HORIZON_MIN = 24 * 60  # 1440, để chuẩn hoá cửa sổ thời gian


def save_instance(inst: Instance, path: Path):
    """Lưu instance ra .npz, gồm cả ma trận khoảng cách (OSRM) đã precompute."""
    path = Path(path)
    np.savez(
        path,
        coords=inst.coords,
        demands=inst.demands,
        time_windows=inst.time_windows,
        service=inst.service_times,
        pairs=np.array(inst.pairs, dtype=int).reshape(-1, 2),
        starts=np.array(inst.starts, dtype=int),
        capacity=int(inst.vehicle_capacity),
        dist=inst.distance_matrix,
        open_route=bool(inst.open_route),
        max_distance=(-1.0 if inst.max_distance is None else float(inst.max_distance)),
    )


def load_instance(path: Path) -> Instance:
    """Nạp instance từ .npz, tái tạo distance_matrix từ file (không recompute haversine)."""
    d = np.load(path)
    md = float(d["max_distance"]) if "max_distance" in d else -1.0
    return Instance(
        coords=d["coords"],
        demands=d["demands"],
        time_windows=d["time_windows"],
        pairs=[tuple(p) for p in d["pairs"]],
        starts=list(d["starts"]),
        vehicle_capacity=int(d["capacity"]),
        open_route=bool(d["open_route"]),
        distance_matrix=d["dist"],
        service_times=d["service"],
        max_distance=(None if md < 0 else md),
    )


def node_features(inst: Instance) -> np.ndarray:
    """Đặc trưng node (N, FEATURE_DIM): toạ độ chuẩn hoá + loại + nhu cầu + toạ độ node ghép cặp."""
    coords = inst.coords
    mn, mx = coords.min(0), coords.max(0)
    span = np.where(mx - mn == 0, 1.0, mx - mn)
    norm = (coords - mn) / span  # (N, 2) trong hộp đơn vị

    starts = set(inst.starts)
    pair_of = {}
    pickups, deliveries = set(), set()
    for p, dd in inst.pairs:
        pair_of[p] = dd
        pair_of[dd] = p
        pickups.add(p)
        deliveries.add(dd)

    N = inst.num_nodes
    feats = np.zeros((N, FEATURE_DIM), dtype=np.float32)
    for i in range(N):
        feats[i, 0:2] = norm[i]
        if i in starts:
            feats[i, 2] = 1.0  # origin
        elif i in pickups:
            feats[i, 3] = 1.0  # pickup
        else:
            feats[i, 4] = 1.0  # delivery
        feats[i, 5] = inst.demands[i] / max(inst.vehicle_capacity, 1)
        feats[i, 6:8] = norm[pair_of.get(i, i)]
        feats[i, 8:10] = inst.time_windows[i] / _HORIZON_MIN   # cửa sổ thời gian [a,b] chuẩn hoá
    return feats


class RLPool:
    """Bộ instance đã cache trên đĩa; nạp theo yêu cầu (có cache trong RAM)."""

    def __init__(self, folder: Path):
        self.paths = sorted(Path(folder).glob("*.npz"))
        if not self.paths:
            raise FileNotFoundError(f"Không có .npz trong {folder}")
        self._cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i: int) -> Instance:
        if i not in self._cache:
            self._cache[i] = load_instance(self.paths[i])
        return self._cache[i]
