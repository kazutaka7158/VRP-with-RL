"""Bộ benchmark Li & Lim PDPTW: tải, parse, best-known, và chuyển đổi multi-depot.

Nguồn: https://github.com/zhu-he/pdptw-data (mirror SINTEF). Mỗi instance có file txt
và file .sol (lời giải best-known). Toạ độ phẳng (x, y), khoảng cách Euclid, mục tiêu
tối thiểu số xe rồi tổng quãng đường.

Định dạng txt:
  <num_vehicles> <capacity> <speed>
  <id> <x> <y> <demand> <earliest> <latest> <service_time> <pickup_idx> <delivery_idx>
  (node 0 = depot; pickup: delivery_idx != 0; delivery: pickup_idx != 0)
"""

import json
import urllib.request
from pathlib import Path

import numpy as np

from ..config import ROOT
from ..instance import Instance, euclidean_matrix

_RAW = "https://raw.githubusercontent.com/zhu-he/pdptw-data/main"
_API = "https://api.github.com/repos/zhu-he/pdptw-data/contents"
CACHE = ROOT / "data" / "benchmark" / "lilim"


def list_instances(size: int = 100):
    """Liệt kê tên instance của một size (100, 200, 400, 600, 800, 1000)."""
    with urllib.request.urlopen(f"{_API}/{size}", timeout=30) as resp:
        data = json.load(resp)
    return sorted(f["name"][:-4] for f in data if f["name"].endswith(".txt"))


def _download(size: int, name: str, ext: str) -> Path:
    d = CACHE / str(size)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.{ext}"
    if not path.exists():
        with urllib.request.urlopen(f"{_RAW}/{size}/{name}.{ext}", timeout=30) as resp:
            path.write_bytes(resp.read())
    return path


def load_lilim(name: str, size: int = 100, with_best_known: bool = True) -> Instance:
    """Tải + parse một instance Li & Lim thành ``Instance`` (single-depot, tuyến đóng, TW cứng)."""
    txt = _download(size, name, "txt")
    rows = [l.split() for l in txt.read_text().splitlines() if l.strip()]
    num_vehicles, capacity = int(rows[0][0]), int(rows[0][1])

    coords, demands, tws, service, pairs = [], [], [], [], []
    for r in rows[1:]:
        node_id = int(r[0])
        coords.append([float(r[1]), float(r[2])])
        demands.append(int(float(r[3])))
        tws.append([float(r[4]), float(r[5])])
        service.append(float(r[6]))
        delivery_idx = int(r[8])
        if delivery_idx != 0:  # node hiện tại là điểm lấy, cặp với node giao
            pairs.append((node_id, delivery_idx))

    coords = np.array(coords)
    inst = Instance(
        coords=coords,
        demands=np.array(demands),
        time_windows=np.array(tws),
        pairs=pairs,
        starts=[0] * num_vehicles,
        vehicle_capacity=capacity,
        open_route=False,
        distance_matrix=euclidean_matrix(coords),
        service_times=np.array(service),
    )
    if with_best_known:
        _, inst.best_known = parse_best_known(name, size, inst)
    return inst


def parse_best_known(name: str, size: int, instance: Instance):
    """Đọc file .sol, trả (số xe, tổng quãng đường Euclid) của lời giải best-known."""
    sol = _download(size, name, "sol")
    dist = instance.distance_matrix
    routes = []
    for line in sol.read_text().splitlines():
        if line.strip().lower().startswith("route"):
            seq = [int(x) for x in line.split(":", 1)[1].split()]
            routes.append(seq)
    total = 0.0
    for seq in routes:
        path = [0] + seq + [0]  # depot -> khách -> depot
        total += sum(dist[path[i]][path[i + 1]] for i in range(len(path) - 1))
    return len(routes), total


def to_multi_depot(instance: Instance, num_depots: int, num_vehicles: int = None,
                   seed: int = 0, open_route: bool = True) -> Instance:
    """Chuyển instance single-depot thành multi-depot: K vị trí depot NGẪU NHIÊN trong bbox.

    Mỗi xe được cấp MỘT node xuất phát riêng (OR-Tools yêu cầu start phân biệt), toạ độ lấy
    round-robin từ ``num_depots`` vị trí. Giữ nguyên cỡ đội xe gốc nếu ``num_vehicles`` None.
    Lưu ý: best-known của instance gốc KHÔNG còn áp dụng -> ``best_known`` để None.
    """
    rng = np.random.default_rng(seed)
    num_vehicles = num_vehicles or instance.num_vehicles
    cust = instance.coords[1:]  # bỏ depot gốc (node 0)
    lo, hi = cust.min(axis=0), cust.max(axis=0)
    depot_locs = rng.uniform(lo, hi, size=(num_depots, 2))
    veh_depots = np.array([depot_locs[i % num_depots] for i in range(num_vehicles)])

    coords = np.vstack([veh_depots, cust])
    demands = np.concatenate([[0] * num_vehicles, instance.demands[1:]])
    horizon = instance.time_windows[0][1]  # cửa sổ depot gốc
    tws = np.vstack([np.tile([0, horizon], (num_vehicles, 1)), instance.time_windows[1:]])
    service = np.concatenate([[0.0] * num_vehicles, instance.service_times[1:]])
    shift = num_vehicles - 1  # node cũ i>=1 -> i + shift
    pairs = [(p + shift, d + shift) for p, d in instance.pairs]

    return Instance(
        coords=coords,
        demands=demands,
        time_windows=tws,
        pairs=pairs,
        starts=list(range(num_vehicles)),
        vehicle_capacity=instance.vehicle_capacity,
        open_route=open_route,
        distance_matrix=euclidean_matrix(coords),
        service_times=service,
        best_known=None,
    )
