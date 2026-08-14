"""Dựng instance PDPTW bằng cách ghép cặp điểm lấy (LaDe-P) với điểm giao (LaDe-D).

Toạ độ và cửa sổ thời gian lấy hàng lấy từ dữ liệu thật; quan hệ ghép cặp là tổng hợp.

Hai chế độ điểm xuất phát của xe:
- ``multi_start``: mỗi tài xế xuất phát tại một vị trí NGẪU NHIÊN trong khung bao dữ liệu
  (mặc định, tuyến mở — không quay về).
- ``centroid``: một depot chung đặt tại tâm cụm các điểm (PDPTW cổ điển 1 depot).
"""

import numpy as np

from .. import config
from ..data import schema
from ..osrm import osrm_matrix
from .pdptw import Instance, haversine_matrix

_HORIZON_MIN = 24 * 60  # 1440


def _minutes_of_day(series):
    """Đổi cột datetime -> phút kể từ 0h. Trả về mảng float (NaN nếu thiếu)."""
    return series.dt.hour * 60 + series.dt.minute


def _pair_deliveries(pickups, deliveries, strategy, rng):
    """Với mỗi pickup, chọn một hàng delivery. Trả về DataFrame delivery đã sắp cùng thứ tự."""
    lng, lat = schema.COORD
    chosen = []
    used = set()
    for _, prow in pickups.iterrows():
        if strategy == "region":
            cand = deliveries[deliveries[schema.REGION_ID] == prow[schema.REGION_ID]]
            if len(cand) == 0:
                cand = deliveries
            idx = rng.choice(cand.index.to_numpy())
        elif strategy == "nearest":
            d = haversine_matrix(
                np.vstack([[prow[lng], prow[lat]], deliveries[[lng, lat]].to_numpy()])
            )[0, 1:]
            order = np.argsort(d)
            idx = next(
                (deliveries.index[i] for i in order if deliveries.index[i] not in used),
                deliveries.index[order[0]],
            )
            used.add(idx)
        else:
            raise ValueError(f"strategy không hợp lệ: {strategy!r}")
        chosen.append(idx)
    return deliveries.loc[chosen]


def _random_driver_coords(all_lng, all_lat, k, rng, max_km=5.0):
    """Sinh k vị trí tài xế ngẫu nhiên trong bbox nhưng RÀNG BUỘC TRÊN ĐẤT LIỀN.

    Dùng rejection sampling: chỉ nhận điểm ngẫu nhiên nếu nằm trong ``max_km`` của một
    điểm dữ liệu thật (các điểm pickup/delivery ở khu dân cư/đất liền), tránh rơi xuống biển.
    """
    from ..data.synthetic import _in_water  # loại điểm xuất phát rơi xuống Hồ Tây / sông Hồng
    pts = np.column_stack([all_lng, all_lat])
    out = []
    while len(out) < k:
        cand = np.array([
            rng.uniform(all_lng.min(), all_lng.max()),
            rng.uniform(all_lat.min(), all_lat.max()),
        ])
        nearest_m = haversine_matrix(np.vstack([cand, pts]))[0, 1:].min()
        if nearest_m <= max_km * 1000 and not _in_water([cand[0]], [cand[1]])[0]:
            out.append(cand)
    return np.array(out)


def build_instance(
    pickup_df,
    delivery_df,
    num_requests: int = config.DEFAULT_NUM_REQUESTS,
    num_vehicles: int = config.DEFAULT_NUM_VEHICLES,
    vehicle_capacity: int = config.DEFAULT_VEHICLE_CAPACITY,
    demand: int = config.DEFAULT_DEMAND,
    strategy: str = config.PAIRING_STRATEGY,
    mode: str = "multi_start",
    open_route: bool = True,
    distance: str = "haversine",
    delivery_deadline_min: int = None,
    dynamic_start: bool = False,
    max_distance_km: float = 40.0,
    capacity: int = 5,
    seed: int = 0,
) -> Instance:
    """Sinh một instance PDPTW gồm ``num_requests`` cặp (pickup, delivery).

    ``distance``: "haversine" (đường chim bay) hoặc "road" (ma trận cự ly đường bộ OSRM,
    bất đối xứng; tự fallback về haversine nếu OSRM lỗi).
    ``delivery_deadline_min``: nếu đặt, cửa sổ điểm giao = [mở cửa sổ lấy, +deadline] (hạn giao);
    mặc định None -> điểm giao mở tới hết ngày.
    ``dynamic_start``: chế độ TÀI XẾ ĐỘNG — KHÔNG tạo node xuất phát (tài xế xuất hiện tại pickup đầu
    của tuyến do RL tạo); ``vehicle_capacity`` = ``capacity`` (trần số đơn/tuyến); lưu ``max_distance``.
    """
    rng = np.random.default_rng(seed)
    lng, lat = schema.COORD
    start_col, end_col = schema.TIME_WINDOW

    # Chỉ lấy pickup có cửa sổ thời gian hợp lệ.
    pk = pickup_df.dropna(subset=[start_col, end_col])
    if len(pk) < num_requests:
        raise ValueError(f"Chỉ có {len(pk)} pickup hợp lệ, cần {num_requests}.")
    pickups = pk.sample(num_requests, random_state=seed).reset_index(drop=True)
    deliveries = _pair_deliveries(pickups, delivery_df, strategy, rng).reset_index(drop=True)

    all_lng = np.concatenate([pickups[lng], deliveries[lng]])
    all_lat = np.concatenate([pickups[lat], deliveries[lat]])

    coords, demands, tws = [], [], []

    # --- Node xuất phát của xe (bỏ qua ở chế độ động: tài xế xuất hiện tại pickup đầu) ---
    if dynamic_start:
        starts = []
        vehicle_capacity = capacity
    elif mode == "multi_start":
        for xy in _random_driver_coords(all_lng, all_lat, num_vehicles, rng):
            coords.append(xy)
            demands.append(0)
            tws.append([0, _HORIZON_MIN])
        starts = list(range(num_vehicles))
    elif mode == "centroid":
        coords.append([all_lng.mean(), all_lat.mean()])
        demands.append(0)
        tws.append([0, _HORIZON_MIN])
        starts = [0] * num_vehicles
    else:
        raise ValueError(f"mode không hợp lệ: {mode!r}")

    # --- Node request: [p0, d0, p1, d1, ...] ---
    p_start = _minutes_of_day(pickups[start_col]).to_numpy()
    p_end = _minutes_of_day(pickups[end_col]).to_numpy()
    pairs = []
    for k in range(num_requests):
        p_idx = len(coords)
        coords.append([pickups.loc[k, lng], pickups.loc[k, lat]])
        demands.append(demand)
        tws.append([p_start[k], p_end[k]])

        d_idx = len(coords)
        coords.append([deliveries.loc[k, lng], deliveries.loc[k, lat]])
        demands.append(-demand)
        d_end = (_HORIZON_MIN if delivery_deadline_min is None
                 else min(p_start[k] + delivery_deadline_min, _HORIZON_MIN))
        tws.append([p_start[k], d_end])  # giao sau khi mở cửa sổ lấy, trước hạn giao

        pairs.append((p_idx, d_idx))

    coords = np.array(coords)
    dist_matrix = None
    if distance == "road":
        dist_matrix = osrm_matrix([(c[0], c[1]) for c in coords])
        if dist_matrix is None:
            print("[cảnh báo] OSRM lỗi -> dùng khoảng cách haversine.")

    return Instance(
        coords=coords,
        demands=np.array(demands),
        time_windows=np.array(tws),
        pairs=pairs,
        starts=starts,
        vehicle_capacity=vehicle_capacity,
        open_route=open_route,
        distance_matrix=dist_matrix,
        max_distance=(max_distance_km * 1000.0 if dynamic_start else None),
    )
