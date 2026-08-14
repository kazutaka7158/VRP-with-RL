"""Sinh dữ liệu synthetic pickup/delivery ở khu vực Hà Nội.

Trả về hai DataFrame tương thích schema LaDe (cùng tên cột) để dùng thẳng với
``build_instance`` và các module viz — điểm được phân cụm quanh các quận thật của Hà Nội,
kèm cửa sổ thời gian lấy hàng.
"""

import numpy as np
import pandas as pd

# Tâm gần đúng (lat, lng) một số quận Hà Nội -> mỗi quận là một region_id.
_HANOI_DISTRICTS = {
    1: ("Hoan Kiem", 21.0287, 105.8524),
    2: ("Ba Dinh", 21.0350, 105.8140),
    3: ("Dong Da", 21.0170, 105.8250),
    4: ("Hai Ba Trung", 21.0080, 105.8560),
    5: ("Cau Giay", 21.0300, 105.7900),
    6: ("Thanh Xuan", 20.9950, 105.8050),
    7: ("Ha Dong", 20.9710, 105.7790),
    8: ("Long Bien", 21.0360, 105.8900),
}

_BASE_DATE = pd.Timestamp("2024-06-01")
_KM_PER_DEG_LAT = 111.0
_KM_PER_DEG_LNG = 103.8  # ~ tại vĩ độ 21°

# Vùng nước cần loại trừ (tránh điểm đơn rơi xuống Hồ Tây / sông Hồng).
_WEST_LAKE = (21.0554, 105.8197, 1.2)  # (lat, lng, bán kính km) — Hồ Tây
_RED_RIVER = [  # đường tim sông Hồng gần đúng (lat, lng); loại điểm trong _RIVER_HALF_KM
    (21.090, 105.820), (21.065, 105.845), (21.045, 105.860),
    (21.020, 105.872), (20.995, 105.888), (20.975, 105.900),
]
_RIVER_HALF_KM = 0.8


def _in_water(lng, lat):
    """Trả về mask (bool) các điểm rơi vào vùng nước (Hồ Tây hoặc sông Hồng)."""
    lng = np.asarray(lng, float)
    lat = np.asarray(lat, float)
    wl_lat, wl_lng, wl_r = _WEST_LAKE
    in_lake = np.hypot((lat - wl_lat) * _KM_PER_DEG_LAT,
                       (lng - wl_lng) * _KM_PER_DEG_LNG) < wl_r
    # Khoảng cách tới đường tim sông (mặt phẳng km cục bộ), lấy min qua các đoạn.
    px, py = lng * _KM_PER_DEG_LNG, lat * _KM_PER_DEG_LAT
    dmin = np.full(len(lng), np.inf)
    for (alat, alng), (blat, blng) in zip(_RED_RIVER[:-1], _RED_RIVER[1:]):
        ax, ay = alng * _KM_PER_DEG_LNG, alat * _KM_PER_DEG_LAT
        bx, by = blng * _KM_PER_DEG_LNG, blat * _KM_PER_DEG_LAT
        dx, dy = bx - ax, by - ay
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
        dmin = np.minimum(dmin, np.hypot(px - (ax + t * dx), py - (ay + t * dy)))
    return in_lake | (dmin < _RIVER_HALF_KM)


def _scatter(region_ids, rng, jitter_km):
    """Sinh toạ độ (lng, lat) quanh tâm quận, RESAMPLE điểm rơi xuống nước (giữ trên đất liền)."""
    std_lat = jitter_km / _KM_PER_DEG_LAT
    std_lng = jitter_km / _KM_PER_DEG_LNG
    lat0 = np.array([_HANOI_DISTRICTS[r][1] for r in region_ids])
    lng0 = np.array([_HANOI_DISTRICTS[r][2] for r in region_ids])
    lat = lat0 + rng.normal(0, std_lat, size=len(region_ids))
    lng = lng0 + rng.normal(0, std_lng, size=len(region_ids))
    bad = _in_water(lng, lat)
    for _ in range(100):                       # rejection sampling tới khi hết điểm dưới nước
        if not bad.any():
            break
        idx = np.where(bad)[0]
        lat[idx] = lat0[idx] + rng.normal(0, std_lat, size=len(idx))
        lng[idx] = lng0[idx] + rng.normal(0, std_lng, size=len(idx))
        bad = _in_water(lng, lat)
    return lng, lat


def _times(n, rng, with_window):
    """Sinh các cột thời gian. Cửa sổ trong giờ làm việc (8h–17h), rộng 60–180 phút.

    Lưu ý: cửa sổ pickup ở đây bị ``generate_hanoi_data`` GHI ĐÈ theo mô hình batch — giữ hàm này nguyên
    vẹn để KHÔNG dịch chuyển chuỗi ``rng`` sinh toạ độ (bảo toàn khoảng cách các thí nghiệm cũ)."""
    start_min = rng.integers(8 * 60, 17 * 60, size=n)
    width = rng.integers(60, 180, size=n)
    end_min = start_min + width
    accept_min = start_min - rng.integers(30, 120, size=n)
    done_min = start_min + rng.integers(0, width)  # thời điểm hoàn thành trong cửa sổ
    to_dt = lambda mins: _BASE_DATE + pd.to_timedelta(mins, unit="m")
    out = {
        "accept_time": to_dt(accept_min),
        "done_time": to_dt(done_min),
    }
    if with_window:
        out["time_window_start"] = to_dt(start_min)
        out["time_window_end"] = to_dt(end_min)
    return out


def _build_df(n, dataset, rng, jitter_km, num_couriers):
    region_ids = rng.choice(list(_HANOI_DISTRICTS), size=n)
    lng, lat = _scatter(region_ids, rng, jitter_km)
    times = _times(n, rng, with_window=(dataset == "pickup"))
    df = pd.DataFrame({
        "id": np.arange(n),
        "region_id": region_ids,
        "city": "Hanoi",
        "courier_id": rng.integers(0, num_couriers, size=n),
        "lng": lng,
        "lat": lat,
        "aoi_id": rng.integers(0, 200, size=n),
        "aoi_type": rng.integers(0, 15, size=n),
        "accept_time": times["accept_time"],
        "ds": rng.integers(1, 31, size=n),
    })
    if dataset == "pickup":
        df["time_window_start"] = times["time_window_start"]
        df["time_window_end"] = times["time_window_end"]
        df["pickup_time"] = times["done_time"]
    else:
        df["delivery_time"] = times["done_time"]
    return df


def generate_hanoi_data(
    num_pickup: int = 500,
    num_delivery: int = 500,
    jitter_km: float = 1.5,
    num_couriers: int = 40,
    seed: int = 0,
    tw_start_min: int = 9 * 60,
    tw_batch_span_min: int = 120,
    tw_complete_min: int = 60,
):
    """Sinh dữ liệu synthetic ở Hà Nội.

    Cửa sổ thời gian theo mô hình BATCH: pickup earliest rải trong ``tw_batch_span_min`` phút kể từ
    ``tw_start_min`` (mặc định 9h–11h); mỗi request có cửa sổ hoàn thành ``tw_complete_min`` phút (mặc định
    60). Kết hợp ``build_instance(delivery_deadline_min=tw_complete_min)`` để đặt hạn giao = earliest + 60.

    Returns:
        (pickup_df, delivery_df) — tương thích ``build_instance`` và ``generate_eda_figures``.
    """
    rng = np.random.default_rng(seed)
    pickup_df = _build_df(num_pickup, "pickup", rng, jitter_km, num_couriers)
    delivery_df = _build_df(num_delivery, "delivery", rng, jitter_km, num_couriers)

    # Ghi ĐÈ cửa sổ pickup theo mô hình BATCH bằng rng RIÊNG (không đụng chuỗi rng sinh toạ độ):
    # pickup earliest rải trong [tw_start_min, +tw_batch_span_min] (9h–11h); cửa sổ = tw_complete_min (60p).
    trng = np.random.default_rng(seed + 987_654_321)
    e = trng.integers(tw_start_min, tw_start_min + tw_batch_span_min, size=len(pickup_df))
    to_dt = lambda m: _BASE_DATE + pd.to_timedelta(m, unit="m")
    pickup_df["time_window_start"] = to_dt(e)
    pickup_df["time_window_end"] = to_dt(e + tw_complete_min)
    return pickup_df, delivery_df
