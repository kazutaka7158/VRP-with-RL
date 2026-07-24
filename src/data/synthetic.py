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


def _scatter(region_ids, rng, jitter_km):
    """Sinh toạ độ (lng, lat) quanh tâm quận tương ứng với mỗi region_id."""
    std_lat = jitter_km / _KM_PER_DEG_LAT
    std_lng = jitter_km / _KM_PER_DEG_LNG
    lat0 = np.array([_HANOI_DISTRICTS[r][1] for r in region_ids])
    lng0 = np.array([_HANOI_DISTRICTS[r][2] for r in region_ids])
    lat = lat0 + rng.normal(0, std_lat, size=len(region_ids))
    lng = lng0 + rng.normal(0, std_lng, size=len(region_ids))
    return lng, lat


def _times(n, rng, with_window):
    """Sinh các cột thời gian. Cửa sổ trong giờ làm việc (8h–17h), rộng 60–180 phút."""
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
):
    """Sinh dữ liệu synthetic ở Hà Nội.

    Returns:
        (pickup_df, delivery_df) — tương thích ``build_instance`` và ``generate_eda_figures``.
    """
    rng = np.random.default_rng(seed)
    pickup_df = _build_df(num_pickup, "pickup", rng, jitter_km, num_couriers)
    delivery_df = _build_df(num_delivery, "delivery", rng, jitter_km, num_couriers)
    return pickup_df, delivery_df
