"""Bản đồ tương tác (folium) cho dữ liệu LaDe và instance PDPTW, xuất HTML."""

import folium
from folium.plugins import MarkerCluster

from .. import config
from ..data import schema
from ..instance.pdptw import haversine_matrix

_COLOR = {"pickup": "green", "delivery": "blue"}


def _center(df):
    lng, lat = schema.COORD
    return [df[lat].mean(), df[lng].mean()]


def points_map(df, dataset: str, city: str, sample: int = 2000):
    """Bản đồ cụm điểm phục vụ cho một (dataset, city). Trả về đường dẫn HTML."""
    lng, lat = schema.COORD
    if len(df) > sample:
        df = df.sample(sample, random_state=0)

    m = folium.Map(location=_center(df), zoom_start=12, tiles="OpenStreetMap")
    cluster = MarkerCluster(name=f"{dataset} points").add_to(m)
    color = _COLOR.get(dataset, "gray")
    for _, r in df.iterrows():
        folium.CircleMarker(
            [r[lat], r[lng]], radius=3, color=color, fill=True, fill_opacity=0.7,
            popup=f"aoi={r.get(schema.AOI_TYPE)} region={r.get(schema.REGION_ID)}",
        ).add_to(cluster)

    path = config.MAP_DIR / f"{dataset}_{city}_points.html"
    m.save(str(path))
    return path


# Bảng màu cho các tài xế (lặp lại nếu số xe vượt quá).
# Chọn màu HỢP LỆ cho CẢ folium.Icon (AwesomeMarkers) lẫn CSS polyline — tránh "darkpurple"
# (hợp lệ cho Icon nhưng KHÔNG phải màu CSS -> polyline không được vẽ).
_VEHICLE_COLORS = [
    "red", "blue", "green", "purple", "orange",
    "darkred", "darkblue", "darkgreen", "cadetblue", "pink",
]


def _instance_center(instance):
    c = instance.coords
    return [float(c[:, 1].mean()), float(c[:, 0].mean())]


def _fmt_min(x) -> str:
    """Phút kể từ 0h -> 'HH:MM'."""
    x = int(round(float(x)))
    return f"{x // 60:02d}:{x % 60:02d}"


def _tw_str(instance, node) -> str:
    """Chuỗi cửa sổ thời gian của node để hiện khi di chuột (rỗng nếu không có)."""
    tw = getattr(instance, "time_windows", None)
    if tw is None:
        return ""
    a, b = tw[node]
    return f" | TW {_fmt_min(a)}–{_fmt_min(b)}"


def _add_requests(m, instance):
    """Vẽ các điểm pickup (xanh lá) / delivery (xanh dương) và nối cặp bằng nét mờ.

    Di chuột vào điểm sẽ hiện cửa sổ thời gian (TW) của điểm đó.
    """
    coords = instance.coords
    for k, (p, d) in enumerate(instance.pairs):
        p_lng, p_lat = coords[p]
        d_lng, d_lat = coords[d]
        folium.CircleMarker(
            [p_lat, p_lng], radius=5, color="green", fill=True, fill_opacity=0.9,
            tooltip=f"pickup #{k}{_tw_str(instance, p)}",
        ).add_to(m)
        folium.CircleMarker(
            [d_lat, d_lng], radius=5, color="blue", fill=True, fill_opacity=0.9,
            tooltip=f"delivery #{k}{_tw_str(instance, d)}",
        ).add_to(m)
        folium.PolyLine(
            [[p_lat, p_lng], [d_lat, d_lng]], color="gray", weight=1, opacity=0.4, dash_array="4",
        ).add_to(m)


def _add_driver_start(m, instance, k, color):
    s = instance.starts[k]
    lng, lat = instance.coords[s]
    folium.Marker(
        [lat, lng], tooltip=f"tài xế {k}",
        icon=folium.Icon(color=color, icon="user", prefix="fa"),
    ).add_to(m)


def instance_map(instance, name: str = "instance"):
    """Vẽ instance PDPTW: vị trí xuất phát tài xế + các cặp (pickup -> delivery). Trả về HTML."""
    m = folium.Map(location=_instance_center(instance), zoom_start=11, tiles="OpenStreetMap")
    for k in range(instance.num_vehicles):
        _add_driver_start(m, instance, k, _VEHICLE_COLORS[k % len(_VEHICLE_COLORS)])
    _add_requests(m, instance)

    path = config.MAP_DIR / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)  # cho phép name có thư mục con
    m.save(str(path))
    return path


def solution_map(instance, solution, name: str = "solution", road_info=None):
    """Vẽ lời giải: tuyến của từng tài xế theo màu riêng, kèm điểm xuất phát và request.

    ``road_info``: nếu truyền (list theo từng xe, mỗi phần tử là dict
    {"geometry", "distance"} từ OSRM hoặc None), tuyến vẽ bám đường thật và tooltip
    hiển thị CẢ cự ly đường bộ lẫn đường chim bay. Nếu None -> vẽ đường thẳng.
    """
    coords = instance.coords
    crow_mat = haversine_matrix(coords)  # để hiển thị cự ly chim bay đúng cho mọi chế độ
    m = folium.Map(location=_instance_center(instance), zoom_start=11, tiles="OpenStreetMap")
    _add_requests(m, instance)

    for k, route in enumerate(solution.routes):
        if len(route) <= 1:
            continue
        color = _VEHICLE_COLORS[k % len(_VEHICLE_COLORS)]
        _add_driver_start(m, instance, k, color)

        crow_km = sum(crow_mat[route[i]][route[i + 1]] for i in range(len(route) - 1)) / 1000
        info = road_info[k] if road_info else None
        if info is not None:
            latlng = info["geometry"]
            tooltip = (f"tài xế {k} — đường bộ: {info['distance'] / 1000:.1f} km | "
                       f"chim bay: {crow_km:.1f} km")
        else:
            latlng = [[coords[node][1], coords[node][0]] for node in route]  # [lat, lng]
            tooltip = f"tài xế {k} — chim bay: {crow_km:.1f} km"
        folium.PolyLine(latlng, color=color, weight=3, opacity=0.8, tooltip=tooltip).add_to(m)

    path = config.MAP_DIR / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)  # cho phép name có thư mục con
    m.save(str(path))
    return path


def dynamic_solution_map(instance, solution, profit_rate: float = 5000.0,
                         name: str = "dynamic", road_info=None):
    """Bản đồ chế độ tài xế ĐỘNG: tài xế xuất hiện tại ``solution.driver_starts[k]`` (gần pickup đầu),
    nối start → các điểm của tuyến. Tooltip hiện số đơn, km, **thu nhập = profit_rate × km**.
    """
    coords = instance.coords
    crow = haversine_matrix(coords)
    starts = getattr(solution, "driver_starts", [None] * len(solution.routes))
    pickset = {p for p, _ in instance.pairs}
    m = folium.Map(location=_instance_center(instance), zoom_start=11, tiles="OpenStreetMap")
    _add_requests(m, instance)

    total_km, total_profit = 0.0, 0.0
    for k, route in enumerate(solution.routes):
        if not route:
            continue
        color = _VEHICLE_COLORS[k % len(_VEHICLE_COLORS)]
        s = starts[k] if k < len(starts) else None
        pts = []
        if s is not None:
            pts.append([float(s[1]), float(s[0])])
            folium.Marker([float(s[1]), float(s[0])],
                          icon=folium.Icon(color=color, icon="user", prefix="fa"),
                          tooltip=f"tài xế {k}").add_to(m)
        pts += [[coords[nd][1], coords[nd][0]] for nd in route]

        km = solution.route_distances[k] / 1000 if k < len(solution.route_distances) else 0.0
        profit = profit_rate * km
        total_km += km
        total_profit += profit
        n_orders = sum(1 for nd in route if nd in pickset)
        info = road_info[k] if road_info else None
        latlng = info["geometry"] if info is not None else pts
        tooltip = f"tài xế {k}: {n_orders} đơn | {km:.1f} km | thu nhập {profit:,.0f}đ"
        folium.PolyLine(latlng, color=color, weight=3, opacity=0.8, tooltip=tooltip).add_to(m)

    path = config.MAP_DIR / f"{name}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(path))
    return path
