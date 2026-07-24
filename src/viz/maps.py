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
_VEHICLE_COLORS = [
    "red", "blue", "purple", "orange", "darkgreen", "cadetblue",
    "darkred", "darkpurple", "black", "darkblue",
]


def _instance_center(instance):
    c = instance.coords
    return [float(c[:, 1].mean()), float(c[:, 0].mean())]


def _add_requests(m, instance):
    """Vẽ các điểm pickup (xanh lá) / delivery (xanh dương) và nối cặp bằng nét mờ."""
    coords = instance.coords
    for k, (p, d) in enumerate(instance.pairs):
        p_lng, p_lat = coords[p]
        d_lng, d_lat = coords[d]
        folium.CircleMarker(
            [p_lat, p_lng], radius=5, color="green", fill=True, fill_opacity=0.9,
            tooltip=f"pickup #{k}",
        ).add_to(m)
        folium.CircleMarker(
            [d_lat, d_lng], radius=5, color="blue", fill=True, fill_opacity=0.9,
            tooltip=f"delivery #{k}",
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
    m.save(str(path))
    return path
