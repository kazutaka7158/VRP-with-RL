"""Tiện ích gọi OSRM (dịch vụ định tuyến công khai) để lấy hình học đường đi và cự ly
đường bộ. Module trung lập, không phụ thuộc viz/solver. Lỗi mạng/dịch vụ -> trả None.
"""

import json
import urllib.request

import numpy as np

_OSRM = "https://router.project-osrm.org/route/v1/driving/"
_OSRM_TABLE = "https://router.project-osrm.org/table/v1/driving/"


def osrm_route(coords_lnglat, timeout: float = 20.0):
    """Định tuyến đường bộ qua các waypoint theo thứ tự.

    Args:
        coords_lnglat: chuỗi (lng, lat) các điểm cần nối theo đường thật.
    Returns:
        dict {"geometry": [[lat, lng], ...], "distance": mét} nếu thành công, ngược lại None.
    """
    if len(coords_lnglat) < 2:
        return None
    path = ";".join(f"{lng},{lat}" for lng, lat in coords_lnglat)
    url = f"{_OSRM}{path}?overview=full&geometries=geojson"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
        if data.get("code") == "Ok":
            route = data["routes"][0]
            geom = [[lat, lng] for lng, lat in route["geometry"]["coordinates"]]
            return {"geometry": geom, "distance": float(route["distance"])}
    except Exception:
        return None
    return None


def osrm_matrix(coords_lnglat, timeout: float = 30.0):
    """Ma trận cự ly đường bộ (mét) giữa mọi cặp node qua OSRM Table.

    Ma trận có thể BẤT ĐỐI XỨNG (đường một chiều). Trả về np.ndarray (n, n) hoặc None nếu lỗi.
    """
    path = ";".join(f"{lng},{lat}" for lng, lat in coords_lnglat)
    url = f"{_OSRM_TABLE}{path}?annotations=distance"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
        if data.get("code") == "Ok" and "distances" in data:
            return np.asarray(data["distances"], dtype=float)
    except Exception:
        return None
    return None
