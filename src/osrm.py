"""Tiện ích gọi OSRM (dịch vụ định tuyến công khai) để lấy hình học đường đi và cự ly
đường bộ. Module trung lập, không phụ thuộc viz/solver. Lỗi mạng/dịch vụ -> trả None.
"""

import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

# Host OSRM: mặc định server công khai; đặt OSRM_HOST để trỏ sang server self-host
# (ví dụ: OSRM_HOST=http://localhost:5000) -> bỏ giới hạn tần suất & max-table-size.
_HOST = os.environ.get("OSRM_HOST", "https://router.project-osrm.org").rstrip("/")
_OSRM = f"{_HOST}/route/v1/driving/"
_OSRM_TABLE = f"{_HOST}/table/v1/driving/"
_OSRM_NEAREST = f"{_HOST}/nearest/v1/driving/"

# Cache hình học tuyến trên đĩa: gọi OSRM một lần cho một chuỗi waypoint rồi tái dùng.
_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "osrm_cache"


def _cache_file(coords_lnglat) -> Path:
    key = ";".join(f"{lng:.6f},{lat:.6f}" for lng, lat in coords_lnglat)
    digest = hashlib.md5(f"{_HOST}|{key}".encode()).hexdigest()
    return _CACHE_DIR / f"route_{digest}.json"


def osrm_route(coords_lnglat, timeout: float = 20.0, use_cache: bool = True):
    """Định tuyến đường bộ qua các waypoint theo thứ tự (có cache hình học trên đĩa).

    Args:
        coords_lnglat: chuỗi (lng, lat) các điểm cần nối theo đường thật.
        use_cache: đọc/ghi cache đĩa (key = hash chuỗi toạ độ + host) để tránh gọi lại OSRM.
    Returns:
        dict {"geometry": [[lat, lng], ...], "distance": mét} nếu thành công, ngược lại None.
    """
    if len(coords_lnglat) < 2:
        return None

    cache = _cache_file(coords_lnglat) if use_cache else None
    if cache is not None and cache.exists():
        try:
            return json.loads(cache.read_text())
        except Exception:
            pass  # cache hỏng -> gọi lại

    path = ";".join(f"{lng},{lat}" for lng, lat in coords_lnglat)
    url = f"{_OSRM}{path}?overview=full&geometries=geojson"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.load(resp)
        if data.get("code") == "Ok":
            route = data["routes"][0]
            geom = [[lat, lng] for lng, lat in route["geometry"]["coordinates"]]
            result = {"geometry": geom, "distance": float(route["distance"])}
            if cache is not None:
                _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(result))
            return result
    except Exception:
        return None
    return None


def osrm_nearest(coords_lnglat, timeout: float = 20.0, use_cache: bool = True):
    """Snap từng điểm (lng, lat) về vị trí ĐƯỜNG BỘ gần nhất (luôn trên cạn — tránh rơi sông/hồ).

    Trả list (lng, lat) đã snap; điểm nào gọi lỗi thì GIỮ NGUYÊN. Cache mỗi điểm trên đĩa.
    """
    out = []
    for lng, lat in coords_lnglat:
        cache = None
        if use_cache:
            digest = hashlib.md5(f"{_HOST}|near|{lng:.6f},{lat:.6f}".encode()).hexdigest()
            cache = _CACHE_DIR / f"near_{digest}.json"
            if cache.exists():
                try:
                    loc = json.loads(cache.read_text())
                    out.append((loc[0], loc[1])); continue
                except Exception:
                    pass
        try:
            with urllib.request.urlopen(f"{_OSRM_NEAREST}{lng},{lat}?number=1", timeout=timeout) as resp:
                data = json.load(resp)
            if data.get("code") == "Ok" and data.get("waypoints"):
                loc = data["waypoints"][0]["location"]        # [lng, lat] đã snap
                out.append((loc[0], loc[1]))
                if cache is not None:
                    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    cache.write_text(json.dumps(loc))
                continue
        except Exception:
            pass
        out.append((lng, lat))                                # lỗi -> giữ nguyên
    return out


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
