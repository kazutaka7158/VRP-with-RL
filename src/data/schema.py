"""Hằng số về cấu trúc cột của LaDe-P (pickup) và LaDe-D (delivery).

Cả LaDe-P và LaDe-D (bản phát hành thực tế) đều dùng cột `order_id` cho mã kiện —
loader chuẩn hoá về cột `id`.
"""

# Cột định danh gốc; chuẩn hoá về "id".
ID_COL = {"pickup": "order_id", "delivery": "order_id"}

# Toạ độ điểm phục vụ (điểm lấy với pickup, điểm giao với delivery).
COORD = ["lng", "lat"]

# Các cột thời gian dạng chuỗi cần parse sang datetime, theo từng bộ.
TIME_COLS = {
    "pickup": [
        "accept_time",
        "accept_gps_time",
        "time_window_start",
        "time_window_end",
        "pickup_time",
        "pickup_gps_time",
    ],
    "delivery": [
        "accept_time",
        "accept_gps_time",
        "delivery_time",
        "delivery_gps_time",
    ],
}

# Cột cửa sổ thời gian (chỉ có ở pickup).
TIME_WINDOW = ("time_window_start", "time_window_end")

# Mốc thời gian courier hoàn thành tác vụ — dùng để dựng route ground-truth.
EVENT_TIME = {"pickup": "pickup_time", "delivery": "delivery_time"}

# Cột phân loại / gom nhóm dùng chung.
AOI_TYPE = "aoi_type"
REGION_ID = "region_id"
COURIER_ID = "courier_id"
DS = "ds"
