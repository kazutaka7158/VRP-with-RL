"""Đường dẫn và tham số cấu hình dùng chung cho toàn dự án."""

from pathlib import Path

# --- Đường dẫn ---
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"
FIG_DIR = OUTPUTS / "figures"
MAP_DIR = OUTPUTS / "maps"
INSTANCE_DIR = OUTPUTS / "instances"

for _d in (DATA_RAW, FIG_DIR, MAP_DIR, INSTANCE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Thành phố ---
# Viết tắt -> tên đầy đủ. Split trên HuggingFace có dạng {pickup,delivery}_{abbr}.
CITIES = {
    "sh": "Shanghai",
    "hz": "Hangzhou",
    "cq": "Chongqing",
    "jl": "Jilin",
    "yt": "Yantai",
}

# --- Dataset trên HuggingFace ---
HF_REPO = {
    "pickup": "Cainiao-AI/LaDe-P",
    "delivery": "Cainiao-AI/LaDe-D",
}

# --- Tham số mặc định khi dựng instance PDPTW ---
DEFAULT_NUM_REQUESTS = 20     # số cặp (pickup, delivery)
DEFAULT_NUM_VEHICLES = 4
DEFAULT_VEHICLE_CAPACITY = 15
DEFAULT_DEMAND = 1            # nhu cầu mỗi request (đơn vị tải)
PAIRING_STRATEGY = "region"  # "region" (random trong cùng region_id) | "nearest"
