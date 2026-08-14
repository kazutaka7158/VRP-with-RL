# Self-host OSRM (Docker) cho khoảng cách đường bộ không giới hạn

Chạy server OSRM cục bộ để tránh **giới hạn tần suất** và **giới hạn kích thước Table (~100 điểm)**
của server công khai — nhờ đó dựng pool road lớn và instance nhiều node (n=50 = 108 node) chạy được.

## Yêu cầu
- **Docker**.
- RAM: Việt Nam cần ~4–8 GB khi tiền xử lý (`osrm-extract`/`osrm-customize`).
- Đĩa: file `.osm.pbf` ~300–400 MB + dữ liệu xử lý vài GB.
- Thời gian tiền xử lý: vài phút tới ~15 phút (một lần duy nhất).

## Các bước

### 1. Tải bản đồ Việt Nam (Geofabrik)
```bash
mkdir osrm && cd osrm
wget https://download.geofabrik.de/asia/vietnam-latest.osm.pbf
```

### 2. Tiền xử lý (thuật toán MLD — khuyến nghị)
```bash
docker run -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend \
  osrm-extract -p /opt/car.lua /data/vietnam-latest.osm.pbf
docker run -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend \
  osrm-partition /data/vietnam-latest.osrm
docker run -t -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend \
  osrm-customize /data/vietnam-latest.osrm
```
(`-p /opt/car.lua` = hồ sơ xe hơi. Nếu ảnh `ghcr.io/...` lỗi, thử `osrm/osrm-backend`.)

### 3. Chạy server — NÂNG max-table-size để bỏ giới hạn 100 điểm
```bash
docker run -t -i -p 5000:5000 -v "${PWD}:/data" ghcr.io/project-osrm/osrm-backend \
  osrm-routed --algorithm mld --max-table-size 10000 /data/vietnam-latest.osrm
```
Server lắng nghe ở `http://localhost:5000`.

### 4. Kiểm tra
```bash
curl "http://localhost:5000/table/v1/driving/105.85,21.02;105.84,21.03?annotations=distance"
# -> {"code":"Ok","distances":[[0,...],[...]]}
```

## Trỏ dự án sang server local
Code đọc host từ biến môi trường `OSRM_HOST` (mặc định server công khai) — xem [src/osrm.py](../src/osrm.py):
```bash
export OSRM_HOST=http://localhost:5000

# Dựng pool road n=50/v=8 (108 node) — giờ chạy được vì đã nâng max-table-size
uv run python scripts/build_rl_pool.py --n 50 --vehicles 8 --count 128 --distance road

# Giải + vẽ bản đồ với đường bộ thật
uv run python scripts/solve_instance.py --source hanoi --n 50 --vehicles 8 --distance road --roads
```

## Ghi chú
- `--max-table-size 10000`: cho phép ma trận Table tới 10000 điểm → hết lỗi "108 > 100".
- Không còn rate-limit → dựng pool `--count` lớn thoải mái, nhanh (local, ~ms/truy vấn).
- **Colab không hỗ trợ Docker** → self-host hợp cho **máy local / VPS**. Trên Colab nên dùng
  `--distance haversine` để dựng pool (policy vốn distance-agnostic), hoặc trỏ `OSRM_HOST` tới
  một server OSRM bạn tự dựng trên VPS.
- Cập nhật bản đồ: tải lại `.osm.pbf` mới rồi chạy lại bước 2.
