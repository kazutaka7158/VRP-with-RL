# Kế hoạch: Nền tảng thử nghiệm thuật toán Pickup-and-Delivery (PDPTW) trên dữ liệu LaDe

## Context (Bối cảnh)

Repo `VRP-with-RL` hiện gần như trống: chỉ có `main.py` (ví dụ VRP dùng OR-Tools);
`README.md`, `maps.py`, `src/__init__.py` đều rỗng, chưa có commit nào.

Mục tiêu: xây một **nền tảng thử nghiệm thuật toán giải bài toán Pickup-and-Delivery có
cửa sổ thời gian (PDPTW)**, lấy dữ liệu last-mile thật của Cainiao (LaDe) làm nền. Kế hoạch
này tập trung **Giai đoạn 1: scaffold + nạp dữ liệu + trực quan hóa**, và định nghĩa module
**dựng instance PDPTW** (đặc thù của framing đã chọn), rồi phác thảo phần solver về sau.

### Ba bộ dữ liệu
- **LaDe** = bộ tổng gồm **LaDe-P** (pickup) + **LaDe-D** (delivery). 5 thành phố:
  Shanghai, Hangzhou, Chongqing, Jilin, Yantai. ~10.68M gói / 21k courier, 5–10/2022, ~2.88GB.
  Kèm `roads.csv` (mạng đường) + file quỹ đạo courier (`.pkl.xz`).
- **LaDe-P** (~6.14M): có `time_window_start`/`time_window_end`, `pickup_time`, `pickup_gps_*`.
- **LaDe-D** (~4.51M): KHÔNG có time window; có `delivery_time`, `delivery_gps_*`.
- Cột chung: `order_id`/`package_id`, `lng`/`lat`, `city`, `region_id`, `aoi_id`, `aoi_type`,
  `courier_id`, `accept_time`, `accept_gps_*`, `ds`.

### Framing đã chốt: PDPTW cổ điển (ghép cặp nhân tạo)
LaDe-P và LaDe-D là **hai kịch bản tác nghiệp tách rời** (pickup = gom hàng many-to-one;
delivery = phát hàng one-to-many). Dữ liệu **không có sẵn cặp origin→destination của cùng
một kiện**, nên ta **tổng hợp** các cặp để tạo instance PDPTW chuẩn:
- Mỗi **request** = (điểm lấy `p`, điểm giao `d`, nhu cầu `q`), ràng buộc: cùng một xe,
  lấy trước giao sau (precedence), tôn trọng tải trọng.
- **Toạ độ & cửa sổ thời gian lấy hàng lấy từ dữ liệu thật** (điểm lấy dùng pool LaDe-P kèm
  `time_window_*`; điểm giao dùng pool LaDe-D). → instance trung thực về mặt địa lý/thời gian,
  chỉ có *quan hệ ghép cặp* là tổng hợp.
- Đây là cách chuẩn để sinh benchmark PDPTW (kiểu Li & Lim) nhưng đặt trên bản đồ thật.

## Cập nhật hướng (đang triển khai): PDPTW nhiều điểm xuất phát, tuyến mở

Sau khi làm rõ với dữ liệu: **LaDe không có depot** (không trường nào cho vị trí trạm/xuất phát;
chỉ có toạ độ điểm pickup/delivery + GPS courier khi làm việc). Vì vậy mô hình vận hành đã chốt:

- **Mỗi tài xế xuất phát tại một vị trí NGẪU NHIÊN trong vùng dữ liệu** (multi-start), **tuyến mở**
  (không quay về). "1 depot" chỉ là một chế độ phụ (`mode=centroid`).
- **Solver OR-Tools multi-start** (`src/solver/`) tìm tuyến cho từng tài xế: precedence lấy→giao,
  cùng xe, tải trọng, và **cân bằng tải** qua `SetGlobalSpanCostCoefficient` (tham số `--span-coeff`;
  0 = chỉ tối thiểu tổng quãng đường → dồn vào ít xe).
- Cửa sổ thời gian để tuỳ chọn (`use_time_windows`, mặc định tắt để đảm bảo khả thi).

## Mặc định đã chọn (có thể chỉnh khi duyệt)
- **Phạm vi khởi đầu:** 1 thành phố nhỏ (**Yantai**) để lặp nhanh; code generic cho mọi thành phố.
- **Trực quan hóa:** CẢ HAI — bản đồ tương tác (folium/HTML) + biểu đồ tĩnh (matplotlib/PNG).
- **Chiến lược ghép cặp mặc định:** random trong cùng `region_id` (giữ mạch địa lý); có thể
  cấu hình sang nearest-neighbor. Depot = tâm cụm của region; tải trọng/nhu cầu/số xe cấu hình được.
- **Hướng solver về sau:** OR-Tools PDP làm baseline (mở rộng `main.py`) + agent RL (khớp tên repo).

## Cấu trúc dự án đề xuất

```
VRP-with-RL/
├── requirements.txt          # datasets, huggingface_hub, pandas, pyarrow, matplotlib, folium
├── src/
│   ├── __init__.py
│   ├── config.py             # đường dẫn, viết tắt thành phố (sh,hz,cq,jl,yt), tham số instance
│   ├── data/
│   │   ├── schema.py         # hằng số cột cho LaDe-P / LaDe-D, nhóm trường
│   │   ├── download.py       # tải/cache từ HuggingFace về data/raw/
│   │   └── loader.py         # load 1 split -> DataFrame, parse thời gian, làm sạch
│   ├── instance/
│   │   ├── pdptw.py          # dataclass Instance (nodes, demands, TW, pairs, depot, capacity)
│   │   └── builder.py        # ghép cặp pickup↔delivery -> Instance PDPTW; distance haversine
│   └── viz/
│       ├── maps.py           # folium: điểm pickup/delivery, cặp request, depot, route
│       └── plots.py          # matplotlib: phân phối không gian/thời gian, thống kê
├── scripts/
│   ├── run_eda.py            # CLI EDA dữ liệu thô
│   └── build_instance.py     # CLI sinh + visualize 1 instance PDPTW mẫu
├── outputs/{figures,maps,instances}/
├── main.py                   # GIỮ NGUYÊN ví dụ OR-Tools (mầm cho baseline PDP)
└── README.md
```

Tái sử dụng: `main.py` là mẫu OR-Tools VRP → nền cho baseline solver (OR-Tools có
`AddPickupAndDelivery` khớp PDPTW). `maps.py` rỗng ở gốc → chuyển nội dung vào `src/viz/maps.py`.

## Giai đoạn A — Setup & scaffold
1. `requirements.txt`: `datasets`, `huggingface_hub`, `pandas`, `pyarrow`, `matplotlib`,
   `folium` (numpy đã có). → verify: `pip install -r requirements.txt` chạy sạch.
2. Tạo thư mục/`__init__.py`, `src/config.py` (đường dẫn + tham số instance mặc định).

## Giai đoạn B — Nạp dữ liệu
1. `src/data/schema.py`: hằng số cột pickup vs delivery, nhóm (id, toạ độ, thời gian, gps, aoi).
2. `src/data/download.py`: `datasets.load_dataset("Cainiao-AI/LaDe-P", split="pickup_yt")` và
   `LaDe-D` split `delivery_yt`. Nạp trực tiếp LaDe-P/LaDe-D thay vì bộ `LaDe` tổng (viewer bộ
   tổng lỗi đặt tên cột không nhất quán). Cache về `data/raw/`.
3. `src/data/loader.py`: `load_lade(dataset, city) -> DataFrame`; parse cột thời gian
   (**verify định dạng thực tế sau khi tải**, LaDe thường là `MM-DD HH:MM:SS` không có năm);
   làm sạch (bỏ thiếu `lng`/`lat`, kiểm khoảng toạ độ, khử trùng lặp).

## Giai đoạn C — EDA + Trực quan hóa (deliverable chính giai đoạn này)
`src/viz/plots.py` (matplotlib → `outputs/figures/`):
- Scatter không gian điểm pickup vs delivery (2 màu), tô theo `aoi_type`/`region_id`.
- Histogram: độ rộng cửa sổ thời gian (pickup); order/courier/ngày; phân bố theo giờ.
- Bar: số lượng theo `aoi_type`, `region_id`; bảng tóm tắt chất lượng dữ liệu.

`src/viz/maps.py` (folium → `outputs/maps/*.html`):
- Bản đồ điểm với `MarkerCluster` cho một (city, ngày), phân biệt pickup/delivery.
- (Xem trước framing PDP) overlay depot + vài **cặp request** tổng hợp bằng mũi tên p→d.

`scripts/run_eda.py`: CLI ráp: tải → load → sinh figure + map cho
`--dataset {pickup,delivery} --city {yt,...}`, in đường dẫn output.

## Giai đoạn D — Dựng instance PDPTW (đặc thù framing đã chọn)
`src/instance/pdptw.py`: `dataclass Instance` gồm toạ độ nodes, depot, demand, cửa sổ thời gian,
ma trận khoảng cách (haversine trước; đường thật qua `roads.csv` sau), danh sách cặp (p,d),
số xe, tải trọng.
`src/instance/builder.py`: từ DataFrame LaDe → chọn N điểm lấy (pool pickup, kèm TW thật) và
N điểm giao (pool delivery) → **ghép cặp** theo chiến lược cấu hình (mặc định random trong cùng
`region_id`) → gán depot (tâm region), demand, capacity → xuất `Instance` (JSON/npz vào
`outputs/instances/`). `scripts/build_instance.py` sinh + visualize một instance mẫu.

## Giai đoạn E — Solver
- [x] Baseline OR-Tools multi-start (`src/solver/ortools_pdptw.py`): `AddPickupAndDelivery`,
  tải trọng, tuyến mở, cân bằng tải; CLI `scripts/solve_instance.py`, vẽ tuyến `solution_map`.
- [ ] Bật cửa sổ thời gian mặc định + metric so với route ground-truth.
- [ ] Môi trường RL + agent giải PDPTW; so sánh với baseline OR-Tools.

## Verification (kiểm thử end-to-end)
1. `pip install -r requirements.txt` → không lỗi.
2. `python scripts/run_eda.py --dataset pickup --city yt`: load được split Yantai (in `shape`,
   `dtypes`, `head`); sinh ≥3 PNG + ≥1 HTML; mở HTML thấy điểm pickup/delivery trên OpenStreetMap.
3. Chạy lại `--dataset delivery --city yt` → nhánh delivery (không TW) hoạt động.
4. `python scripts/build_instance.py --city yt --n 20`: sinh một `Instance` PDPTW hợp lệ (mỗi
   request có đúng 1 pickup + 1 delivery, precedence rõ, TW pickup lấy từ dữ liệu thật) và một
   HTML bản đồ hiển thị depot + các cặp p→d.
5. Kiểm thủ công: toạ độ trong phạm vi thành phố; cột thời gian đã là `datetime`; mỗi cặp request
   đúng một điểm lấy một điểm giao.
