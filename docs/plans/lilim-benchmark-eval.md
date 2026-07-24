# Kế hoạch: Benchmark Li & Lim + harness đánh giá (OR-Tools baseline)

## Context
Cần một khung **đánh giá định lượng** mức độ hiệu quả của các phương pháp giải PDPTW,
với **OR-Tools làm baseline ban đầu**. Dùng ba nguồn instance làm benchmark:
1. **Li & Lim** — bộ chuẩn học thuật, CÓ lời giải best-known → đo **gap%** (thước đo tuyệt đối).
2. **Synthetic Hà Nội** (`generate_hanoi_data`) — kiểm soát được, so sánh tương đối giữa các phương pháp.
3. **LaDe** (`load_lade`) — dữ liệu thật, so sánh tương đối.

### Điểm mấu chốt: Li & Lim là biến thể KHÁC với default hiện tại
| Khía cạnh | Li & Lim | Synthetic/LaDe (hiện tại) |
|---|---|---|
| Depot | 1 depot chung (node 0) | nhiều điểm xuất phát ngẫu nhiên |
| Tuyến | đóng (về depot) | mở |
| Khoảng cách | Euclid (x,y phẳng) | haversine / OSRM (lat,lng) |
| Cửa sổ thời gian | **cứng, bắt buộc** | tuỳ chọn |
| Mục tiêu | min #xe → rồi min quãng đường | min quãng đường + cân bằng |
| Best-known | có (.sol) → đo gap | không có → so tương đối |

→ Harness phải hỗ trợ **hai "profile" bài toán**, và metric khác nhau (gap chỉ có nghĩa cho Li & Lim).
Thuận lợi: cả ba đều quy về cùng kiểu `Instance` (`src/instance/pdptw.py`) nên runner dùng chung.

## Nguồn dữ liệu (đã xác nhận)
- Repo `zhu-he/pdptw-data` (mirror SINTEF): thư mục `100/,200/,…,1000/`, mỗi instance có
  `lcXXX.txt` + `lcXXX.sol` (best-known: các dòng `Route k : ...`).
- Định dạng txt: dòng đầu `<num_vehicles> <capacity> <speed>`; mỗi dòng node:
  `id x y demand earliest latest service_time pickup_idx delivery_idx`.
  Node 0 = depot. Pickup: demand>0, delivery_idx trỏ node giao. Delivery: demand<0, pickup_idx trỏ node lấy.

## Các thành phần cần xây

### 1. Mở rộng `Instance` — `src/instance/pdptw.py`
- Thêm field `service_times: np.ndarray` (mặc định 0) — cần cho ràng buộc TW đúng.
- (Đã hỗ trợ) truyền `distance_matrix` tường minh → dùng cho ma trận Euclid.
- Thêm field tuỳ chọn `best_known: float | None` để runner tính gap.
- Cập nhật `to_json/from_json` cho các field mới.

### 2. Loader Li & Lim — `src/benchmark/lilim.py`
- `download_lilim(size=100, cache=data/benchmark/lilim/)`: tải txt+sol từ GitHub (raw url / gh api).
- `parse_instance(path) -> Instance`: map sang `Instance` với `starts=[0]*K`, `open_route=False`,
  `distance_matrix=` ma trận Euclid (`scipy`/numpy cdist), `service_times`, `pairs` từ cột pickup/delivery.
- `parse_best_known(sol_path, instance) -> (num_vehicles, total_distance)`: đọc route trong `.sol`,
  tính tổng khoảng cách Euclid (depot→…→depot). Gán `best_known`.

### 3. Profile solver cho Li & Lim — `src/solver/ortools_pdptw.py`
Bổ sung để chấm điểm Li & Lim trung thực (bật qua tham số, không phá hành vi mặc định):
- **Cửa sổ thời gian cứng**: dùng nhánh `use_time_windows=True` sẵn có, sửa `time_cb` để
  travel_time = khoảng cách + `service_times[from]` (speed=1), thay cho `distance/speed`.
- **Tối thiểu số xe**: `routing.SetFixedCostOfAllVehicles(C)` với C lớn → ưu tiên ít xe rồi tới quãng đường.
- Tuyến đóng đã có sẵn (`open_route=False` → không zero cạnh về depot).

### 4. Metrics — `src/benchmark/metrics.py`
- `check_feasible(instance, solution)`: tải trọng, precedence (lấy trước giao, cùng xe), TW (nếu có).
- `evaluate(instance, solution)`: `{num_vehicles, total_distance, feasible, runtime}`
  + `gap_distance%`, `gap_vehicles` nếu `instance.best_known` có.

### 5. Runner + CLI — `src/benchmark/runner.py`, `scripts/run_benchmark.py`
- Interface phương pháp thống nhất: `solver_fn(instance) -> Solution` (hiện: OR-Tools; sau: RL cắm vào).
- `run_suite(instances, solver_fn) -> DataFrame` gộp metric; xuất `outputs/benchmark/*.csv` + bảng markdown.
- CLI: `--suite {lilim,hanoi,lade}`, `--size`, `--n`, `--time-limit`; in bảng tổng hợp (gap trung bình…).

## Phạm vi khởi đầu (mặc định, chỉnh được)
- Li & Lim: bắt đầu **bộ 100-task** (LC1/LC2/LR1/LR2/LRC1/LRC2 ~56 instance) cho lặp nhanh; mở rộng size sau.
- Phương pháp: chỉ **OR-Tools baseline** giờ; harness thiết kế để cắm RL về sau.

## Verification
1. Parse: `parse_instance(lc101.txt)` → 101 node, 50 request, depot 0, TW cứng; `best_known(lc101)` ≈ 10 xe / 828.94.
2. Solver Li & Lim profile giải lc101 (time-limit ~30s) → lời giải **khả thi** (feasible=True),
   gap quãng đường in ra hợp lý (baseline OR-Tools thường vài %–20%).
3. `scripts/run_benchmark.py --suite lilim --size 100 --time-limit 20` → bảng CSV có cột
   instance, #xe, distance, best-known, gap%, feasible, runtime.
4. `--suite hanoi` và `--suite lade` chạy cùng runner, in metric (không có gap), đối chiếu được.
