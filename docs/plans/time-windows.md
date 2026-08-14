# Kế hoạch: Ràng buộc cửa sổ thời gian (Time Windows) cho OR-Tools và RL (MS-OPDP)

## Context
Hiện tại bài MS-OPDP (synthetic Hà Nội / LaDe) **bỏ qua cửa sổ thời gian**:
- **OR-Tools**: ĐÃ có sẵn máy TW (`use_time_windows` + chiều Time, dùng cho Li & Lim single-depot),
  nhưng **chưa bật/chưa nối** vào luồng MS-OPDP (multi-start, tuyến mở).
- **RL**: **hoàn toàn chưa có** — env không có trục thời gian; reward/mask bỏ qua TW.

Mục tiêu: cho **cả hai** tôn trọng TW để bài toán sát thực tế (LaDe có `time_window_start/end` thật).

## 1. Định nghĩa TW (thống nhất cho cả hai)
- Mỗi node `i`: cửa sổ `[a_i, b_i]` + thời gian phục vụ `t_i`.
- Xe đến node `i` lúc `τ_i`; nếu `τ_i < a_i` thì **chờ** tới `a_i`; yêu cầu **`τ_i ≤ b_i`** (đến trễ = vi phạm).
- Thời gian đi `i→j` = `c_{ij} / speed` (+ `t_i` phục vụ tại `i`). `speed` là tham số (km/h).
- Xe `k` bắt đầu tại `o_k` lúc `τ_{o_k} ∈ [a_{o_k}, b_{o_k}]` (mặc định `[0, horizon]`).
- **Precedence thời gian**: `τ_{p_r} ≤ τ_{d_r}` (lấy trước giao) — tự nhiên từ thứ tự + travel.

## 2. Dữ liệu TW
- **LaDe**: `time_window_start/end` thật cho điểm LẤY. Điểm GIAO không có TW → **suy diễn**:
  `[a_{p_r}, a_{p_r} + Δ_giao]` (Δ_giao cấu hình, vd 240 phút) hoặc mở `[a_{p_r}, horizon]`.
- **Synthetic** (`generate_hanoi_data`): đã sinh `time_window_*` cho pickup; delivery suy diễn tương tự
  (đã có tham số `delivery_deadline_min` trong builder — tái dùng).
- Đơn vị thời gian: **phút trong ngày**; `speed` quy đổi mét→phút.

## 3. OR-Tools — nối máy TW sẵn có vào MS-OPDP
Máy đã có trong [src/solver/ortools_pdptw.py](../../src/solver/ortools_pdptw.py) (`use_time_windows`,
chiều "Time", `time_dim.CumulVar.SetRange`, precedence thời gian). Việc cần làm:
1. **Bật cho luồng MS-OPDP**: truyền `use_time_windows=True` + `speed_kmh` từ `solve_instance.py`
   và `run_benchmark.py` (thêm cờ `--tw`, `--speed`).
2. **Thích ứng multi-start mở**: đặt `time_dim.CumulVar(routing.Start(k))` theo TW của `o_k`;
   tuyến mở → không ràng buộc thời gian điểm kết thúc (chỉ ràng buộc các node khách).
3. **Xử lý bất khả thi**: nếu TW quá chặt với số xe hiện có → solver vô nghiệm. Thêm
   `AddDisjunction([node], penalty)` để **cho phép BỎ đơn** kèm phạt (phục vụ một phần) — hoặc
   yêu cầu đủ xe. Cấu hình qua `--allow-drop`.
4. Builder: đặt TW điểm giao (dùng `delivery_deadline_min`).

## 4. RL — xây TW từ đầu
### 4a. Env ([src/rl/env_static.py](../../src/rl/env_static.py))
- Thêm **đồng hồ mỗi xe** `time_k`; khi xe `k` đi `cur→j`:
  `arrival = time_k + t_cur + c_{cur,j}/speed`; `time_k = max(arrival, a_j)` (chờ nếu sớm).
- **Trễ hạn** `late_j = max(0, arrival − b_j)`.
- Reset đồng hồ khi CLOSE (xe mới bắt đầu tại `a_{o_{k+1}}`).
### 4b. Cách áp ràng buộc — 2 lựa chọn
- **(khuyến nghị) Mềm**: cho phép đến trễ nhưng **phạt** `w_late · Σ late_j` ở reward. MƯỢT, không
  deadlock, policy học tôn trọng TW dần (giống cách std cân bằng đã hiệu quả).
- **Cứng**: mask node `j` nếu `arrival > b_j`. Feasible-by-construction nhưng **dễ deadlock**
  (đơn có cửa sổ giao không kịp → kẹt) → cần fallback bỏ đơn. Làm SAU nếu cần chặt.
### 4c. Đặc trưng cho policy (quan trọng — như edge-feature khoảng cách)
- Node features: thêm `[a_i, b_i]` chuẩn hoá.
- **Time edge-feature**: với mỗi ứng viên `j`, đưa **độ khẩn/slack** `(b_j − arrival_dự_kiến)` vào
  decoder (giống `dist_row`) → policy "nhìn" được tính cấp thiết thời gian. Kỳ vọng là đòn bẩy lớn
  (tương tự edge-feature khoảng cách đã giảm gap 12%→4.5%).
### 4d. Reward
`r_t = −Δquãng đường/scale`; terminal `− (penalty cân bằng + w_late·Σ late)/scale`.
### 4e. CLI: `--use-tw`, `--speed`, `--w-late`.

## 5. Đánh giá
- Chỉ số mới: **tỉ lệ đúng hạn (%)**, số đơn trễ, độ trễ trung bình, cạnh tổng km/gap.
- So **RL(mềm) vs OR-Tools(cứng)** trên cùng instance có TW (synthetic + LaDe replay TW thật).
- Lưu CSV `outputs/benchmark/`.

## 6. Lộ trình
1. Data: builder đặt TW điểm giao (Δ_giao). Verify TW hợp lý.
2. OR-Tools: bật TW cho MS-OPDP + `--tw/--speed/--allow-drop`; verify feasible + on-time 100%.
3. RL env: đồng hồ + travel-time + late; reward mềm `w_late`. Verify không deadlock.
4. RL policy: thêm TW node-feature + time edge-feature. Train + đo on-time%.
5. Benchmark RL vs OR-Tools có TW; báo cáo.

## 7. Caveat
- TW + ít xe → dễ **bất khả thi**: OR-Tools cần `AddDisjunction` (bỏ đơn + phạt); RL dùng phạt mềm
  (không cứng) để luôn ra lời giải. Cần đối chiếu định nghĩa "đúng hạn" giữa hai bên khi so sánh.
- Bật TW **cùng** ràng buộc cân bằng/cap đơn có thể xung đột → tinh chỉnh trọng số.
