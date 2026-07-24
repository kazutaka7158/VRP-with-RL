# Kế hoạch: Mục tiêu tối thiểu số tài xế (fleet minimization) + hạn giao

## Context
Ngoài tối thiểu quãng đường, cần thêm mục tiêu **tối thiểu số tài xế huy động**. Bối cảnh:
tại một thời điểm có `n` request, `m` tài xế online → chọn **ít tài xế nhất** để hoàn thành
đơn **đúng hạn giao**, với quãng đường phù hợp. Đây là bài **đa mục tiêu theo thứ tự ưu tiên
(lexicographic)**: (1) tối thiểu số tài xế → (2) tối thiểu quãng đường; ràng buộc cứng: hạn giao.

Phần này đã được implement thử rồi **tháo ra** (theo yêu cầu giữ code gọn), backup ở
`backups/min-drivers-feature/` (`builder.py`, `solve_instance.py`). Tài liệu này để tái tích hợp khi cần.

## Cơ chế (đã kiểm chứng chạy được)
Cơ chế lõi **đã có sẵn trong solver** [src/solver/ortools_pdptw.py](../../src/solver/ortools_pdptw.py)
(dùng cho profile Li & Lim): tham số `vehicle_fixed_cost` và `use_time_windows`.
- **Tối thiểu số tài xế**: `SetFixedCostOfAllVehicles(C)` với `C` lớn → mục tiêu
  `C·(số xe dùng) + quãng đường`; `C ≫ mọi quãng đường` ⇒ ưu tiên ít xe trước (lexicographic).
  Giảm `C` ⇒ thành đánh đổi có trọng số ("thêm 1 xe nếu tiết kiệm > C quãng đường").
- **Hạn giao cứng**: bật `use_time_windows` + đặt cửa sổ thời gian điểm giao có **hạn trên**.
  Nếu `m` tài xế không đủ kịp hạn ⇒ solver vô nghiệm ⇒ cần thêm tài xế.
- Khi bật min-drivers phải **tắt cân bằng tải** (`span_coefficient=0`) vì span cost *trải* việc
  ra nhiều xe — ngược mục tiêu.

## Việc cần làm khi tái tích hợp
1. **Builder** [src/instance/builder.py](../../src/instance/builder.py): thêm tham số
   `delivery_deadline_min` — đặt cửa sổ điểm giao `= [p_start, min(p_start + deadline, HORIZON)]`
   thay cho `[p_start, HORIZON]` (hạn giao tương đối, X phút sau khi mở cửa sổ lấy).
2. **CLI** [scripts/solve_instance.py](../../scripts/solve_instance.py): thêm cờ
   - `--min-drivers`: đặt `vehicle_fixed_cost=1e8`, `span_coefficient=0`.
   - `--deadline PHÚT`: truyền `delivery_deadline_min`, bật `use_time_windows=True`.
   - `--speed KMH`: `speed_kmh` để quy đổi khoảng cách → thời gian.
   - (Tuỳ chọn) `--driver-cost C`: expose C để làm **đánh đổi mềm** thay vì lexicographic tuyệt đối.
3. Gọi `solve(inst, ..., span_coefficient=0 nếu min-drivers, vehicle_fixed_cost=..., use_time_windows=deadline>0, speed_kmh=...)`.

## Kết quả đã quan sát (synthetic Hà Nội, n=20, 8 tài xế online)
| Cấu hình | Số tài xế dùng | Tổng quãng đường |
|---|---|---|
| Mặc định (cân bằng tải) | 8/8 | 78.4 km |
| `--min-drivers --deadline 300` | 1/8 | 98.5 km |
→ Đúng lexicographic: ít tài xế hơn, quãng đường dài hơn, vẫn kịp hạn.

## Verification (khi tái tích hợp)
- `--min-drivers` không hạn giao → dồn về 1 xe (như quan sát).
- `--min-drivers --deadline D` với D nhỏ dần → số tài xế tăng dần (đủ để kịp hạn).
- Hạn quá gắt + ít tài xế online → solver báo vô nghiệm (cần thêm tài xế).

## Ghi chú
- Hạn giao hiện là **tương đối** (X phút sau khi mở cửa sổ lấy). Nếu dữ liệu có hạn tuyệt đối
  từng đơn thì gắn trực tiếp vào `time_windows` của điểm giao.
- Code tham chiếu đầy đủ nằm ở `backups/min-drivers-feature/`.
