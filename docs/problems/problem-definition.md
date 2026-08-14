# Định nghĩa bài toán: PDPTW tài xế ĐỘNG có cửa sổ thời gian (batch)

Bài toán dự án đang giải (cấu hình dynamic driver-matching cho synthetic Hà Nội). Biến thể PDP với ba đặc
trưng: **tài xế động** (không cho trước vị trí lẫn số lượng), **tuyến mở** (không quay về), và **cửa sổ thời
gian theo lô (batch)** với thời gian hoàn thành mỗi request giới hạn. Mô hình đồ thị chi tiết:
`docs/plans/dynamic-driver-matching-pdp.md`.

## 1. Dữ liệu vào (tương ứng với `Instance`)

- Tập yêu cầu `R = {1,…,n}`. Mỗi yêu cầu `r` gồm **điểm lấy** `p_r` và **điểm giao** `d_r` (`pairs`).
- Tập node `V = P ∪ D`, `P = {p_r}`, `D = {d_r}` — **KHÔNG có depot/node xuất phát** (tài xế động).
- Ma trận khoảng cách `c_{ij} ≥ 0` (`distance_matrix`, đường bộ OSRM — **bất đối xứng**, hoặc haversine).
- Sức chứa mỗi tuyến `Q = 5` **đơn** (`vehicle_capacity` — trần **số đơn**/tuyến, không phải tải trọng).
- Trần quãng đường mỗi tuyến `D_max = 40 km` (`max_distance`).
- **Cửa sổ thời gian** `[a_i, b_i]` và thời gian phục vụ `t_i` (`time_windows`, `service_times`).

### 1.1 Mô hình cửa sổ thời gian theo LÔ (batch)
Một lô (batch) đơn được xử lý cùng nhau, các cửa sổ nằm trong một khung ngắn:
- **Khung batch** `S = 120 phút`: **thời điểm sớm nhất lấy hàng** `a_{p_r}` của các đơn **rải trong 120 phút**
  (mặc định 9h–11h). `a_{p_r} ~ Uniform[T_0, T_0 + S]`.
- **Thời gian hoàn thành mỗi request** `C = 60 phút`: một request phải hoàn tất trong 60 phút kể từ đầu cửa
  sổ lấy → **hạn giao muộn nhất** `b_{d_r} = a_{p_r} + C`. Do đó `b_{d_r} ∈` 10h–12h.
- Cửa sổ mỗi node: pickup `[a_{p_r}, a_{p_r} + C]`, delivery `[a_{p_r}, a_{p_r} + C]` (cùng "hộp" 60 phút);
  precedence + thời gian di chuyển đảm bảo lấy trước giao.
- Sinh dữ liệu: `generate_hanoi_data(tw_start_min, tw_batch_span_min=120, tw_complete_min=60)` +
  `build_instance(delivery_deadline_min=60)`.

## 2. Biến quyết định

- Lời giải = tập tuyến `𝓡 = {R_1,…,R_K}`, `K` **phát sinh** (= số tài xế). Mỗi `R_r` là **đường đi mở** qua
  các cặp lấy→giao.
- Tài xế tuyến `r` **xuất hiện tại vị trí ảo** `s_r` (trong bán kính quanh pickup đầu `v_r^1`); leg
  `s_r → v_r^1` **được tính** vào quãng đường & `D_max`.
- `τ_i ≥ 0`: thời điểm bắt đầu phục vụ tại node `i` (đến sớm thì chờ tới `a_i`).

## 3. Hàm mục tiêu

Tối thiểu **số tài xế + tổng quãng đường**:
```
min  Σ_r len(R_r)  +  w_veh · K
```
với `len(R_r) = c_{s_r, v_r^1} + Σ_j c_{v_r^j, v_r^{j+1}}` (gồm leg xuất phát). `w_veh` lớn ⇒ ưu tiên gộp xe.
Thu nhập tài xế `= ρ · len(R_r)` (ρ = 5000đ/km) — **chỉ báo cáo**, không vào mục tiêu.

## 4. Ràng buộc

**(a) Phục vụ đúng một lần** — mỗi `i ∈ P ∪ D` thuộc đúng một tuyến, đúng một lần.

**(b) Ghép cặp + cùng tuyến** — `p_r` và `d_r` do cùng một tài xế phục vụ.

**(c) Precedence (lấy trước giao)** — vị trí `p_r` đứng trước `d_r` trong tuyến.

**(d) Sức chứa (trần số đơn)**
```
|R_r ∩ P| ≤ Q = 5      ∀ r
```

**(e) Trần quãng đường**
```
len(R_r) ≤ D_max = 40 km      ∀ r
```

**(f) Cửa sổ thời gian (CỨNG)** — bắt đầu phục vụ tuyến tại `τ_{v_r^1} = a_{v_r^1}`; lan truyền dọc tuyến
```
τ_j = max( a_j,  τ_i + t_i + c_{ij} · mpm )        nếu i → j trên tuyến
τ_i ≤ b_i                                            ∀ i        (KHÔNG được đến sau hạn muộn)
```
với `mpm` = phút mỗi mét = `60 / (speed_kmh · 1000)`. Hệ quả của mô hình batch (mục 1.1): mỗi request
**hoàn thành trong 60 phút**, cả lô nằm trong khung 120 phút.

## 5. Điểm khác biệt với các biến thể chuẩn

- **Tài xế động** (khác multi-depot/multi-start cố định): số tuyến `K` là biến quyết định, cần
  `K ≥ ⌈n/Q⌉`; tài xế xuất hiện gần pickup đầu.
- **Open** (khác VRP đóng): tuyến là đường đi, không quay về; chi phí về = 0.
- **Ràng buộc cụm** (khác PDPTW thuần): thêm trần **≤5 đơn** & **≤40 km** mỗi tuyến.
- **Cửa sổ thời gian theo lô**: thời gian hoàn thành 1 request ≤ 60 phút, batch rải trong 120 phút — khiến
  ràng buộc thời gian **tương quan với việc gom cụm** (đơn cùng tuyến phải gần nhau cả **không gian lẫn
  thời gian**).

## 6. Ánh xạ sang code

| Ký hiệu | Code |
|---|---|
| `(p_r, d_r)` | `Instance.pairs` |
| `c_{ij}` | `Instance.distance_matrix` (OSRM đường bộ) |
| `Q = 5` (số đơn/tuyến) | `Instance.vehicle_capacity` / `capacity` |
| `D_max = 40km` | `Instance.max_distance` / `max_distance_km` |
| `[a_i, b_i]`, `t_i` | `Instance.time_windows`, `service_times` |
| Khung batch 120p, hoàn thành 60p | `generate_hanoi_data(tw_batch_span_min=120, tw_complete_min=60)` + `build_instance(delivery_deadline_min=60)` |
| `mpm` (phút/mét) | `60 / (speed_kmh · 1000)`, mặc định `speed_kmh=25` |
| tuyến mở (leg về = 0) | `dynamic_start=True`, `open_route=True` |
| min số xe + quãng đường | `w_veh` trong LNS/env; OR-Tools `SetFixedCostOfAllVehicles` |
| enforce TW khi giải | `cluster_solve(enforce_tw=True, tw_weight=…)`, `lns(enforce_tw=True)`, `solve_dynamic(use_time_windows=True)` |

## 7. Giải & tôn trọng TW

- **Cluster-first**: `cluster_solve(enforce_tw=True, tw_weight>0)` — gom cụm theo **không gian + thời gian**
  (thêm chiều pickup-earliest) rồi chia nhỏ tới khi mọi tuyến trễ = 0. Gom không-gian+thời-gian giảm mạnh số
  xe so với gom thuần không gian.
- **LNS**: `lns(enforce_tw=True)` — chèn/nhận chỉ khi tuyến **không trễ** (kiểm `τ_i ≤ b_i`), song song ≤5 & ≤40km.
- **OR-Tools động**: `solve_dynamic(use_time_windows=True)` — depot ảo + Capacity(5) + Distance(≤40km) +
  Time dimension với cửa sổ cứng + fixed-vehicle-cost (min xe).
