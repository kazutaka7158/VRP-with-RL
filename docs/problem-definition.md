# Định nghĩa bài toán: Multi-start Open Pickup-and-Delivery Problem (MS-OPDP)

Bài toán mà dự án đang giải (cấu hình mặc định cho synthetic Hà Nội / LaDe). Đây là một biến
thể của PDP với hai đặc trưng: **mỗi xe xuất phát tại một vị trí riêng (multi-start)** và
**tuyến mở (không quay về điểm xuất phát)**.

## 1. Dữ liệu vào (tương ứng với `Instance`)

- Đội xe `K = {1, …, m}`. Mỗi xe `k` có **node xuất phát riêng** `o_k`.
  Tập điểm xuất phát `O = {o_1, …, o_m}` (trong code: `starts`, mỗi phần tử một node).
- Tập yêu cầu `R = {1, …, n}`. Mỗi yêu cầu `r` gồm **điểm lấy** `p_r` và **điểm giao** `d_r`,
  với lượng hàng `δ_r > 0` (trong code: `pairs`).
- Tập node `V = O ∪ P ∪ D`, với `P = {p_r}`, `D = {d_r}` (trong code: `coords`).
- Ma trận khoảng cách `c_{ij} ≥ 0`, `i, j ∈ V` (trong code: `distance_matrix`, haversine hoặc OSRM).
- Nhu cầu tại node: `q_{p_r} = +δ_r`, `q_{d_r} = −δ_r`, `q_{o_k} = 0` (trong code: `demands`).
- Tải trọng mỗi xe `Q` (trong code: `vehicle_capacity`).
- (Tuỳ chọn) cửa sổ thời gian `[a_i, b_i]` và thời gian phục vụ `t_i`
  (trong code: `time_windows`, `service_times`; mặc định MS-OPDP **tắt** ràng buộc này).

## 2. Biến quyết định

- `x^k_{ij} ∈ {0,1}`: xe `k` đi cung `(i, j)`.
- `u_i ≥ 0`: lượng hàng trên xe **sau khi** rời node `i`.
- (Tuỳ chọn) `τ_i ≥ 0`: thời điểm bắt đầu phục vụ tại node `i`.

Để hình thức hoá "tuyến mở", thêm **một node kết thúc ảo** `e` với `c_{ie} = 0 ∀ i`
(xe kết thúc tại `e` sau điểm cuối cùng, không mất chi phí quay về). Đây chính là cách solver
hiện thực: cạnh đi VÀO node xuất phát được gán chi phí 0.

## 3. Hàm mục tiêu

Tối thiểu tổng quãng đường di chuyển:

```
min  Σ_k Σ_{i,j ∈ V}  c_{ij} · x^k_{ij}
```

(Tuỳ chọn cân bằng tải) cộng thêm `λ · L_max`, với `L_max = max_k (độ dài tuyến xe k)`
— trong code là `SetGlobalSpanCostCoefficient(λ)` (`span_coefficient`).

## 4. Ràng buộc

**(a) Mỗi điểm lấy/giao được phục vụ đúng một lần bởi đúng một xe**
```
Σ_k Σ_{j ∈ V}  x^k_{ij} = 1        ∀ i ∈ P ∪ D
```

**(b) Mỗi xe rời điểm xuất phát của mình nhiều nhất một lần** (có thể không dùng xe)
```
Σ_{j}  x^k_{o_k, j} ≤ 1            ∀ k
```
và không xe nào đi vào điểm xuất phát của xe khác:
```
x^k_{i, o_l} = 0                   ∀ k, ∀ l, ∀ i ≠ e   (chỉ được vào e)
```

**(c) Bảo toàn luồng tại các node khách** (vào = ra), cho phép kết thúc tại `e` (tuyến mở)
```
Σ_i x^k_{ih} = Σ_j x^k_{hj}        ∀ h ∈ P ∪ D, ∀ k
Σ_i x^k_{ie} = Σ_j x^k_{o_k, j}    ∀ k        (đã rời o_k thì kết thúc ở e)
```

**(d) Ghép cặp + cùng một xe**: điểm lấy và điểm giao của một yêu cầu do cùng một xe phục vụ
```
Σ_j x^k_{p_r, j} = Σ_j x^k_{d_r, j}   ∀ r, ∀ k
```

**(e) Precedence — lấy trước giao** (trên tuyến của xe phục vụ `r`)
```
vị_trí(p_r)  <  vị_trí(d_r)         ∀ r
```
(hiện thực bằng ràng buộc thứ tự tải trọng: `u_{p_r} ≤ u_{d_r}` do lấy làm tăng, giao làm giảm;
hoặc bằng thời gian `τ_{p_r} + t_{p_r} + c_{p_r d_r} ≤ τ_{d_r}` nếu bật cửa sổ thời gian.)

**(f) Tải trọng** (lan truyền theo cung, kiểu MTZ)
```
u_j ≥ u_i + q_j − Q·(1 − Σ_k x^k_{ij})     ∀ i, j
0 ≤ u_i ≤ Q                                 ∀ i
u_{o_k} = 0                                  ∀ k
```

**(g) [Tuỳ chọn] Cửa sổ thời gian**
```
a_i ≤ τ_i ≤ b_i                              ∀ i
τ_i + t_i + c_{ij} ≤ τ_j   nếu x^k_{ij}=1
```

## 5. Điểm khác biệt với các biến thể chuẩn

- **Multi-start** (thay vì 1 depot): mỗi xe một `o_k` riêng — tổng quát hơn multi-depot
  (mỗi xe là một "depot"). Nếu nhiều `o_k` trùng vị trí thì thành multi-depot chia sẻ.
- **Open** (khác VRP/MDVRP đóng): không có ràng buộc quay về `o_k`; tuyến là **đường đi**
  bắt đầu tại `o_k` và kết thúc tại điểm giao cuối (chi phí về = 0).
- **PDP có cặp** (khác VRP-giao-thuần): mỗi yêu cầu là một cặp lấy→giao với precedence + cùng xe.

## 6. Ánh xạ sang code

| Ký hiệu | Code |
|---|---|
| `o_k`, `O` | `Instance.starts` |
| `(p_r, d_r)`, `δ_r` | `Instance.pairs`, `Instance.demands` |
| `c_{ij}` | `Instance.distance_matrix` |
| `Q` | `Instance.vehicle_capacity` |
| tuyến mở (cạnh về = 0) | `open_route=True` → solver zero hoá cạnh vào `starts` |
| mục tiêu + cân bằng | `SetArcCostEvaluatorOfAllVehicles` + `SetGlobalSpanCostCoefficient` |
| `[a_i,b_i]`, `t_i` | `time_windows`, `service_times` (bật `use_time_windows`) |
