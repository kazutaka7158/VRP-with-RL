# Định nghĩa bài toán: Dynamic Insertion (chèn đơn trực tuyến) có cửa sổ thời gian

Mở rộng bài toán **batch** (`problem-definition.md`) sang **trực tuyến**: sau khi một lô đơn được gom thành
routes và tài xế **đang thực thi**, hệ thống nhận **request lẻ theo thời gian** và phải **chèn** vào tuyến hiện
có (nếu còn đủ ràng buộc **≤5 đơn, ≤40 km, và KHÔNG phá cửa sổ thời gian**), nếu không thì **dồn vào stack** cho
lần xử lý batch sau. Đây là tài liệu định nghĩa + phân tích; hiện thực: `src/dynamic_insertion.py`,
`scripts/sim_dynamic_insertion.py`.

## 1. Bối cảnh & hai chế độ vận hành
- **Batch định kỳ**: gom lô đơn → routes (`cluster_solve(enforce_tw)` + `lns(enforce_tw)`), tài xế động ≤5 đơn & ≤40 km/tuyến.
- **Online insertion (giữa hai batch)**: request đến rải rác → chèn ngay vào tuyến đang chạy, hoặc hoãn.

## 2. Mô hình trực tuyến (trạng thái tại thời điểm thực `t_now`)
- Tập tuyến `𝓡 = {R_1,…,R_K}`, mỗi tuyến gán một tài xế đang chạy.
- **Frozen prefix**: mỗi tuyến chia thành **prefix đã phục vụ** `π_r^done` (đóng băng — các node có thời điểm
  phục vụ `τ_j ≤ t_now`) và **suffix chưa đi** `π_r^rem` (được phép sửa). Con trỏ `frozen_len[r] = |π_r^done|`.
- Request `(p_r, d_r, t_r)` đến tại `t_r`, có cửa sổ hoàn thành 60 phút `[e_{p_r}, e_{p_r}+60]`.
- **Quyết định online**: **CHÈN** `(p_r,d_r)` vào suffix một tuyến, hoặc **HOÃN** (đẩy vào stack `S`, kèm hạn
  `expiry = l_{p_r}`). Đơn trong `S` quá hạn (`t_now > expiry`) → **MẤT** (`lost`).

## 3. Ràng buộc (áp lên tuyến SAU chèn)
1. **Sức chứa**: `|R_r ∩ P| ≤ 5` (tính cả prefix + suffix).
2. **Quãng đường**: `len(R_r) ≤ 40 km`.
3. **Precedence + pairing**: `p_r` trước `d_r`, **cả hai nằm trong suffix** (không chèn vào prefix đã đóng băng).
4. **Cửa sổ thời gian (CỨNG)**: mọi node `τ_j ≤ l_j`. Vì chèn làm **trễ dây chuyền** các node hạ nguồn, phải
   kiểm cả chuỗi — xem §4 (forward slack).

## 4. Phân tích: TW làm KHÓ dynamic insertion thế nào (điểm cốt lõi)

**(A) Chèn tác động DÂY CHUYỀN.** Chèn `(p,d)` vào giữa suffix đẩy mọi node phía sau trễ thêm `Δt` (đi vòng +
phục vụ). Cửa sổ hẹp 60 phút ⇒ một node hạ nguồn dễ **vượt `latest`** → chèn bất khả thi dù `(p,d)` tự nó vừa
cửa sổ. Phải kiểm **toàn tuyến**, không chỉ 2 node như bài không-TW.

**(B) Forward Time Slack (Savelsbergh) — công cụ then chốt.** Độ trễ tối đa có thể thêm tại vị trí `i` mà không
node hạ nguồn nào vượt hạn:
$$F_r(i) = \min_{j \ge i}\ \big(l_j - \tau_j\big)$$
Chèn tại `i` khả thi ⟺ `Δt(i) ≤ F_r(i)`. Tính một lượt → kiểm mỗi vị trí **O(1)**. (Hiện thực v1 kiểm gọn bằng
`_route_dist_late(cand)[1] == 0` trên cả tuyến — đúng nhưng O(dài tuyến); tuyến ≤10 node nên rẻ.)

**(C) Đồng hồ thực + frozen prefix.** Feasibility tính từ **thời điểm & vị trí hiện tại** của tài xế, không phải
`earliest` node đầu. Lịch trình đầy đủ (prefix + suffix) tái hiện đúng thời gian đã phục vụ rồi tiếp diễn — nên
kiểm TW = chạy lịch cả tuyến (`τ_{route[0]}=e_{route[0]}`, cộng dồn) và đòi độ trễ = 0.

**(D) Tương thích KHÔNG GIAN + THỜI GIAN.** Request chỉ chèn được vào tuyến mà tài xế đang ở gần **cả vị trí lẫn
thời gian** với cửa sổ của request (đúng bài học batch: gom cụm không-gian + thời-gian).

**(E) MÂU THUẪN batch ↔ TW.** Hoãn để gom lô >< cửa sổ 60 phút **sắp đóng**. Đơn hoãn có **hạn chót vào batch**:
phải phục vụ trước `l_{p}=e_p+60`. Nếu batch kế chạy quá trễ → đơn **hết hạn (mất)**. ⇒ Không thể trigger batch
chỉ theo **số lượng**; phải thêm trigger theo **thời gian/expiry** (hoặc mở tài xế mới khẩn cho đơn sắp hết hạn).

## 5. Thuật toán
- **5a. Online insertion**: với `(p,d)`, duyệt vị trí `(a,b)` trong **suffix** mọi tuyến, loại vị trí vi phạm
  ≤5 / ≤40 km / **TW (độ trễ>0)**; chọn `Δ_dist` nhỏ nhất. `Δ_min ≤ θ` → chèn; ngược lại → hoãn (`S`).
- **5b. Ngưỡng θ**: chèn rẻ nhận ngay; chèn đắt để dành batch tối ưu toàn cục. Đặt tuyệt đối (km) hoặc %.
- **5c. Stack + expiry + batch re-opt**: đơn hoãn vào `S` kèm `expiry`. Trigger batch khi `|S| ≥ N` **HOẶC** có
  đơn `S` sắp hết hạn. Batch: `cluster_solve(enforce_tw=True, tw_weight=1.0)` + `lns(enforce_tw=True)` cho `S` →
  **tuyến/tài xế mới**; đơn không kịp cửa sổ → `lost`. Reset `S`.

## 6. Mô hình đồ thị (mở rộng `dynamic-driver-matching-pdp.md`)
Thêm **trục thời gian**: request `(p_r,d_r,t_r)` đến tại `t_r`; frozen-prefix = đỉnh đã thăm **cố định**; biến
quyết định online `y_r ∈ {chèn(vị trí), hoãn}`; slack `F_r(i)`; kết cục `{phục vụ, hoãn, mất}`. Mục tiêu giữ
nguyên `min Σ len(R_r) + w_veh·K`, cộng **phạt/đếm đơn mất** (chỉ số dịch vụ, không vào mục tiêu định tuyến).

## 7. Độ đo đánh giá (mới do TW)
- **Tỉ lệ chèn thành công** (accept online), số **hoãn**, số **đơn MẤT (hết hạn)**.
- Δ quãng đường trung bình mỗi lần chèn; số tài xế & tổng km cuối; **tổng trễ = 0** (bất biến).
- So **online+batch** vs **batch-thuần** (giải lại toàn bộ mỗi request — tốn kém, mốc chất lượng).

## 8. Ánh xạ code & tái sử dụng
| Thành phần | Code |
|---|---|
| Chèn khả thi rẻ nhất có TW | `insert_request()` (`src/dynamic_insertion.py`, tách từ `best_two` `src/lns.py:49`) |
| Kiểm ≤5 đơn | `_feasible_capacity` (`src/local_search.py`) |
| Lịch trình/độ trễ (TW), quãng tuyến | `_route_dist_late` (`src/local_search.py`, mpm thật) |
| Batch re-opt (stack) | `cluster_solve(enforce_tw=True, tw_weight=1.0)` + `lns(enforce_tw=True)` |
| Trạng thái online | `OnlineState` (routes + `frozen_len` + stack `S` + `lost`) `src/dynamic_insertion.py` |
| Mô phỏng + chỉ số | `scripts/sim_dynamic_insertion.py` |

## 9. Tham số & mở rộng tương lai
θ (ngưỡng chèn), N=5, D_max=40 km, buffer expiry, chu kỳ batch. Hướng: **RL học chính sách chèn/hoãn có nhận
thức thời gian**; (tuỳ chọn) mở tài xế mới online cho đơn khẩn thay vì để mất.
