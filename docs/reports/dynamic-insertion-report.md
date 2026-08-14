# Báo cáo: Dynamic Insertion (chèn đơn trực tuyến) có cửa sổ thời gian

Kết quả nhánh **dynamic insertion**: sau khi batch tạo tuyến cho tài xế đang chạy, hệ thống nhận **request lẻ
theo thời gian** → chèn vào tuyến hiện có nếu còn khả thi, nếu không thì hoãn/xử lý sau. Định nghĩa hình thức:
`docs/problems/dynamic-insertion.md`. Bài toán nền (TW): `docs/reports/tw-dynamic-report.md`.

## 1. Bài toán & thiết lập
- **40 đơn** synthetic Hà Nội, đường bộ OSRM, cửa sổ thời gian **batch 120 phút / hoàn thành 60 phút**
  (mỗi request phải lấy+giao trong 60 phút). Ràng buộc cứng: ≤5 đơn & ≤40 km/tuyến.
- Chia: **18 đơn mở cửa sổ sớm** = **batch khởi tạo** (giải một lần bằng `cluster_solve(enforce_tw,tw_weight)`
  + `lns(enforce_tw)`); **22 đơn còn lại** = **đến lẻ theo thời gian** (dynamic insertion).
- **`seed` định nghĩa kịch bản ngẫu nhiên** (vị trí đơn, cửa sổ) — cùng seed cho cùng instance.

## 2. "Đơn MẤT" là gì
Đơn **không được giao kịp cửa sổ 60 phút** → bị bỏ. Xảy ra khi một đơn bị **hoãn vào stack**, rồi khi batch
xử lý thì **cửa sổ đã đóng** (`t_now > e_p+60`). Thực tế = **lỗi dịch vụ** (huỷ đơn / vi phạm SLA) → phạt nặng
(30k trong hàm chi phí). Hàm mục tiêu đánh giá: `cost = km·1000 + 15000·số_xe + 30000·đơn_mất`.

## 3. Hai chính sách chèn
- **Quy tắc θ** (heuristic): mỗi request → tìm **vị trí chèn RẺ NHẤT khả thi** (≤5 & ≤40 km & TW 0 trễ, chỉ
  ở suffix chưa đi); nếu `Δ ≤ θ (=8 km)` → chèn, ngược lại → **hoãn** vào stack.
- **PPO** (học): MDP mỗi request một bước; **action = chọn tuyến để chèn (vị trí rẻ nhất) HOẶC hoãn**; policy
  chấm điểm từng tuyến từ đặc trưng `[Δkm, tải, ngân sách quãng đường, gần không gian, lệch thời gian, slack]`
  + đầu hoãn. Huấn luyện: **BC bắt chước θ (acc 95%)** → **PPO fine-tune** (critic + clip, reward cuối = −cost).

## 4. Cải tiến ENV — chìa khoá xoá ĐƠN MẤT
| # | Cải tiến | Cơ chế |
|---|---|---|
| 1 | **Expiry-trigger** | `should_batch`: batch nổ khi có đơn stack **sắp hết hạn** (không chỉ đủ N=5 đơn) |
| 2 | **Emergency driver** | `emergency_serve`: đơn cực gấp (hết hạn <5 phút) mà tuyến 1-đơn khả thi → **mở tài xế mới ngay** |

→ Đây là cải tiến **cơ chế**, không phải thuật toán chèn — nhưng tác động lớn nhất (xem §5).

## 5. Kết quả

### 5a. Cải tiến ENV xoá sạch đơn mất (θ-rule, seed 200–203)
| Trigger | Đơn mất mỗi seed | cost TB |
|---|---|---|
| Chỉ số lượng (N=5) | 3 · 3 · 0 · 4 | ~331k |
| **Expiry + emergency** | **0 · 0 · 0 · 0** | **~306k (−7–10%)** |

→ Tránh đơn mất (30k/đơn) đáng giá hơn nhiều so với thêm 2–3 tài xế → **giảm ~10% chi phí**.

### 5b. θ vs PPO trên env cải tiến (held-out seed 200–203, 30 đơn: 18 batch + 12 online)
*(Đã sửa lỗi ≤5 đơn/tuyến — trước đây `insert_request` chỉ kiểm tải onboard nên có tuyến 6 đơn; nay kiểm
TỔNG số đơn ≤5. PPO train lại trên env đúng, BC acc 96.3%.)*

| Seed | θ-rule (xe/km/mất · cost) | PPO (xe/km/mất · cost) | KQ |
|---|---|---|---|
| 200 | 10 / 180.1 / 0 · 330114 | **9** / **174.0** / 0 · **309023** | **PPO thắng** |
| 201 | 10 / 179.8 / 0 · 329768 | 10 / 179.8 / 0 · 329768 | Hoà |
| 202 | **7** / 171.5 / 0 · 276495 | 7 / 182.5 / 0 · 287505 | θ |
| 203 | 10 / 171.4 / 0 · 321417 | 10 / 171.4 / 0 · 321417 | Hoà |

→ **PPO: 1 thắng / 2 hoà / 1 thua**, **0 đơn mất mọi seed**.

### 5c-bis. Tổng quát hoá — setting MỞ RỘNG n=50 (20 batch đầu + 30 đến lẻ)
PPO **chỉ train trên n=30** nhưng chạy tốt ở n=50 (đặc trưng chuẩn hoá → không phụ thuộc kích thước):

| Seed | θ (xe/km · cost) | PPO (xe/km · cost) | KQ |
|---|---|---|---|
| 200 | 17 / 262 · 517k | **16** / 289 · 529k | θ |
| 201 | 13 / 299 · 494k | **12** / 306 · **486k** | **PPO thắng** |
| 202 | 13 / 266 · 461k | **12** / 265 · **445k** | **PPO thắng** |
| 203 | 12 / 286 · 466k | **11** / 290 · **455k** | **PPO thắng** |

→ **PPO THẮNG 3/4** ở n=50, **0 đơn mất**. RL nhất quán **tiết kiệm 1 tài xế** (bớt 15k > km tăng nhẹ). Bản đồ:
`insertion_ppo_n50_seed200.html`, `insertion_osrm_n50_seed200.html`.

### 5c-stack. Cơ chế gom stack & kích thước tối ưu
Stack được gom bằng **cùng thuật toán batch (cluster không-gian+thời-gian + LNS)** như lô khởi tạo — 5 đơn
stack thường thành ~2–3 tài xế (không phải 1). **`n_trigger` (mặc định 5) chặn kích thước stack**; quét cho thấy:
**N≈5 là điểm ngọt** (9 xe), N=1 kém (11 xe, mỗi đơn 1 batch tí hon), N=∞/unlim kém (13 xe — đơn hoãn không
kịp thành tuyến để nhận chèn đơn sau). Expiry-trigger giữ stack bị chặn kể cả khi N lớn.

### 5c. Chặng đường cải thiện RL (trung thực)
| Giai đoạn | Kết quả vs θ |
|---|---|
| REINFORCE từ đầu (LOST_PEN 60k) | **thua 4/4** — RL dùng quá nhiều xe |
| REINFORCE + slack + LOST_PEN 30k | thua 4/4 |
| **PPO + BC warm-start** (env cũ) | 1 thắng / 2 hoà / 1 thua |
| **PPO + BC + env cải tiến + sửa ≤5 + train dài** | n=30: 1 thắng/2 hoà/1 thua · **n=50: 3 thắng/1 thua** ✅ |

### 5d. Bộ test-case EDGE (9 kịch bản, θ vs PPO)
Các trường hợp có thể xảy ra trong vận hành thực (map so sánh 2 chính sách đồng bộ:
`outputs/maps/insertion_test_cases/*.html`; sinh bởi `scripts/compare_insertion_test_cases.py`).

**Xử lý request ĐỒNG THỜI**: các đơn cùng thời điểm (vd 3 đơn cùng 10:07) được xử lý **TUẦN TỰ** (tie-break
theo id) — đơn trước quyết định, đơn sau thấy trạng thái đã cập nhật → kết cục **phụ thuộc thứ tự**. (Cải tiến
khả dĩ: gom nhóm cùng-giờ thành mini-batch giải chung.)

| # | Edge-case | θ (xe/chèn/mất) | PPO (xe/chèn/mất) | Nhận xét |
|---|---|---|---|---|
| 01 | baseline (18+22) | 11 / 9 / 0 | 11 / 7 / 0 | ~hoà |
| 02 | **đồng thời** (3 đơn @10:07) | 11 / 8 / 0 | **10** / 7 / 0 | PPO ít xe hơn |
| 03 | surge (8 đơn/4 phút) | 13 / 9 / 0 | 13 / 9 / 0 | hoà |
| 04 | tất cả online (0 batch đầu) | 13 / 12 / 0 | 13 / 12 / 0 | hoà, nhiều xe |
| 05 | **sát hạn** (cửa sổ 15 phút) | 13 / 10 / 0 | **11** / 11 / 0 | PPO thắng rõ |
| 06 | **quy mô lớn** n=50 | 17 / 6 / 0 | **15** / 10 / 0 | PPO chèn nhiều, ít xe |
| 07 | phân tán (jitter 3 km) | 16 / 5 / 0 | 16 / 5 / 0 | khó chèn nhất |
| 08 | ít online (35+5) | 12 / 1 / 0 | 12 / 1 / 0 | hoà (đơn giản) |
| 09 | nhiều online (5+35) | 12 / 13 / 0 | 12 / 13 / 0 | hoà |

- **0 đơn mất ở TẤT CẢ 9 kịch bản** — env (expiry-trigger + emergency driver) robust kể cả đồng thời / surge /
  sát hạn / all-online.
- **PPO vượt ở case KHÓ/dày** (đồng thời, sát hạn, quy mô lớn) — chèn thông minh hơn → ít tài xế; case dễ/thưa thì hoà.
- **spread** (điểm xa nhau) khó nhất: chỉ chèn 5/22, phần lớn hoãn → nhiều tài xế (bản chất TW + không gian).

## 6. Bài học
- **θ (cheapest-insertion + ngưỡng) là baseline RẤT mạnh** — RL-từ-đầu không vượt nổi. **BC warm-start (bắt
  chước θ) là bắt buộc** để RL khởi đầu ngang θ rồi mới fine-tune vượt lên.
- **Lever lớn nhất là cải tiến ENV** (expiry-trigger + emergency driver) — xoá đơn mất, giảm ~10% cost cho CẢ
  hai chính sách. Chỉ trên nền env tốt đó, PPO mới thực sự vượt được θ (không còn nhiễu bởi đơn mất).
- **Đánh đổi hợp lý**: phục vụ HẾT đơn (0 mất) cần nhiều xe hơn (9–10 vs 6–7) nhưng **tổng chi phí thấp hơn**.

## 7. Tệp liên quan
- Định nghĩa: `docs/problems/dynamic-insertion.md`.
- Mã: `src/dynamic_insertion.py` (OnlineState, insert_request, should_batch, emergency_serve),
  `src/rl/insertion_policy.py` (policy + PPO helpers), `scripts/{sim_dynamic_insertion, train_insertion_ppo,
  gen_insertion_test_cases, viz_dynamic_insertion_osrm, viz_compare_insertion, compare_insertion_test_cases}.py`.
- Model: `outputs/rl/dynamic_insertion/insertion_ppo.pt` (sau khi phân loại model theo task vào folder con).
- Bản đồ (bám đường OSRM, animation từng bước, box stack + cửa sổ thời gian, điểm lộ dần, snap lên đường):
  - Đơn lẻ: `outputs/maps/dynamic_insertion/insertion_{ppo,osrm}[_n50]_seed200.html`.
  - **So sánh θ vs PPO** (2 map đồng bộ): `outputs/maps/dynamic_insertion/compare_theta_ppo[_n50]_seed200.html`.
  - **9 edge-case** (so sánh θ vs PPO): `outputs/maps/insertion_test_cases/{01_baseline…09_many_online}.html`.
