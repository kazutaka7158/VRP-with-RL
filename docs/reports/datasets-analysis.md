# Phân tích bộ dữ liệu: Li & Lim vs Synthetic Hà Nội

Hai bộ dùng cho bài toán **PDPTW tài xế động** (định nghĩa: `docs/plans/dynamic-driver-matching-pdp.md`):
Li & Lim = **benchmark chuẩn** (đánh giá tổng quát hoá), Synthetic Hà Nội = **dữ liệu huấn luyện + test chính**.

---

## 1. Li & Lim size-100

**Nguồn**: SINTEF (mirror `zhu-he/pdptw-data`). Toạ độ phẳng $(x,y)$, **khoảng cách Euclid ĐỐI XỨNG**,
1 depot (node 0), tuyến đóng, TW cứng. Mã: `src/benchmark/lilim.py`. Cục bộ có **14 instance**:
`lc101/102/103, lc201/202, lr101/102/103, lr201/202, lrc101/102, lrc201/202`.

### Cấu trúc: 3 họ × 2 series
| | **1xx** (TW hẹp, horizon ngắn) | **2xx** (TW rộng, capacity lớn) |
|---|---|---|
| **LC** (clustered) | điểm gom cụm chặt, p→d NGẮN | ít xe, TW rất rộng |
| **LR** (random) | điểm rải đều ngẫu nhiên | — |
| **LRC** (mix) | nửa cụm nửa ngẫu nhiên | p→d DÀI, trải rộng |

### Số liệu (đo trực tiếp)
| inst | cap gốc | #đơn | bbox | p→d TB/max | TW rộng TB | service | best-known (PDPTW cổ điển) |
|---|---:|---:|---|---:|---:|---:|---|
| lc101 | 200 | 53 | [0,95]×[5,85] | 5.3 / 14.1 | 61 | 90 | 10 xe / 829 |
| lc102 | 200 | 53 | [0,95]×[5,85] | 5.7 / 11.2 | 320 | 90 | 10 xe / 829 |
| lc201 | 700 | 51 | [0,95]×[5,85] | 18.8 / **59.9** | 160 | 90 | 3 xe / 592 |
| lr101 | 200 | 53 | [2,67]×[3,77] | 11.4 / 25.3 | **10** | 10 | 19 xe / 1651 |
| lr102 | 200 | 55 | [2,67]×[3,77] | 11.4 / 26.9 | 58 | 10 | 17 xe / 1488 |
| lr201 | 1000 | 51 | [2,67]×[3,77] | 16.8 / 40.0 | 116 | 10 | 4 xe / 1253 |
| lrc101 | 200 | 53 | [0,95]×[3,85] | 12.4 / 46.5 | 30 | 10 | 14 xe / 1709 |
| lrc201 | 1000 | 51 | [0,95]×[3,85] | 31.0 / **69.2** | 120 | 10 | 4 xe / 1407 |

- **Scale**: toạ độ trải **0–95 đơn vị** (đường kính ~90–95). Depot ở giữa [40,50].
- **1xx vs 2xx**: series 1xx TW hẹp (lr101 rộng ~10) + horizon ngắn (960) → **ép NHIỀU xe** (BK 10–19);
  series 2xx TW rộng + capacity lớn → **ít xe** (BK 3–4). Đây là biến chính điều khiển số xe của Li & Lim.
- **LC → LR → LRC**: quãng p→d tăng dần (5.3 → 11.4 → 31.0), độ trải rộng tăng.

### Cách ta REPURPOSE cho bài toán động (⚠️ quan trọng)
Ta **chỉ giữ HÌNH HỌC (toạ độ)** của Li & Lim; **thay đổi bản chất bài toán** (`bench_*`, `draw_lilim_solution.py`):
| Thuộc tính gốc | Ta đổi thành |
|---|---|
| capacity 200–1000 (theo demand) | **≤5 ĐƠN/tuyến** (demand ép về ±1) |
| tuyến đóng (về depot) | **tuyến mở**, tài xế xuất hiện tại pickup đầu |
| TW cứng (đặc trưng cốt lõi) | **BỎ** (env động không enforce TW) |
| — | **thêm ràng buộc ≤40 unit/tuyến** |

→ **Best-known KHÔNG còn so được** (đã đổi mục tiêu + ràng buộc). #đơn ~51–55 → cận dưới **⌈53/5⌉=11 xe**.
→ **Ràng buộc ≤40 unit gây bất khả thi cục bộ**: nhiều đơn có p→d>40 (lc201 max 59.9, lrc201 max 69.2) →
không tuyến ≤40 nào chứa nổi → **phải drop** (xem báo cáo chính Mục 4). ≤100 unit thì mọi instance khả thi.

---

## 2. Synthetic Hà Nội

**Cách sinh** (`src/data/synthetic.py`, `src/instance/builder.py`):
- **8 quận Hà Nội** làm tâm cụm (Hoàn Kiếm, Ba Đình, …); mỗi điểm = tâm quận + **jitter Gaussian** (std 1.5km).
- **Rejection sampling loại điểm dưới nước** (Hồ Tây, sông Hồng) → mọi điểm trên đất liền.
- Toạ độ **địa lý thật (lat/lng)**; **khoảng cách ĐƯỜNG BỘ OSRM** — **BẤT đối xứng**, factor road/haversine **~1.65**.
- Ghép cặp pickup→delivery theo **region** (cùng quận) hoặc **nearest**.
- TW pickup trong giờ làm (8h–17h, rộng 60–180 phút) — **có sinh nhưng KHÔNG dùng** ở chế độ động.

### Số liệu (seed 200, n=40, road)
| Thuộc tính | Giá trị |
|---|---|
| #đơn/instance | **40** (cận dưới xe = ⌈40/5⌉ = **8**) |
| bbox | ~**15.8 km × 10.9 km** |
| p→d (đường bộ) | TB **4.6 km** / max **9.0 km** |
| road/haversine factor | **~1.65** (ma trận bất đối xứng) |
| ràng buộc | ≤5 đơn & **≤40 km**/tuyến |

- **Ràng buộc ≤40km rất LỎNG** (p→d max chỉ 9km) → **ràng buộc BINDING thực sự là ≤5 đơn/tuyến**.
- Điểm luôn **gom cụm quanh 8 quận** → cấu trúc gần họ **LC** của Li & Lim (clustered).
- **Chia train/test**: pool huấn luyện seed **0–127**; đánh giá seed **200–203** (**out-of-distribution**).

---

## 3. Đối chiếu & hàm ý

| Tiêu chí | Li & Lim | Synthetic Hà Nội |
|---|---|---|
| Vai trò | benchmark tổng quát hoá | train + test chính |
| Toạ độ | trừu tượng (0–95 unit) | địa lý thật (~16×11 km) |
| Khoảng cách | Euclid, **đối xứng** | **đường bộ OSRM, bất đối xứng** (×1.65) |
| Phân bố điểm | LC/LR/LRC (cụm→ngẫu nhiên) | **luôn clustered** (8 quận) |
| Time window | đặc trưng cốt lõi (1xx chặt) | có nhưng **không dùng** |
| #đơn | ~51–55 | 40 |
| Ràng buộc ≤40 | **cắt ngang** → phải drop | **lỏng** (binding là ≤5 đơn) |

**Hàm ý cho nghiên cứu**:
1. **Scale mismatch**: cùng con số "40" nhưng ≠ ý nghĩa — km (synthetic) vs unit trừu tượng (Li & Lim). Không
   thể bê nguyên ngưỡng giữa hai bộ; với Li & Lim nên dùng ≤100 unit (~đường kính) hoặc drop khi ép ≤40.
2. **Tổng quát hoá**: RL train **chỉ trên dữ liệu clustered (8 quận)** → gần họ LC; **LR/LRC (ngẫu nhiên) là
   phép thử out-of-distribution thật sự** — kết quả Li & Lim vì thế đánh giá độ bền của policy.
3. **Tính hiện thực**: Synthetic dùng **đường bộ bất đối xứng** (thực tế hơn Euclid của Li & Lim), nhưng
   **thiếu TW** — trong khi TW lại là điểm mạnh của Li & Lim. Hai bộ **bù trừ** nhau.
4. **Số xe**: cả hai đều dùng cận dưới ⌈n/5⌉ (synthetic 8, Li & Lim 11) làm mốc "tối ưu số tài xế".

**Khuyến nghị**:
- Giữ **Synthetic (road, clustered) làm bộ chính** để train + báo cáo (đúng ngữ cảnh giao vận đô thị).
- Dùng **Li & Lim làm stress-test tổng quát hoá** (LR/LRC), với **≤100 unit** (fair) hoặc **≤40 unit + drop**
  (đã phân tích khả thi). **Không so best-known** — đã khác bài toán.
- Nếu muốn benchmark có TW: bổ sung TW vào mô hình động (biến $a_v$, ràng buộc $e_v\le a_v\le l_v$) để khai thác
  đặc trưng cốt lõi của Li & Lim.

---
*Mã liên quan*: `src/data/synthetic.py`, `src/instance/builder.py`, `src/benchmark/lilim.py`,
`scripts/{draw_lilim,draw_lilim_solution}.py`. Trực quan: `outputs/maps/lilim/`, `outputs/maps/lilim_solution/`.
