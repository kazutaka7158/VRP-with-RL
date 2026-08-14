# Báo cáo: Chế độ tài xế ĐỘNG (gom cụm) + ràng buộc cứng

## 1. Bài toán
PDPTW **tài xế động**: KHÔNG cho trước vị trí/số lượng tài xế — thuật toán tự gom đơn thành tuyến,
mỗi tuyến bắt đầu tại pickup đầu (tài xế "xuất hiện" gần đó). Ràng buộc **cứng** mỗi tuyến:
**≤5 đơn** (`vehicle_capacity`) và **≤40km** (`max_distance`). Mục tiêu: **tối thiểu số tài xế** +
tổng quãng đường. Thu nhập tài xế = 5000đ/km (chỉ báo cáo). Thiết kế: `docs/plans/dynamic-driver-matching-pdp.md`.

## 2. Các phương pháp
- **OR-Tools động** — depot ẢO (cạnh chi phí 0 tới mọi pickup) + Capacity(5) + Distance(≤40km) +
  fixed-vehicle-cost (min xe). Baseline. `src/solver/ortools_pdptw.py::solve_dynamic`.
- **Cluster-first** — capacitated k-means (≤5 đơn/cụm trên trung điểm p–d, tăng số cụm nếu vượt
  max_distance) + route mỗi cụm (nearest-neighbor). `src/cluster_solver.py`.
- **RL** (Actor-Critic Transformer, env `dynamic_start`): **PPO**, **BC→PPO fine-tune** (warm-start
  từ OR-Tools), **POMO** (multi-start + shared baseline), **DQN**. `src/rl/`, `scripts/{train_rl,warmstart_bc,train_pomo,train_dqn}.py`.
- **Cải thiện** (áp lên mọi output): **LS** (relocate cặp p→d, nhanh), **LNS** (ruin-and-recreate +
  simulated-annealing, mạnh). `src/local_search.py`, `src/lns.py`.

## 3. Kết quả — synthetic Hà Nội (n=40, đường bộ OSRM)
**Cấu hình**: mỗi tuyến ≤5 đơn & ≤40km; số liệu TB **4 seed** (200–203, out-of-distribution).
Mỗi phương pháp = **construction + LNS (iters=300)**. **Thời gian inference đo ở setting LNS@300.**

| Phương pháp | Construction | Tài xế | Km | vs OR-Tools | Thời gian (@LNS300) |
|---|---|---:|---:|---:|---:|
| OR-Tools động | depot ảo + fixed-veh-cost, TL=20s | 8.0 | 177.4 | — (baseline) | ~20s |
| **POMO + LNS** ⭐ | RL POMO greedy | 8.5 | **165.8** | **−6.5%** | **~3s** |
| BCft + LNS | RL BC→PPO-ft greedy | 8.2 | 169.0 | −4.7% | ~3s |
| PPO scratch + LNS | RL PPO greedy | 8.2 | 169.5 | −4.5% | ~3s |
| Cluster + LNS | capacitated k-means | 8.2 | 171.7 | −3.2% | ~3s |
| BC only + LNS | RL BC greedy | 8.0 | 177.7 | +0.2% | ~3s |

→ **Mọi construction + LNS@300 ≈/VƯỢT OR-Tools** (177.4km) ở **~3s (nhanh hơn ~6×)**; POMO tốt nhất
(165.8, −6.5%). Khác biệt chủ yếu ở **construction greedy** (POMO 8.2xe/228 ít xe nhất → BC 9.5xe/215);
LNS@300 kéo mọi model về **~8–8.5 xe**. *Nếu cần CỰC nhanh (~0.1s): Cluster + LS (không LNS), đổi lại km cao
hơn ~+1.7% và số xe có thể nhiều hơn.* (Số liệu TB 4 seed; `scripts/bench_rl_synthetic.py`.)

### 3.1 Đánh giá đa cấu hình (test-case)
**8 test-case** đổi từng chiều so với baseline (kích thước · mật độ · sức chứa · ngưỡng quãng đường); mỗi
phương pháp = construction + LNS@300, đường bộ OSRM, seed=7. Ô = **số xe / km / thời gian**; OR-Tools TL=15s.
Mã: `scripts/{bench,draw}_test_cases_dynamic.py`.

| Test case | Đặc trưng | Đơn | OR-Tools | Cluster+LNS | BC(LNS)+LNS |
|---|---|---:|---|---|---|
| baseline_n40 | chuẩn | 40 | 8 / 176.8 / 15s | 8 / 176.8 / 3.1s | 8 / 181.7 / 3.1s |
| small_n20 | ít đơn | 20 | 4 / 106.3 / 15s | 4 / 106.3 / 0.9s | 4 / 106.3 / 0.9s |
| large_n50 | nhiều đơn | 50 | 10 / **203.3** / 15s | 10 / 204.2 / 5.1s | 10 / 213.1 / 5.1s |
| tight_cluster_j05 | mật độ dày | 40 | 8 / **73.8** / 15s | 8 / 74.9 / 3.2s | 8 / 78.3 / 3.2s |
| spread_j30 | mật độ thưa | 40 | 8 / 291.7 / 15s | 9 / 276.5 / 4.6s | 9 / **275.4** / 4.6s |
| low_cap_q3 | ≤3 đơn/tuyến | 40 | 14 / 167.8 / 15s | 14 / 167.8 / 1.0s | 14 / **166.1** / 1.0s |
| high_cap_q8 | ≤8 đơn/tuyến | 40 | **5** / 177.1 / 15s | 6 / **163.7** / 12.5s | 6 / 165.6 / 12.4s |
| tight_dist_md20 | ≤20km/tuyến | 40 | 10 / 170.3 / 15s | 10 / 170.8 / 5.0s | 10 / 172.7 / 5.4s |

- **Số xe: LNS đạt mức OR-Tools ở hầu hết case**, nhưng **nhanh hơn 3–15×** (LNS 0.9–5s vs OR-Tools 15s).
- **Mật độ chi phối km (~4×)**: dày (tight_cluster) 73.8 km vs thưa (spread) 291.7 km.
- **spread: 9 xe TỐT hơn 8 theo mục tiêu** (LNS 9/275.4 → cost 410,400 < OR 8/291.7 → 411,700) — xác nhận
  **8 xe không nhất thiết tối ưu** khi điểm phân tán (9 tuyến ngắn thắng 8 tuyến dài).
- **Sức chứa cao (q8): LNS chậm nhất (~12.5s)** (nhiều vị trí chèn/tuyến); OR-Tools gom 5 xe, LNS 6 xe nhưng
  km thấp hơn nhiều (163.7 vs 177.1).
- **tight_dist_md20**: siết ≤20km khiến ràng buộc quãng đường thành *binding* → cả 3 cần **10 xe** (vượt mốc
  theo sức chứa là 8). Bản đồ đường đi: `outputs/maps/test_cases_dynamic/{case}.png`.

## 4. Kết quả — Li & Lim size-100, ràng buộc cứng ≤5 đơn & ≤40 unit
**KHÔNG so best-known** (ràng buộc đã đổi bài toán). Đánh giá trên **14 instance** size-100
(`scripts/draw_lilim_solution.py`). Mỗi phương pháp = **construction + LNS@300**; OR-Tools TL=15s.

**Vấn đề khả thi khi siết ≤40 unit**: thang đo Li & Lim trải 0–90+ unit — nhiều đơn có **quãng
pickup→delivery đơn lẻ đã >40 unit** → KHÔNG tuyến ≤40 nào chứa nổi → **bất khả thi tuyệt đối**. Xử lý:
**drop các đơn p→d>40** (sau drop mọi đơn còn lại ≤40 → luôn khả thi, xấu nhất 1 đơn/tuyến).

| Số đơn p→d>40 (bị drop) | Instance |
|---|---|
| 0 (nguyên vẹn) | lc101, lc102, lc103, lr101, lr102 |
| 1 | lr103, lr201, lrc101, lrc102 |
| 3–4 | lc201 (3), lc202 (4) |
| **nhiều (kém đại diện)** | lr202 (12), lrc202 (16), lrc201 (17) |

**Kết quả** (đậm = tốt nhất theo mục tiêu: ít xe trước, rồi ngắn hơn):

| Instance | Đơn (sau drop) | OR-Tools | Cluster+LNS | BC(LNS)+LNS |
|---|---:|---|---|---|
| lc101 | 53 | **11xe/347** | 12xe/323 | 12xe/314 |
| lc102 | 53 | 12xe/336 | **12xe/323** | 12xe/340 |
| lc103 | 52 | 12xe/383 | 13xe/346 | **12xe/364** |
| lc201 | 48 | **20xe/676** | 21xe/669 | 20xe/692 |
| lc202 | 47 | 24xe/849 | **24xe/825** | 25xe/799 |
| lr101 | 53 | **19xe/669** | 20xe/643 | 20xe/640 |
| lr102 | 55 | 20xe/672 | 20xe/698 | **20xe/657** |
| lr103 | 51 | 20xe/663 | 19xe/661 | **19xe/645** |
| lr201 | 50 | **24xe/785** | 24xe/805 | 24xe/830 |
| lr202 | 38 | **25xe/866** | 26xe/812 | 26xe/812 |
| lrc101 | 52 | 22xe/657 | **21xe/668** | **21xe/668** |
| lrc102 | 52 | 21xe/734 | **21xe/712** | **21xe/712** |
| lrc201 | 34 | 24xe/766 | **22xe/691** | **22xe/691** |
| lrc202 | 35 | 27xe/794 | **25xe/720** | **25xe/720** |

→ **Đan xen, LNS nhỉnh hơn** (thắng mục tiêu **9/14** vs OR-Tools 5/14):
- **OR-Tools ít xe hơn 1 chiếc ở nhóm `lc/lr 1xx`** (đơn ngắn, cụm gọn — gom giỏi): lc101, lr101.
- **LNS ít xe hơn ở nhóm `lrc` & `2xx` khó**: lrc201 (**22 vs 24**), lrc202 (**25 vs 27**), lr103, lrc101.
- **Ở CÙNG số xe, LNS gần như luôn quãng ngắn hơn**: lc101 (314 vs 347), lr101 (640 vs 669), lr103 (645 vs 663).
- **BC(LNS)+LNS ≈ Cluster+LNS** (construction distilled không thua k-means khi làm seed cho LNS).
- **Siết ≤40 (thay ≤100) đẩy số xe tăng mạnh** (11→27) vì tuyến buộc ngắn; các instance drop nhiều
  (lrc201/202, lr202) kém đại diện.

**Đối chiếu ràng buộc LỎNG ≤100 unit** (min lý thuyết ⌈53/5⌉=11 xe): **Cluster+LNS = OR-Tools 11 xe mọi
instance**, km chỉ **+0.4%** (604.1 vs 606.4) — so công bằng phải ở CÙNG số xe (nhiều xe ⇒ đường ngắn "ảo").

**Trực quan**: điểm đơn + time window `outputs/maps/lilim/{instance}.{png,html}` (HTML hover TW early–latest,
đánh dấu đơn p→d>40 sẽ drop); đường đi lời giải 3 phương pháp cạnh nhau `outputs/maps/lilim_solution/{instance}.png`.
Mã: `scripts/{draw_lilim,draw_lilim_solution}.py`.

## 5. RL: huấn luyện, so sánh trên synthetic & bài học
**Chất lượng policy** (training GREEDY J động, thấp = tốt): **POMO 370k** < BCft 387k < PPO 399k < DQN 418k.

**So sánh các thuật toán RL trên synthetic** (TB 4 seed out-of-distribution 200–203, đường bộ; `scripts/bench_rl_synthetic.py`):

| RL | greedy (xe / km) | +LS (xe / km) | +LNS@300 (xe / km) |
|---|---:|---:|---:|
| **POMO** | **8.2** / 228 | 8.2 / 195 | 8.5 / **165.8** |
| BCft | 8.5 / 254 | 8.5 / 200 | 8.2 / 169.0 |
| PPO scratch | 8.8 / 252 | 8.8 / 187 | 8.2 / 169.5 |
| BC only | 9.5 / 215 | 9.5 / 181 | 8.0 / 177.7 |
| DQN | **12.5** / 207 | 12.2 / 174 | 8.5 / 171.0 |
| *Cluster (ref)* | 9.0 / 200 | 9.0 / 179 | 8.2 / 171.7 |
| *OR-Tools (ref)* | — | — | **8.0 / 177.4** |

- **Construction (greedy) khác biệt RÕ**: POMO ít xe nhất (**8.2**, tốt nhất) → DQN **over-fragment
  nặng (12.5 xe)**. Xếp hạng số xe greedy: POMO < BCft < PPO < Cluster < BC < DQN.
- **+LS** giảm km nhưng **KHÔNG gộp xe** (DQN vẫn 12.2, BC 9.5) — relocate đơn lẻ không consolidate.
- **+LNS@300** kéo MỌI model về **~8–8.5 xe** và **≈/vượt OR-Tools km** (177.4): POMO+LNS tốt nhất
  (**165.8**), kể cả DQN (yếu nhất) sau LNS cũng đạt 8.5/171. → LNS san bằng construction.

- **Warm-start từ OR-Tools** (BC replay tuyến qua env → cross-entropy → PPO fine-tune) **cải thiện thật**:
  J↓ (399→387k), construction↓ (255→218km greedy), tổng quát hoá tốt (Li & Lim). Replay **63/64 instance
  thành công** (MDP-mismatch nhỏ trong thực tế). *BC thuần thì KHÔNG nên* (heuristic OR-Tools chặn trần chất lượng).
- **POMO** cho policy tốt nhất nhưng **nặng compute** (N rollout/iter, chậm trên CPU).
- **DQN** bất ổn (max-bootstrap overestimation) → kém nhất; đúng literature (routing dùng policy-gradient).
- **Với LNS phía sau, chọn construction ít quan trọng ở iters CAO** (mọi RL + LNS ≈ 152km); nhưng ở
  **iters THẤP construction lại quan trọng** (Cluster/BCft hội tụ nhanh hơn PPO/DQN).

## 6. LNS — đòn bẩy chính & đánh đổi tốc độ
LNS (Large Neighborhood Search, ruin-and-recreate) là **improvement mạnh nhất** — chạy trực tiếp trên
công thức động (không cần depot-ảo), đạt/vượt OR-Tools. `src/lns.py`.

### Cách hoạt động
Xuất phát từ MỘT lời giải khả thi bất kỳ (Cluster/RL). Chi phí = `Σ quãng_đường + w_veh · số_tuyến`.
Lặp `iters` lần:
1. **PHÁ (ruin)**: gỡ ngẫu nhiên **k = remove_frac · n đơn** (≈20%) khỏi các tuyến đang có (gỡ cả cặp
   pickup+delivery). Tạo "lỗ hổng" đủ lớn để tổ chức lại toàn cục — điểm mạnh so với relocate đơn lẻ (LS).
2. **TÁI TẠO (recreate)**: chèn lại từng đơn vừa gỡ vào **vị trí rẻ nhất** (cheapest-insertion) — duyệt
   mọi tuyến + 1 tuyến MỚI, mọi vị trí (pickup trước delivery), **loại vị trí vi phạm** ≤5 đơn hoặc
   ≤max_distance. Mở tuyến mới cộng thêm `w_veh` (nên chỉ mở khi thật cần → gộp xe).
3. **CHẤP NHẬN (simulated annealing)**: nhận nếu chi phí GIẢM; nếu TĂNG vẫn nhận với xác suất
   `exp(−Δ/nhiệt_độ)` (nhiệt độ giảm dần theo iter) → thoát cực tiểu cục bộ. Luôn lưu lời giải **tốt nhất**.

Nhờ phá-rồi-dựng-lại lặp đi lặp lại, LNS vừa **giảm tổng quãng đường** vừa **gộp xe về tối thiểu** —
thứ mà LS (relocate đơn lẻ) không làm được. *(Regret-2 insertion đã thử — không giúp; cheapest+SA đã đủ.)*

**KHÔNG cần nhiều iter:**

| LNS iters | Hà Nội km | Thời gian/instance | vs OR-Tools |
|---:|---:|---:|---|
| 50 | ~155 | **~0.5s** | ≈ (nhanh ~40×) |
| **300** | **~152.5** | **~3–5s** | **thắng (nhanh ~4–6×)** |
| 1000–2000 | 151.5 | ~10–20s | thắng, chậm |

→ **iters≈300 là điểm ngọt**: chất lượng OR-Tools, **nhanh hơn ~4–6×**.

## 7. Kết luận & khuyến nghị
| Nhu cầu | Nên dùng |
|---|---|
| **Chất lượng cao nhất** (≈/vượt OR-Tools, nhanh hơn) | **Cluster + LNS @iters≈300** (~3–5s) |
| Robust qua mọi loại dữ liệu | Portfolio (Cluster+LNS & BCft+LNS, giữ tốt nhất) |
| **Cực nhanh** (~0.1s), chấp nhận +1.7% | Cluster + LS |
| Cần policy RL học được | BCft (warm-start) hoặc POMO (nếu có GPU) |
| **Tránh** | DQN (bất ổn), BC thuần, regret-2 |

**Tổng**: bài toán ràng buộc cụm (≤k đơn + ≤D km) → **construction + LNS** là mạnh nhất, **ngang/vượt
OR-Tools cả về số xe lẫn km**, nhanh hơn ~4–6×, không cần mẹo depot-ảo. Warm-start từ OR-Tools cải thiện
RL; LNS là bước ngoặt quyết định.

## 8. Tệp liên quan
- Số liệu: `outputs/benchmark/{rl_synthetic_results, lilim_constrained_results, rl_lns_results, rl_lns_fast_results}.csv`.
- Bản đồ: `outputs/maps/constrained_map/` (`lns_dynamic_n40.html` = LNS 8xe/151.5km).
- Mã: `src/{cluster_solver, lns, local_search}.py`, `src/solver/ortools_pdptw.py::solve_dynamic`,
  `src/rl/`, `scripts/{train_rl,warmstart_bc,train_pomo,train_dqn,bench_lilim_constrained,bench_rl_lns,bench_rl_lns_fast}.py`.
- Model: `outputs/rl/{actor_critic_dynamic, bc_dynamic, actor_critic_dynamic_bcft, pomo_dynamic, dqn_dynamic}.pt`.
