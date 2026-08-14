# Báo cáo: So sánh OR-Tools và các phương pháp RL cho MS-OPDP (± Time Window)

## 1. Mục tiêu
So sánh **chất lượng lời giải**, **mức tôn trọng cửa sổ thời gian** và **tốc độ suy luận** giữa
baseline **OR-Tools** (cổ điển) và các mô hình **RL (Actor-Critic Transformer + PPO)** đã phát triển,
trên bài toán **Multi-start Open PDP** với khoảng cách **đường bộ OSRM**, cho **hai tác vụ**:
không time window và có time window.

## 2. Bài toán & dữ liệu đánh giá
- **Bài toán**: MS-OPDP — mỗi xe có điểm xuất phát riêng, tuyến mở (không quay về), mỗi đơn là cặp
  pickup→delivery (precedence + cùng xe), ràng buộc tải trọng. Xem `docs/problem-definition.md`.
- **Instance đánh giá chuẩn**: **`instance_n40_v8`** (seed=100) — synthetic Hà Nội **40 đơn, 8 tài xế**,
  ma trận **đường bộ OSRM**. Dữ liệu đã **lọc vùng nước** (không còn điểm rơi xuống Hồ Tây / sông Hồng).
  Bản đồ gốc (đơn + tài xế, chưa route): `outputs/maps/land_constrained/instance_n40_v8.html`.
- **Hai tác vụ**:
  - **Không TW**: chỉ tối thiểu quãng đường / cân bằng tải.
  - **Có TW**: thêm cửa sổ thời gian giao hàng (deadline 180 phút sau khi mở cửa sổ pickup).
- **Thước đo**: tổng quãng đường (km), **tổng độ trễ (phút)**, số xe dùng, **thời gian suy luận**.
- **Bản đồ lời giải** (bám đường OSRM, di chuột hiện TW): `outputs/maps/land_constrained/no_tw/`
  và `outputs/maps/land_constrained/tw/`.

## 3. Mô tả các phương pháp

### 3.1 OR-Tools (cổ điển, baseline)
- **PCI — Parallel Cheapest Insertion** (*construction*): lặp chèn node vào vị trí làm **tăng chi phí
  ít nhất**, dựng nhiều tuyến song song; dừng ngay sau lời giải khả thi đầu tiên (cờ `solution_limit=1`).
- **GLS — Guided Local Search** (*improvement*): từ lời giải PCI, chạy các toán tử local search
  (2-opt, or-opt, relocate) với **phạt có hướng** để thoát cực tiểu cục bộ, đến hết ngân sách thời gian.
  Đây là baseline "chuẩn vàng". Ràng buộc TW là **cứng** (`Time` dimension + `SetRange` → không vi phạm).

### 3.2 RL — kiến trúc Actor-Critic Transformer + PPO

Lời giải được **dựng tuần tự**: mỗi bước, xe đang hoạt động chọn một điểm lấy khả thi, một điểm giao
của đơn đang trên xe, hoặc "**đóng xe**" (sang xe kế). Bài toán được mô hình như MDP; **Actor** (chính
sách π_θ) sinh hành động, **Critic** (hàm giá trị V_φ) làm baseline. Cả hai **dùng chung một trunk**:

- **Encoder Transformer** ([src/rl/encoder.py](../../src/rl/encoder.py)): mỗi node có vector đặc trưng
  (toạ độ chuẩn hoá, loại node one-hot, nhu cầu, toạ độ node ghép cặp, cửa sổ thời gian). Qua `Linear`
  → **2 lớp self-attention** (4 heads, ff=4d) → embedding `h_i` (d=64) cho từng node. Self-attention
  cho mỗi node "thấy" toàn bộ các node khác. **Không phụ thuộc số lượng node** → cùng model chạy được
  ở n/v khác lúc train.
- **Context động** `z` (mỗi bước decode): ghép `[graph_mean, h_cur, h_veh, pending_mean, load_frac]`
  — lần lượt là embedding trung bình toàn đồ thị, node hiện tại, node xuất phát xe đang chạy, trung
  bình các node **còn phải phục vụ**, và tỉ lệ chỗ trống còn lại. `z` tóm tắt "đang ở đâu, còn gì, xe nào".

#### 3.2.1 Mô hình Actor (chính sách π_θ) — [src/rl/actor.py](../../src/rl/actor.py)
Nhiệm vụ: từ trạng thái hiện tại, xuất **phân phối xác suất** trên tập hành động (mỗi node + "đóng xe").
Cơ chế **pointer/attention** (kiểu con trỏ chỉ vào node):
1. Từ context `z` → **query** `q = W_q(z)`; từ embedding node → **key** `k_i = W_k(h_i)`.
2. **Điểm tương hợp** (attention): `comp_i = C·tanh( (q·k_i)/√d )` — độ "hợp" giữa trạng thái và node i
   (`C=10` là hệ số clip giữ logit ổn định).
3. **Cộng edge-feature** (điểm khác biệt then chốt, xem 3.3): `dist_term_i = MLP(cự_ly_tới_i)`,
   `tw_term_i = MLP(slack_thời_gian_tới_i)`. → `logit_i = comp_i + dist_term_i + tw_term_i`.
4. **Logit "đóng xe"**: `W_close(z)`. Ghép vào vector logit `(N+1)`.
5. **Mask hành động bất khả thi** (đặt logit = −∞): node đã phục vụ, vượt tải trọng, vượt trần
   `max_orders`, đóng xe khi chưa đủ điều kiện… ⇒ đảm bảo lời giải **luôn hợp lệ** (precedence + same-vehicle).
6. **Softmax** → phân phối; lúc train **lấy mẫu**, lúc suy luận **greedy (argmax)** hoặc sampling.

Ý nghĩa output: xác suất chọn từng điểm lấy/giao khả thi hoặc kết thúc tuyến của xe hiện tại.

#### 3.2.2 Mô hình Critic (hàm giá trị V_φ) — [src/rl/critic.py](../../src/rl/critic.py)
Nhiệm vụ: ước lượng **tổng reward kỳ vọng còn lại** `V(s_t)` từ trạng thái hiện tại (không sinh hành động).
- Dùng **cùng context động** `z` như Actor (chung trunk encoder), qua một **MLP** `(4d+1 → d → 1)` → `V`.
- **Vai trò**: làm **baseline** trong PPO — advantage `A_t = return_t − V(s_t)` (qua GAE) giảm **phương
  sai** của gradient chính sách, giúp học ổn định và nhanh hơn. **Chỉ dùng lúc train**, bỏ khi suy luận.
- **Lưu ý kỹ thuật**: vì chia sẻ encoder với Actor, nếu `V` khớp kém thì **critic loss bùng nổ có thể
  lấn át** gradient của Actor qua trunk chung → đây chính là lý do phải **chuẩn hoá reward** (xem 3.3).

*Ba biến thể `ppo_edge` / `ppo_balanced` / `RL v2` dùng **CHUNG kiến trúc trên**, chỉ khác **hàm mục
tiêu lúc huấn luyện** (Mục 4.1) → sinh ra "tính cách" khác nhau.*

### 3.3 Các kỹ thuật phát triển thêm (giải thích chi tiết)

**(a) Edge-feature — đóng góp LỚN NHẤT cho chất lượng.**
Vấn đề: Actor gốc chỉ thấy toạ độ node (qua embedding), **không trực tiếp biết cự ly đường bộ** từ vị
trí hiện tại tới ứng viên → chính sách *distance-agnostic*, kẹt plateau. Giải pháp: đưa **cự ly OSRM**
(hàng `dist_row` từ node hiện tại) và **slack thời gian TW** (`b_j − giờ_đến_dự_kiến`) qua hai MLP nhỏ
`(1→8→1)` rồi **cộng thẳng vào logit** mỗi node. Chính sách "nhìn" được đường bộ và deadline khi chọn.
Kết quả: gap **12%→4.5%** (bản không-TW) — bước nhảy lớn nhất.

**(b) Xử lý Time Window mềm.**
Env giữ **đồng hồ cho mỗi xe**: khi đi cạnh `i→j`, `arrival = time + service_i + dist_ij·phút/mét`;
đến **sớm thì chờ** tới cận dưới `a_j`, đến **muộn** cộng độ trễ `max(0, arrival − b_j)`. Trễ được
phạt **theo TỪNG BƯỚC** (không gộp cuối episode) → **credit assignment** đúng bước gây trễ, học tốt hơn.
Ngoài ra cửa sổ `[a,b]` vào **node-feature** và slack vào **edge-feature** (mục a) để policy né trễ.
TW là **mềm** (phạt) khác OR-Tools **cứng** (loại nghiệm vi phạm).

**(c) Local-search hậu xử lý — [src/local_search.py](../../src/local_search.py) (tự phát triển).**
Toán tử **relocate cặp pickup→delivery**: gỡ cả `p` và `d` của một đơn ra khỏi tuyến hiện tại, thử
**chèn lại** ở mọi vị trí `(xe, i, j)` với `i<j` (pickup trước delivery). Việc chèn cặp cùng một tuyến,
p trước d ⇒ **tự động** thoả precedence + same-vehicle; có kiểm tra **capacity** và **max_orders**.
Chấp nhận nước đi nếu giảm chi phí `dist + w_late·trễ`; lặp đến khi không cải thiện. Độ phức tạp nhỏ
(~vài chục nghìn phép/lượt) → **~0.5s**. Vai trò tương tự GLS của OR-Tools nhưng chạy trên output RL:
đưa gap **+19% → ≈0**. Núm `w_late` (mét/phút-trễ) đánh đổi km ↔ đúng giờ, **chỉnh lúc suy luận**.

**(d) Sampling best-of-N.**
Greedy (argmax) có thể **kẹt** ở local optimum của bộ giải mã. Lấy **N lời giải ngẫu nhiên** (sample
theo phân phối Actor), **giữ tốt nhất** theo `env.cost()` thật. Cải thiện ~3–8% km, đổi lấy N lần thời
gian (vẫn ~0.3s). Cờ `--samples`. *Hạn chế:* `env.cost()` bị quãng đường (mét) áp đảo nên best-of-N ưu
tiên km hơn đúng giờ — muốn giữ đúng giờ cần tăng trọng số trễ trong tiêu chí chọn.

**(e) Ổn định huấn luyện.**
- **Chuẩn hoá reward** (chia theo **EMA std** của return mỗi episode): đưa critic loss & GAE về O(1),
  **chống critic loss bùng nổ** lấn át Actor qua encoder chung — thiếu bước này model **không học** (J phẳng).
- **lr cosine decay** (về 5%): **triệt tiêu dao động** cuối chặng, hạ đáy đều.
- *(Negative result)* Tăng **entropy** để "khám phá thêm" làm **tệ hơn** → plateau do kiến trúc, không do khám phá.

## 4. Cấu hình huấn luyện

**Chung** (mọi model): encoder Transformer `d_model=64`; PPO `γ=1.0, λ_GAE=0.95, clip ε=0.2,
c1(critic)=0.5, c2(entropy)=0.01`; `lr=1e-4` + **cosine decay** về 5%; `epochs=3`,
`16 instance/iter`, `2000 iter`; **reward normalization** (EMA std). Pool 128 instance synthetic
Hà Nội, đường bộ OSRM.

| Model | Pool (tác vụ) | Cờ objective đặc thù | GREEDY J (đầu → cuối) |
|---|---|---|---|
| `ppo_edge` | `pool_road` (không TW) | `--lambda-bal 1` | 1.07M → 437k |
| `ppo_balanced` | `pool_road` (không TW) | `--lambda-bal 0 --max-orders 12 --w-bal-dist 1 --w-bal-orders 200` | 496k → 269k |
| `RL v2` | `pool_road_tw` (TW, deadline 180′) | `--use-tw --speed 25 --w-late 30 --max-orders 6 --w-bal-orders 200 --lambda-bal 0` | 613k → 341k |

Lệnh mẫu:
```bash
uv run python scripts/train_rl.py --pool data/rl/pool_road      --iters 2000 --lambda-bal 1
uv run python scripts/train_rl.py --pool data/rl/pool_road      --iters 2000 --lambda-bal 0 \
    --max-orders 12 --w-bal-dist 1 --w-bal-orders 200
uv run python scripts/train_rl.py --pool data/rl/pool_road_tw   --iters 2000 --use-tw --speed 25 \
    --w-late 30 --max-orders 6 --w-bal-orders 200 --lambda-bal 0
```

### 4.1 Ý nghĩa các tham số objective
Hàm mục tiêu (tối thiểu, đơn vị gốc là **mét**) môi trường RL dùng ([src/rl/env_static.py](../../src/rl/env_static.py)):

```
J = Σ_k L_k                        # (1) tổng quãng đường tất cả xe — mục tiêu CHÍNH
  + lambda_bal · max_k L_k         # (2) phạt makespan (tuyến dài nhất)
  + w_bal_dist  · std_k(L_k)       # (3) phạt lệch quãng đường giữa các xe
  + w_bal_orders· std_k(orders_k)  # (4) phạt lệch số đơn giữa các xe
  + w_late      · Σ độ_trễ         # (5) phạt trễ hạn (chỉ khi có TW)
  s.t.  orders_k ≤ max_orders      # ràng buộc CỨNG: trần số đơn mỗi xe
```

| Tham số | Ý nghĩa | Đơn vị / hiệu ứng |
|---|---|---|
| `--lambda-bal` (λ_bal) | Trọng số phạt **makespan** = tuyến dài nhất `max_k L_k`. Cân bằng tải kiểu "gay gắt". | Hệ số nhân lên mét. Cao → ép tuyến dài nhất ngắn lại, nhưng **nhiễu, khó hội tụ** bằng policy-gradient → thường đặt 0, dùng std thay thế. |
| `--max-orders` (K_max) | **Trần cứng** số đơn mỗi xe (không phải phạt — là *mask* hành động). | Ép chia tối thiểu `ceil(n/K_max)` xe → chống dồn hết vào 1 xe. Nếu `m·K_max < n` (vô nghiệm) thì tự bỏ trần. |
| `--w-bal-dist` | Trọng số phạt **std (độ lệch chuẩn) quãng đường** giữa các xe đang dùng. | Cân bằng **mượt** hơn makespan (phạt cả phân bố, không chỉ đỉnh). Cao → các xe đi quãng đường đều nhau hơn (đánh đổi tổng km). |
| `--w-bal-orders` | Trọng số phạt **std số đơn** giữa các xe đang dùng. | Mét / (đơn-std): quy đổi 1 đơn-vị-lệch-số-đơn ra mét. Cao → các xe nhận số đơn đều nhau hơn. |
| `--w-late` | Trọng số phạt **tổng độ trễ** so cửa sổ TW. | **Mét / phút-trễ**: "giá" 1 phút trễ quy ra mét. Cao → ưu tiên đúng giờ (đánh đổi km). |
| `--use-tw` / `--speed` | Bật xử lý TW; `speed` (km/h) quy đổi quãng đường → thời gian di chuyển cho đồng hồ mỗi xe. | `use_tw` off → bỏ qua (5) và cửa sổ thời gian. |
| `--dist-scale` | Chia quãng đường khi tính **reward** (chuẩn hoá). | **Không đổi lời giải tối ưu** — chỉ giữ reward về O(1) cho ổn định huấn luyện. |

Nhờ đó mỗi model có "tính cách" khác nhau: `ppo_edge` (chỉ (1)+(2) nhẹ) → gom ít xe, km ngắn;
`ppo_balanced` ((3)+(4)+trần) → trải đều nhiều xe; `RL v2` ((4)+(5)+trần) → tôn trọng TW.
**Lưu ý phân biệt** `w_late` lúc **train** (định hình reward học policy) với `w_late` của
**local-search** lúc suy luận (tiêu chí chấp nhận nước đi) — hai núm độc lập.

## 5. Bảng so sánh — TÁC VỤ KHÔNG TIME WINDOW (`instance_n40_v8`)

| Phương pháp | Hàm mục tiêu | Km | Xe | Inference | Tăng tốc |
|---|---|---:|---:|---:|---:|
| **OR-Tools PCI** (khởi tạo) | dist + span | 176.7 | 6/8 | 0.17s | ~180× |
| **OR-Tools PCI+GLS** (30s) | dist + span(makespan) | 208.6 | 8/8 | 30.0s | 1× |
| `ppo_edge` | distance (edge-feat) | 237.0 | **2/8** | **0.035s** | ~860× |
| `ppo_balanced` | std(km,đơn) + cap 12 | 224.3 | 4/8 | 0.057s | ~530× |

- **Mỗi phương pháp tối ưu mục tiêu khác nhau** nên km không so trực tiếp: `ppo_edge` gom **2 xe**
  (tối thiểu km/xe, mất cân bằng), `ppo_balanced` trải **4 xe** (nhờ cap + std) — đúng bản chất 2 objective.
- **PCI có km thấp nhất (176.7) nhưng KHÔNG phải tốt nhất**: objective gồm `span·makespan`; PCI dừng
  ở lời giải ít xe (6) tổng đường ngắn nhưng **mất cân bằng**, còn GLS **đánh đổi tăng km để cân bằng**
  (8 xe, tuyến dài nhất ngắn lại). Bản đồ: `outputs/maps/land_constrained/no_tw/`.

## 6. Bảng so sánh — TÁC VỤ CÓ TIME WINDOW (`instance_n40_v8`, deadline 180′)

Baseline gap = **OR-Tools PCI+GLS**.

| Phương pháp | Km | Gap vs GLS | Trễ (phút) | Xe | Inference | Tăng tốc |
|---|---:|---:|---:|---:|---:|---:|
| **OR-Tools PCI** (TW cứng) | 215.0 | −6.8% | **0** | 6/8 | 0.15s | ~200× |
| **OR-Tools PCI+GLS** (30s) | 230.8 | — (base) | **0** | 8/8 | 30.0s | 1× |
| **`ppo_ls_w100`** (RL v2 + LS) | 226.2 | −2.0% | 1 | 8/8 | 0.66s | ~45× |
| **`ppo_ls_w300`** (RL v2 + LS) | **224.3** | **−2.8%** | 1 | 8/8 | 0.59s | ~51× |

- **RL v2 + local-search THẮNG OR-Tools PCI+GLS** (`ppo_ls_w300`: 224.3 km vs 230.8 km) với **≈0 trễ**,
  ở **~50× tốc độ**. Chỉ kém OR-Tools PCI (215.0 km — cũng 0 trễ, nhưng ít xe hơn).
- `w100` vs `w300`: cùng ≈1 phút trễ trên instance này; `w300` km thấp hơn chút (ưu tiên đúng giờ
  vẫn cắt được đường). Bản đồ: `outputs/maps/land_constrained/tw/`.
- **RL greedy thuần (chưa LS) yếu hơn nhiều** — xem Mục 7: chính local-search đóng gap.

## 7. Phân tích & nhận xét

### 7.1 Vì sao RL cần local-search (gốc rễ gap)
Đo trên tác vụ TW cho thấy **GLS chỉ cải thiện PCI ~1%** → sức mạnh OR-Tools nằm ở **construction**
(cheapest-insertion toàn cục), còn RL dựng tuyến **tuần tự từng-xe**, tham lam, không sửa lại → construction
yếu hơn. RL v2 greedy đơn thuần lệch **+19%** và trễ **~560 phút**. Thêm một pha **local-search nhẹ**
(relocate cặp p→d) đưa chất lượng lên **đạt/vượt OR-Tools** ở ~50–60× tốc độ. Đây là mô hình lai ghép
**neural construction + classical improvement**.

### 7.2 Km một mình gây HIỂU NHẦM cho bài TW
Bản RL không xử lý TW có thể có km thấp **nhưng phớt lờ cửa sổ thời gian** (trễ hàng nghìn phút). Ba
cải tiến của RL v2 (phạt trễ **theo từng bước**, **rescale** edge-feature TW ÷120′, **bỏ** λ_bal·makespan)
giảm trễ **~11×**, đổi lấy chút km — mới là hành vi ĐÚNG. **Luôn báo cáo cùng lúc km + độ trễ.**

### 7.3 Tiến hoá phương pháp RL (bài học)
| Bước | Thay đổi | Kết quả |
|---|---|---|
| 0 | Chưa chuẩn hoá reward | **Không học** (critic loss bùng nổ lấn át actor) |
| 1 | Chuẩn hoá reward (EMA std) | Bắt đầu học; J giảm ~49% |
| 2 | + lr cosine decay | Triệt tiêu dao động cuối chặng |
| 3 | + tăng entropy | **Tệ hơn** — *negative result*: plateau KHÔNG do thiếu khám phá |
| 4 | + **edge-feature cự ly OSRM** | **Bước nhảy lớn nhất** (gap 12%→4.5%): policy "nhìn" được đường bộ |
| 5 | Objective **std + cap** | Đa xe, cân bằng (đánh đổi km) |
| 6 | **Local-search hậu xử lý** | Đóng gap về OR-Tools (đạt/vượt, ~50× nhanh hơn) |

- **Nút thắt plateau là KIẾN TRÚC, không phải khám phá** (tăng entropy làm tệ hơn).
- **Makespan (`max`) khó tối ưu bằng policy-gradient**; **std (phương sai)** cho đường cong giảm mượt hơn.
- **Cân bằng cần ràng buộc cứng**: trần số đơn/xe (`max_orders`) ép chia xe, rồi std cân bằng giữa các xe.

## 8. Kiểm chứng trên benchmark chuẩn Li & Lim PDPTW

Ngoài dữ liệu synthetic, đánh giá thêm trên bộ **Li & Lim PDPTW** (size 100) — chuẩn kinh điển có
**lời giải best-known công bố** (nguồn SINTEF / `zhu-he/pdptw-data`). Script: `scripts/bench_lilim.py`;
báo cáo chi tiết: `outputs/benchmark/lilim_report.md`.

### 8.1 Ép bài toán về đúng dạng Li & Lim
Li & Lim khác công thức MS-OPDP (single-depot, tuyến **đóng**, TW **cứng**, khoảng cách Euclid). Nhưng
**MS-OPDP là tổng quát hoá của Li & Lim** nên chỉ cần *thu hẹp*:
- **Multi-start → single-depot**: mọi xe dùng chung 1 điểm xuất phát (depot node 0).
- **Mở → đóng**: cộng leg quay **về depot** vào quãng đường + kiểm TW tại depot
  (thêm `closed` cho [src/local_search.py](../../src/local_search.py)).
- **TW cứng**: `w_late` cực lớn (1e4) để local-search **ép về khả thi**; đồng hồ TW = khoảng cách Euclid.

Nhờ đó **cùng bộ công cụ** (RL v2 dựng khởi tạo + local-search) chạy được, **không train lại**.

### 8.2 Kết quả (14 instance size 100 — gap% TB vs best-known; bảng đầy đủ: `outputs/benchmark/lilim_report.md`)

| Phương pháp | Gap TB (khả thi) | #khả thi / tổng |
|---|---:|---:|
| OR-Tools GLS (15s) | +46.3% | 13/14 |
| RL greedy + LS | +9.5% | 14/14 |
| **RL best-of4 + LS** (sampling) | **+5.3%** | **14/14** |

Một số instance tiêu biểu (gap% — số xe):

| Instance | best-known | OR-Tools GLS | RL greedy+LS | **RL best-of4+LS** |
|---|---|---:|---:|---:|
| lc101 | 10 / 829 | +67.2% (16) | −0.0% (10) | **−0.0%** (10) |
| lc201 | 3 / 592 | +120.2% (10) | +0.0% (3) | **+0.0%** (3) |
| lr103 | 13 / 1293 | +25.3% (17) | +7.1% (15) | **+2.5%** (13) |
| lr201 | 4 / 1253 | +26.9% (13) | +14.8% (7) | **+4.8%** (6) |
| lrc101 | 14 / 1709 | +17.7% (19) | +11.3% (18) | **+3.0%** (16) |

### 8.3 Cải thiện RL & nhận xét
- **Sampling (best-of-N) là cải thiện chính** (không train lại): lấy N construction (1 greedy + N−1
  ngẫu nhiên), LS mỗi cái, **giữ tốt nhất theo (khả thi → ít xe → ngắn)**. Giảm gap TB **+9.5% → +5.3%**
  và **hạ số xe** về sát best-known (vd lrc101 18→16, lr103 15→13, lr201 7→6).
- **RL best-of4 + LS vượt trội OR-Tools** (+5.3% vs +46.3%) và **khả thi 14/14**; đạt **≈ best-known**
  trên clustered (lc), thu hẹp mạnh trên random/mixed (lr/lrc).
- **Caveat đọc gap**: best-known tối thiểu **số xe TRƯỚC** rồi quãng đường. Gap **âm** (vd lc103 −20%)
  đến từ việc **dùng nhiều xe hơn** best-known (đánh đổi xe↔đường), không phải "tốt hơn" theo Li & Lim.
- **Hướng cải thiện thêm (đã code, cần tối ưu)**: `reduce_vehicles` (dồn tuyến nhỏ để bỏ xe) — hiện
  chậm trên class-2 (tuyến dài, kiểm TW O(L³)); cần feasibility incremental. Và train model RL **trực
  tiếp** trên instance kiểu Li & Lim (in-distribution) để construction mạnh hơn.
- **Caveat công bằng**: OR-Tools dùng **cấu hình MS-OPDP mặc định** (chưa tinh chỉnh min-vehicle);
  RL+LS cũng **transfer** (không train trên Li & Lim). So sánh *out-of-the-box*.

## 9. Kết luận & khuyến nghị
- **Có TW**: dùng **RL v2 + local-search** (`ppo_ls_w300`) — **đạt/vượt OR-Tools GLS, ≈0 trễ, nhanh ~50×**.
  Muốn đúng giờ tuyệt đối và tối ưu chuẩn vàng: OR-Tools TW cứng. Núm vặn `w_late` (LS) đánh đổi km ↔ trễ,
  chỉnh **ngay lúc suy luận, không cần train lại**.
- **Không TW**: chọn RL theo nhu cầu — `ppo_edge` (ngắn, ít xe) hay `ppo_balanced` (đa xe, cân bằng);
  OR-Tools GLS khi cần tối ưu chuẩn + cân bằng tải.
- **Tốc độ là ưu thế cốt lõi của RL**: greedy ~0.03–0.06s, RL+LS ~0.5–0.7s, so với OR-Tools 30s.
- **Tổng quát hoá mạnh**: cùng bộ công cụ (transfer, không train lại) đạt **≈ best-known** trên
  benchmark chuẩn **Li & Lim** (Mục 8) — chứng tỏ pipeline không chỉ hợp dữ liệu synthetic.
- **Hướng nghiên cứu tiếp** (để ngỏ): đổi paradigm dựng tuyến (insertion-based), POMO baseline / model lớn hơn.

## 10. Tệp liên quan
- **Số liệu**: `outputs/benchmark/all_methods_comparison.csv`, `test_cases_report.md`,
  `test_cases_results.csv`, `lilim_report.md`, `lilim_results.csv`.
- **Bản đồ**: `outputs/maps/land_constrained/instance_n40_v8.html` (instance),
  `.../no_tw/` và `.../tw/` (lời giải 4 phương pháp mỗi tác vụ).
- **Mã**: `src/solver/ortools_pdptw.py` (PCI/GLS/TW), `src/rl/` (encoder/actor/critic/ppo/env),
  `src/local_search.py` (local-search + closed), `src/benchmark/lilim.py` (Li & Lim loader).
  Scripts: `train_rl.py`, `solve_rl.py`, `draw_land_constrained.py`, `bench_lilim.py`.
- **Thiết kế**: `docs/plans/actor-critic-transformer.md`, `static-rl-algorithm.md`,
  `rl-exploration-tuning.md`, `balanced-objective.md`, `time-windows.md`.
