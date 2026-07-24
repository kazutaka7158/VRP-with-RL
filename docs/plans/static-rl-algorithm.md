# Thuật toán RL cho MS-OPDP static (khoảng cách OSRM)

## 1. Bài toán & mục tiêu
Static Multi-start Open PDP: `m` xe (mỗi xe điểm xuất phát riêng `o_k`), `n` request cặp
`(p_r, d_r)` với nhu cầu `δ_r`, tải trọng `Q`. Khoảng cách `c_{ij}` = **ma trận OSRM đường bộ**
(bất đối xứng), tính một lần mỗi instance bằng `osrm_matrix(...)`.

Chi phí cần tối thiểu (khớp OR-Tools, có cân bằng mềm):
```
J = Σ_k L_k + λ · max_k L_k
```
`L_k` = tổng OSRM dọc tuyến xe `k` (tuyến MỞ, không tính quãng về); `λ` = `--span-coeff`.

## 2. MDP: xây dựng lời giải tuần tự
Lời giải được **dựng dần**: xử lý lần lượt từng xe; mỗi bước xe đang hoạt động chọn node kế.

- **State `s_t`**:
  - Tĩnh: đặc trưng mọi node `(x_i, y_i chuẩn hoá, loại ∈ {origin, pickup, delivery}, δ_i)`.
  - Động: xe đang hoạt động `k` (vị trí hiện tại `cur`, tải còn `Q − load`, độ dài `L_k` đã đi);
    trạng thái mỗi request (chưa lấy / đang trên xe `k` / đã giao); tập node đã thăm.
- **Action `a_t`** (cho xe `k` tại `cur`), chọn trong tập khả thi `F_t`:
  1. một **điểm lấy** `p_r` chưa phục vụ, với `load + δ_r ≤ Q`;
  2. một **điểm giao** `d_r` của request **đang ở trên xe `k`** (đảm bảo precedence);
  3. **đóng xe `k`** — chỉ khi `load = 0` (đã giao hết những gì đã lấy) → kích hoạt xe `k+1` tại `o_{k+1}`.
- **Mask khả thi**: loại mọi hành động vi phạm tải trọng / precedence / node đã thăm.
- **Transition**: xe `k` đi `cur → a_t`, cộng `L_k += c_{cur, a_t}` (OSRM), cập nhật tải & trạng thái.
- **Kết thúc**: mọi request đã giao (hoặc hết xe). Nếu còn request khi hết xe → phạt lớn (bất khả thi).
- **Reward**: thưa ở cuối — `r_T = −J = −(Σ_k L_k + λ·max_k L_k)`.
  (Có thể tách dày: `r_t = −c_{cur,a_t}` mỗi bước + terminal `−λ·max_k L_k`; cùng tổng return.)

## 3. Kiến trúc policy π_θ (encoder–decoder attention)
Theo Attention Model (Kool, van Hoof, Welling 2019), thích hợp đầu vào kích thước thay đổi.

- **Encoder** (một lần/instance): nhúng đặc trưng từng node → vài lớp **multi-head self-attention
  (Transformer)** → embedding node `h_i` (bất biến hoán vị). Graph embedding `h̄ = mean_i h_i`.
- **Decoder** (tự hồi quy): tại bước `t` tạo **context query** `q_t` từ
  `[h̄, h_cur, embedding xe k, tải còn]`; tính **attention kiểu con trỏ (pointer)** giữa `q_t`
  và `{h_j : j ∈ F_t}`, softmax (đã **mask** node bất khả thi) → `π_θ(a_t | s_t)`.
- **Đa xe**: xử lý xe tuần tự, **chia sẻ tham số** decoder; trạng thái xe đưa vào query.

*Ghi chú OSRM*: encoder dùng toạ độ (xấp xỉ hình học); **reward/`L_k` dùng đúng OSRM thật**.
Nâng cao: đưa `c_{ij}` OSRM làm bias attention (edge feature) nếu muốn sát đường bộ hơn.

## 4. Huấn luyện: REINFORCE + greedy rollout baseline (khuyến nghị cho static)
Baseline rollout ổn định, ít tham số hơn actor-critic, đã chứng minh tốt cho routing.

```
Khởi tạo policy θ; baseline θ_BL ← θ
Lặp mỗi epoch:
  Lấy batch instance từ generator (generate_hanoi_data), precompute OSRM matrix mỗi instance
  Với mỗi instance:
     π^s ~ p_θ            (giải mã LẤY MẪU)  → chi phí c^s = J(π^s)
     π^g = argmax p_{θ_BL} (giải mã THAM/greedy) → baseline b = J(π^g)
  loss = mean[ (c^s − b) · Σ_t log p_θ(a_t | s_t) ]     # advantage = c^s − b
  θ ← θ − α · ∇θ loss                                    # Adam
  Nếu θ tốt hơn θ_BL rõ rệt trên tập eval (t-test 1 phía): θ_BL ← θ
```
- Gradient: `∇θ E[J] = E[(J(π^s) − b) · ∇θ log p_θ(π^s)]`.
- **Cân bằng mềm** nằm trong `J` (số hạng `λ·max_k L_k`) → dùng **cùng `λ`** với OR-Tools để so công bằng.

**Thay thế: PPO** (actor-critic, critic ước lượng baseline) — ổn định khi thêm cửa sổ thời gian
/reward phức tạp, nhưng nặng hơn. Dùng chung interface; bắt đầu bằng REINFORCE+rollout.

## 5. Chi tiết thực hành
- **OSRM**: precompute + cache ma trận mỗi instance (đắt nếu gọi trong vòng lặp) → tính 1 lần khi sinh.
- **Chuẩn hoá**: scale toạ độ về hộp đơn vị; chuẩn hoá `L_k`/khoảng cách cho ổn định huấn luyện.
- **Phân phối instance**: `generate_hanoi_data` (đổi `num_pickup/num_delivery`, seed) → vô hạn episode;
  cố định `m`, `n`, `Q`, `λ` cho một chế độ huấn luyện.
- **Giải mã lúc suy luận**: greedy (nhanh) hoặc sampling/beam-search (chất lượng cao hơn).
- **Đánh giá**: cắm vào `benchmark/runner.py` qua `solver_fn(instance)->Solution`; so **RL vs
  OR-Tools** (`solve` với cùng `λ`, `--distance road`) về **gap chi phí** và **tốc độ suy luận**.

## 6. Thành phần & file (khi triển khai)
```
src/rl/
  encoder.py   # Transformer encoder cho node embedding
  decoder.py   # pointer/attention decoder + action masking (khả thi PDP)
  policy.py    # ghép encoder+decoder; rollout lấy mẫu & greedy
  reinforce.py # vòng huấn luyện REINFORCE + greedy-rollout baseline
  env_static.py# môi trường dựng lời giải tuần tự (state/mask/transition/reward theo mục 2)
  train.py, eval.py
```
Tái dùng: `Instance`/`osrm_matrix`, `generate_hanoi_data`, `solve()` (baseline), `benchmark`.

## 7. Verification (khi triển khai)
- Mask không bao giờ cho hành động vi phạm tải trọng/precedence; mọi episode kết thúc với đủ
  request được giao.
- Chi phí `J` do RL giảm dần qua epoch; RL đạt gap hợp lý so OR-Tools (`--distance road`, cùng `λ`),
  và **suy luận nhanh hơn** OR-Tools trên cùng instance.
