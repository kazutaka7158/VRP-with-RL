# Actor–Critic (PPO) dùng Transformer cho MS-OPDP static (OSRM)

Thay baseline greedy-rollout bằng **Critic học được** → giảm phương sai gradient, ổn định khi
reward/ràng buộc phức tạp. Actor = chính sách chọn node; Critic = ước lượng giá trị trạng thái.

Ký hiệu: `λ_bal` = trọng số cân bằng mềm (trong chi phí `J`); `λ_gae` = tham số GAE; `γ` = chiết khấu.

## 1. Trunk chung (Transformer encoder)
Một **encoder Transformer** nhúng các node → embedding `h_i` (dùng CHUNG cho Actor và Critic để
tiết kiệm và chia sẻ biểu diễn):
- Đầu vào mỗi node: `(x_i, y_i chuẩn hoá, loại∈{origin,pickup,delivery}, δ_i, [tw])`.
- Vài lớp multi-head self-attention → `h_i ∈ R^d`. Graph embedding `h̄ = mean_i h_i`.

**Context động** tại bước `t` (dùng cho cả hai đầu ra) tổng hợp trạng thái hiện tại:
```
z_t = W · [ h̄ , h_{cur} , e_veh(k) , (Q − load)/Q , mean_{i ∈ chưa phục vụ} h_i ]
```
với `h_cur` = embedding node xe đang đứng, `e_veh(k)` = embedding xe hoạt động. `z_t` mang **trạng
thái động** (node nào đã phục vụ, vị trí/tải xe) — cả Actor lẫn Critic đều cần thông tin này.

## 2. Actor  π_θ(a_t | s_t)
Decoder kiểu con trỏ (pointer/attention):
```
query q_t = Linear(z_t)
logit_j = C · tanh( q_t · k_j / √d )   với k_j = Linear(h_j),  j ∈ F_t (tập khả thi)
logit_j = −∞  nếu j ∉ F_t             (MASK tải trọng/precedence/đã thăm)
π_θ(a_t=j | s_t) = softmax_j(logit_j)
```
Actor xuất phân phối trên các node khả thi; mask đảm bảo mọi hành động hợp lệ.

## 3. Critic  V_φ(s_t)
Đầu giá trị (scalar) trên cùng context động:
```
V_φ(s_t) = MLP_φ( z_t )  ∈ R
```
Ước lượng **return kỳ vọng còn lại** từ `s_t` (tức ≈ −(chi phí còn lại)). Có thể:
- **Chia sẻ encoder** với Actor (khuyến nghị, 1 trunk) — cân trọng số loss để tránh nhiễu gradient; hoặc
- **Encoder riêng** cho Critic nếu thấy xung đột biểu diễn.

## 4. Reward, return, advantage
Dùng **reward dày** để Critic học tốt (thưa terminal khiến value khó học):
```
r_t = − c_{cur, a_t}            (quãng đường OSRM tăng thêm mỗi bước)
r_T += − λ_bal · max_k L_k      (phạt cân bằng mềm ở bước cuối)
```
Tổng return = −J. **GAE** cho advantage:
```
δ_t = r_t + γ·V_φ(s_{t+1}) − V_φ(s_t)
Â_t = Σ_{l≥0} (γ·λ_gae)^l · δ_{t+l}
return-to-go  Ĝ_t = Â_t + V_φ(s_t)     (mục tiêu hồi quy cho Critic)
```

## 5. Hàm mất mát PPO (huấn luyện ĐỒNG THỜI hai mạng)
```
ratio_t = π_θ(a_t|s_t) / π_{θ_old}(a_t|s_t)

L_actor  = − E_t[ min( ratio_t · Â_t , clip(ratio_t, 1−ε, 1+ε) · Â_t ) ]   (PPO-clip)
L_critic =   E_t[ ( V_φ(s_t) − Ĝ_t )^2 ]                                   (MSE giá trị)
L_entropy=   E_t[ H(π_θ(·|s_t)) ]                                          (khuyến khích khám phá)

L = L_actor + c1 · L_critic − c2 · L_entropy        (c1≈0.5, c2≈0.01)
```
Cập nhật `θ, φ` (và encoder chung) bằng Adam để **giảm `L`**. Chuẩn hoá `Â_t` theo batch.

## 6. Vòng huấn luyện (PPO)
```
Khởi tạo encoder ψ, actor θ, critic φ;  θ_old ← θ
Lặp mỗi iteration:
  # --- Thu thập (rollout) ---
  Lấy batch instance (generate_hanoi_data), precompute ma trận OSRM mỗi instance
  Với mỗi instance: chạy Actor (lấy mẫu) dựng lời giải, lưu (s_t, a_t, logπ_old, r_t, V_t)
  Tính Â_t (GAE) và Ĝ_t cho mọi bước
  # --- Tối ưu (K epoch, minibatch) ---
  for epoch in 1..K:            # K ≈ 3–10
     for minibatch of transitions:
        tính lại logπ_θ(a_t|s_t), V_φ(s_t), entropy
        L = L_actor + c1·L_critic − c2·L_entropy
        Adam step trên (ψ, θ, φ); clip norm gradient
  θ_old ← θ
```

## 7. Thực hành
- **Reward scaling**: chuẩn hoá quãng đường (chia hằng số) để value không quá lớn.
- **Advantage normalization** mỗi batch; **entropy coeff** giảm dần theo huấn luyện.
- **γ ≈ 0.99–1.0** (bài hữu hạn bước, có thể γ=1 với reward chuẩn hoá); **λ_gae ≈ 0.95**; **ε ≈ 0.2**.
- **Chia sẻ vs tách encoder**: bắt đầu chia sẻ (1 trunk) + `c1` vừa phải; nếu Critic kéo lệch Actor thì tách.
- **Mask** áp cho cả rollout lẫn lúc tính lại logπ (nếu không, ratio sai).
- `λ_bal` = cùng `--span-coeff` của OR-Tools để so công bằng; khoảng cách = OSRM (reward), toạ độ ở encoder.

## 8. So sánh với REINFORCE+rollout
| | REINFORCE + greedy rollout | Actor–Critic (PPO) |
|---|---|---|
| Baseline | rollout tham của policy cũ | **Critic học được** `V_φ` |
| Phương sai | trung bình | **thấp hơn** (GAE) |
| Ổn định | tốt cho bài dựng tuyến thuần | tốt hơn khi reward/ràng buộc phức tạp |
| Chi phí | 2× forward (sample+greedy) | rollout + K epoch cập nhật |

## 9. File (khi triển khai)
```
src/rl/
  encoder.py     # Transformer trunk (dùng chung)
  actor.py       # pointer decoder + masking -> π_θ
  critic.py      # value head V_φ trên context động
  ppo.py         # GAE + PPO-clip, tối ưu đồng thời θ,φ
  env_static.py  # môi trường dựng lời giải (state/mask/transition/reward)
  train.py, eval.py
```
Tái dùng: `Instance`/`osrm_matrix`, `generate_hanoi_data`, `solve()` (baseline), `benchmark`.
