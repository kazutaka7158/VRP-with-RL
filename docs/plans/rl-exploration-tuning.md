# Kế hoạch: Tinh chỉnh khám phá cho RL (thoát local optimum / plateau)

## Context
Sau khi fix chuẩn hoá reward + lr decay, RL học tốt nhưng **plateau ~480k J**, cách OR-Tools **12%**.
Chẩn đoán: **hội tụ sớm vào local optimum do THIẾU KHÁM PHÁ** (policy nhọn dần → advantage của
hành động thay thế ≈ 0 → kẹt), *không phải saddle point* (saddle thường bị nhiễu SGD/entropy thoát).

## Đánh giá các kỹ thuật (ROI cho bài PDP reward-dày)
| Kỹ thuật | Đánh giá | Ưu tiên |
|---|---|---|
| **Tăng/anneal hệ số entropy** | Đúng thuốc: tăng khám phá, thoát local optimum. Rẻ. | ⭐⭐⭐ (làm trước — #1) |
| **Curriculum + đa kích thước (nhỏ/lớn)** | Học n nhỏ→lớn, tín hiệu dày, dễ tối ưu, tổng quát hoá tốt hơn | ⭐⭐⭐ |
| **Reward shaping (potential-based)** | Thế năng hướng tới điểm giao onboard; giữ nghiệm tối ưu | ⭐⭐ |
| **Intrinsic Curiosity (ICM)** | ROI THẤP: dành cho reward THƯA; bài ta reward DÀY → hoãn | ⭐ |

## #1 — Entropy (bước này)
1. **Log entropy trung bình** của policy mỗi mốc → kiểm chứng giả thuyết "entropy tụt về ~0".
2. **Anneal hệ số entropy** `c2`: cao đầu (khám phá) → thấp cuối (khai thác), tuyến tính
   `c2_start → c2_final` qua `iters`. Mặc định thí nghiệm: **0.05 → 0.005** (so với cũ cố định 0.01).
3. Hiện thực trong [src/rl/ppo.py](../../src/rl/ppo.py): `_loss` đã trả entropy; train() gom entropy
   + tính `cur_c2` theo iteration; CLI `--ent-coef`, `--ent-final` trong [scripts/train_rl.py](../../scripts/train_rl.py).

## Giao thức thí nghiệm
- **Giữ nguyên setting như lần trước**: pool road (n=40, v=8), lr 3e-4, cosine lr-decay, lambda_bal 1,
  1000 iters — **chỉ thêm entropy annealing**.
- **Smoke test** 3 iter xác nhận log entropy + anneal chạy đúng.
- **Train 1000 iter**, lưu `outputs/rl/actor_critic_road_entropy.pt`.
- **So sánh 3 chiều** trên cùng bộ instance pool road:
  1. Model mới (entropy) vs 2. Model cũ (decay, `actor_critic_road_decay.pt`) vs 3. OR-Tools (10s).
  - Chỉ số: quãng đường (km), gap% so OR-Tools, số xe, thời gian suy luận.
- **Lưu kết quả** CSV vào `outputs/benchmark/rl_entropy_vs_prev_ortools.csv`.

## Kỳ vọng / tiêu chí
- Entropy đầu cao rồi giảm; nếu **greedy J phá plateau < 480k** và **gap < 12%** → xác nhận
  chẩn đoán đúng, entropy giúp thoát local optimum. Nếu không cải thiện → chuyển sang curriculum + shaping.

## Bước sau (nếu #1 chưa đủ)
Curriculum (pool n=15/40/60, warm-start) → potential-based reward shaping → (cuối cùng) cân nhắc ICM.
Song song: edge-feature khoảng cách OSRM vào Actor; sơ đồ (xe, node) xen kẽ.
