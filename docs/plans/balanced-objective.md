# Kế hoạch: Objective cân bằng tải (quãng đường + số đơn) với số tài xế tối thiểu

## Context (requirement đã phỏng vấn & chốt)
Đổi hàm mục tiêu để **cân bằng giữa các tài xế cả về quãng đường lẫn số đơn**, với **số tài xế
tối thiểu**. Các quyết định đã chốt:
- **Ràng buộc cứng mỗi xe**: số đơn ≤ `K_max` VÀ quãng đường ≤ `D_max` (giới hạn ca).
- **Kết hợp**: tổng có trọng số (weighted sum).
- **Đo mất cân bằng**: **độ lệch chuẩn** (std) — MƯỢT, tránh nhiễu của makespan (`max`) đã thấy khó hội tụ.
- **Ưu tiên**: **tổng quãng đường ngắn là CHÍNH**; cân bằng là phụ.

## Hàm mục tiêu (tối thiểu)
```
J = Σ_k L_k                         # (1) tổng quãng đường — CHÍNH (trọng số lớn nhất)
  + α · (số xe dùng)                # (2) tối thiểu số tài xế
  + β · std_k(L_k)                  # (3) cân bằng QUÃNG ĐƯỜNG (phụ, mượt)
  + γ · std_k(orders_k)             # (4) cân bằng SỐ ĐƠN (phụ, mượt)
ràng buộc cứng:  orders_k ≤ K_max ,  L_k ≤ D_max   ∀ xe k
```
- `α, β, γ` NHỎ so với số hạng (1) vì quãng đường là chính. Ràng buộc cứng `K_max` là thứ **ép
  dùng nhiều xe** (min xe ≈ ceil(n/K_max)); số hạng (2) đẩy về mức tối thiểu khả thi.
- Dùng **std** (không phải makespan) cho (3),(4) → gradient mượt, hội tụ ổn định hơn.

## Hiện thực trong RL (nhắm chính vào đây)
- **Env** [src/rl/env_static.py](../../src/rl/env_static.py):
  - Theo dõi `orders_k` (số đơn mỗi xe) và `L_k` (đã có).
  - **Mask cứng số đơn**: khi xe đang hoạt động đạt `K_max` đơn → cấm hành động "lấy" thêm.
  - `D_max`: cấm lấy nếu ước lượng vượt (hoặc phạt mềm ở terminal cho đơn giản, vòng đầu).
- **Reward**: `r_t = − Δ quãng đường` mỗi bước; **terminal** cộng
  `− α·(#xe) − β·std(L_k) − γ·std(orders_k)` (và − phạt vượt `D_max` nếu để mềm).
  → Vì std mượt + trọng số nhỏ, không tái diễn dao động như λ_bal·makespan.
- **CLI** [scripts/train_rl.py](../../scripts/train_rl.py): thêm `--max-orders K`, `--max-dist D`,
  `--w-veh α`, `--w-bal-dist β`, `--w-bal-orders γ` (mặc định α,β,γ nhỏ; distance weight = 1).

## OR-Tools (baseline, cho benchmark)
- Ràng buộc cứng: **Capacity dimension** cho số đơn (≤ K_max), **Distance dimension** (≤ D_max),
  `SetFixedCostOfAllVehicles` cho số xe.
- Hạn chế: **std/phương sai là phi tuyến → OR-Tools không tối ưu trực tiếp được**; xấp xỉ cân bằng
  bằng `SetGlobalSpanCostCoefficient` (makespan). Sẽ ghi rõ đây là điểm khác giữa RL (std) và OR-Tools (span).

## Tham số mặc định đề xuất (chỉnh được)
- `K_max` = 15 đơn/xe (n=40 → tối thiểu ~3 xe). `D_max` = tắt lúc đầu (hoặc rất lớn) rồi bật sau.
- `α` (số xe): vừa; `β`, `γ` (cân bằng): nhỏ (vì phụ). Tinh chỉnh theo tổng km so với độ cân bằng.

## Verification
1. Env: mask không bao giờ cho một xe nhận > `K_max` đơn; mọi đơn vẫn được phục vụ.
2. Train (setting tốt: edge-feature, lr 3e-4, cosine decay): greedy J giảm **mượt** (không dao động
   như λ_bal·makespan); số xe ≈ ceil(n/K_max).
3. So RL vs OR-Tools: tổng km (gap%), **std quãng đường**, **std số đơn**, số xe, thời gian suy luận —
   lưu CSV `outputs/benchmark/`.

## Ghi chú tương thích
- Actor edge-feature giữ nguyên (không đổi kiến trúc). Objective mới chỉ đổi **reward + env mask**.
- Giữ `lambda_bal` cũ (makespan) như một tuỳ chọn; thêm đường cân bằng-std mới song song.
