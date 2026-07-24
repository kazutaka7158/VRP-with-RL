# Kế hoạch: Dynamic Multi-start Open PDP giải bằng RL

## Context
Bài hiện tại (MS-OPDP static): vị trí tài xế `o_k` **cố định biết trước**, toàn bộ đơn biết
trước, giải **một lần offline** bằng OR-Tools. Ta muốn chuyển sang **động**:
- **Vị trí tài xế không biết trước**: mỗi episode khởi tạo ngẫu nhiên (chính sách phải tổng
  quát, không tối ưu cho một cấu hình cố định); vị trí sau đó **tiến hoá theo quyết định**.
- **Đơn cập nhật theo timestep**: yêu cầu **đến dần** (release time), tại thời điểm `t` chỉ biết
  các đơn đã xuất hiện.

→ Đây là **Dynamic / Online Pickup-and-Delivery Problem (DPDP)**: ra quyết định tuần tự dưới
bất định về tương lai. OR-Tools chỉ giải được kiểu **re-optimize từng đợt** (myopic, chậm); RL
học **chính sách điều phối** nhanh, biết **đón đầu** nhu cầu tương lai.

## Phân tích: static đổi thành dynamic ở đâu
| Yếu tố | Static MS-OPDP | Dynamic (DPDP) |
|---|---|---|
| Vị trí tài xế | input cố định | trạng thái tiến hoá; khởi tạo ngẫu nhiên mỗi episode |
| Tập đơn | biết hết từ đầu | đến dần theo `release_time` |
| Lời giải | tuyến tĩnh, 1 lần | **chính sách** ra quyết định tại mỗi mốc |
| Bất định tương lai | không | có (đơn tương lai chưa biết) |
| Thước đo | quãng đường | quãng đường + trễ hẹn + tỉ lệ phục vụ + tốc độ quyết định |

## Phát biểu MDP
- **Mốc quyết định (epoch)**: hướng *event-driven* — khi có đơn mới đến HOẶC một xe rảnh
  (đến node kế). (Phương án đơn giản hơn: bước thời gian cố định `Δt`.)
- **Trạng thái `s_t`**:
  - thời gian `t`;
  - mỗi xe: vị trí hiện tại, tải hiện tại, sức chứa còn, mục tiêu đang tới, đang rảnh?;
  - mỗi đơn đã lộ: toạ độ lấy/giao, `δ`, release time, hạn/cửa sổ thời gian, trạng thái
    (chờ / đã-được-gán / đã-lấy / đã-giao).
- **Hành động `a_t`**: cho xe đang cần quyết định (focal vehicle), chọn **node kế tiếp hợp lệ**
  trong: {điểm lấy của đơn đang chờ, điểm giao của đơn đã ở trên xe, "đứng chờ"}. Có **mask**
  loại hành động vi phạm tải trọng/precedence/đã phục vụ.
- **Chuyển trạng thái**: xe di chuyển về node đã chọn; thời gian tăng; **đơn mới bơm vào** theo
  tiến trình đến (ngẫu nhiên hoặc replay dữ liệu).
- **Phần thưởng `r_t`**: `− (quãng đường tăng thêm)` `− λ₁·(trễ hẹn)` `− λ₂·(đơn bị bỏ)`
  `+ λ₃·(hoàn tất giao)`. Mục tiêu: tối đa kỳ vọng tổng thưởng cả episode.
- **Tính bất định**: đơn tương lai chưa biết → MDP với dòng đến ngoại sinh ngẫu nhiên (POMDP nhẹ).

## Hướng giải RL
- **Chính sách (policy)**: đầu vào kích thước thay đổi (số đơn/xe biến động) → dùng **encoder
  attention/Transformer (hoặc GNN)** trên tập node (bất biến hoán vị), + **decoder tự hồi quy**
  chọn node kế với **feasibility masking** (kiểu Attention Model — Kool et al. 2019, pointer net).
- **Đa xe**: mỗi epoch chỉ xe focal quyết định; **chia sẻ tham số** giữa các xe (1 policy chung).
- **Thuật toán**: **PPO** (actor-critic, ổn định cho môi trường động) — hoặc REINFORCE với
  greedy-rollout baseline. Bắt đầu bằng một trong hai, giữ interface đổi được.
- **Baseline so sánh**: **OR-Tools rolling-horizon** — tại mỗi epoch, re-optimize MS-OPDP tĩnh
  trên tập đơn đã biết bằng `solve()` sẵn có. Đây là mốc để RL vượt về tốc độ (và/hoặc chất lượng).

## Dòng đơn đến (tái dùng dữ liệu sẵn có)
- **Synthetic (huấn luyện)**: sinh đến kiểu Poisson trên toạ độ Hà Nội bằng `generate_hanoi_data`
  — rẻ, sample vô hạn episode.
- **Replay thật (đánh giá)**: dùng **`accept_time` của LaDe làm release time** → dòng đơn động
  có thật; `load_lade` đã có sẵn các mốc thời gian này.

## Thành phần & file (dự kiến)
```
src/dynamic/
  streams.py      # dòng đơn đến: Poisson-synthetic (Hà Nội) | replay LaDe theo accept_time
  env.py          # Gymnasium Env DPDP: reset/step, di chuyển xe, bơm đơn, reward, mask
  observation.py  # mã hoá state -> tensor (tập node có padding + mask)
  rolling_ortools.py  # baseline re-optimize từng epoch (bọc solve() hiện có)
src/rl/
  policy.py       # encoder attention/GNN + decoder chọn node (PyTorch)
  ppo.py          # vòng huấn luyện PPO (hoặc REINFORCE) với action masking
  train.py, eval.py
scripts/
  train_rl.py, eval_dynamic.py
```
Tái dùng: `Instance`/khoảng cách (`haversine`/OSRM), `generate_hanoi_data`, `load_lade`,
`solve()` (cho baseline), `benchmark/metrics.py` (mở rộng chỉ số động).

## Đánh giá
- Chỉ số động: tổng quãng đường, #đơn phục vụ / #bị bỏ, **trễ hẹn trung bình**, **thời gian
  quyết định mỗi epoch** (tốc độ suy luận), so **RL vs OR-Tools rolling-horizon** trên cùng dòng đơn.
- Chạy qua runner benchmark (thêm suite "dynamic"): synthetic + LaDe-replay.

## Kế hoạch theo giai đoạn
1. **Env tối thiểu**: `streams.py` (synthetic) + `env.py` (event-driven, reward khoảng cách),
   kiểm bằng một chính sách tham (nearest-request). → verify: episode chạy, reward hợp lý.
2. **Baseline**: `rolling_ortools.py` bọc `solve()`; đo trên dòng đơn cố định seed.
3. **RL**: `policy.py` + `ppo.py`; train trên synthetic; so với baseline.
4. **Replay LaDe** + mở rộng metrics; đánh giá cuối; (tuỳ chọn) thêm cửa sổ thời gian/hạn giao.

## Quyết định đã chốt
- Epoch: **event-driven** (đơn mới đến hoặc xe rảnh). ✓
- Dòng đơn: **synthetic (Hà Nội) để train + LaDe replay (accept_time) để eval** — cả hai. ✓
- RL: **PPO + encoder attention**, action masking; baseline OR-Tools rolling-horizon. ✓
- Reward: **khoảng cách + phạt trễ + phạt bỏ đơn** (đa mục tiêu, có trọng số) — mặc định, chỉnh sau khi thử.

## Verification (khi triển khai, không thuộc bước lập kế hoạch này)
- Env: episode kết thúc, mọi đơn được phục vụ hoặc bị bỏ có ghi nhận; mask không cho hành động
  vi phạm tải trọng/precedence.
- RL vượt baseline nearest-request về reward; so OR-Tools rolling-horizon về tốc độ quyết định.
