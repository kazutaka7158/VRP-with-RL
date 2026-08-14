# Kế hoạch: Tái cấu trúc bài toán — gom cụm tuyến + tài xế ĐỘNG + ràng buộc max_distance/capacity/profit

## Context
Hiện tại synthetic data cho **trước** vị trí đơn hàng VÀ vị trí + số lượng tài xế cố định; RL học định tuyến trên tập tài xế cố định (`starts[k]`). Yêu cầu đổi cấu trúc:
- **Tài xế không còn cố định vị trí lẫn số lượng** — RL tự **gom** đơn thành các tuyến (emergent),
  mỗi tuyến ≤ 5 đơn và ≤ 40km. Tài xế "xuất hiện" **gần** pickup đầu tiên của mỗi tuyến.
- Thêm 3 biến ràng buộc/điều kiện: `max_distance` (40km/tuyến, **cứng**), `vehicle_capacity`
  (5 đơn/tuyến, **cứng**), `profit_rate` (5000đ/km — **chỉ để tính/báo cáo** thu nhập tài xế).
- **Mục tiêu RL**: tối thiểu **số tài xế** (số tuyến) + tổng quãng đường.

Giữ nguyên PDPTW pickup→delivery. Cần **build lại synthetic data** và **train lại RL**. 

### Quyết định đã chốt với người dùng
| Câu hỏi | Chốt |
|---|---|
| Cấu trúc | **Giữ pickup→delivery** (PDPTW), chỉ đổi cách sinh tài xế + thêm ràng buộc |
| minimum profit | **Chỉ để tính/báo cáo** thu nhập (không vào mục tiêu, không phải ràng buộc cứng) |
| Công thức profit | **Gộp theo km**: `profit = 5000đ/km × quãng đường` |
| Ai gom cụm | **RL tự gom** (emergent) — "cụm" = tuyến RL tạo ra |
| Mục tiêu | **Tối thiểu số tài xế + quãng đường** (consolidate) |
| Vị trí xuất phát | **Gần (trong bán kính)** pickup đầu — leg start→pickup-đầu TÍNH vào km & max_distance |

## Định nghĩa bài toán (mô hình ĐỒ THỊ — Open PDP, tài xế động)

### Đồ thị
Mô hình hoá bằng **đồ thị có hướng, đầy đủ** $G=(V,A)$:
- Tập đơn $N=\{1,\dots,n\}$; đơn $i$ là **cặp lấy–giao** $(p_i,d_i)$.
- $P=\{p_1,\dots,p_n\}$ (pickup), $D=\{d_1,\dots,d_n\}$ (delivery); $V=P\cup D$, $|V|=2n$.
- **KHÔNG có đỉnh depot** trong $V$ (khác PDPTW cổ điển) — tài xế động, không cố định vị trí lẫn số lượng.
- Cung $A=\{(u,v):u,v\in V,\ u\ne v\}$, trọng số $c_{uv}\ge 0$ = khoảng cách (đường bộ OSRM hoặc haversine).

### Ký hiệu
| Ký hiệu | Ý nghĩa |
|---|---|
| $G=(V,A)$ | đồ thị có hướng đầy đủ trên các đỉnh đơn |
| $P,D$ | tập pickup / delivery; $(p_i,d_i)$ = đơn $i$ |
| $c_{uv}$ | khoảng cách cung $(u,v)$ |
| $Q=5$ | trần **số đơn**/tuyến (ràng buộc cứng) |
| $D_{\max}=40$ km | trần **quãng đường**/tuyến (ràng buộc cứng) |
| $R_{\text{rad}}$ | bán kính sinh điểm xuất phát tài xế quanh pickup đầu ($=2$ km) |
| $s_r\notin V$ | đỉnh xuất phát ẢO của tuyến $r$ (không thuộc $V$) |
| $K$ | số tuyến = **số tài xế** (biến quyết định, phát sinh) |
| $w_{veh}$ | trọng số phạt mỗi tài xế trong mục tiêu |
| $\rho=5000$ đ/km | đơn giá thu nhập (chỉ báo cáo) |

### Lời giải
Lời giải là **tập $K$ tuyến** $\mathcal{R}=\{R_1,\dots,R_K\}$, với $K$ **phát sinh** (không cho trước). Mỗi
tuyến $R_r=(v_r^1,v_r^2,\dots,v_r^{m_r})$ là một **đường đi có hướng đơn** (simple path) trên $G$, khởi hành
từ đỉnh ảo $s_r$ sinh ngẫu nhiên trong đĩa bán kính $R_{\text{rad}}$ quanh pickup đầu $v_r^1\in P$. Gọi
$V(R_r)$ là tập đỉnh và $\pi_r(\cdot)$ là vị trí (thứ tự) đỉnh trong $R_r$.

### Ràng buộc
1. **Phân hoạch đỉnh** (phục vụ đúng 1 lần): $\bigcup_{r} V(R_r)=V$ và $V(R_r)\cap V(R_{r'})=\varnothing\ (r\ne r')$.
2. **Ghép cặp + cùng tuyến**: $\forall i,\ \exists!\,r:\ \{p_i,d_i\}\subseteq V(R_r)$.
3. **Precedence** (lấy trước giao): $\pi_r(p_i)<\pi_r(d_i)$ trong tuyến chứa đơn $i$.
4. **Sức chứa** (trần số đơn): $\lvert V(R_r)\cap P\rvert\le Q\quad\forall r$.
5. **Quãng đường** (gồm leg xuất phát $s_r\!\to\!v_r^1$):
   $\ \operatorname{len}(R_r)=c_{s_r,v_r^1}+\sum_{j=1}^{m_r-1}c_{v_r^{j},v_r^{j+1}}\ \le\ D_{\max}\quad\forall r.$

### Mục tiêu
$$\min_{\mathcal{R}}\ \sum_{r=1}^{K}\operatorname{len}(R_r)\;+\;w_{veh}\cdot K$$
tối thiểu **tổng quãng đường + phạt số tài xế** ($w_{veh}$ lớn ⇒ ưu tiên gộp xe). Cận dưới số tài xế:
$K\ge\lceil n/Q\rceil$.

### Thu nhập (chỉ báo cáo)
$\operatorname{profit}(R_r)=\rho\cdot\operatorname{len}(R_r)$ với $\rho=5000$ đ/km — **KHÔNG** vào mục tiêu,
**KHÔNG** phải ràng buộc.

## Thiết kế & thay đổi theo file

### 1. Sinh dữ liệu phân cụm — `src/data/synthetic.py`
- Thêm tham số sinh **điểm giao phân cụm địa lý** rõ hơn (để tồn tại tuyến khả thi ≤40km):
  `num_clusters` (mặc định 8, có thể trùng 8 quận hiện có) — tâm cụm + jitter cho delivery; pickup
  đặt gần delivery hoặc theo hub-cụm. Giữ `_in_water` (đã có, lọc Hồ Tây/sông Hồng).
- KHÔNG cần thay đổi cột schema (vẫn dùng `build_instance`).

### 2. Instance & builder — `src/instance/pdptw.py`, `src/instance/builder.py`
- `Instance`: thêm field `max_distance` (mét); `vehicle_capacity` **đổi nghĩa** thành *trần số đơn/tuyến*
  (demand vẫn ±1 để kiểm onboard). Bỏ yêu cầu `starts` (list rỗng/None; giữ field cho tương thích cũ).
- `build_instance`: thêm `dynamic_start=True` — KHÔNG gọi `_random_driver_coords`, KHÔNG tạo node
  xuất phát; `coords = [p0,d0,p1,d1,...]`, `pairs` như cũ. Thêm `max_distance_km=40`, `capacity=5`,
  `start_radius_km` (mặc định 2.0). Bỏ `num_vehicles` (không dùng ở chế độ động).

### 3. Môi trường RL — `src/rl/env_static.py` (thêm chế độ `dynamic_start`)
Mở rộng `StaticPDPEnv` với cờ `dynamic_start=True` (giữ nhánh cũ để không phá thí nghiệm cũ):
- `reset`: `k=0`, tuyến hiện tại RỖNG, `cur=None`, `route_dist=0`, `route_orders=0`, `max_veh=N_orders`.
- `action_mask`:
  - Tuyến rỗng (`cur is None`): chỉ cho chọn **pickup chưa lấy** (mở tuyến mới). Chọn `p` →
    sample driver-start trong bán kính R quanh `p`; `first_leg=haversine(start,p)` (×road-factor nếu
    road); `route_dist=first_leg`; `cur=p`.
  - Tuyến đang chạy: cho chọn (a) **giao** của đơn onboard, (b) **lấy** pickup mới nếu
    `route_orders < capacity` **và** `route_dist + leg ≤ max_distance` **và** vẫn giao hết onboard
    trong ngân sách (bất biến khả thi, kiểm bảo thủ bằng cận dưới).
  - CLOSE: khi onboard rỗng, tuyến có ≥1 đơn, còn đơn chưa phục vụ → mở tuyến mới.
- `step`: cộng `leg/first_leg` vào `route_dist`, `L[k]`, reward `-leg/dist_scale`. CLOSE: `k+=1`, reset
  route state. Kết thúc khi giao hết → cộng `-w_veh·num_routes/dist_scale` (+ tuỳ chọn std cân bằng).
- `cost()` = `Σ L + w_veh·num_routes`. Lưu `self.driver_starts` (toạ độ) cho viz.
- Driver-start là toạ độ MỚI ngoài ma trận → `first_leg` tính bằng haversine trực tiếp (lưu `coords`,
  road-factor); các leg còn lại dùng `distance_matrix`.

### 4. Đặc trưng node + Actor/Critic — `src/rl/data.py`, `encoder.py`, `actor.py`, `critic.py`
- `data.py`: bỏ chiều "origin" (không còn node xuất phát) → type onehot 2 (pickup/delivery). Cập nhật
  `FEATURE_DIM` (10→9) và `node_features`. `save/load_instance` thêm `max_distance`.
- `encoder.build_context`: bỏ phụ thuộc `veh` (node xuất phát) — thay bằng embedding `cur` khi tuyến
  đang chạy và **token "tuyến mới"** (vector học được / graph_mean) khi tuyến rỗng. Thêm đặc trưng trạng
  thái `route_dist/max_distance`, `route_orders/capacity` vào context.
- `actor.py`/`critic.py`: cập nhật kích thước context theo build_context mới. Giữ edge-feature cự ly
  (và slack TW nếu bật). CLOSE logit giữ nguyên.

### 5. Huấn luyện — `scripts/build_rl_pool.py`, `scripts/train_rl.py`, `src/rl/ppo.py`
- `build_rl_pool.py`: sinh pool theo chế độ động (`--dynamic-start`, `--max-distance 40`, `--capacity 5`,
  `--num-clusters`, `--start-radius`); KHÔNG cần `--vehicles`.
- `train_rl.py`/`ppo.py`: thêm `max_distance`, `capacity`, `w_veh` (mặc định >0), `start_radius`;
  `env_kwargs` truyền `dynamic_start=True`. Bỏ phụ thuộc `num_vehicles`.
- Train model mới: `outputs/rl/actor_critic_dynamic.pt`.

### 6. Suy luận + bản đồ + profit — `src/rl/solver.py`, `src/viz/maps.py`, `scripts/solve_rl.py`
- `rl_solve`: chế độ động, trả `Solution` gồm routes + `driver_starts` (toạ độ) + `route_distances`.
  Số xe = số tuyến. Hỗ trợ `samples`/local-search (LS tôn trọng max_distance/capacity).
- `maps.py`: vẽ tài xế tại `driver_start` (trong bán kính pickup đầu), nối start→pickup-đầu; tooltip
  tuyến hiện **số đơn, km, thu nhập = 5000đ/km × km**; tổng thu nhập đội xe.
- `solve_rl.py`: thêm `--max-distance`, `--capacity`, `--start-radius`, `--profit-rate`.

### 7. (Tuỳ chọn, phase sau) Baseline OR-Tools & local-search
- `local_search.py`: thêm ràng buộc `max_distance`/`capacity`(đơn) khi relocate; profit chỉ báo cáo.
- OR-Tools: pool xe lớn + `SetFixedCostOfAllVehicles` (min xe) + `Distance` dimension cận trên 40km +
  start ảo (khó — để phase sau; trọng tâm là RL).

## Tham số mặc định (chốt)
| Tham số | Giá trị | Vai trò |
|---|---|---|
| `max_distance` | 40 km | ràng buộc cứng/tuyến |
| `vehicle_capacity` | 5 đơn | ràng buộc cứng/tuyến (trần số đơn) |
| `profit_rate` | 5000 đ/km | chỉ báo cáo thu nhập |
| `start_radius` | 2.0 km | bán kính sample vị trí tài xế quanh pickup đầu (tunable) |
| `w_veh` | > 0 (vd 5000 m/xe) | phạt số tài xế trong mục tiêu |
| `num_clusters` | 8 | cụm địa lý khi sinh delivery |

## Các bước triển khai (phases)
1. **Data**: clustering trong `synthetic.py` → verify điểm giao phân cụm, 0 điểm dưới nước.
2. **Instance/builder**: `dynamic_start` (bỏ starts, thêm max_distance) → verify coords/pairs đúng.
3. **Env**: chế độ động trong `env_static.py` → **smoke test** (không deadlock, giao hết đơn, ≤5 đơn &
   ≤40km/tuyến, số tuyến ≥ ceil(n/5)).
4. **Features + Actor/Critic**: cập nhật FEATURE_DIM/context → smoke forward pass.
5. **PPO/CLI**: env_kwargs động + tham số → **train ngắn** (haversine pool) không lỗi.
6. **Build pool + train thật** (road, 2000 iter) → model `actor_critic_dynamic.pt`.
7. **Inference + map**: vẽ tài xế tại pickup-đầu, hiện profit; xuất HTML.
8. (Tuỳ chọn) LS + OR-Tools baseline + report.

## Verification (chạy sau khi triển khai)
```bash
# Env động: smoke — giao hết đơn, tôn trọng ràng buộc, tối thiểu xe
uv run python -c "
from src.data.synthetic import generate_hanoi_data
from src.instance.builder import build_instance
from src.rl.env_static import StaticPDPEnv
import numpy as np
p,d=generate_hanoi_data(seed=1)
inst=build_instance(p,d,num_requests=20,dynamic_start=True,max_distance_km=40,capacity=5)
env=StaticPDPEnv(inst,dynamic_start=True,max_distance=40000,capacity=5,w_veh=5000)
obs=env.reset(); steps=0
while not env.done and steps<500:
    a=int(np.where(obs['action_mask'])[0][0]); obs,r,done=env.step(a); steps+=1
print('done',env.done,'routes',env.num_routes,'<=5/route:',all(o<=5 for o in env.orders if o>0),'<=40km:',max(env.L)<=40000+1e-6)
"

# Train ngắn + suy luận + map
uv run python scripts/build_rl_pool.py --n 20 --count 16 --distance haversine --dynamic-start --out data/rl/pool_dyn
uv run python scripts/train_rl.py --pool data/rl/pool_dyn --iters 50 --dynamic-start --max-distance 40 --capacity 5 --w-veh 5000 --out /tmp/dyn.pt
uv run python scripts/solve_rl.py --model /tmp/dyn.pt --n 20 --dynamic-start --profit-rate 5000 --map-name pdptw_dynamic_demo
```
Kỳ vọng: env giao hết 20 đơn, mỗi tuyến ≤5 đơn & ≤40km, số tuyến ≥ 4; train chạy không lỗi; map hiện
tài xế gần pickup đầu + thu nhập 5000đ/km.

## Rủi ro / lưu ý
- **Env là thay đổi lớn nhất** (bỏ fixed starts → tuyến động). Dùng cờ `dynamic_start` để giữ nhánh cũ,
  tránh phá thí nghiệm/benchmark hiện có (Li & Lim, land_constrained).
- `max_distance=40km` **khá lỏng** với Hà Nội (~30km ngang) → ràng buộc **binding chính là ≤5 đơn/tuyến**.
- Driver-start ngẫu nhiên thêm nhiễu train → seed theo episode để tái lập; `start_radius` nhỏ (2km).
- Bất biến khả thi khi mask (không strand onboard vượt 40km) cần kiểm cẩn thận như đã làm với capacity.
