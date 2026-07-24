# Dữ liệu huấn luyện cho RL (MS-OPDP static, OSRM)

## 0. Bản chất
RL construction **không cần nhãn/lời giải mẫu**: "dữ liệu" là **tập instance** lấy từ một phân
phối; mô hình học từ **reward = −chi phí `J`** (self-supervised). Một *episode* = một lần dựng
lời giải trên một instance. Một *batch huấn luyện* = nhiều instance.

**Ràng buộc mấu chốt:** OSRM là dịch vụ mạng có giới hạn tần suất → **KHÔNG gọi trong vòng lặp
huấn luyện**. Phải **precompute ma trận OSRM và cache thành pool instance offline** (hoặc self-host
OSRM cục bộ bằng Docker để truy vấn không giới hạn). Đây là khác biệt lớn so với dữ liệu Euclid.

## 1. Một instance huấn luyện gồm gì (schema)
Với `m` xe, `n` request → `N = m + 2n` node. Mỗi instance (chính là `Instance` + ma trận OSRM):
```
coords       : (N, 2)   toạ độ (lng, lat)  — origins, rồi p0,d0,p1,d1,...
node_type    : (N,)     0=origin(xe), 1=pickup, 2=delivery
demand       : (N,)     0 ở origin, +δ ở pickup, −δ ở delivery
pairs        : (n, 2)   (pickup_idx, delivery_idx)
starts       : (m,)     node xuất phát mỗi xe
capacity     : scalar   Q
dist_osrm    : (N, N)   ma trận OSRM (bất đối xứng)   ← precompute + cache
[time_windows: (N, 2)]  tuỳ chọn (nếu bật hạn giao)
[service     : (N,)]    tuỳ chọn
```

## 2. Đặc trưng node đưa vào encoder (feature vector mỗi node)
```
[ x̂, ŷ,                      # toạ độ chuẩn hoá về hộp đơn vị
  onehot(node_type)[3],       # origin / pickup / delivery
  δ̂,                         # nhu cầu (có dấu) chuẩn hoá theo Q
  x̂_pair, ŷ_pair,            # toạ độ node ghép cặp (pickup↔delivery); origin = 0
  (tuỳ chọn) â, b̂ ]          # cửa sổ thời gian chuẩn hoá
```
`dist_osrm` không nhét vào feature node mà dùng cho **reward** (và tuỳ chọn làm bias attention).

## 3. Phân phối sinh dữ liệu
Sinh bằng `generate_hanoi_data` + `build_instance(distance="road")`:
- **Cố định một "chế độ"**: `m` (xe), `n` (request), `Q`, `λ_bal` cho một lần huấn luyện.
- **Ngẫu nhiên mỗi instance**: vị trí xuất phát xe (ràng buộc trên đất liền), điểm lấy/giao
  (quanh các quận Hà Nội), nhu cầu, ghép cặp — đổi `seed`.
- **Curriculum (tuỳ chọn)**: bắt đầu `n` nhỏ, tăng dần để dễ hội tụ.

## 4. Quy trình tạo pool offline (bắt buộc vì OSRM)
```
for i in 1..P:                              # P ≈ 10k–50k instance
    p,d = generate_hanoi_data(seed=i, ...)
    inst = build_instance(p, d, num_requests=n, num_vehicles=m,
                          distance="road", seed=i)   # gọi OSRM 1 lần -> dist_osrm
    lưu inst (coords, node_type, demand, pairs, starts, Q, dist_osrm) -> data/rl/pool/{i}.npz
```
Huấn luyện **sample từ pool** (dùng lại nhiều lần). Nếu cần dữ liệu vô hạn/không lặp → **self-host
OSRM** (Docker + bản đồ Việt Nam) rồi sinh on-the-fly.

## 5. Chuẩn hoá (ổn định huấn luyện)
- Toạ độ → hộp đơn vị theo bbox mỗi instance (hoặc theo vùng Hà Nội cố định).
- Nhu cầu → chia `Q`.
- Khoảng cách/`L_k`/reward → chia một hằng số (vd km) để value & advantage không quá lớn.

## 6. Batching
- **Cố định `(m, n)`** trong một chế độ → `N` cố định → gộp batch trực tiếp `(B, N, F)`, `(B, N, N)`.
- Nếu trộn nhiều cỡ → **padding tới `N_max` + mask** (mask cả trong encoder attention lẫn reward).

## 7. Chia tập
| Tập | Nguồn | Vai trò |
|---|---|---|
| **Train** | pool synthetic (sample lại) | học policy/critic |
| **Val** | ~256 instance seed cố định (OSRM cached) | theo dõi hội tụ, early-stop, so OR-Tools |
| **Test** | (a) synthetic seed **held-out**; (b) **LaDe replay** (`build_instance(load_lade, distance="road")`) | đo tổng quát hoá sang địa lý thật |

Không rò rỉ: seed val/test **tách khỏi** train.

## 8. Lưu trữ
- `Instance.to_json` hiện **không** lưu `distance_matrix` → với pool RL cần lưu **kèm ma trận OSRM**
  (npz gồm mọi trường ở mục 1). Khi triển khai: thêm hàm lưu/nạp npz (hoặc mở rộng serialize) để
  tái tạo `Instance` với `distance_matrix=dist_osrm` (không recompute haversine).

## 9. File (khi triển khai)
```
src/rl/
  data.py     # sinh pool offline (cache OSRM), Dataset/DataLoader, chuẩn hoá, batching+mask
scripts/
  build_rl_pool.py   # tạo pool: --n --vehicles --count --out data/rl/pool
```
Tái dùng: `generate_hanoi_data`, `build_instance(distance="road")`, `osrm_matrix`, `load_lade` (test).

## 10. Tóm tắt "dữ liệu" là gì
Một **tập (pool) instance MS-OPDP** — mỗi instance = (toạ độ + loại + nhu cầu + cặp + điểm xuất
phát xe + tải trọng + **ma trận OSRM cache**). Không có nhãn; tín hiệu học là **reward = −J**.
Train sample từ pool synthetic; val/test cố định seed, test thêm LaDe-replay để đo tổng quát hoá.
