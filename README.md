# VRP-with-RL — Nền tảng thử nghiệm thuật toán Pickup-and-Delivery (PDPTW): OR-Tools & Reinforcement Learning

Thử nghiệm các thuật toán giải bài toán **Pickup-and-Delivery có cửa sổ thời gian (PDPTW)**,
lấy dữ liệu giao vận chặng cuối thật của Cainiao ([LaDe](https://huggingface.co/datasets/Cainiao-AI/LaDe))
làm nền. Toạ độ và cửa sổ thời gian lấy hàng lấy từ dữ liệu thật; các cặp lấy→giao được
tổng hợp để tạo instance PDPTW chuẩn.

Mô hình mặc định: **nhiều tài xế xuất phát tại vị trí ngẫu nhiên trên bản đồ, tuyến mở**
(không quay về), solver tìm tuyến cho từng tài xế. Dữ liệu LaDe không có depot nên vị trí
xuất phát là do sinh (ngẫu nhiên trong vùng dữ liệu) chứ không có sẵn.

## Cài đặt

Dùng [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

Hoặc pip (ví dụ cho Colab / môi trường không có uv):

```bash
pip install -r requirements.txt
```

## Sử dụng

```bash
# EDA + bản đồ điểm cho một thành phố (yt=Yantai, sh, hz, cq, jl)
uv run python scripts/run_eda.py --dataset pickup --city yt
uv run python scripts/run_eda.py --dataset delivery --city yt

# Sinh một instance PDPTW + bản đồ các cặp (pickup -> delivery)
uv run python scripts/build_instance.py --city yt --n 20

# Giải PDPTW nhiều tài xế + vẽ tuyến cho từng tài xế
uv run python scripts/solve_instance.py --city yt --n 20 --vehicles 4 --span-coeff 100
# --span-coeff: hệ số cân bằng tải (0 = chỉ tối thiểu tổng quãng đường, dồn vào ít xe)
# --closed: tuyến đóng (quay về xuất phát); --mode centroid: một depot chung
# --roads: vẽ đường đi bám road thật qua OSRM (cần mạng; fallback về đường thẳng)
```

Vị trí xuất phát tài xế được ràng buộc **trên đất liền** (rejection sampling quanh các điểm
dữ liệu thật). Với `--roads`, đường vẽ bám đường thật; lưu ý solver vẫn tối ưu trên cự ly
haversine nên đường bám road chỉ đúng về hiển thị và thứ tự ghé.

## Benchmark & đánh giá

Chạy OR-Tools baseline và thu chỉ số (số xe, quãng đường, gap so best-known, khả thi, thời gian suy luận):

```bash
# Li & Lim (chuẩn học thuật, có best-known -> đo gap%); --size 100/200/.../1000
uv run python scripts/run_benchmark.py --suite lilim --size 100 --limit 5 --time-limit 20
# Biến thể multi-depot của Li & Lim (K depot ngẫu nhiên, mất best-known)
uv run python scripts/run_benchmark.py --suite lilim --size 100 --limit 5 --multi-depot 4
# Synthetic Hà Nội / LaDe (so tương đối, không có best-known)
uv run python scripts/run_benchmark.py --suite hanoi --limit 5 --n 30 --time-limit 8
uv run python scripts/run_benchmark.py --suite lade  --city yt --limit 3 --n 30
```

Kết quả in bảng + lưu CSV vào `outputs/benchmark/`. Cột `runtime_s` đo tốc độ suy luận —
thay đổi `--n` (synthetic/LaDe) hoặc `--size` (Li & Lim) để so tốc độ trên các lượng dữ liệu khác nhau.
Phương pháp cắm vào runner qua giao diện thống nhất `solver_fn(instance) -> Solution`
(hiện: OR-Tools; RL sẽ cắm vào sau).

Kết quả xuất ra `outputs/`: biểu đồ PNG (`figures/`), bản đồ HTML (`maps/`),
instance JSON (`instances/`). Dữ liệu tải về nằm trong `data/raw/`.

## Huấn luyện RL (Actor-Critic Transformer + PPO)

Mô hình học dựng lời giải MS-OPDP static (khoảng cách OSRM). Vì OSRM là dịch vụ mạng,
**precompute pool instance offline** rồi mới huấn luyện (xem [docs/plans/rl-training-data.md](docs/plans/rl-training-data.md)).

```bash
# 1) Dựng pool (cache khoảng cách). road = OSRM; haversine = nhanh để thử pipeline
uv run python scripts/build_rl_pool.py --n 12 --vehicles 3 --count 128 --distance haversine

# 2) Huấn luyện Actor-Critic (PPO); tự dùng CUDA nếu có; lưu mô hình .pt
uv run python scripts/train_rl.py --pool data/rl/pool_haversine --iters 200

# Mô hình lưu ở outputs/rl/actor_critic.pt

# 3) Giải + vẽ bản đồ bằng mô hình RL (bám đường OSRM)
uv run python scripts/solve_rl.py --model outputs/rl/actor_critic.pt \
    --source hanoi --n 12 --vehicles 3 --roads

# 4) Đánh giá RL qua benchmark (so tốc độ/chi phí với OR-Tools)
uv run python scripts/run_benchmark.py --suite hanoi --method rl --n 12 --vehicles 3 \
    --model outputs/rl/actor_critic.pt
```

Huấn luyện trên **Colab** (GPU): mở [notebooks/train_rl_colab.ipynb](notebooks/train_rl_colab.ipynb).
Thiết kế thuật toán: [docs/plans/actor-critic-transformer.md](docs/plans/actor-critic-transformer.md),
[docs/plans/static-rl-algorithm.md](docs/plans/static-rl-algorithm.md).

## Cấu trúc

- `src/data/` — nạp & làm sạch LaDe-P/LaDe-D (`load_lade`), tải từ HuggingFace về local.
- `src/instance/` — `Instance` PDPTW (nhiều điểm xuất phát) + `build_instance` (ghép cặp lấy↔giao).
- `src/solver/` — baseline OR-Tools PDPTW multi-start (`solve`): precedence + tải trọng + cân bằng tải.
- `src/benchmark/` — Li & Lim loader + metrics + runner đánh giá đa nguồn.
- `src/rl/` — Actor-Critic Transformer + PPO: `data` (pool), `env_static`, `encoder`/`actor`/`critic`, `ppo`.
- `src/viz/` — biểu đồ tĩnh (matplotlib) và bản đồ tương tác (folium: điểm, instance, tuyến giải).
- `scripts/` — CLI: EDA, dựng/giải instance, benchmark, dựng pool RL, huấn luyện RL.
- `main.py` — ví dụ OR-Tools VRP gốc (tham chiếu).

Chi tiết kế hoạch: [docs/plans/pdptw-lade-platform.md](docs/plans/pdptw-lade-platform.md).
