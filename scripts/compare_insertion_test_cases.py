"""Sinh MAP SO SÁNH θ vs PPO cho từng EDGE-CASE dynamic insertion -> outputs/maps/insertion_test_cases/.

Mỗi edge-case = 1 file HTML (2 map cạnh nhau, ▶Chạy đồng bộ). Các kịch bản có thể xảy ra: đồng thời, surge,
tất cả online, sát hạn, quy mô lớn, phân tán, ít online, nhiều online.

  uv run python scripts/compare_insertion_test_cases.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from viz_compare_insertion import make_compare, load_policy

CAP = 5


def base(seed=200, n=40, jitter=1.5):
    p, d = generate_hanoi_data(seed=seed, jitter_km=jitter)
    inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=seed, delivery_deadline_min=60)
    return inst, np.asarray(inst.time_windows)


def split(inst, tw, ninit):
    od = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    return od[:ninit], od[ninit:]


def late_ids(inst, tw, k, after=9 * 60 + 40):
    return [i for i in range(len(inst.pairs)) if tw[inst.pairs[i][0]][0] > after][:k]


def set_window(inst, tw, ids, t, width=60):
    for k in ids:
        pp, dd = inst.pairs[k]
        tw[pp] = [t, t + width]; tw[dd] = [t, t + width]
    inst.time_windows = tw


def scenarios():
    S = []
    # 1. baseline
    inst, tw = base(200, 40); S.append(("01_baseline", inst, *split(inst, tw, 18)))
    # 2. ĐỒNG THỜI: 3 đơn cùng 10:07
    inst, tw = base(200, 40); set_window(inst, tw, late_ids(inst, tw, 3), 10 * 60 + 7); S.append(("02_simultaneous_3", inst, *split(inst, tw, 18)))
    # 3. SURGE: 8 đơn dồn 4 phút
    inst, tw = base(201, 40)
    for i, k in enumerate(late_ids(inst, tw, 8)):
        set_window(inst, tw, [k], 10 * 60 + i // 2)
    S.append(("03_surge_8", inst, *split(inst, tw, 18)))
    # 4. TẤT CẢ ONLINE (0 batch đầu)
    inst, tw = base(200, 40); S.append(("04_all_online", inst, *split(inst, tw, 0)))
    # 5. SÁT HẠN: 5 đơn cửa sổ 15 phút
    inst, tw = base(202, 40)
    for k in late_ids(inst, tw, 5):
        e = tw[inst.pairs[k][0]][0]; set_window(inst, tw, [k], e, 15)
    S.append(("05_near_expiry", inst, *split(inst, tw, 18)))
    # 6. QUY MÔ LỚN n=50
    inst, tw = base(200, 50); S.append(("06_large_n50", inst, *split(inst, tw, 20)))
    # 7. PHÂN TÁN (jitter 3km -> khó chèn)
    inst, tw = base(203, 40, jitter=3.0); S.append(("07_spread", inst, *split(inst, tw, 18)))
    # 8. ÍT ONLINE (35 batch + 5 online)
    inst, tw = base(201, 40); S.append(("08_few_online", inst, *split(inst, tw, 35)))
    # 9. NHIỀU ONLINE (5 batch + 35 online)
    inst, tw = base(201, 40); S.append(("09_many_online", inst, *split(inst, tw, 5)))
    return S


def main():
    policy = load_policy(ROOT / "outputs" / "rl" / "dynamic_insertion" / "insertion_ppo.pt")
    outdir = ROOT / "outputs" / "maps" / "insertion_test_cases"
    outdir.mkdir(parents=True, exist_ok=True)
    S = scenarios()
    print(f"[test-cases] {len(S)} edge-case -> {outdir}")
    for name, inst, init, online in S:
        make_compare(inst, init, online, policy, 200, outdir / f"{name}.html")


if __name__ == "__main__":
    main()
