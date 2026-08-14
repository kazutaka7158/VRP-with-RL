"""Sinh các TEST-CASE edge của bài toán dynamic insertion + demo cách xử lý.

Các kịch bản có thể xảy ra: nhiều request đến CÙNG LÚC, đợt bùng nổ (surge), tất cả online (không batch đầu),
sức chứa chật, đơn sát hạn. Mỗi kịch bản chạy quy tắc θ và in metrics + hành vi.

  uv run python scripts/gen_insertion_test_cases.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import generate_hanoi_data
from src.instance import build_instance
from src.dynamic_insertion import OnlineState
from src.rl.insertion_policy import solve_batch

CAP, MD, THETA, N = 5, 40000.0, 8000.0, 5


def hm(m): return f"{int(m)//60:02d}:{int(m)%60:02d}"


def base(seed=200, n=40):
    p, d = generate_hanoi_data(seed=seed)
    inst = build_instance(p, d, num_requests=n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=seed, delivery_deadline_min=60)
    return inst, np.asarray(inst.time_windows)


def force_same_time(inst, tw, ids, t):
    """Ép các đơn ``ids`` đến CÙNG thời điểm t (cửa sổ hoàn thành 60p)."""
    for k in ids:
        pp, dd = inst.pairs[k]
        tw[pp] = [t, t + 60]; tw[dd] = [t, t + 60]
    inst.time_windows = tw
    return inst


def split(inst, tw, init_count):
    od = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    return od[:init_count], od[init_count:]


def run(inst, tw, init, online, verbose_group=None):
    r0 = solve_batch(inst, [inst.pairs[k] for k in init], iters=80) if init else []   # init rỗng -> không batch đầu
    st = OnlineState(inst, [list(r) for r in r0 if r], cap=CAP, max_distance=MD, speed_kmh=25)
    log = []
    for k in online:
        pk, dl = inst.pairs[k]; t = tw[pk][0]
        st.insert_or_defer(pk, dl, THETA, t)
        ev = st.last_event
        if verbose_group and k in verbose_group:
            act = f"CHÈN→xe{ev['ridx']} (Δ+{ev['delta']/1000:.1f}km)" if ev["kind"] == "insert" else f"HOÃN (stack {len(st.stack)})"
            log.append(f"    [{hm(t)}] đơn #{k}: {act}")
        if st.should_batch(t, N):
            st.batch_reopt(t, iters=80)
    st.batch_reopt(float(tw[:, 1].max()), iters=80)
    return st.metrics(), log


SPEED = 25


def main():
    print("=" * 70)
    print("BỘ TEST-CASE EDGE — DYNAMIC INSERTION (θ-rule)")
    print("=" * 70)

    # 1. Baseline
    inst, tw = base(200, 40); init, online = split(inst, tw, 18)
    m, _ = run(inst, tw, init, online)
    print(f"\n[1] baseline (40 đơn, 18 batch + 22 online):")
    print(f"    -> {m['vehicles']}xe/{m['km']:.0f}km · chèn {m['inserted']} · hoãn {m['deferred']} · mất {m['lost']}")

    # 2. NHIỀU REQUEST CÙNG LÚC (3 đơn @ 10:07)
    inst, tw = base(200, 40)
    on_ids = [k for k in range(len(inst.pairs)) if tw[inst.pairs[k][0]][0] > 9 * 60 + 40]
    trio = on_ids[:3]
    inst = force_same_time(inst, tw, trio, 10 * 60 + 7)      # 10:07
    init, online = split(inst, tw, 18)
    m, log = run(inst, tw, init, online, verbose_group=set(trio))
    print(f"\n[2] ĐỒNG THỜI — 3 đơn {trio} cùng đến 10:07:")
    print("    (xử lý TUẦN TỰ, đơn sau thấy trạng thái sau đơn trước)")
    for l in log:
        print(l)
    print(f"    -> {m['vehicles']}xe · chèn {m['inserted']} · hoãn {m['deferred']} · mất {m['lost']}")

    # 3. SURGE — 8 đơn dồn trong 4 phút
    inst, tw = base(201, 40)
    on_ids = [k for k in range(len(inst.pairs)) if tw[inst.pairs[k][0]][0] > 9 * 60 + 40][:8]
    for i, k in enumerate(on_ids):
        pp, dd = inst.pairs[k]; t = 10 * 60 + i // 2      # 8 đơn trong 4 phút
        tw[pp] = [t, t + 60]; tw[dd] = [t, t + 60]
    inst.time_windows = tw; init, online = split(inst, tw, 18)
    m, _ = run(inst, tw, init, online)
    print(f"\n[3] SURGE — 8 đơn dồn trong 4 phút:")
    print(f"    -> {m['vehicles']}xe · chèn {m['inserted']} · hoãn {m['deferred']} · mất {m['lost']} (stack dồn -> batch gom)")

    # 4. TẤT CẢ ONLINE (không batch đầu)
    inst, tw = base(200, 40); init, online = split(inst, tw, 0)
    m, _ = run(inst, tw, init, online)
    print(f"\n[4] TẤT CẢ ONLINE (0 batch đầu, 40 đơn đến lẻ):")
    print(f"    -> {m['vehicles']}xe · chèn {m['inserted']} · hoãn {m['deferred']} · mất {m['lost']} (batch đầu rỗng -> đơn đầu mở tài xế)")

    # 5. SÁT HẠN — đơn đến khi cửa sổ chỉ còn 15 phút
    inst, tw = base(202, 40)
    on_ids = [k for k in range(len(inst.pairs)) if tw[inst.pairs[k][0]][0] > 9 * 60 + 40][:5]
    for k in on_ids:
        pp, dd = inst.pairs[k]; e = tw[pp][0]
        tw[pp] = [e, e + 15]; tw[dd] = [e, e + 15]         # cửa sổ hẹp 15 phút
    inst.time_windows = tw; init, online = split(inst, tw, 18)
    m, _ = run(inst, tw, init, online)
    print(f"\n[5] SÁT HẠN — 5 đơn cửa sổ chỉ 15 phút:")
    print(f"    -> {m['vehicles']}xe · chèn {m['inserted']} · hoãn {m['deferred']} · mất {m['lost']} (khó chèn -> emergency/mất)")

    print("\n" + "=" * 70)
    print("KẾT LUẬN xử lý ĐỒNG THỜI: hiện TUẦN TỰ (greedy, phụ thuộc thứ tự tie-break).")
    print("Cải tiến khả dĩ: gom nhóm cùng-giờ thành MINI-BATCH giải chung (cluster+LNS) thay vì tuần tự.")
    print("=" * 70)


if __name__ == "__main__":
    main()
