"""CLI benchmark: chạy OR-Tools baseline trên các suite (Li & Lim / synthetic Hà Nội / LaDe).

Ví dụ:
  uv run python scripts/run_benchmark.py --suite lilim --size 100 --limit 5 --time-limit 20
  uv run python scripts/run_benchmark.py --suite lilim --size 100 --limit 5 --multi-depot 4
  uv run python scripts/run_benchmark.py --suite hanoi --limit 5 --n 30 --time-limit 8
  uv run python scripts/run_benchmark.py --suite lade  --city yt --limit 3 --n 30
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import config
from src.data import generate_hanoi_data, load_lade
from src.instance import build_instance
from src.solver import solve
from src.benchmark import list_instances, load_lilim, to_multi_depot, run_suite

BENCH_DIR = config.OUTPUTS / "benchmark"
BENCH_DIR.mkdir(parents=True, exist_ok=True)

# Chi phí cố định mỗi xe cho Li & Lim (đủ lớn để ưu tiên tối thiểu số xe rồi tới quãng đường).
_VEHICLE_FIXED_COST = 1_000_000


def _lilim_cases(args):
    names = list_instances(args.size)[: args.limit]
    cases = []
    for name in names:
        inst = load_lilim(name, size=args.size)
        if args.multi_depot:
            inst = to_multi_depot(inst, args.multi_depot, seed=args.seed)
        cases.append((name, inst))
    # multi-depot: bài mở, không best-known; single: bài đóng, TW cứng, tối thiểu số xe.
    if args.multi_depot:
        solver_fn = lambda i: solve(i, time_limit=args.time_limit, span_coefficient=100,
                                    use_time_windows=True, time_scale=1.0, cost_scale=100)
    else:
        solver_fn = lambda i: solve(i, time_limit=args.time_limit, span_coefficient=0,
                                    use_time_windows=True, time_scale=1.0,
                                    vehicle_fixed_cost=_VEHICLE_FIXED_COST, cost_scale=100)
    return cases, solver_fn, True, 1.0


def _pdp_cases(args, pickup_df, delivery_df, tag):
    """Sinh nhiều instance (khác seed) từ nguồn pickup/delivery cho synthetic/LaDe."""
    cases = []
    for s in range(args.limit):
        inst = build_instance(pickup_df, delivery_df, num_requests=args.n,
                              num_vehicles=args.vehicles, seed=s)
        cases.append((f"{tag}_{args.n}_s{s}", inst))
    solver_fn = lambda i: solve(i, time_limit=args.time_limit, span_coefficient=100)
    return cases, solver_fn, False, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["lilim", "hanoi", "lade"], required=True)
    ap.add_argument("--size", type=int, default=100, help="Li & Lim: 100/200/400/600/800/1000")
    ap.add_argument("--limit", type=int, default=5, help="số instance chạy")
    ap.add_argument("--multi-depot", type=int, default=0,
                    help="Li & Lim: chuyển sang multi-depot với K depot (mất best-known)")
    ap.add_argument("--n", type=int, default=30, help="số request (hanoi/lade)")
    ap.add_argument("--vehicles", type=int, default=config.DEFAULT_NUM_VEHICLES)
    ap.add_argument("--city", default="yt", help="LaDe: thành phố")
    ap.add_argument("--time-limit", type=int, default=15)
    ap.add_argument("--method", choices=["ortools", "rl"], default="ortools",
                    help="phương pháp giải: OR-Tools baseline hay mô hình RL")
    ap.add_argument("--model", default=str(config.OUTPUTS / "rl" / "legacy" / "actor_critic.pt"),
                    help="đường dẫn .pt khi --method rl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.suite == "lilim":
        cases, solver_fn, check_tw, ts = _lilim_cases(args)
    elif args.suite == "hanoi":
        p, d = generate_hanoi_data(num_pickup=max(500, args.n * 4),
                                   num_delivery=max(500, args.n * 4), seed=args.seed)
        cases, solver_fn, check_tw, ts = _pdp_cases(args, p, d, "hanoi")
    else:
        p = load_lade("pickup", args.city)
        d = load_lade("delivery", args.city)
        cases, solver_fn, check_tw, ts = _pdp_cases(args, p, d, f"lade_{args.city}")

    # Thay solver bằng mô hình RL nếu chọn --method rl (import lười để không ép torch cho OR-Tools).
    if args.method == "rl":
        from src.rl.solver import load_model, rl_solve
        encoder, actor, _ = load_model(args.model)
        solver_fn = lambda inst: rl_solve(inst, encoder, actor)

    tag = f"{args.suite}_{args.method}" + (f"_md{args.multi_depot}" if args.multi_depot else "")
    print(f"[benchmark] suite={tag}, {len(cases)} instance, time-limit={args.time_limit}s")
    rows = run_suite(cases, solver_fn, check_tw=check_tw, time_scale=ts)

    df = pd.DataFrame(rows)
    csv = BENCH_DIR / f"{tag}_{args.size if args.suite == 'lilim' else args.n}.csv"
    df.to_csv(csv, index=False)

    print("\n=== KẾT QUẢ ===")
    print(df.to_string(index=False))
    feasible = df["feasible"].sum()
    print(f"\nkhả thi: {feasible}/{len(df)} | thời gian suy luận TB: {df['runtime_s'].mean():.2f}s")
    if df["gap_distance_%"].notna().any():
        print(f"gap quãng đường TB so best-known: {df['gap_distance_%'].mean():.2f}%")
    print(f"[csv] {csv}")


if __name__ == "__main__":
    main()
