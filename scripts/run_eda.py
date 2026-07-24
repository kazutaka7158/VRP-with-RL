"""CLI: nạp một split LaDe và sinh biểu đồ EDA + bản đồ điểm.

Ví dụ: uv run python scripts/run_eda.py --dataset pickup --city yt
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_lade
from src.viz import generate_eda_figures, points_map


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["pickup", "delivery"], default="pickup")
    ap.add_argument("--city", default="yt")
    args = ap.parse_args()

    df = load_lade(args.dataset, args.city)
    print(f"[shape] {df.shape}")
    print(f"[dtypes]\n{df.dtypes}")
    print(f"[head]\n{df.head()}")

    figs = generate_eda_figures(df, args.dataset, args.city)
    m = points_map(df, args.dataset, args.city)

    print("\n[figures]")
    for f in figs:
        print(f"  {f}")
    print(f"[map] {m}")


if __name__ == "__main__":
    main()
