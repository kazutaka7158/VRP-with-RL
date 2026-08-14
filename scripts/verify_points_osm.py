"""Tải tile OSM thật, ghép bằng PIL, chồng điểm pickup/delivery (đã snap lên đường) -> PNG để kiểm
mắt thường xem điểm có rơi xuống sông/hồ không.

  uv run python scripts/verify_points_osm.py --seed 200
"""
import argparse, io, math, sys, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image, ImageDraw

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.osrm import osrm_nearest

TILE = 256
UA = {"User-Agent": "vrp-research/1.0 (point verification)"}


def deg2num(lng, lat, z):
    lat_r = math.radians(lat)
    n = 2 ** z
    x = (lng + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n
    return x, y


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--zoom", type=int, default=13); args = ap.parse_args()
    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40, capacity=5,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    snap = np.asarray(osrm_nearest([(c[0], c[1]) for c in inst.coords]))
    lngs, lats = snap[:, 0], snap[:, 1]
    z = args.zoom
    xs = [deg2num(l, la, z)[0] for l, la in zip(lngs, lats)]
    ys = [deg2num(l, la, z)[1] for l, la in zip(lngs, lats)]
    x0, x1 = int(min(xs)) - 1, int(max(xs)) + 1
    y0, y1 = int(min(ys)) - 1, int(max(ys)) + 1
    W, H = (x1 - x0 + 1) * TILE, (y1 - y0 + 1) * TILE
    canvas = Image.new("RGB", (W, H))
    for tx in range(x0, x1 + 1):
        for ty in range(y0, y1 + 1):
            url = f"https://tile.openstreetmap.org/{z}/{tx}/{ty}.png"
            try:
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=20) as r:
                    tile = Image.open(io.BytesIO(r.read())).convert("RGB")
                canvas.paste(tile, ((tx - x0) * TILE, (ty - y0) * TILE))
            except Exception as e:
                print(f"tile {tx},{ty} lỗi: {e}")
    draw = ImageDraw.Draw(canvas)
    deliv = {dd for _, dd in inst.pairs}
    for i, (lng, lat) in enumerate(zip(lngs, lats)):
        px = (deg2num(lng, lat, z)[0] - x0) * TILE
        py = (deg2num(lng, lat, z)[1] - y0) * TILE
        r = 5
        col = (214, 39, 40) if i in deliv else (31, 119, 180)     # delivery đỏ, pickup xanh
        draw.ellipse([px - r, py - r, px + r, py + r], fill=col, outline=(0, 0, 0))
    out = ROOT / "outputs" / "maps" / "constrained_map" / f"verify_points_seed{args.seed}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(f"[verify] {len(lngs)} điểm (đã snap) -> {out}")


if __name__ == "__main__":
    main()
