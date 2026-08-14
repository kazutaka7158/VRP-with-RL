"""Vẽ điểm pickup/delivery của các instance Li & Lim trên đồ thị 2D (tọa độ trừu tượng).

Mỗi instance -> 1 PNG + 1 HTML tương tác trong outputs/maps/lilim/. Pickup xanh, delivery đỏ, nối cặp p->d.
Đơn có p->d > MAX_DIST (unit) tô ĐỎ ĐẬM nét đứt = đơn BẤT KHẢ THI nếu ràng buộc ≤MAX_DIST (sẽ bị drop).
HTML: hover mỗi điểm hiện time window [early, latest] + service time; hover 1 điểm làm nổi điểm ghép cặp.

  uv run python scripts/draw_lilim.py --max-dist 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT
from src.benchmark import load_lilim

INSTANCES = sorted(p.stem for p in (ROOT / "data" / "benchmark" / "lilim" / "100").glob("*.txt"))


def draw(name, max_dist, outdir):
    b = load_lilim(name, 100, with_best_known=False)
    dm = b.distance_matrix
    fig, ax = plt.subplots(figsize=(7, 7))
    over = 0
    for p, d in b.pairs:
        (px, py), (dx, dy) = b.coords[p], b.coords[d]
        far = dm[p][d] > max_dist                          # đơn vượt ràng buộc -> sẽ drop
        over += far
        ax.plot([px, dx], [py, dy],
                color="crimson" if far else "0.7",
                lw=1.6 if far else 0.5, ls="--" if far else "-",
                zorder=3 if far else 1, alpha=0.9 if far else 0.6)
    ps = [b.coords[p] for p, _ in b.pairs]
    ds = [b.coords[d] for _, d in b.pairs]
    ax.scatter([c[0] for c in ps], [c[1] for c in ps], c="tab:blue", s=28, label="pickup", zorder=4)
    ax.scatter([c[0] for c in ds], [c[1] for c in ds], c="tab:red", s=28, marker="s",
               label="delivery", zorder=4)
    ax.set_title(f"{name}  ({len(b.pairs)} đơn, {over} đơn p→d>{max_dist:g} sẽ drop)")
    ax.set_xlabel("x (unit)"); ax.set_ylabel("y (unit)")
    ax.legend(loc="best"); ax.set_aspect("equal"); ax.grid(True, ls=":", alpha=0.4)
    out = outdir / f"{name}.png"
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
    print(f"  {name}: {len(b.pairs)} đơn, {over} vượt {max_dist:g} unit -> {out}", flush=True)


def draw_html(name, max_dist, outdir):
    """HTML tự chứa (SVG + JS): hover hiện time window [early, latest] + service của pickup/delivery."""
    b = load_lilim(name, 100, with_best_known=False)
    dm, tw, sv = b.distance_matrix, b.time_windows, b.service_times
    W = H = 760
    pad = 46
    xs = [b.coords[n][0] for pr in b.pairs for n in pr]
    ys = [b.coords[n][1] for pr in b.pairs for n in pr]
    xmin, xmax, ymin, ymax = min(xs), max(xs), min(ys), max(ys)

    def sx(x): return pad + (x - xmin) / (xmax - xmin + 1e-9) * (W - 2 * pad)
    def sy(y): return H - pad - (y - ymin) / (ymax - ymin + 1e-9) * (H - 2 * pad)  # lật trục y

    lines, nodes, over = [], [], 0
    for oi, (p, d) in enumerate(b.pairs):
        far = dm[p][d] > max_dist
        over += far
        lines.append(f'<line class="lnk o{oi}" x1="{sx(b.coords[p][0]):.1f}" y1="{sy(b.coords[p][1]):.1f}" '
                     f'x2="{sx(b.coords[d][0]):.1f}" y2="{sy(b.coords[d][1]):.1f}" '
                     f'stroke="{"#dc143c" if far else "#bbb"}" stroke-width="{1.6 if far else 0.6}" '
                     f'{"stroke-dasharray=4" if far else ""} opacity="{0.9 if far else 0.5}"/>')
        for nd, kind in ((p, "pickup"), (d, "delivery")):
            cx, cy = sx(b.coords[nd][0]), sy(b.coords[nd][1])
            tip = (f"{kind} #{nd} (đơn {oi})&#10;TW [early {tw[nd][0]:.0f}, latest {tw[nd][1]:.0f}]"
                   f"&#10;service {sv[nd]:.0f}&#10;p→d dist {dm[p][d]:.1f}{' (DROP >'+format(max_dist,'g')+')' if far else ''}")
            common = (f'data-o="{oi}" data-cx="{cx:.1f}" data-cy="{cy:.1f}" '
                      f'onmousemove="show(evt)" onmouseout="hide()" data-tip="{tip}"')
            if kind == "pickup":
                nodes.append(f'<circle class="nd" cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="#1f77b4" {common}/>')
            else:
                nodes.append(f'<rect class="nd" x="{cx-5:.1f}" y="{cy-5:.1f}" width="10" height="10" '
                             f'fill="#d62728" {common}/>')

    svg = (f'<svg id="plot" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
           f'<rect x="0" y="0" width="{W}" height="{H}" fill="#fff" stroke="#ccc"/>'
           + "".join(lines) + "".join(nodes) + "</svg>")
    html = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>{name} — Li&amp;Lim</title><style>
body{{font-family:system-ui,Arial,sans-serif;margin:16px;color:#222}}
h2{{margin:0 0 4px}} .sub{{color:#666;font-size:14px;margin-bottom:10px}}
.legend span{{margin-right:16px;font-size:14px}} .dot{{display:inline-block;width:12px;height:12px;margin-right:4px;vertical-align:middle}}
#tip{{position:fixed;pointer-events:none;background:#111;color:#fff;padding:6px 8px;border-radius:5px;
font-size:12px;white-space:pre;display:none;z-index:10}} .nd{{cursor:pointer}} .nd:hover{{stroke:#000;stroke-width:2}}
.hl{{stroke:#ff9800 !important;stroke-width:3 !important;opacity:1 !important}}</style></head><body>
<h2>{name}</h2>
<div class="sub">{len(b.pairs)} đơn · {over} đơn p→d&gt;{max_dist:g} unit (đỏ nét đứt = drop nếu ràng buộc ≤{max_dist:g}) · hover điểm để xem time window</div>
<div class="legend"><span><span class="dot" style="background:#1f77b4;border-radius:50%"></span>pickup</span>
<span><span class="dot" style="background:#d62728"></span>delivery</span>
<span><span class="dot" style="background:#dc143c"></span>đơn p→d&gt;{max_dist:g} (drop)</span></div>
{svg}
<div id="tip"></div>
<script>
var tip=document.getElementById('tip');
function show(e){{var t=e.target;tip.innerHTML=t.getAttribute('data-tip');tip.style.display='block';
tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px';
var o=t.getAttribute('data-o');document.querySelectorAll('.o'+o).forEach(function(l){{l.classList.add('hl')}});}}
function hide(){{tip.style.display='none';document.querySelectorAll('.lnk').forEach(function(l){{l.classList.remove('hl')}});}}
</script></body></html>"""
    out = outdir / f"{name}.html"
    out.write_text(html, encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dist", type=float, default=40.0, help="ngưỡng đánh dấu đơn p→d bất khả thi")
    args = ap.parse_args()
    outdir = ROOT / "outputs" / "maps" / "lilim"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"[lilim] vẽ {len(INSTANCES)} instance (PNG + HTML) -> {outdir}")
    for name in INSTANCES:
        draw(name, args.max_dist, outdir)
        draw_html(name, args.max_dist, outdir)


if __name__ == "__main__":
    main()
