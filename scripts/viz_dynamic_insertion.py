"""Trực quan hoá QUÁ TRÌNH chèn đơn trực tuyến (dynamic insertion có TW).

Sinh synthetic data RIÊNG cho bài toán này (lưu data/dynamic_insertion/), mô phỏng chuỗi request đến theo
thời gian và GHI LẠI từng bước (batch đầu → mỗi lần chèn/hoãn → batch gom stack). Xuất HTML tự chứa (SVG+JS)
có thanh trượt bước: mỗi bước hiện tuyến hiện tại + đơn vừa đến (CHÈN xanh / HOÃN đỏ).

  uv run python scripts/viz_dynamic_insertion.py --seed 200
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.dynamic_insertion import OnlineState, _sub_instance
from src.cluster_solver import cluster_solve
from src.lns import lns

MD, CAP, SPEED = 40000.0, 5, 25.0
_KM_LAT, _KM_LNG = 111.0, 103.8
W = H = 780
PAD = 44


def solve_batch(inst, pairs):
    sub = _sub_instance(inst, pairs)
    r0 = cluster_solve(sub, cap=CAP, max_distance=MD, enforce_tw=True, tw_weight=1.0).routes
    return lns(sub, r0, w_veh=15000, cap=CAP, max_distance=MD, closed=False, iters=300, seed=1, enforce_tw=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--theta-km", type=float, default=8.0)
    ap.add_argument("--batch-n", type=int, default=5)
    ap.add_argument("--split-min", type=float, default=40.0)
    args = ap.parse_args()

    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=40, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    tw = np.asarray(inst.time_windows)
    coords = np.asarray(inst.coords)
    deliv = {dd for _, dd in inst.pairs}
    theta = args.theta_km * 1000.0

    # Chia batch đầu / đến lẻ theo thời điểm mở cửa sổ pickup.
    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
    init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + args.split_min]
    online = [k for k in orders if k not in init]

    # --- Lưu synthetic data riêng cho bài toán ---
    ddir = ROOT / "data" / "dynamic_insertion"; ddir.mkdir(parents=True, exist_ok=True)
    np.savez(ddir / f"instance_seed{args.seed}.npz", coords=coords, pairs=np.array(inst.pairs),
             time_windows=tw, service_times=np.asarray(inst.service_times), demands=np.asarray(inst.demands),
             init=np.array(init), online=np.array(online))
    print(f"[data] lưu -> {ddir / f'instance_seed{args.seed}.npz'} (batch đầu {len(init)} · đến lẻ {len(online)})")

    # --- Toạ độ SVG (quy về km rồi scale) ---
    xy = coords.copy(); xy[:, 0] *= _KM_LNG; xy[:, 1] *= _KM_LAT
    xmin, ymin = xy.min(0); xmax, ymax = xy.max(0)
    def S(n):
        x = PAD + (xy[n, 0] - xmin) / (xmax - xmin + 1e-9) * (W - 2 * PAD)
        y = H - PAD - (xy[n, 1] - ymin) / (ymax - ymin + 1e-9) * (H - 2 * PAD)
        return [round(x, 1), round(y, 1)]
    def rt_xy(routes):
        return [[S(n) + [1 if n in deliv else 0] for n in r] for r in routes if r]

    allpts = [S(n) + [1 if n in deliv else 0] for n in range(len(coords)) if n in deliv or any(n == pp for pp, _ in inst.pairs)]

    def hm(m): return f"{int(m)//60:02d}:{int(m)%60:02d}"

    # --- Mô phỏng + ghi frame ---
    frames = []
    state = OnlineState(inst, solve_batch(inst, [inst.pairs[k] for k in init]),
                        cap=CAP, max_distance=MD, speed_kmh=SPEED)
    m0 = state.metrics()
    frames.append(dict(cap=f"Bước 0 — Batch khởi tạo: {len(init)} đơn · {m0['vehicles']} tài xế · {m0['km']:.1f} km",
                       routes=rt_xy(state.routes), arr=None, stack=0))
    for k in online:
        pk, dl = inst.pairs[k]; t_now = tw[pk][0]
        state.insert_or_defer(pk, dl, theta, t_now)
        ev = state.last_event
        if ev["kind"] == "insert":
            cap = f"t={hm(t_now)} — Đơn #{k} đến → CHÈN vào tài xế {ev['ridx']} (Δ +{ev['delta']/1000:.1f} km)"
        else:
            cap = f"t={hm(t_now)} — Đơn #{k} đến → HOÃN (stack: {len(state.stack)} đơn)"
        frames.append(dict(cap=cap, routes=rt_xy(state.routes),
                           arr=dict(p=S(pk), d=S(dl), kind=ev["kind"], ridx=ev["ridx"]),
                           stack=len(state.stack)))
        if len(state.stack) >= args.batch_n:
            kb = len([r for r in state.routes if r]); state.batch_reopt(t_now)
            ka = len([r for r in state.routes if r])
            frames.append(dict(cap=f"t={hm(t_now)} — BATCH gom stack → +{ka-kb} tài xế mới",
                               routes=rt_xy(state.routes), arr=None, stack=0))
    kb = len([r for r in state.routes if r]); state.batch_reopt(float(tw[:, 1].max()))
    ka = len([r for r in state.routes if r]); mf = state.metrics()
    frames.append(dict(cap=f"Kết thúc — BATCH cuối → +{ka-kb} tài xế · TỔNG {mf['vehicles']} xe / {mf['km']:.1f} km / "
                           f"chèn {mf['inserted']} · hoãn {mf['deferred']} · mất {mf['lost']} · trễ {mf['late']:.0f}p",
                       routes=rt_xy(state.routes), arr=None, stack=0))

    # --- HTML tự chứa ---
    html = _render(frames, allpts, W, H, args.seed, len(init), len(online))
    odir = ROOT / "outputs" / "maps" / "dynamic_insertion"; odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"insertion_process_seed{args.seed}.html"
    out.write_text(html, encoding="utf-8")
    print(f"[viz] {len(frames)} bước -> {out}")


def _render(frames, allpts, W, H, seed, ninit, nonline):
    data = json.dumps(frames, ensure_ascii=False)
    pts = json.dumps(allpts)
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<title>Dynamic insertion — seed {seed}</title><style>
body{{font-family:system-ui,Arial,sans-serif;margin:14px;color:#1a1a1a}}
h2{{margin:0 0 2px}} .sub{{color:#666;font-size:13px;margin-bottom:8px}}
#cap{{font-size:15px;font-weight:600;margin:8px 0;min-height:22px}}
.ctrl{{margin:6px 0}} button{{font-size:14px;padding:3px 10px;margin-right:6px;cursor:pointer}}
#rng{{width:640px;vertical-align:middle}} .lg span{{margin-right:14px;font-size:13px}}
.dot{{display:inline-block;width:11px;height:11px;margin-right:3px;vertical-align:middle}}</style></head><body>
<h2>Quá trình chèn đơn trực tuyến (dynamic insertion + cửa sổ thời gian)</h2>
<div class="sub">seed {seed} · {ninit} đơn batch đầu · {nonline} đơn đến lẻ · điểm tròn = pickup, vuông = delivery ·
<span class="lg"><span class="dot" style="background:#16a34a;border-radius:50%"></span>đơn CHÈN
<span class="dot" style="background:#dc2626"></span>đơn HOÃN</span></div>
<div id="cap"></div>
<div class="ctrl"><button onclick="go(-1)">◀ Trước</button><button onclick="tog()" id="pb">▶ Chạy</button>
<button onclick="go(1)">Sau ▶</button> <input id="rng" type="range" min="0" max="{len(frames)-1}" value="0" oninput="show(+this.value)"> <span id="idx"></span></div>
<svg id="sv" width="{W}" height="{H}" style="border:1px solid #ddd;background:#fff"></svg>
<script>
var F={data}, PTS={pts}, cur=0, timer=null;
var SV=document.getElementById('sv'), NS='http://www.w3.org/2000/svg';
function el(t,a){{var e=document.createElementNS(NS,t);for(var k in a)e.setAttribute(k,a[k]);return e;}}
function hsl(i,n){{return 'hsl('+Math.round(i*360/Math.max(n,1))+',70%,45%)';}}
function show(i){{cur=i;SV.innerHTML='';
  PTS.forEach(function(p){{ // nền mờ toàn bộ điểm
    if(p[2]) SV.appendChild(el('rect',{{x:p[0]-2.5,y:p[1]-2.5,width:5,height:5,fill:'#e5e7eb'}}));
    else SV.appendChild(el('circle',{{cx:p[0],cy:p[1],r:2.5,fill:'#e5e7eb'}}));}});
  var f=F[i];
  f.routes.forEach(function(r,ri){{var c=hsl(ri,f.routes.length);
    var d='M'+r.map(function(p){{return p[0]+' '+p[1];}}).join(' L ');
    SV.appendChild(el('path',{{d:d,stroke:c,'stroke-width':1.6,fill:'none',opacity:0.85}}));
    if(r.length) SV.appendChild(el('path',{{d:'M'+(r[0][0])+' '+(r[0][1])+' m-6,-6 l12,0 l-6,10 z',fill:c,stroke:'#000','stroke-width':0.4}})); // sao xuất phát
    r.forEach(function(p){{ if(p[2]) SV.appendChild(el('rect',{{x:p[0]-3.5,y:p[1]-3.5,width:7,height:7,fill:c,stroke:'#000','stroke-width':0.3}}));
      else SV.appendChild(el('circle',{{cx:p[0],cy:p[1],r:3.5,fill:c,stroke:'#000','stroke-width':0.3}}));}});}});
  if(f.arr){{var col=f.arr.kind=='insert'?'#16a34a':'#dc2626';
    SV.appendChild(el('line',{{x1:f.arr.p[0],y1:f.arr.p[1],x2:f.arr.d[0],y2:f.arr.d[1],stroke:col,'stroke-width':2,'stroke-dasharray':'5 3'}}));
    SV.appendChild(el('circle',{{cx:f.arr.p[0],cy:f.arr.p[1],r:8,fill:'none',stroke:col,'stroke-width':2.5}}));
    SV.appendChild(el('rect',{{x:f.arr.d[0]-6,y:f.arr.d[1]-6,width:12,height:12,fill:'none',stroke:col,'stroke-width':2.5}}));}}
  document.getElementById('cap').textContent=f.cap;
  document.getElementById('rng').value=i; document.getElementById('idx').textContent=(i+1)+'/'+F.length;}}
function go(d){{show(Math.max(0,Math.min(F.length-1,cur+d)));}}
function tog(){{var b=document.getElementById('pb');
  if(timer){{clearInterval(timer);timer=null;b.textContent='▶ Chạy';}}
  else{{b.textContent='⏸ Dừng';timer=setInterval(function(){{if(cur>=F.length-1){{clearInterval(timer);timer=null;b.textContent='▶ Chạy';}}else go(1);}},700);}}}}
show(0);
</script></body></html>"""


if __name__ == "__main__":
    main()
