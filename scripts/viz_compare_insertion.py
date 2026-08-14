"""So sánh QUÁ TRÌNH chèn đơn của 2 phương pháp (θ-rule vs PPO) — 2 bản đồ CẠNH NHAU, chạy ĐỒNG BỘ.

Cùng instance; mỗi bước = một đơn online đến (batch gom stack gộp vào bước đó) nên hai map thẳng hàng.
Nút ▶Chạy tự động tua CẢ HAI map cùng lúc; thanh trượt điều khiển chung.

  uv run python scripts/viz_compare_insertion.py --seed 200 --n 40
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.config import ROOT
from src.data import generate_hanoi_data
from src.instance import build_instance
from src.dynamic_insertion import OnlineState, _sub_instance
from src.cluster_solver import cluster_solve
from src.lns import lns
from src.osrm import osrm_route, osrm_nearest, osrm_matrix
from src.rl.insertion_policy import InsertionPolicy, _route_feats

MD, CAP, SPEED, THETA, N = 40000.0, 5, 25.0, 8000.0, 5


def solve_batch(inst, pairs):
    sub = _sub_instance(inst, pairs)
    r0 = cluster_solve(sub, cap=CAP, max_distance=MD, enforce_tw=True, tw_weight=1.0).routes
    return lns(sub, r0, w_veh=15000, cap=CAP, max_distance=MD, closed=False, iters=300, seed=1, enforce_tw=True)


def load_policy(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    pol = InsertionPolicy(); pol.load_state_dict(ck["policy"]); pol.eval()
    return pol


def make_compare(inst, init, online, policy, seed, out_path):
    """Sinh HTML so sánh θ vs PPO (2 map đồng bộ) cho instance + chia init/online cho trước."""
    snap_c = osrm_nearest([(c[0], c[1]) for c in inst.coords])
    if snap_c is not None:
        inst.coords = np.asarray(snap_c, float)
        m = osrm_matrix([(c[0], c[1]) for c in inst.coords])
        if m is not None:
            inst.distance_matrix = m
    tw = np.asarray(inst.time_windows); coords = np.asarray(inst.coords)
    oid = {}
    for k, (pp, dd) in enumerate(inst.pairs):
        oid[pp] = k; oid[dd] = k

    geo_cache, geo = {}, []
    def gidx(route):
        key = tuple(route)
        if key in geo_cache:
            return geo_cache[key]
        g = None; c = [(coords[n][0], coords[n][1]) for n in route]
        for _ in range(4):
            g = osrm_route(c)
            if g is not None:
                break
        geo_cache[key] = len(geo); geo.append(g["geometry"] if g else [[coords[n][1], coords[n][0]] for n in route])
        return geo_cache[key]
    def ll(n): return [round(float(coords[n][1]), 6), round(float(coords[n][0]), 6)]
    def hm(mn): return f"{int(mn)//60:02d}:{int(mn)%60:02d}"

    r0_shared = [r for r in (solve_batch(inst, [inst.pairs[k] for k in init]) if init else []) if r]

    def decide(state, pk, dl, t_now, mode):
        if mode == "theta":
            state.insert_or_defer(pk, dl, THETA, t_now)
        else:
            c = state.candidates(pk, dl, t_now); rf, df = _route_feats(state, c, pk, dl)
            with torch.no_grad():
                a = int(torch.argmax(policy.logits(rf, df)))
            state.apply_insert(c[a]["ridx"], c[a]["cand"], c[a]["delta"]) if a < len(c) else state.defer(pk, dl)

    def record(mode):
        state = OnlineState(inst, [list(r) for r in r0_shared], cap=CAP, max_distance=MD, speed_kmh=SPEED)
        frames = []
        def snap(cap, arr=None, rev=0):
            m = state.metrics()
            frames.append(dict(routes=[[gidx(r), ll(r[0])] for r in state.routes if r], arr=arr, cap=cap, rev=rev,
                               stack=[oid[pp] for pp, _, _ in state.stack],
                               st=[m["vehicles"], m["inserted"], m["deferred"], m["lost"]]))
        snap(f"Batch khởi tạo: {len(init)} đơn · {state.metrics()['vehicles']} tài xế", rev=0)
        rev = 0
        for k in online:
            pk, dl = inst.pairs[k]; t = tw[pk][0]; rev += 1
            decide(state, pk, dl, t, mode)
            ev = state.last_event
            note = ""
            if state.should_batch(t, N):
                kb = len([r for r in state.routes if r]); state.batch_reopt(t)
                note = f" · BATCH +{len([r for r in state.routes if r])-kb} xe"
            act = f"CHÈN → tài xế {ev['ridx']} (Δ+{ev['delta']/1000:.1f}km)" if ev["kind"] == "insert" else f"HOÃN (stack {len(state.stack)})"
            snap(f"t={hm(t)} · Đơn #{k}: {act}{note}", dict(p=ll(pk), d=ll(dl), kind=ev["kind"], oid=k), rev)
        state.batch_reopt(float(tw[:, 1].max()))
        mf = state.metrics()
        snap(f"XONG · {mf['vehicles']} xe / {mf['km']:.0f}km · chèn {mf['inserted']} · hoãn {mf['deferred']} · mất {mf['lost']}", rev=rev)
        return frames

    fa, fb = record("theta"), record("ppo")
    pts = [[ll(pp), ll(dd), hm(tw[pp][0]), hm(tw[pp][1])] for pp, dd in inst.pairs]
    center = [float(coords[:, 1].mean()), float(coords[:, 0].mean())]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_render(fa, fb, geo, pts, init, online, center, seed), encoding="utf-8")
    print(f"[compare] {out_path.name}: θ {fa[-1]['st']} | PPO {fb[-1]['st']} ({len(fa)} bước)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=200)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--init-count", type=int, default=0)
    ap.add_argument("--split-min", type=float, default=40.0)
    ap.add_argument("--policy", default=str(ROOT / "outputs" / "rl" / "dynamic_insertion" / "insertion_ppo.pt"))
    args = ap.parse_args()
    policy = load_policy(args.policy)
    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=args.n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    tw = np.asarray(inst.time_windows)
    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    if args.init_count > 0:
        init, online = orders[:args.init_count], orders[args.init_count:]
    else:
        t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
        init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + args.split_min]
        online = [k for k in orders if k not in init]
    nsuf = "" if args.n == 40 else f"_n{args.n}"
    out = ROOT / "outputs" / "maps" / "dynamic_insertion" / f"compare_theta_ppo{nsuf}_seed{args.seed}.html"
    make_compare(inst, init, online, policy, args.seed, out)


def _render(FA, FB, geo, pts, ini, onl, center, seed):
    import json as J
    d = dict(FA=J.dumps(FA), FB=J.dumps(FB), G=J.dumps(geo), P=J.dumps(pts), C=J.dumps(center),
             INI=J.dumps(list(ini)), ONL=J.dumps(list(onl)), NF=len(FA) - 1, seed=seed)
    return """<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>So sánh θ vs PPO — seed %(seed)s</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><style>
body{font-family:system-ui,Arial;margin:0;background:#f8fafc}
#bar{padding:8px 12px;background:#fff;border-bottom:1px solid #e2e8f0}
button{font-size:14px;padding:4px 12px;margin-right:6px;cursor:pointer}#rng{width:55%%;vertical-align:middle}
.wrap{display:flex;gap:6px;padding:6px}.col{flex:1;background:#fff;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden}
.hd{padding:6px 10px;font-weight:700;color:#fff}.hd.a{background:#0ea5e9}.hd.b{background:#8b5cf6}
.mp{height:66vh}.cap{padding:6px 10px;font-size:13px;min-height:20px;border-top:1px solid #eee}
.st{padding:4px 10px;font-size:12px;color:#334155;background:#f1f5f9}.chip{display:inline-block;background:#fee2e2;color:#991b1b;border-radius:8px;padding:0 6px;margin:1px;font-size:11px}
.lg{font-size:12px;color:#475569}.lg b{color:#166534}</style></head><body>
<div id="bar"><b>So sánh quá trình chèn đơn: θ-rule vs PPO</b> (seed %(seed)s) — bấm ▶Chạy để tua ĐỒNG BỘ cả hai
<div style="margin-top:6px">
<button onclick="go(-1)">◀</button><button onclick="tog()" id="pb">▶ Chạy</button><button onclick="go(1)">▶</button>
<input id="rng" type="range" min="0" max="%(NF)s" value="0" oninput="show(+this.value)"> <span id="idx"></span>
&nbsp;<span class="lg"><b>●</b> pickup · <span style="color:#3b82f6">●</span> delivery · 🚗 tài xế · <span style="color:#f59e0b">◯</span> đơn mới</span></div></div>
<div class="wrap">
<div class="col"><div class="hd a">θ-rule (ngưỡng 8km)</div><div id="mA" class="mp"></div><div class="st" id="sA"></div><div class="cap" id="cA"></div></div>
<div class="col"><div class="hd b">PPO (học)</div><div id="mB" class="mp"></div><div class="st" id="sB"></div><div class="cap" id="cB"></div></div>
</div>
<script>
var FA=%(FA)s, FB=%(FB)s, G=%(G)s, PTS=%(P)s, INI=%(INI)s, ONL=%(ONL)s, cur=0, timer=null;
function mk(id){var m=L.map(id).setView(%(C)s,12);
  L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:18,attribution:'© OSM'}).addTo(m);
  return {map:m,base:L.layerGroup().addTo(m),layer:L.layerGroup().addTo(m)};}
var MA=mk('mA'), MB=mk('mB');
function col(ri){return 'hsl('+Math.round((ri*137.508)%%360)+',68%%,47%%)';}
function dv(c){return L.divIcon({className:'',iconSize:[22,22],iconAnchor:[11,11],
  html:'<div style="background:'+c+';border:2px solid #fff;border-radius:50%%;width:20px;height:20px;display:flex;align-items:center;justify-content:center;box-shadow:0 0 3px rgba(0,0,0,.6);font-size:12px">🚗</div>'});}
function pt(base,id){var q=PTS[id];
  L.circleMarker(q[0],{radius:4.5,color:'#166534',weight:1,fillColor:'#22c55e',fillOpacity:.95}).addTo(base).bindTooltip('#'+id+' pickup '+q[2]+'–'+q[3]);
  L.circleMarker(q[1],{radius:4.5,color:'#1e3a8a',weight:1,fillColor:'#3b82f6',fillOpacity:.95}).addTo(base).bindTooltip('#'+id+' delivery '+q[2]+'–'+q[3]);
  L.polyline([q[0],q[1]],{color:'#9ca3af',weight:1,opacity:.45,dashArray:'4 3'}).addTo(base);}
function draw(M,F,capEl,stEl,i){M.base.clearLayers();M.layer.clearLayers();var f=F[i];
  INI.forEach(function(id){pt(M.base,id);});for(var j=0;j<f.rev;j++)pt(M.base,ONL[j]);
  f.routes.forEach(function(r,ri){var c=col(ri);
    L.polyline(G[r[0]],{color:c,weight:3,opacity:.85}).addTo(M.layer);
    L.marker(r[1],{icon:dv(c)}).addTo(M.layer);});
  if(f.arr){var ac=f.arr.kind=='insert'?'#16a34a':'#dc2626';
    L.polyline([f.arr.p,f.arr.d],{color:ac,weight:3,dashArray:'6 4'}).addTo(M.layer);
    L.circleMarker(f.arr.p,{radius:9,color:'#f59e0b',weight:3.5,fill:false}).addTo(M.layer);
    L.circleMarker(f.arr.d,{radius:9,color:'#f59e0b',weight:3.5,fill:false}).addTo(M.layer);}
  var s=f.st; stEl.innerHTML='🚗 '+s[0]+' xe · chèn '+s[1]+' · hoãn '+s[2]+' · mất '+s[3]+
    (f.stack.length?' · 📦 '+f.stack.map(function(o){return '<span class=chip>#'+o+'</span>';}).join(''):'');
  capEl.textContent=f.cap;}
function show(i){cur=i;draw(MA,FA,document.getElementById('cA'),document.getElementById('sA'),i);
  draw(MB,FB,document.getElementById('cB'),document.getElementById('sB'),i);
  document.getElementById('rng').value=i;document.getElementById('idx').textContent=(i+1)+'/'+FA.length;}
function go(dd){show(Math.max(0,Math.min(FA.length-1,cur+dd)));}
function tog(){var b=document.getElementById('pb');if(timer){clearInterval(timer);timer=null;b.textContent='▶ Chạy';}
  else{b.textContent='⏸ Dừng';timer=setInterval(function(){if(cur>=FA.length-1){clearInterval(timer);timer=null;b.textContent='▶ Chạy';}else go(1);},1000);}}
setTimeout(function(){MA.map.invalidateSize();MB.map.invalidateSize();show(0);},200);
</script></body></html>""" % d


if __name__ == "__main__":
    main()
