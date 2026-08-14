"""Trực quan hoá QUÁ TRÌNH chèn đơn trên BẢN ĐỒ ĐƯỜNG BỘ THẬT (Leaflet + OSM, tuyến bám đường OSRM).

Full animation từng bước: batch đầu -> mỗi chèn/hoãn -> batch gom stack. Có thanh trượt + nút chạy, và
**BOX STACK** hiển thị các request đang bị đẩy vào hàng chờ (hoãn) tại mỗi bước.

  uv run python scripts/viz_dynamic_insertion_osrm.py --seed 200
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
from src.osrm import osrm_route, osrm_nearest, osrm_matrix
import torch
from src.rl.insertion_policy import InsertionPolicy, _route_feats

MD, CAP, SPEED = 40000.0, 5, 25.0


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
    ap.add_argument("--n", type=int, default=40, help="tổng số đơn")
    ap.add_argument("--init-count", type=int, default=0, help="số đơn batch đầu (chia theo SỐ LƯỢNG); 0 = dùng split-min")
    ap.add_argument("--policy", default=None, help="checkpoint PPO (vd outputs/rl/dynamic_insertion/insertion_ppo.pt); mặc định = quy tắc θ")
    args = ap.parse_args()

    policy = None
    if args.policy:
        ck = torch.load(args.policy, map_location="cpu", weights_only=False)
        policy = InsertionPolicy(); policy.load_state_dict(ck["policy"]); policy.eval()

    def decide(state, pk, dl, t_now):
        if policy is None:
            state.insert_or_defer(pk, dl, args.theta_km * 1000.0, t_now)
            return
        cands = state.candidates(pk, dl, t_now)
        rf, df = _route_feats(state, cands, pk, dl)
        with torch.no_grad():
            a = int(torch.argmax(policy.logits(rf, df)))
        if a < len(cands):
            state.apply_insert(cands[a]["ridx"], cands[a]["cand"], cands[a]["delta"])
        else:
            state.defer(pk, dl)

    p, d = generate_hanoi_data(seed=args.seed)
    inst = build_instance(p, d, num_requests=args.n, dynamic_start=True, max_distance_km=40, capacity=CAP,
                          distance="road", seed=args.seed, delivery_deadline_min=60)
    # SNAP điểm lên mạng lưới đường bộ OSRM -> không rơi vào sông/hồ; cập nhật ma trận cho nhất quán.
    snap = osrm_nearest([(c[0], c[1]) for c in inst.coords])
    if snap is not None:
        inst.coords = np.asarray(snap, dtype=float)
        m = osrm_matrix([(c[0], c[1]) for c in inst.coords])
        if m is not None:
            inst.distance_matrix = m
    tw = np.asarray(inst.time_windows)
    coords = np.asarray(inst.coords)               # [lng, lat] (đã snap lên đường)
    deliv = {dd for _, dd in inst.pairs}
    oid = {}                                       # node -> order id
    for k, (pp, dd) in enumerate(inst.pairs):
        oid[pp] = k; oid[dd] = k
    theta = args.theta_km * 1000.0

    orders = sorted(range(len(inst.pairs)), key=lambda k: tw[inst.pairs[k][0]][0])
    if args.init_count > 0:                            # chia theo SỐ LƯỢNG: N đơn mở sớm nhất = batch đầu
        init = orders[:args.init_count]; online = orders[args.init_count:]
    else:
        t0 = min(tw[inst.pairs[k][0]][0] for k in orders)
        init = [k for k in orders if tw[inst.pairs[k][0]][0] <= t0 + args.split_min]
        online = [k for k in orders if k not in init]

    # cache hình học đường bộ theo dãy node tuyến (tài xế xuất phát tại pickup đầu)
    geo_cache, geo_list = {}, []
    def geom_idx(route):
        key = tuple(route)
        if key in geo_cache:
            return geo_cache[key]
        g = None
        c = [(coords[n][0], coords[n][1]) for n in route]
        for _ in range(4):
            g = osrm_route(c)
            if g is not None:
                break
        latlng = g["geometry"] if g else [[coords[n][1], coords[n][0]] for n in route]
        geo_cache[key] = len(geo_list); geo_list.append(latlng)
        return geo_cache[key]

    def ll(n):
        return [round(float(coords[n][1]), 6), round(float(coords[n][0]), 6)]

    def hm(m): return f"{int(m)//60:02d}:{int(m)%60:02d}"

    frames = []
    def snap(cap, arr=None, rev=0):
        rts = [[geom_idx(r), ll(r[0])] for r in state.routes if r]      # (geo idx, toạ độ tài xế)
        stk = [[oid[pp], hm(tw[pp][0]), hm(tw[pp][1])] for pp, dd, _ in state.stack]  # [id, sớm, muộn]
        frames.append(dict(cap=cap, routes=rts, arr=arr, stack=stk, rev=rev))

    state = OnlineState(inst, solve_batch(inst, [inst.pairs[k] for k in init]),
                        cap=CAP, max_distance=MD, speed_kmh=SPEED)
    m0 = state.metrics()
    snap(f"Bước 0 — Batch khởi tạo: {len(init)} đơn · {m0['vehicles']} tài xế · {m0['km']:.1f} km", rev=0)
    revealed = 0
    for k in online:
        pk, dl = inst.pairs[k]; t_now = tw[pk][0]
        revealed += 1                                                   # đơn online này vừa XUẤT HIỆN
        decide(state, pk, dl, t_now)
        ev = state.last_event
        arr = dict(p=ll(pk), d=ll(dl), kind=ev["kind"], oid=k)
        if ev["kind"] == "insert":
            snap(f"t={hm(t_now)} — Đơn #{k} → CHÈN vào tài xế {ev['ridx']} (Δ +{ev['delta']/1000:.1f} km)", arr, revealed)
        else:
            snap(f"t={hm(t_now)} — Đơn #{k} → HOÃN vào stack ({len(state.stack)} đơn)", arr, revealed)
        if state.should_batch(t_now, args.batch_n):
            kb = len([r for r in state.routes if r]); state.batch_reopt(t_now)
            snap(f"t={hm(t_now)} — BATCH gom stack → +{len([r for r in state.routes if r])-kb} tài xế mới", rev=revealed)
    kb = len([r for r in state.routes if r]); state.batch_reopt(float(tw[:, 1].max()))
    mf = state.metrics()
    snap(f"Kết thúc — TỔNG {mf['vehicles']} xe / {mf['km']:.1f} km · chèn {mf['inserted']} · hoãn {mf['deferred']} "
         f"· mất {mf['lost']} · trễ {mf['late']:.0f}p", rev=revealed)

    pts_by_id = [[ll(pp), ll(dd), hm(tw[pp][0]), hm(tw[pp][1])]   # [pickup, delivery, TW sớm, TW muộn]
                 for pp, dd in inst.pairs]
    center = [float(coords[:, 1].mean()), float(coords[:, 0].mean())]
    html = _render(frames, geo_list, pts_by_id, init, online, center, args.seed, len(init), len(online))
    odir = ROOT / "outputs" / "maps" / "dynamic_insertion"; odir.mkdir(parents=True, exist_ok=True)
    tag = "ppo" if policy is not None else "osrm"
    nsuf = "" if args.n == 40 else f"_n{args.n}"
    out = odir / f"insertion_{tag}{nsuf}_seed{args.seed}.html"
    out.write_text(html, encoding="utf-8")
    print(f"[viz] {len(frames)} bước · {len(geo_list)} tuyến bám đường -> {out}")


def _render(frames, geo, pts, init_ids, online_ids, center, seed, ninit, nonline):
    F = json.dumps(frames); G = json.dumps(geo); P = json.dumps(pts); C = json.dumps(center)
    INI = json.dumps(list(init_ids)); ONL = json.dumps(list(online_ids))
    return f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Insertion OSRM — seed {seed}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><style>
body{{font-family:system-ui,Arial;margin:0}} #map{{height:78vh}}
#bar{{padding:8px 12px}} #cap{{font-weight:600;font-size:15px;margin:4px 0;min-height:20px}}
button{{font-size:14px;padding:3px 10px;margin-right:6px;cursor:pointer}} #rng{{width:60%;vertical-align:middle}}
#stackbox{{position:absolute;top:70px;right:12px;z-index:1000;background:rgba(255,255,255,.94);border:1px solid #bbb;
border-radius:8px;padding:8px 10px;font-size:13px;max-width:200px;box-shadow:0 1px 4px rgba(0,0,0,.2)}}
#stackbox b{{color:#dc2626}} .chip{{display:block;background:#fee2e2;color:#991b1b;border-radius:6px;
padding:3px 7px;margin:3px 0;font-size:12px;line-height:1.35}} .chip b{{color:#7f1d1d}}
.chip .tw{{color:#555}}</style></head><body>
<div id="bar"><div id="cap"></div>
<button onclick="go(-1)">◀</button><button onclick="tog()" id="pb">▶ Chạy</button><button onclick="go(1)">▶</button>
<input id="rng" type="range" min="0" max="{len(frames)-1}" value="0" oninput="show(+this.value)"> <span id="idx"></span></div>
<div id="map"></div>
<div id="stackbox">
<div style="font-size:12px;color:#333;margin-bottom:6px;line-height:1.6">
<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#22c55e;border:1px solid #166534"></span> pickup
&nbsp;<span style="display:inline-block;width:11px;height:11px;border-radius:50%;background:#3b82f6;border:1px solid #1e3a8a"></span> delivery<br>
🚗 tài xế &nbsp;<span style="display:inline-block;width:11px;height:11px;border-radius:50%;border:2px solid #f59e0b"></span> đơn mới đến</div>
<b>📦 Stack hoãn</b><div id="stk">—</div></div>
<script>
var F={F}, G={G}, PTS={P}, INI={INI}, ONL={ONL}, cur=0, timer=null;
var map=L.map('map').setView({C},12);
L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:18,attribution:'© OpenStreetMap'}}).addTo(map);
var base=L.layerGroup().addTo(map);      // điểm đã XUẤT HIỆN (batch đầu + online lộ dần)
var layer=L.layerGroup().addTo(map);     // tuyến + đơn đang xử lý
function col(ri){{return 'hsl('+Math.round((ri*137.508)%360)+',68%,47%)';}}  // màu ỔN ĐỊNH theo chỉ số tuyến (góc vàng)
function drawPt(id){{var q=PTS[id];  // pickup = chấm XANH LÁ, delivery = chấm XANH DƯƠNG (giống constrained_map)
  L.circleMarker(q[0],{{radius:5,color:'#166534',weight:1.2,fillColor:'#22c55e',fillOpacity:.95}}).addTo(base).bindTooltip('Đơn #'+id+' · PICKUP · '+q[2]+'–'+q[3]);
  L.circleMarker(q[1],{{radius:5,color:'#1e3a8a',weight:1.2,fillColor:'#3b82f6',fillOpacity:.95}}).addTo(base).bindTooltip('Đơn #'+id+' · DELIVERY · '+q[2]+'–'+q[3]);
  L.polyline([q[0],q[1]],{{color:'#9ca3af',weight:1,opacity:.5,dashArray:'4 3'}}).addTo(base);}}
function dvIcon(c){{return L.divIcon({{className:'',iconSize:[24,24],iconAnchor:[12,12],
  html:'<div style="background:'+c+';border:2px solid #fff;border-radius:50%;width:22px;height:22px;display:flex;align-items:center;justify-content:center;box-shadow:0 0 3px rgba(0,0,0,.6);font-size:13px">🚗</div>'}});}}
function show(i){{cur=i;layer.clearLayers();base.clearLayers();var f=F[i];
  INI.forEach(function(id){{drawPt(id);}});                       // batch đầu: luôn hiện
  for(var j=0;j<f.rev;j++) drawPt(ONL[j]);                        // online: lộ dần
  f.routes.forEach(function(r,ri){{var c=col(ri);
    L.polyline(G[r[0]],{{color:c,weight:3,opacity:.85}}).addTo(layer);
    L.marker(r[1],{{icon:dvIcon(c)}}).addTo(layer).bindTooltip('Tài xế '+ri);}});
  if(f.arr){{var acol=f.arr.kind=='insert'?'#16a34a':'#dc2626';  // đơn vừa đến: viền vàng + nối insert(xanh)/hoãn(đỏ)
    L.polyline([f.arr.p,f.arr.d],{{color:acol,weight:3,dashArray:'6 4'}}).addTo(layer);
    L.circleMarker(f.arr.p,{{radius:10,color:'#f59e0b',weight:3.5,fill:false}}).addTo(layer).bindTooltip('MỚI: Đơn #'+f.arr.oid+' (pickup)');
    L.circleMarker(f.arr.d,{{radius:10,color:'#f59e0b',weight:3.5,fill:false}}).addTo(layer).bindTooltip('MỚI: Đơn #'+f.arr.oid+' (delivery)');}}
  document.getElementById('cap').textContent=f.cap;
  document.getElementById('rng').value=i; document.getElementById('idx').textContent=(i+1)+'/'+F.length;
  var s=f.stack.length?f.stack.map(function(o){{return '<div class=chip><b>#'+o[0]+'</b> '
    +'<span class=tw>'+o[1]+'–'+o[2]+'</span></div>';}}).join(''):'—';
  document.getElementById('stk').innerHTML=s+(f.stack.length?'<div style="margin-top:4px;color:#666">'+f.stack.length+' đơn chờ batch</div>':'');}}
function go(d){{show(Math.max(0,Math.min(F.length-1,cur+d)));}}
function tog(){{var b=document.getElementById('pb');if(timer){{clearInterval(timer);timer=null;b.textContent='▶ Chạy';}}
  else{{b.textContent='⏸ Dừng';timer=setInterval(function(){{if(cur>=F.length-1){{clearInterval(timer);timer=null;b.textContent='▶ Chạy';}}else go(1);}},900);}}}}
show(0);
</script></body></html>"""


if __name__ == "__main__":
    main()
