"""RL solver: nạp mô hình đã huấn luyện và sinh Solution từ Instance.

Cùng giao diện với OR-Tools (`solver_fn(instance) -> Solution`) nên dùng được cho cả
vẽ bản đồ (`solution_map`) lẫn đánh giá benchmark (`run_suite`).
"""

import numpy as np
import torch
from torch.distributions import Categorical

from ..solver import Solution
from .actor import Actor
from .critic import Critic
from .data import node_features
from .encoder import Encoder, LSTMEncoder
from .env_static import StaticPDPEnv


def load_model(path, device: str = "cpu"):
    """Nạp checkpoint .pt -> (encoder, actor, config)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    d = cfg["d_model"]
    EncCls = LSTMEncoder if cfg.get("encoder_type") == "lstm" else Encoder
    encoder = EncCls(cfg["feature_dim"], d_model=d).to(device)
    actor = Actor(d_model=d, ctx_extra=cfg.get("ctx_extra", 0)).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    actor.load_state_dict(ckpt["actor"])
    encoder.eval()
    actor.eval()
    return encoder, actor, cfg


@torch.no_grad()
def rl_solve(instance, encoder, actor, device: str = "cpu", lambda_bal: float = 1.0,
             dist_scale: float = 1000.0, max_orders: int = None, use_tw: bool = False,
             speed_kmh: float = 25.0, greedy: bool = True, samples: int = 1,
             dynamic_start: bool = False, w_veh: float = 0.0,
             start_radius_km: float = 2.0) -> Solution:
    """Chạy chính sách dựng lời giải, trả về Solution.

    ``max_orders``/``use_tw``/``speed_kmh``/``dynamic_start``: PHẢI khớp lúc train.
    ``samples`` > 1: lấy mẫu ``samples`` lời giải (stochastic), GIỮ lời giải tốt nhất theo ``env.cost()``.
    Chế độ động: Solution.routes KHÔNG có node xuất phát; ``sol.driver_starts`` = toạ độ tài xế/tuyến.
    """
    feats = torch.tensor(node_features(instance), device=device).unsqueeze(0)
    h = encoder(feats)
    dmat = np.asarray(instance.distance_matrix, dtype=np.float32)
    norm_dist = dmat / (dmat.max() + 1e-9)

    def decode(use_greedy):
        env = StaticPDPEnv(instance, lambda_bal, dist_scale, max_orders=max_orders,
                           use_tw=use_tw, speed_kmh=speed_kmh, w_veh=w_veh,
                           dynamic_start=dynamic_start, start_radius_km=start_radius_km)
        obs = env.reset()
        routes = [] if dynamic_start else [[s] for s in instance.starts]
        done = False
        while not done:
            cur = torch.tensor([obs["cur"]], device=device)
            veh = torch.tensor([obs["veh"]], device=device)
            lf = torch.tensor([[obs["load_frac"]]], dtype=torch.float32, device=device)
            pm = torch.tensor(obs["pending_mask"], device=device).unsqueeze(0)
            am = torch.tensor(obs["action_mask"], device=device).unsqueeze(0)
            dr_np = norm_dist[obs["cur"]] if obs["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
            dr = torch.tensor(dr_np, device=device).unsqueeze(0)
            twr = torch.tensor(env.tw_slack_row(), device=device).unsqueeze(0)
            st = torch.tensor(obs["state"], device=device).unsqueeze(0)
            logits = actor(h, cur, veh, lf, pm, am, dr, twr, st)
            a = int(torch.argmax(logits, dim=-1).item()) if use_greedy \
                else int(Categorical(logits=logits).sample().item())
            if a != env.CLOSE:
                if dynamic_start:
                    while len(routes) <= env.k:
                        routes.append([])
                    routes[env.k].append(a)
                else:
                    routes[env.k].append(a)
            obs, _, done = env.step(a)
        return routes, env

    if samples <= 1:
        best_routes, best_env = decode(greedy)
    else:
        best_routes, best_env, best_cost = None, None, float("inf")
        for _ in range(samples):
            routes, env = decode(use_greedy=False)   # sampling
            c = env.cost()
            if c < best_cost:
                best_routes, best_env, best_cost = routes, env, c

    if dynamic_start:
        routes = [rt for rt in best_routes if rt]                      # bỏ tuyến rỗng
        rd = [float(best_env.L[k]) for k in range(len(best_routes)) if best_routes[k]]
        starts = [best_env.driver_starts[k] for k in range(len(best_routes)) if best_routes[k]]
        sol = Solution(routes=routes, route_distances=rd,
                       total_distance=float(sum(rd)), used_vehicles=len(routes))
        sol.driver_starts = starts                                     # toạ độ tài xế mỗi tuyến
        return sol

    start_set = set(instance.starts)
    used = sum(1 for rt in best_routes if any(nd not in start_set for nd in rt))
    return Solution(
        routes=best_routes,
        route_distances=[float(x) for x in best_env.L],
        total_distance=float(sum(best_env.L)),
        used_vehicles=used,
    )
