"""RL solver: nạp mô hình đã huấn luyện và sinh Solution từ Instance.

Cùng giao diện với OR-Tools (`solver_fn(instance) -> Solution`) nên dùng được cho cả
vẽ bản đồ (`solution_map`) lẫn đánh giá benchmark (`run_suite`).
"""

import torch
from torch.distributions import Categorical

from ..solver import Solution
from .actor import Actor
from .critic import Critic
from .data import node_features
from .encoder import Encoder
from .env_static import StaticPDPEnv


def load_model(path, device: str = "cpu"):
    """Nạp checkpoint .pt -> (encoder, actor, config)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    d = cfg["d_model"]
    encoder = Encoder(cfg["feature_dim"], d_model=d).to(device)
    actor = Actor(d_model=d).to(device)
    encoder.load_state_dict(ckpt["encoder"])
    actor.load_state_dict(ckpt["actor"])
    encoder.eval()
    actor.eval()
    return encoder, actor, cfg


@torch.no_grad()
def rl_solve(instance, encoder, actor, device: str = "cpu",
             lambda_bal: float = 1.0, dist_scale: float = 1000.0, greedy: bool = True) -> Solution:
    """Chạy chính sách (greedy mặc định) dựng lời giải, trả về Solution."""
    env = StaticPDPEnv(instance, lambda_bal, dist_scale)
    obs = env.reset()
    feats = torch.tensor(node_features(instance), device=device).unsqueeze(0)
    h = encoder(feats)
    routes = [[s] for s in instance.starts]

    done = False
    while not done:
        cur = torch.tensor([obs["cur"]], device=device)
        veh = torch.tensor([obs["veh"]], device=device)
        lf = torch.tensor([[obs["load_frac"]]], dtype=torch.float32, device=device)
        pm = torch.tensor(obs["pending_mask"], device=device).unsqueeze(0)
        am = torch.tensor(obs["action_mask"], device=device).unsqueeze(0)
        logits = actor(h, cur, veh, lf, pm, am)
        a = int(torch.argmax(logits, dim=-1).item()) if greedy \
            else int(Categorical(logits=logits).sample().item())
        if a != env.CLOSE:
            routes[env.k].append(a)
        obs, _, done = env.step(a)

    start_set = set(instance.starts)
    used = sum(1 for rt in routes if any(nd not in start_set for nd in rt))
    return Solution(
        routes=routes,
        route_distances=[float(x) for x in env.L],
        total_distance=float(sum(env.L)),
        used_vehicles=used,
    )
