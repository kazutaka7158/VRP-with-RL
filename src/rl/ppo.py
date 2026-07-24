"""PPO: rollout Actor, tính GAE, và tối ưu ĐỒNG THỜI Actor + Critic (encoder chung)."""

import numpy as np
import torch
from torch.distributions import Categorical

from .data import node_features
from .env_static import StaticPDPEnv


def _tensors(obs, device):
    return (
        torch.tensor([obs["cur"]], device=device),
        torch.tensor([obs["veh"]], device=device),
        torch.tensor([[obs["load_frac"]]], dtype=torch.float32, device=device),
        torch.tensor(obs["pending_mask"], device=device).unsqueeze(0),
        torch.tensor(obs["action_mask"], device=device).unsqueeze(0),
    )


@torch.no_grad()
def rollout(encoder, actor, critic, inst, device, lambda_bal, dist_scale, greedy=False):
    """Chạy một episode, trả trajectory (các tensor) + chi phí J."""
    env = StaticPDPEnv(inst, lambda_bal, dist_scale)
    obs = env.reset()
    feats = torch.tensor(node_features(inst), device=device).unsqueeze(0)  # (1,N,F)
    h = encoder(feats)

    keys = ["cur", "veh", "load_frac", "pending_mask", "action_mask"]
    buf = {k: [] for k in keys}
    actions, logps, values, rewards = [], [], [], []
    done = False
    while not done:
        cur, veh, lf, pm, am = _tensors(obs, device)
        logits = actor(h, cur, veh, lf, pm, am)
        dist = Categorical(logits=logits)
        a = torch.argmax(logits, dim=-1) if greedy else dist.sample()
        v = critic(h, cur, veh, lf, pm)

        buf["cur"].append(obs["cur"])
        buf["veh"].append(obs["veh"])
        buf["load_frac"].append([obs["load_frac"]])
        buf["pending_mask"].append(obs["pending_mask"])
        buf["action_mask"].append(obs["action_mask"])
        actions.append(a.item())
        logps.append(dist.log_prob(a).item())
        values.append(v.item())

        obs, r, done = env.step(a.item())
        rewards.append(r)

    return {
        "feats": feats,
        "cur": torch.tensor(buf["cur"], device=device),
        "veh": torch.tensor(buf["veh"], device=device),
        "load_frac": torch.tensor(buf["load_frac"], dtype=torch.float32, device=device),
        "pending_mask": torch.tensor(np.array(buf["pending_mask"]), device=device),
        "action_mask": torch.tensor(np.array(buf["action_mask"]), device=device),
        "action": torch.tensor(actions, device=device),
        "logp": torch.tensor(logps, dtype=torch.float32, device=device),
        "value": np.array(values, dtype=np.float32),
        "reward": np.array(rewards, dtype=np.float32),
        "cost": env.cost(),
    }


def compute_gae(reward, value, gamma, lam):
    """GAE: trả advantage và return-to-go. V(s_T)=0 (kết thúc episode)."""
    T = len(reward)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        next_v = value[t + 1] if t + 1 < T else 0.0
        delta = reward[t] + gamma * next_v - value[t]
        gae = delta + gamma * lam * gae
        adv[t] = gae
    return adv, adv + value


def _loss(encoder, actor, critic, traj, eps, c1, c2):
    h = encoder(traj["feats"])                       # (1, N, d)
    T = traj["action"].shape[0]
    h = h.expand(T, -1, -1)                          # (T, N, d)
    logits = actor(h, traj["cur"], traj["veh"], traj["load_frac"],
                   traj["pending_mask"], traj["action_mask"])
    dist = Categorical(logits=logits)
    new_logp = dist.log_prob(traj["action"])
    values = critic(h, traj["cur"], traj["veh"], traj["load_frac"], traj["pending_mask"])

    ratio = torch.exp(new_logp - traj["logp"])
    adv = traj["adv"]
    actor_loss = -torch.min(ratio * adv,
                            torch.clamp(ratio, 1 - eps, 1 + eps) * adv).mean()
    critic_loss = ((values - traj["ret"]) ** 2).mean()
    entropy = dist.entropy().mean()
    return actor_loss + c1 * critic_loss - c2 * entropy, actor_loss, critic_loss, entropy


def train(pool, encoder, actor, critic, iters=50, instances_per_iter=16, epochs=3,
          gamma=1.0, lam=0.95, eps=0.2, c1=0.5, c2=0.01, lr=1e-4, dist_scale=1000.0,
          lambda_bal=1.0, device="cpu", log_every=1):
    """Huấn luyện PPO. Trả lịch sử chi phí trung bình mỗi iteration."""
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(actor.parameters()) + list(critic.parameters()), lr=lr)
    history = []
    rng = np.random.default_rng(0)

    for it in range(iters):
        trajs = []
        for idx in rng.integers(0, len(pool), size=instances_per_iter):
            traj = rollout(encoder, actor, critic, pool[int(idx)], device, lambda_bal, dist_scale)
            adv, ret = compute_gae(traj["reward"], traj["value"], gamma, lam)
            traj["adv_raw"] = adv
            traj["ret"] = torch.tensor(ret, device=device)
            trajs.append(traj)

        # Chuẩn hoá advantage trên toàn batch.
        all_adv = np.concatenate([t["adv_raw"] for t in trajs])
        mu, sd = all_adv.mean(), all_adv.std() + 1e-8
        for t in trajs:
            t["adv"] = torch.tensor((t["adv_raw"] - mu) / sd, device=device)

        for _ in range(epochs):
            order = rng.permutation(len(trajs))
            for i in order:
                loss, *_ = _loss(encoder, actor, critic, trajs[i], eps, c1, c2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(encoder.parameters()) + list(actor.parameters())
                    + list(critic.parameters()), 1.0)
                opt.step()

        mean_cost = float(np.mean([t["cost"] for t in trajs]))
        history.append(mean_cost)
        if (it + 1) % log_every == 0:
            print(f"iter {it + 1:3d} | chi phí J TB (sample): {mean_cost:.1f}", flush=True)
    return history
