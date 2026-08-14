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
def rollout(encoder, actor, critic, inst, device, env_kwargs, greedy=False):
    """Chạy một episode, trả trajectory (các tensor) + chi phí J."""
    env = StaticPDPEnv(inst, **env_kwargs)
    obs = env.reset()
    feats = torch.tensor(node_features(inst), device=device).unsqueeze(0)  # (1,N,F)
    h = encoder(feats)
    dmat = np.asarray(inst.distance_matrix, dtype=np.float32)
    norm_dist = dmat / (dmat.max() + 1e-9)   # (N,N) cự ly chuẩn hoá [0,1]

    keys = ["cur", "veh", "load_frac", "pending_mask", "action_mask", "dist_row", "tw_row", "state"]
    buf = {k: [] for k in keys}
    actions, logps, values, rewards = [], [], [], []
    done = False
    while not done:
        cur, veh, lf, pm, am = _tensors(obs, device)
        # cur = -1 (tuyến rỗng, chế độ động) -> cự ly khởi đầu ~đồng đều -> dist_row = 0.
        dr_np = norm_dist[obs["cur"]] if obs["cur"] >= 0 else np.zeros(env.N, dtype=np.float32)
        dr = torch.tensor(dr_np, device=device).unsqueeze(0)                  # (1,N)
        twr_np = env.tw_slack_row()                                           # slack TW (0 nếu tắt)
        twr = torch.tensor(twr_np, device=device).unsqueeze(0)                # (1,N)
        st_np = obs["state"]
        st = torch.tensor(st_np, device=device).unsqueeze(0)                  # (1,E) trạng thái tuyến
        logits = actor(h, cur, veh, lf, pm, am, dr, twr, st)
        dist = Categorical(logits=logits)
        a = torch.argmax(logits, dim=-1) if greedy else dist.sample()
        v = critic(h, cur, veh, lf, pm, st)

        buf["cur"].append(obs["cur"])
        buf["veh"].append(obs["veh"])
        buf["load_frac"].append([obs["load_frac"]])
        buf["pending_mask"].append(obs["pending_mask"])
        buf["action_mask"].append(obs["action_mask"])
        buf["dist_row"].append(dr_np)
        buf["tw_row"].append(twr_np)
        buf["state"].append(st_np)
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
        "dist_row": torch.tensor(np.array(buf["dist_row"]), dtype=torch.float32, device=device),
        "tw_row": torch.tensor(np.array(buf["tw_row"]), dtype=torch.float32, device=device),
        "state": torch.tensor(np.array(buf["state"]), dtype=torch.float32, device=device),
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
                   traj["pending_mask"], traj["action_mask"], traj["dist_row"], traj["tw_row"],
                   traj["state"])
    dist = Categorical(logits=logits)
    new_logp = dist.log_prob(traj["action"])
    values = critic(h, traj["cur"], traj["veh"], traj["load_frac"], traj["pending_mask"],
                    traj["state"])

    ratio = torch.exp(new_logp - traj["logp"])
    adv = traj["adv"]
    actor_loss = -torch.min(ratio * adv,
                            torch.clamp(ratio, 1 - eps, 1 + eps) * adv).mean()
    # Value clipping (PPO chuẩn): kẹp cập nhật critic quanh giá trị cũ -> ổn định.
    old_v = traj["value_t"]
    v_clip = old_v + torch.clamp(values - old_v, -eps, eps)
    critic_loss = torch.max((values - traj["ret"]) ** 2, (v_clip - traj["ret"]) ** 2).mean()
    entropy = dist.entropy().mean()
    approx_kl = (traj["logp"] - new_logp).mean().detach()   # xấp xỉ KL để early-stop
    return actor_loss + c1 * critic_loss - c2 * entropy, actor_loss, critic_loss, entropy, approx_kl


def _greedy_cost(encoder, actor, critic, pool, idxs, device, env_kwargs):
    """Chi phí J trung bình khi giải mã greedy trên tập instance cố định (tín hiệu học thật)."""
    costs = [rollout(encoder, actor, critic, pool[i], device, env_kwargs,
                     greedy=True)["cost"] for i in idxs]
    return float(np.mean(costs))


def train(pool, encoder, actor, critic, iters=50, instances_per_iter=16, epochs=3,
          gamma=1.0, lam=0.95, eps=0.2, c1=0.5, c2=0.01, c2_final=None, lr=1e-4,
          dist_scale=1000.0, lambda_bal=1.0, max_orders=None, w_veh=0.0, w_bal_dist=0.0,
          w_bal_orders=0.0, use_tw=False, speed_kmh=25.0, w_late=0.0,
          dynamic_start=False, lr_decay="cosine", device="cpu", log_every=25,
          mb_trajs=4, target_kl=0.03):
    """Huấn luyện PPO. Trả lịch sử (sample J, greedy J, entropy) mỗi iteration đo.

    ``lr_decay``: "cosine" (giảm mượt về 5% lr), "linear" (giảm tuyến tính về 5%), "none".
    ``c2``: hệ số entropy (khám phá). ``c2_final``: nếu đặt -> anneal tuyến tính c2 -> c2_final.
    ``max_orders``/``w_veh``/``w_bal_dist``/``w_bal_orders``: objective cân bằng (xem env_static).
    """
    env_kwargs = dict(lambda_bal=lambda_bal, dist_scale=dist_scale, max_orders=max_orders,
                      w_veh=w_veh, w_bal_dist=w_bal_dist, w_bal_orders=w_bal_orders,
                      use_tw=use_tw, speed_kmh=speed_kmh, w_late=w_late,
                      dynamic_start=dynamic_start)
    opt = torch.optim.Adam(
        list(encoder.parameters()) + list(actor.parameters()) + list(critic.parameters()), lr=lr)
    if lr_decay == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=lr * 0.05)
    elif lr_decay == "linear":
        sched = torch.optim.lr_scheduler.LinearLR(opt, start_factor=1.0, end_factor=0.05,
                                                  total_iters=iters)
    else:
        sched = None
    history = []
    rng = np.random.default_rng(0)
    reward_scale = None                                   # EMA std của return -> chuẩn hoá reward
    eval_idx = list(range(min(8, len(pool))))             # tập cố định để đo greedy

    for it in range(iters):
        trajs = []
        for idx in rng.integers(0, len(pool), size=instances_per_iter):
            trajs.append(rollout(encoder, actor, critic, pool[int(idx)], device, env_kwargs))

        # Chuẩn hoá reward theo std return episode (EMA) -> critic loss & GAE về O(1).
        ep_ret = np.array([t["reward"].sum() for t in trajs])
        batch_scale = float(ep_ret.std()) + 1e-6
        reward_scale = batch_scale if reward_scale is None else 0.95 * reward_scale + 0.05 * batch_scale

        for t in trajs:
            adv, ret = compute_gae(t["reward"] / reward_scale, t["value"], gamma, lam)
            t["adv_raw"] = adv
            t["ret"] = torch.tensor(ret, device=device)
            t["value_t"] = torch.tensor(t["value"], device=device)   # cho value clipping

        # Chuẩn hoá advantage trên toàn batch.
        all_adv = np.concatenate([t["adv_raw"] for t in trajs])
        mu, sd = all_adv.mean(), all_adv.std() + 1e-8
        for t in trajs:
            t["adv"] = torch.tensor((t["adv_raw"] - mu) / sd, device=device)

        # Anneal hệ số entropy c2 (cao đầu -> thấp cuối) nếu có c2_final.
        cur_c2 = c2 if c2_final is None else c2 + (c2_final - c2) * (it / max(iters - 1, 1))

        params = (list(encoder.parameters()) + list(actor.parameters())
                  + list(critic.parameters()))
        ent_sum, ent_n = 0.0, 0
        stop = False
        for _ in range(epochs):
            if stop:
                break
            perm = rng.permutation(len(trajs))
            # Gộp nhiều trajectory/step (minibatch) -> gradient trung bình qua NHIỀU instance (ít nhiễu).
            for s in range(0, len(trajs), mb_trajs):
                group = [trajs[i] for i in perm[s:s + mb_trajs]]
                tot_w = sum(int(t["action"].shape[0]) for t in group)
                opt.zero_grad()
                kl_sum = 0.0
                for t in group:
                    loss, _, _, entropy, kl = _loss(encoder, actor, critic, t, eps, c1, cur_c2)
                    (loss * int(t["action"].shape[0]) / tot_w).backward()  # tích luỹ grad có trọng số
                    ent_sum += entropy.item(); ent_n += 1
                    kl_sum += float(kl) * int(t["action"].shape[0]) / tot_w
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if kl_sum > 1.5 * target_kl:    # KL early stopping: policy đi quá xa -> dừng epoch
                    stop = True
                    break

        if sched is not None:
            sched.step()

        sample_cost = float(np.mean([t["cost"] for t in trajs]))
        if (it + 1) % log_every == 0 or it == 0:
            greedy_cost = _greedy_cost(encoder, actor, critic, pool, eval_idx, device, env_kwargs)
            cur_lr = opt.param_groups[0]["lr"]
            mean_ent = ent_sum / max(ent_n, 1)
            history.append({"iter": it + 1, "sample": sample_cost, "greedy": greedy_cost,
                            "lr": cur_lr, "entropy": mean_ent, "c2": cur_c2})
            print(f"iter {it + 1:4d} | sample J {sample_cost:12.0f} | GREEDY J {greedy_cost:12.0f} "
                  f"| lr {cur_lr:.2e} | H {mean_ent:.3f}", flush=True)
    return history
