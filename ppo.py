import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

device = torch.device('cpu')


# --------------------------------------------------------------------------- #
#  Observation normalizatsiyasi (harakatlanuvchi o'rtacha / dispersiya)
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    def __init__(self, dim):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        b_mean, b_var, n = x.mean(axis=0), x.var(axis=0), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + n
        m2 = self.var * self.count + b_var * n + delta ** 2 * self.count * n / total
        self.mean = self.mean + delta * n / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x, clip=10.0):
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -clip, clip)

    def state_dict(self):
        # torch.load(weights_only=True) bilan mos bo'lishi uchun tensor sifatida saqlanadi
        return {'mean': torch.tensor(self.mean), 'var': torch.tensor(self.var),
                'count': float(self.count)}

    def load_state_dict(self, d):
        self.mean = d['mean'].numpy().astype(np.float64)
        self.var = d['var'].numpy().astype(np.float64)
        self.count = float(d['count'])


class RolloutBuffer:
    def __init__(self):
        self.actions = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []

    def clear(self):
        del self.actions[:]
        del self.states[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.state_values[:]
        del self.is_terminals[:]

    def __len__(self):
        return len(self.rewards)


# --------------------------------------------------------------------------- #
#  Actor-Critic
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, action_std_init, learn_std=True, hidden=64):
        super().__init__()
        self.action_dim = action_dim

        # Qatlam indekslari eski kod bilan bir xil (actor.0, actor.2, ...),
        # shuning uchun eski .pth fayllarni yuklash mumkin.
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, action_dim), nn.Tanh(),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        # std endi o'rganiladigan parametr (log_std)
        self.log_std = nn.Parameter(
            torch.full((action_dim,), math.log(action_std_init)), requires_grad=learn_std)

        self._init_weights()

    def _init_weights(self):
        for net, last_gain in ((self.actor, 0.01), (self.critic, 1.0)):
            linears = [m for m in net if isinstance(m, nn.Linear)]
            for m in linears:
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
            # oxirgi qatlam: actor uchun kichik gain -> boshida action ~ 0 (hover atrofida)
            nn.init.orthogonal_(linears[-1].weight, gain=last_gain)

    def _dist(self, state):
        mean = self.actor(state)
        std = self.log_std.clamp(-4.0, 1.0).exp().expand_as(mean)
        return Normal(mean, std)

    def act(self, state, deterministic=False):
        dist = self._dist(state)
        action = dist.mean if deterministic else dist.sample()
        logprob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return action, logprob, value

    def evaluate(self, state, action):
        dist = self._dist(state)
        logprob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(state).squeeze(-1)
        return logprob, value, entropy


# --------------------------------------------------------------------------- #
#  PPO
# --------------------------------------------------------------------------- #
class PPO:
    def __init__(self, state_dim, action_dim, lr_actor, lr_critic, gamma, K_epochs, eps_clip,
                 action_std_init=0.6, gae_lambda=0.95, minibatch_size=256,
                 max_grad_norm=0.5, target_kl=0.02, ent_coef=0.001,
                 learn_std=True, normalize_obs=True):

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.minibatch_size = minibatch_size
        self.max_grad_norm = max_grad_norm
        self.target_kl = target_kl
        self.ent_coef = ent_coef
        self.learn_std = learn_std
        self.normalize_obs = normalize_obs
        self.action_std = action_std_init

        self.buffer = RolloutBuffer()
        self.obs_rms = RunningMeanStd(state_dim)

        self.policy = ActorCritic(state_dim, action_dim, action_std_init, learn_std).to(device)
        actor_params = list(self.policy.actor.parameters()) + [self.policy.log_std]
        critic_params = list(self.policy.critic.parameters())
        self.actor_params, self.critic_params = actor_params, critic_params
        self.optimizer = torch.optim.Adam([
            {'params': actor_params, 'lr': lr_actor},
            {'params': critic_params, 'lr': lr_critic},
        ])

    # ------------------------- std boshqaruvi ------------------------------ #
    def set_action_std(self, new_action_std):
        self.action_std = new_action_std
        with torch.no_grad():
            self.policy.log_std.fill_(math.log(new_action_std))

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        """Eski train skripti bilan moslik uchun. learn_std=True bo'lsa hech narsa qilmaydi."""
        if self.learn_std:
            return
        self.action_std = max(round(self.action_std - action_std_decay_rate, 4), min_action_std)
        self.set_action_std(self.action_std)
        print("action_std ->", self.action_std)

    # ----------------------------- yordamchi ------------------------------- #
    def _prep(self, state, update_stats=False):
        obs = np.asarray(state, dtype=np.float32).reshape(-1)
        if self.normalize_obs:
            if update_stats:
                self.obs_rms.update(obs[None, :])
            obs = self.obs_rms.normalize(obs).astype(np.float32)
        return torch.as_tensor(obs, dtype=torch.float32, device=device)

    # ----------------------------- harakat tanlash ------------------------- #
    def select_action(self, state, deterministic=False):
        """deterministic=True: sinov rejimi (o'rtacha action, bufferga yozilmaydi)."""
        with torch.no_grad():
            s = self._prep(state, update_stats=not deterministic)
            action, logprob, value = self.policy.act(s.unsqueeze(0), deterministic)
        if not deterministic:
            self.buffer.states.append(s)
            self.buffer.actions.append(action[0])
            self.buffer.logprobs.append(logprob[0])
            self.buffer.state_values.append(value[0])
        # Muhitga [-1, 1] ga kesilgan action beriladi, bufferda esa asl namuna saqlanadi
        return np.clip(action[0].cpu().numpy(), -1.0, 1.0)

    # ----------------------------- qadamni saqlash ------------------------- #
    def store(self, reward, done, timeout=False, next_obs=None):
        """
        reward  : muhit mukofoti
        done    : haqiqiy tugash (to'qnashuv, chegaradan chiqish, gate o'tildi ...)
        timeout : epizod faqat vaqt tugagani uchun kesildi (done=False bo'lganda)
        next_obs: timeout bo'lsa, oxirgi kuzatuv (V(next_obs) bilan bootstrap qilinadi)
        """
        if timeout and not done and next_obs is not None:
            with torch.no_grad():
                v = self.policy.critic(self._prep(next_obs).unsqueeze(0)).item()
            reward = reward + self.gamma * v
            done = True  # epizod chegarasi: GAE zanjiri shu yerda uziladi
        self.buffer.rewards.append(float(reward))
        self.buffer.is_terminals.append(bool(done))

    # ----------------------------- yangilash ------------------------------- #
    def update(self, last_obs=None):
        """
        last_obs: yangilash epizod o'rtasida chaqirilsa, joriy kuzatuv (bootstrap uchun).
        """
        n = len(self.buffer.rewards)
        assert n == len(self.buffer.states), "select_action() va store() chaqiruvlari soni teng bo'lishi kerak"
        if n == 0:
            return {}

        states = torch.stack(self.buffer.states).detach()
        actions = torch.stack(self.buffer.actions).detach()
        old_logprobs = torch.stack(self.buffer.logprobs).detach()
        values = torch.stack(self.buffer.state_values).detach()
        rewards = torch.tensor(self.buffer.rewards, dtype=torch.float32)
        dones = torch.tensor(self.buffer.is_terminals, dtype=torch.float32)

        # --- GAE(lambda) ---
        last_value = 0.0
        if last_obs is not None and dones[-1] == 0:
            with torch.no_grad():
                last_value = self.policy.critic(self._prep(last_obs).unsqueeze(0)).item()

        advantages = torch.zeros(n)
        gae = 0.0
        for t in reversed(range(n)):
            next_value = last_value if t == n - 1 else values[t + 1]
            nonterminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * nonterminal - values[t]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            advantages[t] = gae
        returns = advantages + values
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # --- minibatch optimizatsiyasi ---
        stats = {'pg_loss': 0.0, 'v_loss': 0.0, 'kl': 0.0, 'clipfrac': 0.0, 'entropy': 0.0}
        n_updates = 0
        stop = False
        for _ in range(self.K_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.minibatch_size):
                mb = perm[start:start + self.minibatch_size]
                logprobs, v, entropy = self.policy.evaluate(states[mb], actions[mb])

                log_ratio = logprobs - old_logprobs[mb]
                ratio = log_ratio.exp()
                a = adv_norm[mb]
                pg_loss = -torch.min(ratio * a,
                                     torch.clamp(ratio, 1 - self.eps_clip, 1 + self.eps_clip) * a).mean()
                v_loss = F.smooth_l1_loss(v, returns[mb])
                loss = pg_loss + 0.5 * v_loss - self.ent_coef * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                # actor va critic gradientlari alohida kesiladi (critic gradienti katta bo'lishi mumkin)
                nn.utils.clip_grad_norm_(self.actor_params, self.max_grad_norm)
                nn.utils.clip_grad_norm_(self.critic_params, self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    kl = ((ratio - 1) - log_ratio).mean().item()
                    stats['pg_loss'] += pg_loss.item()
                    stats['v_loss'] += v_loss.item()
                    stats['kl'] += kl
                    stats['clipfrac'] += ((ratio - 1).abs() > self.eps_clip).float().mean().item()
                    stats['entropy'] += entropy.mean().item()
                    n_updates += 1

                if self.target_kl is not None and kl > 1.5 * self.target_kl:
                    stop = True
                    break
            if stop:
                break

        stats = {k: v / max(n_updates, 1) for k, v in stats.items()}
        var_y = returns.var()
        stats['explained_var'] = float('nan') if var_y == 0 else float(1 - (returns - values).var() / var_y)
        stats['mean_std'] = float(self.policy.log_std.exp().mean())

        self.buffer.clear()
        return stats

    # ----------------------------- saqlash / yuklash ----------------------- #
    def save(self, checkpoint_path):
        torch.save({'policy': self.policy.state_dict(),
                    'obs_rms': self.obs_rms.state_dict(),
                    'normalize_obs': self.normalize_obs}, checkpoint_path)

    def load(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location='cpu')
        if isinstance(ckpt, dict) and 'policy' in ckpt:
            self.policy.load_state_dict(ckpt['policy'])
            self.obs_rms.load_state_dict(ckpt['obs_rms'])
            self.normalize_obs = ckpt.get('normalize_obs', self.normalize_obs)
        else:
            # Eski format (faqat state_dict): normalizatsiyasiz, std = action_std_init
            self.policy.load_state_dict(ckpt, strict=False)
            self.normalize_obs = False
            print("[PPO.load] eski formatdagi checkpoint yuklandi (obs normalizatsiyasi o'chirildi)")