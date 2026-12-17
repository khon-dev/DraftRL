import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# Automatically use the NVIDIA GPU when the installed PyTorch build supports it.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- #
# Running observation statistics
# --------------------------------------------------------------------------- #
class RunningMeanStd:
    """Numerically stable running mean and variance for observations."""

    def __init__(self, dim, epsilon=1e-4):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = float(epsilon)

    def update(self, x):
        x = np.asarray(x, dtype=np.float64).reshape(-1, self.mean.shape[0])
        if x.shape[0] == 0:
            return
        if not np.all(np.isfinite(x)):
            raise ValueError("Observation contains NaN or infinity.")

        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta**2 * self.count * batch_count / total_count
        )

        self.mean += delta * batch_count / total_count
        self.var = np.maximum(m2 / total_count, 1e-8)
        self.count = float(total_count)

    def normalize(self, x, clip=10.0):
        x = np.asarray(x, dtype=np.float32)
        normalized = (x - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(normalized, -clip, clip).astype(np.float32)

    def state_dict(self):
        return {
            "mean": torch.as_tensor(self.mean.copy(), dtype=torch.float64),
            "var": torch.as_tensor(self.var.copy(), dtype=torch.float64),
            "count": float(self.count),
        }

    def load_state_dict(self, state):
        mean = state["mean"]
        var = state["var"]

        if torch.is_tensor(mean):
            mean = mean.detach().cpu().numpy()
        if torch.is_tensor(var):
            var = var.detach().cpu().numpy()

        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.var = np.maximum(np.asarray(var, dtype=np.float64), 1e-8)
        self.count = float(state["count"])


# --------------------------------------------------------------------------- #
# Rollout buffer
# --------------------------------------------------------------------------- #
class RolloutBuffer:
    def __init__(self):
        self.actions = []       # Pre-tanh Gaussian samples (latent actions)
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.state_values = []
        self.is_terminals = []

    def clear(self):
        self.actions.clear()
        self.states.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.state_values.clear()
        self.is_terminals.clear()

    def __len__(self):
        return len(self.rewards)


# --------------------------------------------------------------------------- #
# Actor-Critic network
# --------------------------------------------------------------------------- #
class ActorCritic(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        action_std_init,
        learn_std=True,
        hidden=64,
    ):
        super().__init__()
        self.action_dim = action_dim

        # Keep the actor layer names and dimensions compatible with the
        # previous implementation's checkpoints.
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, action_dim),
            nn.Tanh(),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        if action_std_init <= 0:
            raise ValueError("action_std_init must be positive.")

        self.log_std = nn.Parameter(
            torch.full(
                (action_dim,),
                math.log(action_std_init),
                dtype=torch.float32,
            ),
            requires_grad=learn_std,
        )

        self._init_weights()

    def _init_weights(self):
        for network, output_gain in (
            (self.actor, 0.01),
            (self.critic, 1.0),
        ):
            linear_layers = [
                layer for layer in network if isinstance(layer, nn.Linear)
            ]
            for layer in linear_layers:
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(
                linear_layers[-1].weight,
                gain=output_gain,
            )

    def _distribution(self, state):
        mean = self.actor(state)
        std = self.log_std.clamp(-4.0, 1.0).exp().expand_as(mean)
        return Normal(mean, std)

    @staticmethod
    def _squash_log_probability(distribution, latent_action):
        """
        Log probability of tanh(latent_action), including the tanh
        change-of-variables correction.
        """
        squashed_action = torch.tanh(latent_action)
        base_log_prob = distribution.log_prob(latent_action).sum(dim=-1)

        # Numerically stable enough for float32 and actions near +/-1.
        correction = torch.log(
            1.0 - squashed_action.pow(2) + 1e-6
        ).sum(dim=-1)

        return base_log_prob - correction

    def act(self, state, deterministic=False):
        distribution = self._distribution(state)

        if deterministic:
            latent_action = distribution.mean
        else:
            latent_action = distribution.sample()

        action = torch.tanh(latent_action)
        log_probability = self._squash_log_probability(
            distribution, latent_action
        )
        value = self.critic(state).squeeze(-1)

        return action, latent_action, log_probability, value

    def evaluate(self, state, latent_action):
        distribution = self._distribution(state)

        log_probability = self._squash_log_probability(
            distribution, latent_action
        )
        entropy = distribution.entropy().sum(dim=-1)
        value = self.critic(state).squeeze(-1)

        return log_probability, value, entropy


# --------------------------------------------------------------------------- #
# PPO
# --------------------------------------------------------------------------- #
class PPO:
    """
    PPO implementation with:
      - running observation normalization;
      - tanh-squashed Gaussian actions in [-1, 1];
      - GAE(lambda);
      - minibatch updates and gradient clipping;
      - approximate-KL early stopping;
      - timeout bootstrapping;
      - checkpoint save/load.

    Public methods (select_action, store, update, save, load and action-std
    helpers) retain the interface used by the earlier training scripts.
    """

    def __init__(
        self,
        state_dim,
        action_dim,
        lr_actor,
        lr_critic,
        gamma,
        K_epochs,
        eps_clip,
        action_std_init=0.6,
        gae_lambda=0.95,
        minibatch_size=256,
        max_grad_norm=0.5,
        target_kl=0.02,
        ent_coef=0.001,
        learn_std=True,
        normalize_obs=True,
        value_coef=0.5,
        obs_clip=10.0,
        hidden=64,
    ):
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.eps_clip = float(eps_clip)
        self.K_epochs = int(K_epochs)
        self.minibatch_size = int(minibatch_size)
        self.max_grad_norm = float(max_grad_norm)
        self.target_kl = target_kl
        self.ent_coef = float(ent_coef)
        self.value_coef = float(value_coef)
        self.learn_std = bool(learn_std)
        self.normalize_obs = bool(normalize_obs)
        self.obs_clip = float(obs_clip)
        self.action_std = float(action_std_init)

        if self.K_epochs < 1:
            raise ValueError("K_epochs must be at least 1.")
        if self.minibatch_size < 1:
            raise ValueError("minibatch_size must be at least 1.")
        if not 0.0 < self.gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1].")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be in [0, 1].")

        self.buffer = RolloutBuffer()
        self.obs_rms = RunningMeanStd(state_dim)

        self.policy = ActorCritic(
            state_dim=state_dim,
            action_dim=action_dim,
            action_std_init=action_std_init,
            learn_std=learn_std,
            hidden=hidden,
        ).to(device)

        actor_parameters = (
            list(self.policy.actor.parameters())
            + [self.policy.log_std]
        )
        critic_parameters = list(self.policy.critic.parameters())

        self.actor_params = actor_parameters
        self.critic_params = critic_parameters

        self.optimizer = torch.optim.Adam(
            [
                {"params": actor_parameters, "lr": lr_actor},
                {"params": critic_parameters, "lr": lr_critic},
            ],
            eps=1e-5,
        )

    # ------------------------- action std control ------------------------- #
    def set_action_std(self, new_action_std):
        new_action_std = float(new_action_std)
        if new_action_std <= 0:
            raise ValueError("Action standard deviation must be positive.")

        self.action_std = new_action_std
        with torch.no_grad():
            self.policy.log_std.fill_(math.log(new_action_std))

    def decay_action_std(self, action_std_decay_rate, min_action_std):
        """Compatibility helper for older training scripts."""
        if self.learn_std:
            return

        self.action_std = max(
            round(self.action_std - action_std_decay_rate, 4),
            float(min_action_std),
        )
        self.set_action_std(self.action_std)
        print("action_std ->", self.action_std)

    # ------------------------------ utilities ----------------------------- #
    def _prepare_observation(self, state, update_stats=False):
        observation = np.asarray(state, dtype=np.float32).reshape(-1)

        if not np.all(np.isfinite(observation)):
            raise ValueError("State contains NaN or infinity.")

        if self.normalize_obs:
            if update_stats:
                self.obs_rms.update(observation[None, :])
            observation = self.obs_rms.normalize(
                observation,
                clip=self.obs_clip,
            )

        return torch.as_tensor(
            observation,
            dtype=torch.float32,
            device=device,
        )

    # Keep the old helper name for compatibility if another script uses it.
    def _prep(self, state, update_stats=False):
        return self._prepare_observation(state, update_stats)

    # ----------------------------- action selection ----------------------- #
    def select_action(self, state, deterministic=False):
        """
        Return an action in [-1, 1].

        Stochastic actions are stored as their pre-tanh latent samples.
        This is important: PPO must evaluate the same random variable whose
        log probability was stored, rather than a clipped environment action.
        """
        with torch.no_grad():
            prepared_state = self._prepare_observation(
                state,
                update_stats=not deterministic,
            )

            action, latent_action, log_probability, _ = self.policy.act(
                prepared_state.unsqueeze(0),
                deterministic=deterministic,
            )

        if not deterministic:
            self.buffer.states.append(prepared_state.detach())
            self.buffer.actions.append(latent_action[0].detach())
            self.buffer.logprobs.append(log_probability[0].detach())

        return action[0].detach().cpu().numpy().astype(np.float32)

    # ----------------------------- transition storage -------------------- #
    def store(self, reward, done, timeout=False, next_obs=None):
        """
        Store one transition.

        done:
            True for a true terminal state (success, collision, crash, etc.).
        timeout:
            True when the episode ended only because of a time limit.
        next_obs:
            Final observation, used to bootstrap the value at a timeout.
        """
        reward = float(reward)
        done = bool(done)
        timeout = bool(timeout)

        if timeout and not done and next_obs is not None:
            with torch.no_grad():
                next_state = self._prepare_observation(next_obs)
                next_value = self.policy.critic(
                    next_state.unsqueeze(0)
                ).item()

            reward += self.gamma * next_value
            done = True

        self.buffer.rewards.append(reward)
        self.buffer.is_terminals.append(done)

    # ------------------------------- PPO update --------------------------- #
    def update(self, last_obs=None):
        """
        Optimize the policy using the collected rollout.

        Pass last_obs when the rollout ends mid-episode, so GAE can bootstrap
        from the value of the last observation.
        """
        sample_count = len(self.buffer)

        assert sample_count == len(self.buffer.states), (
            "select_action() and store() must be called equally often."
        )
        assert sample_count == len(self.buffer.actions)
        assert sample_count == len(self.buffer.logprobs)
        assert sample_count == len(self.buffer.state_values) or (
            len(self.buffer.state_values) == 0
        )

        if sample_count == 0:
            return {}

        states = torch.stack(self.buffer.states).to(device).detach()
        latent_actions = torch.stack(self.buffer.actions).to(device).detach()
        old_logprobs = torch.stack(self.buffer.logprobs).to(device).detach()

        rewards = torch.as_tensor(
            self.buffer.rewards,
            dtype=torch.float32,
            device=device,
        )
        dones = torch.as_tensor(
            self.buffer.is_terminals,
            dtype=torch.float32,
            device=device,
        )

        # Re-evaluate old values from the stored normalized states.
        with torch.no_grad():
            old_values = self.policy.critic(states).squeeze(-1)

            last_value = torch.zeros((), dtype=torch.float32, device=device)
            if last_obs is not None and dones[-1].item() == 0.0:
                last_state = self._prepare_observation(last_obs)
                last_value = self.policy.critic(
                    last_state.unsqueeze(0)
                ).squeeze(0).squeeze(0)

        # Generalized Advantage Estimation.
        advantages = torch.zeros(
            sample_count,
            dtype=torch.float32,
            device=device,
        )
        gae = torch.zeros((), dtype=torch.float32, device=device)

        for step in reversed(range(sample_count)):
            if step == sample_count - 1:
                next_value = last_value
            else:
                next_value = old_values[step + 1]

            nonterminal = 1.0 - dones[step]
            delta = (
                rewards[step]
                + self.gamma * next_value * nonterminal
                - old_values[step]
            )
            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * nonterminal
                * gae
            )
            advantages[step] = gae

        returns = advantages + old_values

        # unbiased=False avoids NaN when a rollout contains only one sample.
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std(unbiased=False) + 1e-8)

        stats = {
            "pg_loss": 0.0,
            "v_loss": 0.0,
            "kl": 0.0,
            "clipfrac": 0.0,
            "entropy": 0.0,
        }
        update_count = 0
        stop_early = False

        for _ in range(self.K_epochs):
            permutation = torch.randperm(sample_count, device=device)

            for start in range(0, sample_count, self.minibatch_size):
                indices = permutation[
                    start : start + self.minibatch_size
                ]

                new_logprobs, values, entropy = self.policy.evaluate(
                    states[indices],
                    latent_actions[indices],
                )

                log_ratio = new_logprobs - old_logprobs[indices]
                ratio = torch.exp(log_ratio)
                batch_advantages = advantages[indices]

                surrogate_1 = ratio * batch_advantages
                surrogate_2 = torch.clamp(
                    ratio,
                    1.0 - self.eps_clip,
                    1.0 + self.eps_clip,
                ) * batch_advantages

                policy_loss = -torch.min(
                    surrogate_1,
                    surrogate_2,
                ).mean()

                value_loss = F.smooth_l1_loss(
                    values,
                    returns[indices],
                )

                entropy_mean = entropy.mean()

                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - self.ent_coef * entropy_mean
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.actor_params,
                    self.max_grad_norm,
                )
                nn.utils.clip_grad_norm_(
                    self.critic_params,
                    self.max_grad_norm,
                )

                self.optimizer.step()

                with torch.no_grad():
                    approximate_kl = (
                        (ratio - 1.0) - log_ratio
                    ).mean().item()

                    stats["pg_loss"] += policy_loss.item()
                    stats["v_loss"] += value_loss.item()
                    stats["kl"] += approximate_kl
                    stats["clipfrac"] += (
                        (ratio - 1.0).abs() > self.eps_clip
                    ).float().mean().item()
                    stats["entropy"] += entropy_mean.item()

                    update_count += 1

                if (
                    self.target_kl is not None
                    and approximate_kl > 1.5 * self.target_kl
                ):
                    stop_early = True
                    break

            if stop_early:
                break

        stats = {
            key: value / max(update_count, 1)
            for key, value in stats.items()
        }

        with torch.no_grad():
            return_variance = returns.var(unbiased=False)
            if return_variance.item() < 1e-8:
                explained_variance = float("nan")
            else:
                explained_variance = (
                    1.0
                    - (returns - old_values).var(unbiased=False)
                    / return_variance
                ).item()

            stats["explained_var"] = float(explained_variance)
            stats["mean_std"] = float(
                self.policy.log_std.clamp(-4.0, 1.0).exp().mean().item()
            )
            stats["updates"] = int(update_count)
            stats["early_stop_kl"] = bool(stop_early)

        self.buffer.clear()
        return stats

    # ----------------------------- save / load ---------------------------- #
    def save(self, checkpoint_path):
        checkpoint = {
            "policy": self.policy.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_rms": self.obs_rms.state_dict(),
            "normalize_obs": self.normalize_obs,
            "action_std": self.action_std,
        }
        torch.save(checkpoint, checkpoint_path)

    def load(self, checkpoint_path, load_optimizer=False):
        """
        Load a new-format checkpoint or a legacy ActorCritic state_dict.

        Legacy state_dict checkpoints did not contain observation statistics,
        so observation normalization is disabled for those checkpoints.
        """
        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
                weights_only=True,
            )
        except TypeError:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=device,
            )

        if isinstance(checkpoint, dict) and "policy" in checkpoint:
            self.policy.load_state_dict(checkpoint["policy"])

            if "obs_rms" in checkpoint:
                self.obs_rms.load_state_dict(checkpoint["obs_rms"])

            self.normalize_obs = checkpoint.get(
                "normalize_obs",
                self.normalize_obs,
            )
            self.action_std = float(
                checkpoint.get("action_std", self.action_std)
            )

            if load_optimizer and "optimizer" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer"])

            self.policy.to(device)
            return

        # Legacy checkpoint: only ActorCritic weights.
        self.policy.load_state_dict(checkpoint, strict=False)
        self.normalize_obs = False
        print(
            "[PPO.load] Legacy checkpoint loaded. "
            "Observation normalization is disabled."
        )