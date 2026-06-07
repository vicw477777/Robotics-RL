import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal


class RolloutBuffer:

    def __init__(self):
        self.clear()

    def clear(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []


class ActorCritic(nn.Module):

    def __init__(self, state_dim, action_dim, hidden_dim=64, action_std_init=0.5):
        super().__init__()

        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )

        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.log_std = nn.Parameter(
            torch.ones(action_dim) * np.log(action_std_init),
            requires_grad=False,
        )

    def get_dist(self, states):
        mean = self.actor(states)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)

    def act(self, state):
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state).float()
        else:
            state = state.float()

        state = state.unsqueeze(0)  # (1, state_dim)

        dist = self.get_dist(state)
        action = dist.sample()
        action_logprob = dist.log_prob(action).sum(dim=-1)
        value = self.critic(state)

        return (
            action.detach().squeeze(0).numpy(),
            action_logprob.detach().squeeze(0),
            value.detach().squeeze(0),
        )

    def evaluate(self, states, actions):
        dist = self.get_dist(states)
        action_logprobs = dist.log_prob(actions).sum(dim=-1)
        dist_entropy = dist.entropy().sum(dim=-1)
        state_values = self.critic(states).squeeze(-1)
        return action_logprobs, state_values, dist_entropy


class PPOAgent:

    def __init__(
        self,
        state_dim,
        action_dim,
        lr=3e-4,
        gamma=0.99,
        K_epochs=10,
        eps_clip=0.2,
        vf_coef=0.5,
        ent_coef=0.0,
        max_grad_norm=0.5,
        action_std_init=0.5,
        device=None,
    ):
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.policy = ActorCritic(
            state_dim, action_dim, hidden_dim=64, action_std_init=action_std_init
        ).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

        self.mse_loss = nn.MSELoss()

    def select_action(self, state, memory: RolloutBuffer = None):
        action, logprob, value = self.policy.act(state)

        if memory is not None:
            if isinstance(state, np.ndarray):
                s = torch.from_numpy(state).float()
            else:
                s = state.float()
            memory.states.append(s)
            # 动作也存成 tensor
            memory.actions.append(torch.from_numpy(action.astype(np.float32)))
            memory.logprobs.append(logprob)
        return action

    def select_action_deterministic(self, state):
        if isinstance(state, np.ndarray):
            s = torch.from_numpy(state).float()
        else:
            s = state.float()
        s = s.to(self.device).unsqueeze(0)  # (1, state_dim)

        with torch.no_grad():
            mean = self.policy.actor(s)  # (1, action_dim)

        return mean.cpu().numpy().squeeze(0)

    def compute_returns(self, rewards, is_terminals):
        returns = []
        discounted_sum = 0.0
        for r, done in zip(reversed(rewards), reversed(is_terminals)):
            if done:
                discounted_sum = 0.0
            discounted_sum = r + self.gamma * discounted_sum
            returns.insert(0, discounted_sum)

        returns = torch.tensor(returns, dtype=torch.float32, device=self.device)

        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        return returns

    def update(self, memory: RolloutBuffer):
        states = torch.stack(memory.states).to(self.device)  # (N, state_dim)
        actions = torch.stack(memory.actions).to(self.device)  # (N, action_dim)
        old_logprobs = torch.stack(memory.logprobs).to(self.device)  # (N,)

        returns = self.compute_returns(memory.rewards, memory.is_terminals)

        with torch.no_grad():
            _, state_values, _ = self.policy.evaluate(states, actions)
            advantages = returns - state_values
            advantages = (advantages - advantages.mean()) / (
                advantages.std() + 1e-8
            )

        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(
                states, actions
            )

            ratios = torch.exp(logprobs - old_logprobs)

            # PPO clipped surrogate objective
            surr1 = ratios * advantages
            surr2 = torch.clamp(
                ratios, 1.0 - self.eps_clip, 1.0 + self.eps_clip
            ) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = self.mse_loss(state_values, returns)

            loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * dist_entropy.mean()

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

        memory.clear()
    