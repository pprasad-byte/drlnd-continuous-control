import sys
# Shim: the Udacity workspace runs Python 3.11.0rc1, which lacks these (added in 3.11.0 final).
# Recent torch versions reference them when building optimizers. 0 = no limit (the documented default meaning).
if not hasattr(sys, "get_int_max_str_digits"):
    sys.get_int_max_str_digits = lambda: 0
    sys.set_int_max_str_digits = lambda maxdigits: None

import copy
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Actor, Critic

BUFFER_SIZE = int(1e6)  # replay buffer size
BATCH_SIZE = 128        # minibatch size
GAMMA = 0.99            # discount factor
TAU = 1e-3              # soft update of target parameters
LR_ACTOR = 1e-3         # learning rate of the actor (attempt 1: 1e-4 plateaued ~2.5)
LR_CRITIC = 1e-3        # learning rate of the critic
WEIGHT_DECAY = 0        # L2 weight decay on critic (paper uses 1e-2; hurts on Reacher)
LEARN_EVERY = 20        # learn every N environment steps
LEARN_NUM = 10          # number of learning passes each time
GRAD_CLIP = 1.0         # critic gradient-norm clipping
OU_THETA = 0.15         # Ornstein-Uhlenbeck mean reversion
OU_SIGMA = 0.1          # Ornstein-Uhlenbeck volatility (attempt 1: 0.2)
EPS_START = 1.0         # initial noise scale
EPS_DECAY = 1e-5        # noise scale reduction per learning pass (~0.005/episode; attempt 1: 1e-6)
EPS_MIN = 0.05          # floor on noise scale

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class Agent:
    """DDPG agent shared by all parallel arms: one actor, one critic, one replay buffer."""

    def __init__(self, state_size, action_size, num_agents, random_seed=0):
        self.state_size = state_size
        self.action_size = action_size
        self.num_agents = num_agents
        np.random.seed(random_seed)
        self.eps = EPS_START
        self.t_step = 0

        # Actor (local + target)
        self.actor_local = Actor(state_size, action_size, random_seed).to(device)
        self.actor_target = Actor(state_size, action_size, random_seed).to(device)
        self.actor_optimizer = optim.Adam(self.actor_local.parameters(), lr=LR_ACTOR)

        # Critic (local + target)
        self.critic_local = Critic(state_size, action_size, random_seed).to(device)
        self.critic_target = Critic(state_size, action_size, random_seed).to(device)
        self.critic_optimizer = optim.Adam(self.critic_local.parameters(),
                                           lr=LR_CRITIC, weight_decay=WEIGHT_DECAY)

        # Targets start identical to locals
        self.hard_update(self.actor_local, self.actor_target)
        self.hard_update(self.critic_local, self.critic_target)

        self.noise = OUNoise((num_agents, action_size), random_seed)
        self.memory = ReplayBuffer(state_size, action_size, BUFFER_SIZE, BATCH_SIZE)

    def step(self, states, actions, rewards, next_states, dones):
        """Store every agent's transition, then learn on schedule."""
        self.memory.add_batch(states, actions, rewards, next_states, dones)
        self.t_step += 1
        if len(self.memory) > BATCH_SIZE and self.t_step % LEARN_EVERY == 0:
            for _ in range(LEARN_NUM):
                self.learn(self.memory.sample(), GAMMA)

    def act(self, states, add_noise=True):
        """Return clipped actions for all agents from the current policy."""
        states = torch.from_numpy(states).float().to(device)
        self.actor_local.eval()              # batch-norm uses running stats while acting
        with torch.no_grad():
            actions = self.actor_local(states).cpu().numpy()
        self.actor_local.train()
        if add_noise:
            actions += self.eps * self.noise.sample()
        return np.clip(actions, -1, 1)

    def reset(self):
        self.noise.reset()

    def learn(self, experiences, gamma):
        """One update of critic, actor and targets from a sampled minibatch.

        Q_target = r + gamma * Q_target(s', actor_target(s')) * (1 - done)
        """
        states, actions, rewards, next_states, dones = experiences

        # ---- critic ----
        with torch.no_grad():
            actions_next = self.actor_target(next_states)
            Q_targets_next = self.critic_target(next_states, actions_next)
            Q_targets = rewards + gamma * Q_targets_next * (1 - dones)
        Q_expected = self.critic_local(states, actions)
        critic_loss = F.mse_loss(Q_expected, Q_targets)
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic_local.parameters(), GRAD_CLIP)
        self.critic_optimizer.step()

        # ---- actor ----
        actions_pred = self.actor_local(states)
        actor_loss = -self.critic_local(states, actions_pred).mean()
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # ---- targets ----
        self.soft_update(self.critic_local, self.critic_target, TAU)
        self.soft_update(self.actor_local, self.actor_target, TAU)

        # ---- exploration decay ----
        self.eps = max(EPS_MIN, self.eps - EPS_DECAY)

    @staticmethod
    def soft_update(local_model, target_model, tau):
        """θ_target = τ*θ_local + (1 - τ)*θ_target"""
        for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
            target_param.data.copy_(tau * local_param.data + (1.0 - tau) * target_param.data)

    @staticmethod
    def hard_update(local_model, target_model):
        target_model.load_state_dict(local_model.state_dict())


class OUNoise:
    """Ornstein-Uhlenbeck process, one independent process per agent per action dim."""

    def __init__(self, size, seed, mu=0., theta=OU_THETA, sigma=OU_SIGMA):
        self.size = size
        self.mu = mu * np.ones(size)
        self.theta = theta
        self.sigma = sigma
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.state = copy.copy(self.mu)

    def sample(self):
        # Gaussian increments (the lesson code's uniform [0,1) version biases noise positive)
        dx = self.theta * (self.mu - self.state) + self.sigma * self.rng.standard_normal(self.size)
        self.state = self.state + dx
        return self.state


class ReplayBuffer:
    """Fixed-size circular buffer backed by preallocated numpy arrays (fast with 20 agents)."""

    def __init__(self, state_size, action_size, buffer_size, batch_size):
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.states = np.zeros((buffer_size, state_size), dtype=np.float32)
        self.actions = np.zeros((buffer_size, action_size), dtype=np.float32)
        self.rewards = np.zeros((buffer_size, 1), dtype=np.float32)
        self.next_states = np.zeros((buffer_size, state_size), dtype=np.float32)
        self.dones = np.zeros((buffer_size, 1), dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add_batch(self, states, actions, rewards, next_states, dones):
        """Add one transition per agent (arrays with leading dim = num_agents)."""
        n = len(states)
        idx = (self.ptr + np.arange(n)) % self.buffer_size
        self.states[idx] = states
        self.actions[idx] = actions
        self.rewards[idx, 0] = rewards
        self.next_states[idx] = next_states
        self.dones[idx, 0] = dones
        self.ptr = (self.ptr + n) % self.buffer_size
        self.size = min(self.size + n, self.buffer_size)

    def sample(self):
        idx = np.random.randint(0, self.size, size=self.batch_size)
        to_t = lambda a: torch.from_numpy(a[idx]).to(device)
        return (to_t(self.states), to_t(self.actions), to_t(self.rewards),
                to_t(self.next_states), to_t(self.dones))

    def __len__(self):
        return self.size