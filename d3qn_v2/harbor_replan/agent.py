"""Masked Double DQN, Huber loss, soft target updates and dual replay."""
from copy import deepcopy
from pathlib import Path
import random
import numpy as np
import torch
from torch.nn import functional as F

from .model import DuelQNetwork
from .replay import DualReplayBuffer, Transition


def stack_observations(observations, device):
    return (torch.as_tensor(np.stack([o.context for o in observations]), device=device),
            torch.as_tensor(np.stack([o.candidates for o in observations]), device=device),
            torch.as_tensor(np.stack([o.mask for o in observations]), device=device))


def double_dqn_targets(online_q, target_q, mask, rewards, dones, gamma):
    """No bootstrap at terminal states, including an all-masked terminal row."""
    next_actions = online_q.masked_fill(~mask, -torch.inf).argmax(dim=1, keepdim=True)
    next_values = target_q.gather(1, next_actions).squeeze(1)
    bootstrap = torch.where((~dones) & mask.any(dim=1), next_values, torch.zeros_like(next_values))
    return rewards + gamma * bootstrap


class DDDQNAgent:
    def __init__(self, state_size, candidate_features, seed=0, lr=1e-4,
                 gamma=1.0, tau=1e-3, batch_size=64, device="cpu"):
        if not 0 <= gamma <= 1 or not 0 < tau <= 1 or lr <= 0 or batch_size < 1:
            raise ValueError("Invalid agent hyperparameters")
        self.device = torch.device(device)
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.qnetwork_local = DuelQNetwork(state_size, candidate_features).to(self.device)
        self.qnetwork_target = deepcopy(self.qnetwork_local).to(self.device)
        self.qnetwork_target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.qnetwork_local.parameters(), lr=lr)
        self.memory = DualReplayBuffer(seed=seed)
        self.gamma, self.tau, self.batch_size = gamma, tau, batch_size
        self.updates = 0
        self.metadata = dict(version=1, state_size=state_size, candidate_features=candidate_features)

    def act(self, state, eps=0.0):
        valid = np.flatnonzero(state.mask)
        if not len(valid):
            raise ValueError("No valid action")
        if self.rng.random() < eps:
            return int(self.rng.choice(valid.tolist()))
        with torch.no_grad():
            q = self.qnetwork_local(*stack_observations([state], self.device))[0]
            q = q.masked_fill(~torch.as_tensor(state.mask, device=self.device), -torch.inf)
            return int(q.argmax().item())

    def step(self, state, action, reward, next_state, done, improvement=0.0):
        self.memory.add(Transition(state, action, reward, next_state, done,
                                   improvement, int(state.mask.sum())))
        if len(self.memory) >= self.batch_size:
            return self.learn()
        return None

    def learn(self):
        experiences, indices, weights = self.memory.sample(self.batch_size, beta=min(1.0, 0.4 + self.updates / 50000))
        states = stack_observations([e.state for e in experiences], self.device)
        next_states = stack_observations([e.next_state for e in experiences], self.device)
        actions = torch.tensor([e.action for e in experiences], device=self.device).unsqueeze(1)
        rewards = torch.tensor([e.reward for e in experiences], dtype=torch.float32, device=self.device)
        dones = torch.tensor([e.done for e in experiences], dtype=torch.bool, device=self.device)
        current = self.qnetwork_local(*states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            targets = double_dqn_targets(self.qnetwork_local(*next_states), self.qnetwork_target(*next_states),
                                         next_states[2], rewards, dones, self.gamma)
        errors = targets - current
        loss = (F.smooth_l1_loss(current, targets, reduction="none") * torch.as_tensor(weights, device=self.device)).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.qnetwork_local.parameters(), 10.0)
        self.optimizer.step()
        with torch.no_grad():
            for target, local in zip(self.qnetwork_target.parameters(), self.qnetwork_local.parameters()):
                target.lerp_(local, self.tau)
        self.memory.update(indices, errors.detach().cpu().numpy())
        self.updates += 1
        return float(loss.item())

    def save_weights(self, path, contract=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(metadata=self.metadata, contract=contract,
                        online=self.qnetwork_local.state_dict(), target=self.qnetwork_target.state_dict()), path)

    def load_weights(self, path, contract=None):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        if checkpoint["metadata"] != self.metadata or (contract is not None and checkpoint.get("contract") != contract):
            raise ValueError("Checkpoint dimensions/configuration/terminal layout do not match")
        self.qnetwork_local.load_state_dict(checkpoint["online"])
        self.qnetwork_target.load_state_dict(checkpoint["target"])
