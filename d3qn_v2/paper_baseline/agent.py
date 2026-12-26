"""Table 3 + Eq.34/38/39: uniform replay, MSE and periodic hard target copy."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, asdict
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .model import PaperDuelingNetwork
from .settings import PaperSettings


def tensors(observations, device):
    keys = ("berth", "dynamic", "static", "target")
    if hasattr(observations[0], "extra"):
        keys += ("extra",)
    return tuple(torch.as_tensor(np.stack([getattr(o, key) for o in observations]), device=device)
                 for key in keys)


@dataclass
class Experience:
    state: object
    action: int
    reward: float
    next_state: object
    done: bool


def target_values(online, target, rewards, dones, gamma, action_masks=None):
    if action_masks is not None:
        online = online.masked_fill(~action_masks, -torch.inf)
    actions = online.argmax(dim=1, keepdim=True)
    values = target.gather(1, actions).squeeze(1)
    return rewards + gamma * torch.where(dones, torch.zeros_like(values), values)


class PaperD3QNAgent:
    def __init__(self, berth_size, vessel_count, action_size, settings=None, seed=0,
                 device="cpu", network_factory=PaperDuelingNetwork):
        self.settings = settings or PaperSettings()
        self.device = torch.device(device)
        self.rng = random.Random(seed)
        torch.manual_seed(seed)
        self.online = network_factory(berth_size, vessel_count, action_size, self.settings).to(self.device)
        self.target = deepcopy(self.online).to(self.device)
        self.target.requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=self.settings.learning_rate)
        self.memory = deque(maxlen=self.settings.replay_capacity)
        self.total_steps = 0
        self.updates = 0
        self.target_copies = 0
        self.action_size = action_size

    def act(self, state, train=False):
        mask = getattr(state, "action_mask", None)
        allowed = np.flatnonzero(mask) if mask is not None else None
        if train and self.rng.random() < self.settings.epsilon:
            if allowed is not None:
                return int(self.rng.choice(allowed))
            return self.rng.randrange(self.action_size)
        previous = self.online.training
        self.online.eval()
        with torch.no_grad():
            scores = self.online(*tensors([state], self.device))[0]
            if allowed is not None:
                scores = scores.index_select(0, torch.as_tensor(allowed, device=self.device))
            best = scores.argmax().item()
        self.online.train(previous)
        return int(allowed[best]) if allowed is not None else best

    def step(self, state, action, reward, next_state, done):
        self.memory.append(Experience(state, action, reward, next_state, done))
        self.total_steps += 1
        loss = None
        if self.total_steps > self.settings.warmup_steps and len(self.memory) >= self.settings.batch_size:
            loss = self.learn()
        if self.total_steps % self.settings.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
            self.target_copies += 1
        return loss

    def learn(self):
        batch = self.rng.sample(list(self.memory), self.settings.batch_size)
        states = tensors([e.state for e in batch], self.device)
        next_observations = [e.next_state for e in batch]
        next_states = tensors(next_observations, self.device)
        next_masks = None
        if getattr(next_observations[0], "action_mask", None) is not None:
            next_masks = torch.as_tensor(np.stack([o.action_mask for o in next_observations]), device=self.device)
        actions = torch.tensor([e.action for e in batch], device=self.device).unsqueeze(1)
        rewards = torch.tensor([e.reward for e in batch], dtype=torch.float32, device=self.device)
        dones = torch.tensor([e.done for e in batch], dtype=torch.bool, device=self.device)
        q = self.online(*states).gather(1, actions).squeeze(1)
        # Dropout is disabled while computing the DDQN bootstrap.
        previous = self.online.training
        self.online.eval()
        self.target.eval()
        with torch.no_grad():
            targets = target_values(self.online(*next_states), self.target(*next_states),
                                    rewards, dones, self.settings.gamma, next_masks)
        self.online.train(previous)
        loss = F.mse_loss(q, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite paper D3QN MSE")
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        return float(loss.item())

    def save(self, path, contract, training_complete=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(format="paper_baseline_v1", contract=contract, settings=asdict(self.settings),
                        total_steps=self.total_steps, updates=self.updates, target_copies=self.target_copies,
                        training_complete=training_complete, online=self.online.state_dict(),
                        target=self.target.state_dict()), path)

    def load(self, path, contract):
        saved = torch.load(path, map_location=self.device, weights_only=True)
        if saved.get("format") != "paper_baseline_v1" or saved.get("contract") != contract or saved.get("settings") != asdict(self.settings):
            raise ValueError("Paper checkpoint/environment mismatch; legacy candidate checkpoints cannot be loaded")
        self.online.load_state_dict(saved["online"])
        self.target.load_state_dict(saved["target"])
        return {key: saved[key] for key in ("total_steps", "updates", "training_complete")}
