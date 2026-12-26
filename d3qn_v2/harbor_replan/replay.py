"""Main prioritized + recent FIFO replay, sampled as one exact mixture.

The recent buffer is represented by insertion timestamps into the main ring,
avoiding duplicate transition storage. Sampling is with replacement. Importance
weights use the actual mixture probability (including the recent component).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Transition:
    state: object
    action: int
    reward: float
    next_state: object
    done: bool
    improvement: float = 0.0
    feasible_count: int = 1


class DualReplayBuffer:
    def __init__(self, capacity=10000, recent_capacity=1000, recent_ratio=0.25, seed=0):
        if capacity < 1 or not 1 <= recent_capacity <= capacity or not 0 <= recent_ratio <= 1:
            raise ValueError("Invalid replay configuration")
        self.capacity, self.recent_capacity, self.recent_ratio = capacity, recent_capacity, recent_ratio
        self.items, self.td, self.stamps = [], [], []
        self.cursor, self.clock = 0, 0
        self.rng = np.random.default_rng(seed)

    def add(self, transition):
        # Observations are immutable snapshots created by the environment.
        priority = max(self.td, default=1.0)
        if len(self.items) < self.capacity:
            self.items.append(transition)
            self.td.append(priority)
            self.stamps.append(self.clock)
        else:
            self.items[self.cursor] = transition
            self.td[self.cursor] = priority
            self.stamps[self.cursor] = self.clock
        self.cursor = (self.cursor + 1) % self.capacity
        self.clock += 1

    def probabilities(self):
        if not self.items:
            raise ValueError("Empty replay buffer")
        age = self.clock - 1 - np.asarray(self.stamps)
        quality = (1e-4 + np.asarray(self.td)
                   + 0.1 * np.asarray([max(0, t.improvement) for t in self.items])
                   + 0.1 * np.asarray([1 / max(1, t.feasible_count) for t in self.items])
                   + 0.1 * np.exp(-age / self.recent_capacity)) ** 0.6
        main = quality / quality.sum()
        recent = (age < self.recent_capacity).astype(float)
        recent /= recent.sum()
        return (1 - self.recent_ratio) * main + self.recent_ratio * recent

    def sample(self, batch_size, beta=0.4):
        p = self.probabilities()
        indices = self.rng.choice(len(self.items), size=batch_size, replace=True, p=p)
        weights = (len(self.items) * p[indices]) ** -beta
        weights /= weights.max()
        return [self.items[i] for i in indices], indices, weights.astype(np.float32)

    def update(self, indices, errors):
        # Repeated indices use the largest absolute TD error in this batch.
        updates = {}
        for idx, error in zip(indices, errors):
            updates[int(idx)] = max(updates.get(int(idx), 0), abs(float(error)))
        for idx, error in updates.items():
            self.td[idx] = error + 1e-4

    def __len__(self):
        return len(self.items)
