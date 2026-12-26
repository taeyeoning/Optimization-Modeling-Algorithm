"""Corbelli-style 128/256 shared encoder + value/advantage streams.

The advantage scorer consumes candidate features, so changing the candidate
ordering does not change their semantics. Only valid candidates enter the
dueling mean. Batch rows are never averaged together.
"""
import torch
from torch import nn


class DuelQNetwork(nn.Module):
    def __init__(self, state_size, candidate_features):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(state_size, 128), nn.ReLU(),
                                     nn.Linear(128, 256), nn.ReLU())
        self.value = nn.Linear(256, 1)
        self.advantage = nn.Sequential(nn.Linear(256 + candidate_features, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, context, candidates, mask):
        hidden = self.encoder(context)
        expanded = hidden.unsqueeze(1).expand(-1, candidates.shape[1], -1)
        advantages = self.advantage(torch.cat((expanded, candidates), dim=-1)).squeeze(-1)
        valid = mask.to(advantages.dtype)
        mean = (advantages * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        return self.value(hidden) + advantages - mean
