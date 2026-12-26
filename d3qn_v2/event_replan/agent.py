"""Reuse paper D3QN learning; extend its encoder with padded operational state."""
from dataclasses import asdict
from functools import partial
from pathlib import Path

import torch
from torch import nn

from paper_baseline.agent import PaperD3QNAgent
from paper_baseline.model import PaperDuelingNetwork
from .environment import SHIP_EXTRA


class ReplanNetwork(PaperDuelingNetwork):
    def __init__(self, berth_size, vessel_count, action_size, settings, extra_size):
        super().__init__(berth_size, vessel_count, action_size, settings)
        self.vessel_count = vessel_count
        self.extra_encoder = nn.Sequential(nn.Linear(extra_size, 256), nn.ReLU())
        self.value = nn.Linear(settings.transformer_dim + vessel_count + 256, 1)
        self.advantage = nn.Linear(settings.transformer_dim + vessel_count + 256, action_size)

    def forward(self, berth, dynamic, static, target, extra):
        rows = extra[:, :self.vessel_count * SHIP_EXTRA].reshape(-1, self.vessel_count, SHIP_EXTRA)
        presence = rows[:, :, 0]
        extra = torch.cat(((rows * presence.unsqueeze(-1)).flatten(1),
                           extra[:, self.vessel_count * SHIP_EXTRA:]), dim=1)
        static = (static.reshape(-1, self.vessel_count, 3) * presence.unsqueeze(-1)).flatten(1)
        dynamic = (dynamic.reshape(-1, dynamic.shape[1], self.vessel_count, 3)
                   * presence[:, None, :, None]).flatten(2)
        encoded = self.features(berth, dynamic, static, target * presence)
        combined = torch.cat((encoded, self.extra_encoder(extra)), dim=1)
        advantage = self.advantage(combined)
        return self.value(combined) + advantage - advantage.mean(dim=1, keepdim=True)


class ReplanAgent(PaperD3QNAgent):
    def __init__(self, env, seed=0, device="cpu"):
        super().__init__(len(env.actions), env.experiment.max_vessels, env.action_size, env.settings,
                         seed=seed, device=device, network_factory=partial(ReplanNetwork, extra_size=env.extra_size))
        self.training_seed = seed

    def save(self, path, contract, training_complete=False):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(format="event_replan_v1", contract=contract, settings=asdict(self.settings),
                        total_steps=self.total_steps, updates=self.updates, target_copies=self.target_copies,
                        training_seed=self.training_seed,
                        training_complete=training_complete, online=self.online.state_dict(), target=self.target.state_dict()), path)

    def load(self, path, contract):
        saved = torch.load(path, weights_only=True, map_location=self.device)
        return self.load_state(saved, contract)

    def load_state(self, saved, contract):
        if saved.get("format") != "event_replan_v1" or saved.get("contract") != contract:
            raise ValueError("Event replan checkpoint/config mismatch; baseline and legacy checkpoints are not interchangeable")
        self.online.load_state_dict(saved["online"])
        self.target.load_state_dict(saved["target"])
        return {k: saved[k] for k in ("total_steps", "updates", "training_complete")}

    def initialize_encoder(self, path):
        saved = torch.load(path, weights_only=True, map_location=self.device)
        if saved.get("format") != "paper_baseline_v1":
            raise ValueError("Encoder initialization requires the paper baseline checkpoint")
        own = self.online.state_dict()
        copied = {k: value for k, value in saved["online"].items()
                  if k in own and own[k].shape == value.shape and not k.startswith(("value.", "advantage."))}
        self.online.load_state_dict(copied, strict=False)
        self.target.load_state_dict(self.online.state_dict())
        return dict(copied_tensors=sorted(copied), source_training_complete=saved.get("training_complete", False),
                    note="Only equal-shaped encoder tensors; new state/output parameters are trained separately")
