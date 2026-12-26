"""Published parameters and separately identified choices for missing details."""
from dataclasses import asdict, dataclass
import math


TABLE3 = dict(gamma=0.9, learning_rate=0.0001, target_update_interval=100,
              epsilon=0.01, replay_capacity=10000, batch_size=128, rounds=300)


@dataclass(frozen=True)
class PaperSettings:
    # Paper Table 3 / Algorithm 1.
    gamma: float = 0.9
    learning_rate: float = 0.0001
    target_update_interval: int = 100
    epsilon: float = 0.01
    replay_capacity: int = 10000
    batch_size: int = 128
    rounds: int = 300
    warmup_steps: int = 200
    # Sections 3.3, 3.7, Table 2, and Section 4.2.
    history_length: int = 10
    lstm_hidden: int = 256
    static_hidden: int = 256
    merged_hidden: int = 512
    transformer_dim: int = 1024
    horizon: float = 168.0
    time_step: float = 0.25
    berth_grid: float = 10.0
    # The following details are NOT specified numerically in the paper.
    lstm_layers: int = 1
    transformer_heads: int = 8
    transformer_layers: int = 1
    transformer_ffn: int = 2048
    dropout: float = 0.0
    reward_constant: float | None = None  # Resolve to H + maximum transfer time.
    wait_reward: float = 0.0
    failure_reward: float = 0.0

    def __post_init__(self):
        integer_fields = ("target_update_interval", "replay_capacity", "batch_size", "rounds",
                          "history_length", "lstm_hidden", "static_hidden", "merged_hidden",
                          "transformer_dim", "lstm_layers", "transformer_heads",
                          "transformer_layers", "transformer_ffn")
        for key in integer_fields:
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not isinstance(self.warmup_steps, int) or self.warmup_steps < 0:
            raise ValueError("warmup_steps must be a nonnegative integer")
        for key, value in asdict(self).items():
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Nonfinite setting: {key}")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon <= 1 or not 0 <= self.dropout < 1:
            raise ValueError("Invalid gamma / epsilon / dropout")
        if min(self.learning_rate, self.horizon, self.time_step, self.berth_grid) <= 0:
            raise ValueError("Learning rate and physical scales must be positive")
        if self.transformer_dim % self.transformer_heads:
            raise ValueError("transformer_dim must be divisible by transformer_heads")
        if self.transformer_dim % 2:
            raise ValueError("transformer_dim must be even for positional encoding")
        if self.batch_size > self.replay_capacity:
            raise ValueError("Replay capacity smaller than minibatch")

    def audit(self):
        values = asdict(self)
        structure = dict(history_length=10, lstm_hidden=256, static_hidden=256,
                         merged_hidden=512, transformer_dim=1024, berth_grid=10,
                         time_step=0.25, horizon=168, warmup_steps=200)
        return dict(
            settings=values,
            table3={key: dict(paper=value, actual=values[key], matches=values[key] == value)
                    for key, value in TABLE3.items()},
            all_table3_match=all(values[k] == v for k, v in TABLE3.items()),
            structure={key: dict(paper=value, actual=values[key], matches=values[key] == value)
                       for key, value in structure.items()},
            all_published_settings_match=all(values[k] == v for k, v in (TABLE3 | structure).items()),
            published_structure=dict(history=10, lstm_hidden=256, static_fc=256,
                                     merged_fc=512, transformer_dimension=1024,
                                     berth_grid_m=10, time_step_h=0.25, horizon_h=168),
            implementation_assumptions=[
                "Hard target copy every c environment action transitions; c clock is not explicit in the paper.",
                "Uniform FIFO replay; Adam optimizer; Transformer head/layer/FFN counts and dropout are choices.",
                "Table 2's Transformer 1024 is interpreted as d_model=1024 with a 512->1024 projection.",
                "Temporal LSTM outputs are fused across the ten observation times; static fields are flattened.",
                "Target-ship one-hot is supplied to the output heads because the paper does not specify its encoding.",
                "ReLU is applied to output features; final Q is the signed dueling combination of Eq.38.",
                "Initial missing history is zero-padded; no future observations enter it.",
                "Wait and invalid-as-wait rewards are 0; unrecoverable termination reward is 0 by default.",
                "G defaults to horizon + maximum transfer coefficient to keep allocation rewards nonnegative.",
                "QC count and occupied duration are fixed input values; time-varying QC/workload coupling is not reconstructed.",
                "Ship lengths are assumed to already include safety allowance as in the paper's experimental data.",
            ])
