"""Table 2 dimensions with the unresolved architecture choices made explicit."""
import math
import torch
from torch import nn


class PaperDuelingNetwork(nn.Module):
    def __init__(self, berth_size, vessel_count, action_size, settings):
        super().__init__()
        s = settings
        self.berth_lstm = nn.LSTM(berth_size, s.lstm_hidden, num_layers=s.lstm_layers, batch_first=True)
        self.dynamic_lstm = nn.LSTM(vessel_count * 3, s.lstm_hidden, num_layers=s.lstm_layers, batch_first=True)
        self.static_fc = nn.Sequential(nn.Linear(vessel_count * 3, s.static_hidden), nn.ReLU())
        self.merge_fc = nn.Sequential(nn.Linear(2 * s.lstm_hidden + s.static_hidden, s.merged_hidden), nn.ReLU())
        self.project = nn.Linear(s.merged_hidden, s.transformer_dim)
        layer = nn.TransformerEncoderLayer(d_model=s.transformer_dim, nhead=s.transformer_heads,
                                          dim_feedforward=s.transformer_ffn, dropout=s.dropout,
                                          activation="relu", batch_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=s.transformer_layers, enable_nested_tensor=False)
        position = torch.arange(s.history_length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, s.transformer_dim, 2) * (-math.log(10000.0) / s.transformer_dim))
        encoding = torch.zeros(s.history_length, s.transformer_dim)
        encoding[:, 0::2] = torch.sin(position * div)
        encoding[:, 1::2] = torch.cos(position * div)
        self.register_buffer("position_encoding", encoding.unsqueeze(0))
        self.output_activation = nn.ReLU()
        self.value = nn.Linear(s.transformer_dim + vessel_count, 1)
        self.advantage = nn.Linear(s.transformer_dim + vessel_count, action_size)

    def features(self, berth, dynamic, static, target):
        b, _ = self.berth_lstm(berth)
        e, _ = self.dynamic_lstm(dynamic)
        v = self.static_fc(static).unsqueeze(1).expand(-1, berth.shape[1], -1)
        merged = self.merge_fc(torch.cat((b, e, v), dim=-1))
        encoded = self.transformer(self.project(merged) + self.position_encoding[:, :berth.shape[1]])
        return torch.cat((self.output_activation(encoded[:, -1]), target), dim=1)

    def forward(self, berth, dynamic, static, target):
        features = self.features(berth, dynamic, static, target)
        value, advantage = self.value(features), self.advantage(features)
        return value + advantage - advantage.mean(dim=1, keepdim=True)
