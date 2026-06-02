import torch
import torch.nn as nn


class FollowerPolicyDI(nn.Module):
    def __init__(self, hidden: int = 64, T_min: float = 0.5, T_max: float = 2.0, a_min: float = -1.0, a_max: float = 1.0):
        super().__init__()
        self.T_min, self.T_max = T_min, T_max
        self.a_min, self.a_max = a_min, a_max
        self.net = nn.Sequential(
            nn.Linear(4 + 2 + 2 + 2, hidden),  # z(4) + sigma1,sigma2 + u1(2) + u2(2)
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 3)  # T2, ax2, ay2
        )

    def forward(self, x: torch.Tensor):
        out = self.net(x)
        T_raw = out[..., 0]
        a_raw = out[..., 1:]
        T = self.T_min + (self.T_max - self.T_min) * torch.sigmoid(T_raw)
        # Map tanh output [-1,1] to [a_min, a_max] correctly
        a = (self.a_min + self.a_max) / 2 + (self.a_max - self.a_min) / 2 * torch.tanh(a_raw)
        return T, a


class FollowerValueDI(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 + 2 + 2 + 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x: torch.Tensor):
        return self.net(x).squeeze(-1)
