"""
Simple target network wrapper for stabilizing value learning.
"""

import copy
import torch


class TargetNetwork:
    def __init__(self, online_net, tau: float = 0.005):
        self.online_net = online_net
        self.target_net = copy.deepcopy(online_net)
        self.tau = tau

    def update(self):
        # Polyak averaging: target = tau*online + (1-tau)*target
        with torch.no_grad():
            for p_t, p in zip(self.target_net.parameters(), self.online_net.parameters()):
                p_t.data.mul_(1.0 - self.tau).add_(self.tau * p.data)

    def __call__(self, *args, **kwargs):
        return self.target_net(*args, **kwargs)
