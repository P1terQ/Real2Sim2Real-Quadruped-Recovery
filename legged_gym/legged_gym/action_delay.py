"""Batched command delay, indexed in low-level physics steps."""

import torch


class ActionDelay:
    def __init__(self, actions, bounds):
        self.low, self.high = bounds
        if self.low < 0 or self.high < self.low:
            raise ValueError("Expected 0 <= minimum delay <= maximum delay")
        self.buffer = actions.new_zeros((self.high + 1, *actions.shape))
        self.ids = torch.arange(len(actions), device=actions.device)
        self.delays = torch.zeros_like(self.ids)
        self.cursor = 0

    def reset(self, ids):
        self.buffer[:, ids] = 0
        self.delays[ids] = torch.randint(self.low, self.high + 1, (len(ids),), device=self.ids.device)

    def push(self, actions):
        self.buffer[self.cursor].copy_(actions)
        indices = (self.cursor - self.delays) % len(self.buffer)
        self.cursor = (self.cursor + 1) % len(self.buffer)
        return self.buffer[indices, self.ids]
