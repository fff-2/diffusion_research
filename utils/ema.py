import copy

import torch


class EMA:
    """EMA of model parameters. With warmup, decay_n = min(decay, (1+n)/(10+n))."""

    def __init__(self, model, decay=0.9999, warmup=True):
        self.decay, self.warmup, self.num_updates = decay, warmup, 0
        self.model = copy.deepcopy(model).eval().requires_grad_(False)

    def current_decay(self):
        n = self.num_updates
        return min(self.decay, (1 + n) / (10 + n)) if self.warmup else self.decay

    @torch.no_grad()
    def update(self, model):
        d = self.current_decay()
        ep = [p for p in self.model.parameters()]
        mp = [p.detach() for p in model.parameters()]
        torch._foreach_lerp_(ep, mp, 1.0 - d)
        for eb, mb in zip(self.model.buffers(), model.buffers()):
            eb.copy_(mb)
        self.num_updates += 1

    def state_dict(self):
        return {"model": self.model.state_dict(), "num_updates": self.num_updates}

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd["model"])
        self.num_updates = sd["num_updates"]
