"""CIFAR-10 held entirely on GPU as uint8 (150MB) -> no dataloader bottleneck."""
import numpy as np
import torch
import torchvision


def load_cifar10_uint8(root="./data", train=True):
    ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
    return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # (N,3,32,32) uint8


def to_float(x_uint8):
    return x_uint8.float().div_(127.5).sub_(1.0)  # [-1, 1]


def to_uint8(x):
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


class GPUBatcher:
    """Infinite shuffled batches (drop_last) with optional random hflip, all on GPU."""

    def __init__(self, data_uint8, batch_size, device, hflip=True, seed=42):
        self.data = data_uint8.to(device)
        self.bs, self.hflip, self.device = batch_size, hflip, device
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.steps_per_epoch = len(self.data) // batch_size
        self._perm, self._i = None, self.steps_per_epoch

    def next(self):
        if self._i >= self.steps_per_epoch:
            self._perm = torch.randperm(len(self.data), generator=self.g, device=self.device)
            self._i = 0
        idx = self._perm[self._i * self.bs:(self._i + 1) * self.bs]
        self._i += 1
        x = to_float(self.data[idx])
        if self.hflip:
            flip = torch.rand(len(x), generator=self.g, device=self.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(3), x)
        return x
