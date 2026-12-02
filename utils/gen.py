"""Sharded, resumable sample generation with common random numbers across rows."""
import os

import numpy as np
import torch

from diffusion.ddim import sample
from utils.data import to_uint8
from utils.timing import CudaTimer

GRID_SEED = 1234


def shard_noise(shard_idx, bs, seed=42):
    g = torch.Generator(device="cuda").manual_seed(seed * 100003 + shard_idx)
    return torch.randn(bs, 3, 32, 32, device="cuda", generator=g), g


def warmup(model, bs):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(2):
            model(torch.zeros(bs, 3, 32, 32, device="cuda"), torch.zeros(bs, dtype=torch.long, device="cuda"))
    torch.cuda.synchronize()


def generate(diff, model, n, nfe, sampler, eps_scale, bs, out_dir=None, var_type="posterior", clip_x0=True,
             seed=42, progress=True, eta=0.0):
    """Generate n samples (uint8, CPU). Shards cached in out_dir. Returns (samples, sec_per_batch list)."""
    n_shards = (n + bs - 1) // bs
    outs, times = [], []
    warmup(model, bs)
    for s in range(n_shards):
        path = os.path.join(out_dir, f"shard_{s:04d}.pt") if out_dir else None
        if path and os.path.exists(path):
            outs.append(torch.load(path))
            continue
        xT, g = shard_noise(s, bs, seed)
        with CudaTimer() as tm:
            x = sample(diff, model, xT, nfe, sampler, eps_scale, g, var_type=var_type, clip_x0=clip_x0, eta=eta)
        times.append(tm.elapsed)
        u8 = to_uint8(x).cpu()
        if path:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(u8, path + ".tmp")
            os.replace(path + ".tmp", path)  # atomic: an interrupted write never leaves a corrupt shard
        outs.append(u8)
        if progress:
            print(f"  shard {s + 1}/{n_shards}  {tm.elapsed:.2f}s/batch", flush=True)
    return torch.cat(outs)[:n], times


def fixed_grid(diff, model, nfe, sampler, eps_scale, var_type="posterior", clip_x0=True):
    g = torch.Generator(device="cuda").manual_seed(GRID_SEED)
    xT = torch.randn(64, 3, 32, 32, device="cuda", generator=g)
    return sample(diff, model, xT, nfe, sampler, eps_scale, g, var_type=var_type, clip_x0=clip_x0)
