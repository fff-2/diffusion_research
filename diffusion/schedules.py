"""Beta schedules and timestep respacing (all float64)."""
import math

import numpy as np


def linear_betas(T=1000, beta_start=1e-4, beta_end=0.02):
    return np.linspace(beta_start, beta_end, T, dtype=np.float64)


def cosine_betas(T=1000, s=0.008, max_beta=0.999):
    """Nichol & Dhariwal (2021) cosine schedule with beta clipping."""
    f = lambda t: math.cos((t / T + s) / (1 + s) * math.pi / 2) ** 2
    return np.array([min(1 - f(i + 1) / f(i), max_beta) for i in range(T)], dtype=np.float64)


def get_betas(cfg_diff):
    T = cfg_diff["T"]
    if cfg_diff["schedule"] == "linear":
        return linear_betas(T, cfg_diff["beta_start"], cfg_diff["beta_end"])
    if cfg_diff["schedule"] == "cosine":
        return cosine_betas(T, cfg_diff.get("cosine_s", 0.008), cfg_diff.get("max_beta", 0.999))
    raise ValueError(cfg_diff["schedule"])


def space_timesteps(T, nfe):
    """Evenly spaced subset of {0..T-1} with both endpoints, ascending (iDDPM-style)."""
    if nfe >= T:
        return np.arange(T)
    ts = np.round(np.linspace(0, T - 1, nfe)).astype(np.int64)
    assert len(np.unique(ts)) == nfe
    return ts


def respace_betas(alphas_cumprod, timesteps):
    """Betas of the sub-sampled chain such that its cumprod equals alphas_cumprod[timesteps]."""
    ac = alphas_cumprod[timesteps]
    prev = np.concatenate([[1.0], ac[:-1]])
    return 1.0 - ac / prev
