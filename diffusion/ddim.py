"""Deterministic DDIM sampler (eta=0) on the same evenly spaced timestep subset, with eps-scaling hook."""
import torch

from diffusion.ddpm import GaussianDiffusion, _ex


@torch.no_grad()
def ddim_sample(diff: GaussianDiffusion, model, x_T, nfe, eps_scale=None, eta=0.0, clip_x0=True,
                generator=None, callback=None, amp_dtype=torch.bfloat16, chunk=None):
    R = diff.respaced(nfe)
    x = x_T.float()
    if callback:
        callback(int(R["S"][-1]), x)
    for i in reversed(range(len(R["S"]))):
        x0, eps, ii = diff.predict_x0_eps(model, x, i, R, eps_scale, clip_x0, amp_dtype, chunk)
        ac, ac_prev = _ex(R["ac"], ii, x), _ex(R["ac_prev"], ii, x)
        sigma = eta * ((1 - ac_prev) / (1 - ac) * (1 - ac / ac_prev)).sqrt()
        x = ac_prev.sqrt() * x0 + (1 - ac_prev - sigma ** 2).clamp(min=0).sqrt() * eps
        if eta > 0 and i > 0:
            x = x + sigma * torch.randn(x.shape, device=x.device, generator=generator)
        if callback:
            callback(int(R["S"][i - 1]) if i > 0 else -1, x)
    return x


def sample(diff, model, x_T, nfe, sampler="ddpm", eps_scale=None, generator=None, callback=None,
           var_type="posterior", clip_x0=True, chunk=None, eta=0.0):
    if sampler == "ddpm":
        return diff.ddpm_sample(model, x_T, nfe, eps_scale, var_type, clip_x0, generator, callback, chunk=chunk)
    if sampler == "ddim":
        return ddim_sample(diff, model, x_T, nfe, eps_scale, eta, clip_x0, generator, callback, chunk=chunk)
    raise ValueError(sampler)
