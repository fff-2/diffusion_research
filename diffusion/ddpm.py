"""Gaussian diffusion: forward process, (IP-)training loss, respaced ancestral DDPM sampler.

Precision policy: only the network call runs under bf16 autocast; schedule buffers are float64
and all sampler arithmetic is float32 on the GPU.
"""
import numpy as np
import torch
import torch.nn.functional as F

from diffusion.schedules import get_betas, respace_betas, space_timesteps


def _ex(a, t, ref):
    """Gather float64 table a[t] -> float32 broadcastable to ref."""
    return a[t].float().view(-1, *([1] * (ref.dim() - 1)))


def eps_lambda(spec, t_orig):
    """Epsilon scaling factor lambda_t = b + k * t (t = original timestep index). spec None -> 1."""
    if spec is None:
        return None
    return float(spec.get("b", 1.0)) + float(spec.get("k", 0.0)) * float(t_orig)


def model_eps(model, x, t, amp_dtype=torch.bfloat16, chunk=None):
    """Network call under autocast; returns float32. Optional fixed-size chunking (keeps compiled shape)."""
    if chunk is None or len(x) <= chunk:
        with torch.autocast("cuda", dtype=amp_dtype):
            return model(x, t).float()
    return torch.cat([model_eps(model, x[i:i + chunk], t[i:i + chunk], amp_dtype) for i in range(0, len(x), chunk)])


class GaussianDiffusion:
    def __init__(self, betas: np.ndarray, device="cuda", ip_gamma=0.0):
        self.T = len(betas)
        self.device = device
        self.ip_gamma = ip_gamma
        self.betas_np = betas
        self.alphas_cumprod_np = np.cumprod(1.0 - betas)
        tt = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
        self.betas = tt(betas)
        self.alphas_cumprod = tt(self.alphas_cumprod_np)
        self.sqrt_ac = self.alphas_cumprod.sqrt()
        self.sqrt_1m_ac = (1 - self.alphas_cumprod).sqrt()

    @classmethod
    def from_config(cls, cfg, device="cuda"):
        return cls(get_betas(cfg["diffusion"]), device, cfg["diffusion"].get("ip_gamma", 0.0))

    # ---------------- forward process ----------------
    def q_sample(self, x0, t, noise):
        return _ex(self.sqrt_ac, t, x0) * x0 + _ex(self.sqrt_1m_ac, t, x0) * noise

    def training_loss(self, model, x0, amp_dtype=torch.bfloat16, generator=None):
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        if self.ip_gamma > 0:
            # Input Perturbation (Ning et al., 2023): perturb only the network input; target stays eps.
            noise_in = noise + self.ip_gamma * torch.randn(x0.shape, device=x0.device, generator=generator)
        else:
            noise_in = noise
        x_t = self.q_sample(x0, t, noise_in)
        with torch.autocast("cuda", dtype=amp_dtype):
            pred = model(x_t, t)
        return F.mse_loss(pred.float(), noise)

    # ---------------- respaced reverse process ----------------
    def respaced(self, nfe):
        """Tables for an `nfe`-step chain on the evenly spaced subset S (ascending, original indices)."""
        S = space_timesteps(self.T, nfe)
        b = respace_betas(self.alphas_cumprod_np, S)
        ac = np.cumprod(1.0 - b)  # == alphas_cumprod[S]
        ac_prev = np.concatenate([[1.0], ac[:-1]])
        post_var = b * (1 - ac_prev) / (1 - ac)
        tt = lambda a: torch.tensor(a, dtype=torch.float64, device=self.device)
        return dict(
            S=S, betas=tt(b), ac=tt(ac), ac_prev=tt(ac_prev),
            sqrt_recip_ac=tt(np.sqrt(1 / ac)), sqrt_recipm1_ac=tt(np.sqrt(1 / ac - 1)),
            coef1=tt(b * np.sqrt(ac_prev) / (1 - ac)), coef2=tt((1 - ac_prev) * np.sqrt(1 - b) / (1 - ac)),
            # iDDPM convention: log-var clipped at index 0 (posterior var is 0 there).
            post_logvar=tt(np.log(np.append(post_var[1], post_var[1:]))),
            beta_logvar=tt(np.log(np.append(post_var[1], b[1:]))),
        )

    def predict_x0_eps(self, model, x, i, R, eps_scale=None, clip_x0=True, amp_dtype=torch.bfloat16, chunk=None):
        """Returns (x0_hat, eps_hat) at respaced index i. eps-scaling divides eps by lambda_t."""
        t_orig = int(R["S"][i])
        t = torch.full((x.shape[0],), t_orig, device=x.device, dtype=torch.long)
        eps = model_eps(model, x, t, amp_dtype, chunk)
        lam = eps_lambda(eps_scale, t_orig)
        if lam is not None:
            eps = eps / lam
        ii = torch.full((x.shape[0],), i, device=x.device, dtype=torch.long)
        x0 = _ex(R["sqrt_recip_ac"], ii, x) * x - _ex(R["sqrt_recipm1_ac"], ii, x) * eps
        if clip_x0:
            x0 = x0.clamp(-1, 1)
            eps = (_ex(R["sqrt_recip_ac"], ii, x) * x - x0) / _ex(R["sqrt_recipm1_ac"], ii, x)
        return x0, eps, ii

    @torch.no_grad()
    def ddpm_sample(self, model, x_T, nfe, eps_scale=None, var_type="posterior", clip_x0=True,
                    generator=None, callback=None, amp_dtype=torch.bfloat16, chunk=None):
        """Stochastic ancestral sampling on an nfe-step respaced chain.
        callback(t_orig, x) is called with x_T (t=S[-1]) and with the output of every step
        (the output of step S[i] -> S[i-1] is a sample at t=S[i-1]; final output reported as t=-1)."""
        R = self.respaced(nfe)
        x = x_T.float()
        if callback:
            callback(int(R["S"][-1]), x)
        if var_type == "posterior":
            logvar = R["post_logvar"]
        elif var_type == "beta":
            logvar = R["beta_logvar"]
        elif var_type.startswith("interp:"):  # iDDPM-style log-space interpolation, v=0 -> beta_tilde, v=1 -> beta
            v = float(var_type.split(":")[1])
            logvar = v * R["beta_logvar"] + (1 - v) * R["post_logvar"]
        else:
            raise ValueError(var_type)
        for i in reversed(range(len(R["S"]))):
            x0, _, ii = self.predict_x0_eps(model, x, i, R, eps_scale, clip_x0, amp_dtype, chunk)
            mean = _ex(R["coef1"], ii, x) * x0 + _ex(R["coef2"], ii, x) * x
            if i > 0:
                z = torch.randn(x.shape, device=x.device, generator=generator)
                x = mean + (0.5 * _ex(logvar, ii, x)).exp() * z
            else:
                x = mean
            if callback:
                callback(int(R["S"][i - 1]) if i > 0 else -1, x)
        return x
