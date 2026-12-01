"""Fast unit sanity checks (random-init model; no training needed).  python -m tests.sanity_check"""
import numpy as np
import torch

from diffusion.ddim import ddim_sample
from diffusion.ddpm import GaussianDiffusion
from diffusion.schedules import cosine_betas, linear_betas, respace_betas, space_timesteps
from models.unet import UNet


def main():
    torch.manual_seed(0)
    for name, b in [("linear", linear_betas()), ("cosine", cosine_betas())]:
        d = GaussianDiffusion(b, "cuda")
        x0 = torch.rand(4096, 3, 32, 32, device="cuda") * 2 - 1
        xt = d.q_sample(x0, torch.full((4096,), 999, device="cuda"), torch.randn_like(x0))
        print(f"[{name}] alpha_bar_T={d.alphas_cumprod_np[-1]:.2e}  q(x_T): mean={xt.mean():+.4f} var={xt.var():.4f}")
        assert abs(xt.mean()) < 0.01 and abs(xt.var() - 1) < 0.02
        for nfe in (1000, 500, 100, 50, 20):
            S = space_timesteps(1000, nfe)
            assert S[0] == 0 and S[-1] == 999 and len(S) == nfe
            ac = np.cumprod(1 - respace_betas(d.alphas_cumprod_np, S))
            assert np.allclose(ac, d.alphas_cumprod_np[S], rtol=1e-12), nfe
    print("respacing: subset alpha_bar matches original  OK")

    model = UNet().cuda().eval()
    print(f"UNet params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    with torch.no_grad():  # perturb zero-init output layers so the net is non-trivial
        for p in model.parameters():
            p.add_(0.02 * torch.randn_like(p))
    d = GaussianDiffusion(linear_betas(), "cuda")
    xT = torch.randn(8, 3, 32, 32, device="cuda")
    a = ddim_sample(d, model, xT, 20)
    b = ddim_sample(d, model, xT, 20)
    assert torch.equal(a, b); print("DDIM deterministic  OK")
    g1, g2 = torch.Generator("cuda").manual_seed(1), torch.Generator("cuda").manual_seed(1)
    s0 = d.ddpm_sample(model, xT, 20, None, generator=g1)
    s1 = d.ddpm_sample(model, xT, 20, {"b": 1.0, "k": 0.0}, generator=g2)
    assert torch.equal(s0, s1); print("eps-scale lambda=1 == baseline (bit-identical)  OK")

    x0 = torch.rand(16, 3, 32, 32, device="cuda") * 2 - 1
    d_ip0 = GaussianDiffusion(linear_betas(), "cuda", ip_gamma=0.0)
    l0 = d.training_loss(model, x0, generator=torch.Generator("cuda").manual_seed(3))
    l1 = d_ip0.training_loss(model, x0, generator=torch.Generator("cuda").manual_seed(3))
    assert torch.equal(l0, l1); print("IP gamma=0 == baseline loss  OK")
    d_ip = GaussianDiffusion(linear_betas(), "cuda", ip_gamma=0.1)
    l2 = d_ip.training_loss(model, x0, generator=torch.Generator("cuda").manual_seed(3))
    assert not torch.equal(l0, l2); print("IP gamma=0.1 changes loss  OK")
    print("ALL SANITY CHECKS PASSED")


if __name__ == "__main__":
    main()
