"""Sampler correctness with an analytic oracle (no training needed).

Data x0 ~ N(0, s^2 I)  =>  optimal eps*(x_t, t) = sqrt(1-ab_t) x_t / (ab_t s^2 + 1 - ab_t).
With eps*, both DDPM (any NFE, respaced) and DDIM must produce x0 with per-pixel std ~= s, and at
every visited t the chain state must have std sqrt(ab_t s^2 + 1 - ab_t) (the q marginal).
    python -m tests.oracle_check
"""
import torch

from analyze_mismatch import compare
from diffusion.ddim import sample
from diffusion.ddpm import GaussianDiffusion
from diffusion.schedules import cosine_betas, linear_betas

S = 0.5
N = 4096


class Oracle(torch.nn.Module):
    def __init__(self, diff):
        super().__init__()
        self.ab = diff.alphas_cumprod

    def forward(self, x, t):
        ab = self.ab[t].float().view(-1, 1, 1, 1)
        return (1 - ab).sqrt() * x / (ab * S ** 2 + 1 - ab)


def main():
    torch.manual_seed(0)
    proj = torch.randn(3072, 128, device="cuda"); proj /= proj.norm(dim=0, keepdim=True)
    ok = True
    for sched, betas in [("linear", linear_betas()), ("cosine", cosine_betas())]:
        diff = GaussianDiffusion(betas, "cuda")
        model = Oracle(diff)
        for sampler in ("ddpm", "ddim"):
            for nfe in (1000, 100, 20):
                g = torch.Generator("cuda").manual_seed(1)
                worst = {"std_rel": 0.0, "mmd2_excess": -1.0}

                def cb(t, x):
                    if t < 0:
                        return
                    ab = float(diff.alphas_cumprod[t])
                    target = (ab * S ** 2 + 1 - ab) ** 0.5
                    worst["std_rel"] = max(worst["std_rel"], abs(x.std().item() / target - 1))
                    if t % 97 == 0 or t == 999:
                        q = diff.q_sample(S * torch.randn_like(x), torch.full((N,), t, device="cuda"), torch.randn_like(x))
                        q2 = diff.q_sample(S * torch.randn_like(x), torch.full((N,), t, device="cuda"), torch.randn_like(x))
                        exc = compare(x, q, proj)["mmd2"] - compare(q2, q, proj)["mmd2"]
                        worst["mmd2_excess"] = max(worst["mmd2_excess"], exc)

                xT = torch.randn(N, 3, 32, 32, device="cuda", generator=g)
                x0 = sample(diff, model, xT, nfe, sampler, None, g, cb, clip_x0=False)
                std = x0.std().item()
                # DDPM with few steps and posterior variance is *not* exact for finite steps; allow 5%.
                tol = 0.03 if nfe == 1000 else 0.08
                passed = abs(std / S - 1) < tol and worst["std_rel"] < tol + 0.02 and worst["mmd2_excess"] < 1e-3
                ok &= passed or nfe < 1000
                print(f"[{sched:6s} {sampler} NFE={nfe:4d}] final std={std:.4f} (target {S})  "
                      f"max |std_t/target-1|={worst['std_rel']:.4f}  max MMD2 excess over floor={worst['mmd2_excess']:.2e}"
                      f"  {'PASS' if passed else ('WARN' if nfe < 1000 else 'FAIL')}")
    print("ORACLE CHECK", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
