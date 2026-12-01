"""Quantify exposure bias: compare q(x_t) (real x0 + fresh noise) with reverse-chain states p_theta(x_t)
at every visited timestep.

Metrics per t (D = 3*32*32):
  mean_rms  = ||mu_p - mu_q||_2 / sqrt(D)          (per-pixel mean discrepancy)
  var_diff  = mean_d(var_p - var_q)                 (signed per-pixel variance excess)
  norm_diff = E||x_p||/sqrt(D) - E||x_q||/sqrt(D)   (signed L2-norm gap, Ning et al.'s variance error)
  mmd2      = unbiased RBF MMD^2 (median-heuristic bandwidth)
  swd       = sliced Wasserstein-1 (128 projections)
Control ("floor"): the same metrics between two independent q draws (different x0, different noise).

  python analyze_mismatch.py --rows baseline_ddpm baseline_ddim --nfe 1000 100 20 --n 2000
Saves results/mismatch/<row>_nfe<k>.npz
"""
import argparse
import os

import numpy as np
import torch

from diffusion.ddim import sample
from utils.common import ROOT, RESULTS, eps_scale_for, load_rows, load_trained
from utils.data import load_cifar10_uint8, to_float

METRICS = ["mean_rms", "var_diff", "norm_diff", "mmd2", "swd"]


def mmd2_unbiased(x, y):
    n, m = len(x), len(y)
    z = torch.cat([x, y])
    d2 = torch.cdist(z, z).pow_(2)
    bw = d2[d2 > 0].median()
    k = torch.exp(-d2 / bw)
    kxx, kyy, kxy = k[:n, :n], k[n:, n:], k[:n, n:]
    return ((kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
            - 2 * kxy.mean()).item()


def swd(x, y, proj):
    px, _ = (x @ proj).sort(0)
    py, _ = (y @ proj).sort(0)
    return (px - py).abs().mean().item()


@torch.no_grad()
def compare(p, q, proj):
    p, q = p.flatten(1).double(), q.flatten(1).double()
    D = p.shape[1]
    return dict(
        mean_rms=((p.mean(0) - q.mean(0)).norm() / D ** 0.5).item(),
        var_diff=(p.var(0) - q.var(0)).mean().item(),
        norm_diff=(p.norm(dim=1).mean() - q.norm(dim=1).mean()).item() / D ** 0.5,
        mmd2=mmd2_unbiased(p.float(), q.float()),
        swd=swd(p.float(), q.float(), proj),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--nfe", nargs="+", type=int, default=None)
    p.add_argument("--n", type=int, default=2048, help="multiple of sample.batch_size avoids recompiles")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--run-map", nargs="*", default=[])
    p.add_argument("--allow-untuned", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--out", default=os.path.join(RESULTS, "mismatch"))
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False  # exact-ish metric arithmetic
    os.makedirs(args.out, exist_ok=True)
    rows = load_rows()
    run_map = dict(kv.split("=") for kv in args.run_map)

    data = load_cifar10_uint8(os.path.join(ROOT, "data"))
    perm = torch.randperm(len(data), generator=torch.Generator().manual_seed(0))
    x0_a = to_float(data[perm[:args.n]].cuda())              # reference for q
    x0_b = to_float(data[perm[args.n:2 * args.n]].cuda())    # independent draw for the floor
    proj = torch.randn(3 * 32 * 32, 128, generator=torch.Generator().manual_seed(0)).cuda()
    proj = proj / proj.norm(dim=0, keepdim=True)

    loaded = {}
    for name in args.rows:
        row = rows[name]
        run = run_map.get(row["ckpt_run"], row["ckpt_run"])
        if run not in loaded:
            loaded.clear(); torch.cuda.empty_cache()
            loaded[run] = load_trained(run, args.ckpt_dir)
        model, diff, cfg, step = loaded[run]
        sc = cfg["sample"]
        for nfe in [k for k in row["nfes"] if args.nfe is None or k in args.nfe]:
            out_npz = os.path.join(args.out, f"{name}_nfe{nfe}.npz")
            if os.path.exists(out_npz) and not args.force:
                print(f"[skip] {out_npz}"); continue
            es = eps_scale_for(name, row, nfe, args.allow_untuned)
            g = torch.Generator(device="cuda").manual_seed(42)
            gq = torch.Generator(device="cuda").manual_seed(4242)
            rec = {k: [] for k in ["t"] + METRICS + [f"floor_{m}" for m in METRICS]}

            def cb(t, x):
                if t < 0:  # final output vs data distribution q(x_0)=data
                    q, q2 = x0_a, x0_b
                else:
                    tt = torch.full((args.n,), t, device="cuda", dtype=torch.long)
                    q = diff.q_sample(x0_a, tt, torch.randn(x0_a.shape, device="cuda", generator=gq))
                    q2 = diff.q_sample(x0_b, tt, torch.randn(x0_b.shape, device="cuda", generator=gq))
                rec["t"].append(t)
                for k, v in compare(x, q, proj).items():
                    rec[k].append(v)
                for k, v in compare(q2, q, proj).items():
                    rec[f"floor_{k}"].append(v)

            xT = torch.randn(args.n, 3, 32, 32, device="cuda", generator=g)
            print(f"== mismatch {name} nfe={nfe} eps_scale={es}", flush=True)
            sample(diff, model, xT, nfe, row["sampler"], es, g, cb, sc["var_type"], sc["clip_x0"], chunk=sc["batch_size"])
            arrs = {k: np.array(v) for k, v in rec.items()}
            np.savez(os.path.join(args.out, f"{name}_nfe{nfe}.npz"), row=name, label=row["label"], nfe=nfe,
                     train_step=step, schedule=cfg["diffusion"]["schedule"], **arrs)
            i_T, i_0 = 0, -1
            print(f"   t=T: mmd2={arrs['mmd2'][i_T]:.2e} (floor {arrs['floor_mmd2'][i_T]:.2e})  "
                  f"x0: mmd2={arrs['mmd2'][i_0]:.2e} swd={arrs['swd'][i_0]:.4f} norm_diff={arrs['norm_diff'][i_0]:+.4f}",
                  flush=True)


if __name__ == "__main__":
    main()
