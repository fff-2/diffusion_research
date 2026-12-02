"""Follow-up experiments driven by the main results (inference only, baseline checkpoint).

  Exp A (variance): Does the low-NFE variance shrinkage come from the sampler's reverse variance (beta_tilde)?
      DDPM reverse variance in {posterior(beta_tilde), interp:0.5, beta}.
  Exp B (eta): Does eps-scaling need stochasticity?  DDIM eta in {0, 0.5, 1.0}  (eta=1 == DDPM with beta_tilde).

For every (setting, NFE): lambda sweep on 2k samples (seed 7), then 10k-sample FID (seed 42) at lambda=1 and lambda*.
Also records the mean per-pixel variance of the final samples vs CIFAR-10 train (var_ratio = gen / data).
Resumable: results/followup/results.json is updated after every evaluation.

  python followup.py                 # everything, NFE 20 first
  python followup.py --exp A --nfe 20
"""
import argparse
import json
import os

import numpy as np
import torch

from utils.common import RESULTS, load_trained
from utils.data import load_cifar10_uint8
from utils.fid import fid_is
from utils.gen import generate

OUT = os.path.join(RESULTS, "followup", "results.json")
SWEEP_N, EVAL_N = 2000, 10000
GRID = {"A": [0.99, 1.0, 1.01, 1.02, 1.03, 1.04, 1.05, 1.07],
        "B": [0.98, 0.99, 0.995, 1.0, 1.005, 1.01, 1.02, 1.03, 1.05]}
SETTINGS = {"A": [("ddpm", "posterior", 0.0), ("ddpm", "interp:0.5", 0.0), ("ddpm", "beta", 0.0)],
            "B": [("ddim", "posterior", 0.0), ("ddim", "posterior", 0.5), ("ddim", "posterior", 1.0)]}


def pix_var(u8):
    x = u8.float() / 127.5 - 1
    return float(x.var(0).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", nargs="+", default=["A", "B"])
    p.add_argument("--nfe", nargs="+", type=int, default=[20, 50, 100])
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    save = lambda: json.dump(res, open(OUT, "w"), indent=2)
    if "data_pix_var" not in res:
        d = load_cifar10_uint8("./data")
        res["data_pix_var"] = pix_var(d if torch.is_tensor(d) else torch.from_numpy(np.asarray(d)))
    save()
    model, diff, cfg, step = load_trained("baseline")
    bs = cfg["sample"]["batch_size"]

    for nfe in args.nfe:  # NFE outer loop: cheapest/most informative results land first
        for exp in args.exp:
            for sampler, var, eta in SETTINGS[exp]:
                key = f"{exp}|{sampler}|{var}|eta{eta}|nfe{nfe}"
                r = res.setdefault(key, {"exp": exp, "sampler": sampler, "var_type": var, "eta": eta, "nfe": nfe,
                                         "train_step": step, "sweep": []})

                def gen(lam, n, seed):
                    x, t = generate(diff, model, n, nfe, sampler, {"b": round(lam, 5), "k": 0.0}, bs, None,
                                    var, True, seed=seed, progress=False, eta=eta)
                    return x, t

                done = {s["b"] for s in r["sweep"]}
                for lam in GRID[exp]:
                    if lam in done:
                        continue
                    x, _ = gen(lam, SWEEP_N, 7)
                    r["sweep"].append({"b": lam, "fid": fid_is(x, isc=False)["fid"], "pix_var": pix_var(x)})
                    print(f"{key} sweep lambda={lam:.3f} FID2k={r['sweep'][-1]['fid']:.2f}", flush=True)
                    save()
                for _ in range(3):  # extend if optimum on a grid edge
                    bs_ = sorted(s["b"] for s in r["sweep"])
                    best = min(r["sweep"], key=lambda s: s["fid"])["b"]
                    if best == bs_[-1]:
                        lam = round(bs_[-1] + 2 * (bs_[-1] - bs_[-2]), 4)
                    elif best == bs_[0]:
                        lam = round(bs_[0] - 2 * (bs_[1] - bs_[0]), 4)
                    else:
                        break
                    x, _ = gen(lam, SWEEP_N, 7)
                    r["sweep"].append({"b": lam, "fid": fid_is(x, isc=False)["fid"], "pix_var": pix_var(x)})
                    print(f"{key} sweep(ext) lambda={lam:.3f} FID2k={r['sweep'][-1]['fid']:.2f}", flush=True)
                    save()
                r["sweep"].sort(key=lambda s: s["b"])
                r["best_lambda"] = min(r["sweep"], key=lambda s: s["fid"])["b"]
                for tag, lam in (("no_es", 1.0), ("es", r["best_lambda"])):
                    if tag in r:
                        continue
                    if tag == "es" and lam == 1.0:
                        r["es"] = dict(r["no_es"]); save(); continue
                    x, t = gen(lam, EVAL_N, 42)
                    m = fid_is(x, isc=True)
                    r[tag] = dict(lam=lam, **m, pix_var=pix_var(x), sec_per_batch=float(np.median(t)))
                    print(f"{key} EVAL {tag} lambda={lam} FID10k={m['fid']:.2f} IS={m['is_mean']:.2f} "
                          f"var_ratio={r[tag]['pix_var'] / res['data_pix_var']:.3f}", flush=True)
                    save()


if __name__ == "__main__":
    main()
