"""Sweep the epsilon-scaling factor lambda (eps <- eps / lambda) per (row, NFE) with a small FID set.

  python tune_eps_scale.py --rows attempt3_es combined_ddpm combined_ddim --n 2000
Writes results/eps_scale_choices.json  { "<row>@<nfe>": {"best": {"b":..,"k":0}, "sweep": [...]} }.
Tuning uses a different noise seed (7) than final evaluation (42) to avoid selecting on the test noise.
"""
import argparse
import json
import os

import torch

from utils.common import EPS_CHOICES, load_rows, load_trained
from utils.fid import fid_is
from utils.gen import generate

DEFAULT_GRID = [0.995, 1.0, 1.002, 1.004, 1.006, 1.008, 1.010, 1.015, 1.020, 1.030]
MAX_EXTEND = 4  # if the argmin is on a grid edge, keep stepping outward (by the edge spacing x2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", required=True)
    p.add_argument("--nfe", nargs="+", type=int, default=None)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--grid", nargs="+", type=float, default=DEFAULT_GRID, help="constant lambda (=b) values")
    p.add_argument("--k", type=float, default=0.0, help="optional linear slope: lambda_t = b + k*t")
    p.add_argument("--ckpt-dir", default=None)
    p.add_argument("--run-map", nargs="*", default=[])
    p.add_argument("--out", default=EPS_CHOICES)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = load_rows()
    run_map = dict(kv.split("=") for kv in args.run_map)
    choices = json.load(open(args.out)) if os.path.exists(args.out) else {}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    loaded = {}
    for name in args.rows:
        row = rows[name]
        run = run_map.get(row["ckpt_run"], row["ckpt_run"])
        if run not in loaded:
            loaded.clear(); torch.cuda.empty_cache()
            loaded[run] = load_trained(run, args.ckpt_dir)
        model, diff, cfg, _ = loaded[run]
        sc = cfg["sample"]
        for nfe in [k for k in row["nfes"] if args.nfe is None or k in args.nfe]:
            if f"{name}@{nfe}" in choices and choices[f"{name}@{nfe}"].get("n") == args.n and not args.force:
                print(f"[skip] {name}@{nfe} already tuned: {choices[f'{name}@{nfe}']['best']}")
                continue
            sweep = []

            def run(b):
                spec = {"b": round(b, 5), "k": args.k}
                x, _ = generate(diff, model, args.n, nfe, row["sampler"], spec, sc["batch_size"], None,
                                sc["var_type"], sc["clip_x0"], seed=7, progress=False)
                fid = fid_is(x, isc=False)["fid"]
                sweep.append({"b": spec["b"], "k": args.k, "fid": fid})
                print(f"{name}@{nfe}  lambda={spec['b']:.4f}  FID{args.n // 1000}k={fid:.2f}", flush=True)

            for b in sorted(args.grid):
                run(b)
            edge = None
            for _ in range(MAX_EXTEND):
                bs = sorted(r["b"] for r in sweep)
                best_b = min(sweep, key=lambda r: r["fid"])["b"]
                if best_b == bs[-1]:
                    edge = "upper"; run(bs[-1] + 2 * (bs[-1] - bs[-2]))
                elif best_b == bs[0]:
                    edge = "lower"; run(bs[0] - 2 * (bs[1] - bs[0]))
                else:
                    edge = None; break
            best = min(sweep, key=lambda r: r["fid"])
            choices[f"{name}@{nfe}"] = {"best": {"b": best["b"], "k": best["k"]}, "sweep": sorted(sweep, key=lambda r: r["b"]),
                                        "n": args.n, "edge_optimum": edge}
            json.dump(choices, open(args.out, "w"), indent=2)
            print(f"  -> best lambda for {name}@{nfe}: {best['b']} (FID {best['fid']:.2f})", flush=True)


if __name__ == "__main__":
    main()
