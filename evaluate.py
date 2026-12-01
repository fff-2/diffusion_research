"""Evaluate rows of the summary table: FID (+IS), inference time, fixed-noise 8x8 grids.

  python evaluate.py --rows baseline_ddpm baseline_ddim --fid-samples 10000
  python evaluate.py --rows all --nfe 20 50 --fid-samples 1000   # quick check
Results are cached per (row, nfe) in results/metrics/<row>_nfe<k>.json.
"""
import argparse
import json
import os
import shutil

import numpy as np
import torch
from torchvision.utils import save_image

from utils.common import ROOT, RESULTS, eps_scale_for, load_rows, load_trained
from utils.fid import fid_is
from utils.gen import fixed_grid, generate
from utils.seed import seed_everything


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", nargs="+", default=["all"])
    p.add_argument("--nfe", nargs="+", type=int, default=None, help="subset of each row's NFE list")
    p.add_argument("--fid-samples", type=int, default=10000)
    p.add_argument("--ckpt-dir", default=None, help="override checkpoint dir (e.g. ./checkpoints_dryrun)")
    p.add_argument("--run-map", nargs="*", default=[], help="ckpt_run override, e.g. baseline=dryrun")
    p.add_argument("--results", default=RESULTS)
    p.add_argument("--allow-untuned", action="store_true")
    p.add_argument("--keep-samples", action="store_true", help="keep sample shards after FID")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    seed_everything(42)
    torch.backends.cuda.matmul.allow_tf32 = True
    rows = load_rows()
    names = list(rows) if args.rows == ["all"] else args.rows
    run_map = dict(kv.split("=") for kv in args.run_map)
    for d in ("metrics", "grids", "samples"):
        os.makedirs(os.path.join(args.results, d), exist_ok=True)

    cache = {}
    for name in names:
        row = rows[name]
        run = run_map.get(row["ckpt_run"], row["ckpt_run"])
        if run not in cache:
            cache.clear(); torch.cuda.empty_cache()
            cache[run] = load_trained(run, args.ckpt_dir)
        model, diff, cfg, step = cache[run]
        sc = cfg["sample"]
        nfes = [k for k in row["nfes"] if args.nfe is None or k in args.nfe]
        for nfe in nfes:
            mpath = os.path.join(args.results, "metrics", f"{name}_nfe{nfe}.json")
            if os.path.exists(mpath) and not args.force:
                prev = json.load(open(mpath))
                if prev.get("n_samples") == args.fid_samples:
                    print(f"[skip] {name} nfe={nfe} cached FID={prev['fid']:.2f}")
                    continue
            es = eps_scale_for(name, row, nfe, args.allow_untuned)
            print(f"== {name} ({run} @ step {step}) sampler={row['sampler']} nfe={nfe} eps_scale={es}", flush=True)
            sdir = os.path.join(args.results, "samples", f"{name}_nfe{nfe}_n{args.fid_samples}")
            x, times = generate(diff, model, args.fid_samples, nfe, row["sampler"], es, sc["batch_size"], sdir,
                                sc["var_type"], sc["clip_x0"])
            m = fid_is(x, isc=True)
            grid = fixed_grid(diff, model, nfe, row["sampler"], es, sc["var_type"], sc["clip_x0"])
            save_image((grid + 1) / 2, os.path.join(args.results, "grids", f"{name}_nfe{nfe}.png"), nrow=8)
            rec = dict(row=name, label=row["label"], ckpt_run=run, train_step=step, sampler=row["sampler"],
                       nfe=nfe, eps_scale=es, n_samples=args.fid_samples, batch_size=sc["batch_size"],
                       sec_per_batch=float(np.median(times)) if times else None,
                       sec_per_batch_all=[round(t, 4) for t in times], **m)
            json.dump(rec, open(mpath, "w"), indent=2)
            print(json.dumps(rec), flush=True)
            if not args.keep_samples:
                shutil.rmtree(sdir, ignore_errors=True)


if __name__ == "__main__":
    main()
