"""Throughput benchmark: training it/s (bs128, bf16, compile) and sampling forward img/s at several batch sizes."""
import argparse
import json
import time

import torch

from diffusion.ddpm import GaussianDiffusion, model_eps
from models.unet import build_model
from utils.config import add_config_args, load_config
from utils.ema import EMA
from utils.timing import CudaTimer


def main():
    p = add_config_args(argparse.ArgumentParser(), default="configs/baseline.yaml")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--train-hours", type=float, default=5.5)
    args = p.parse_args()
    cfg = load_config(args)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    model = build_model(cfg).cuda()
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    diff = GaussianDiffusion.from_config(cfg)
    net = torch.compile(model)
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    ema = EMA(model)
    bs = cfg["train"]["batch_size"]
    x = torch.randn(bs, 3, 32, 32, device="cuda")

    def step():
        opt.zero_grad(set_to_none=True)
        diff.training_loss(net, x).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); ema.update(model)

    t0 = time.time()
    for _ in range(3):
        step()
    torch.cuda.synchronize(); print(f"compile+warmup {time.time() - t0:.1f}s")
    torch.cuda.reset_peak_memory_stats()
    with CudaTimer() as tm:
        for _ in range(args.iters):
            step()
    it_s = args.iters / tm.elapsed
    mem = torch.cuda.max_memory_allocated() / 2 ** 30
    res = {"train_it_s": it_s, "train_peak_mem_GB": mem}
    del opt
    model.eval()
    ema_net = torch.compile(ema.model)
    for sbs in (128, 256, 512):
        t = torch.full((sbs,), 500, device="cuda", dtype=torch.long)
        xs = torch.randn(sbs, 3, 32, 32, device="cuda")
        with torch.no_grad():
            for _ in range(3):
                model_eps(ema_net, xs, t)
            with CudaTimer() as tm:
                for _ in range(20):
                    model_eps(ema_net, xs, t)
        res[f"fwd_img_s_bs{sbs}"] = 20 * sbs / tm.elapsed
        res[f"sec_per_step_bs{sbs}"] = tm.elapsed / 20
    steps = int(it_s * args.train_hours * 3600 / 1000) * 1000
    res["suggested_total_steps"] = steps
    fwd = max(v for k, v in res.items() if k.startswith("fwd_img_s"))
    nfe_full = 1000 + 500 + 100 + 50 + 20
    res["hours_10k_fid_full_ddpm_row"] = 10000 * nfe_full / fwd / 3600
    res["hours_10k_fid_ddim_row"] = 10000 * 170 / fwd / 3600
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
