"""Train a DDPM (eps-prediction) on CIFAR-10.

  python train.py --config configs/baseline.yaml [--set train.total_steps=90000]
Resumes automatically from <ckpt_dir>/<run_name>/last.pt.
"""
import argparse
import json
import os
import time

import torch
from torchvision.utils import save_image

from diffusion.ddim import sample
from diffusion.ddpm import GaussianDiffusion
from models.unet import build_model
from utils.config import add_config_args, load_config
from utils.data import GPUBatcher, load_cifar10_uint8
from utils.ema import EMA
from utils.seed import seed_everything


def save_ckpt(path, model, ema, opt, step, cfg):
    tmp = path + ".tmp"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                "step": step, "cfg": cfg}, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def sample_grid(diff, net, path, nfe=100, seed=1234):
    g = torch.Generator(device="cuda").manual_seed(seed)
    xT = torch.randn(64, 3, 32, 32, device="cuda", generator=g)
    x = sample(diff, net, xT, nfe, "ddpm", generator=g)
    save_image((x + 1) / 2, path, nrow=8)


def main():
    args = add_config_args(argparse.ArgumentParser()).parse_args()
    cfg = load_config(args)
    tc = cfg["train"]
    seed_everything(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda"
    out = os.path.join(tc["ckpt_dir"], cfg["run_name"])
    os.makedirs(out, exist_ok=True)

    model = build_model(cfg).to(dev)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    ema = EMA(model, tc["ema_decay"], tc["ema_warmup"])
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"], fused=True)
    diff = GaussianDiffusion.from_config(cfg, dev)
    step = 0
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        sd = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(sd["model"]); ema.load_state_dict(sd["ema"]); opt.load_state_dict(sd["opt"])
        step = sd["step"]
        print(f"resumed from step {step}")
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    batcher = GPUBatcher(load_cifar10_uint8(cfg["data"]["root"]), tc["batch_size"], dev, tc["hflip"], seed=cfg["seed"] + step)
    g = torch.Generator(device=dev).manual_seed(cfg["seed"] * 1000 + step)
    net = torch.compile(model) if tc["compile"] else model
    amp = getattr(torch, tc["amp_dtype"])
    print(f"steps/epoch={batcher.steps_per_epoch}  total_steps={tc['total_steps']}  "
          f"effective_batch={tc['batch_size'] * tc['grad_accum']}")

    model.train()
    t0, loss_acc = time.time(), 0.0
    log_f = open(os.path.join(out, "train_log.jsonl"), "a")
    while step < tc["total_steps"]:
        for gp in opt.param_groups:
            gp["lr"] = tc["lr"] * min(1.0, (step + 1) / tc["warmup_steps"])
        opt.zero_grad(set_to_none=True)
        for _ in range(tc["grad_accum"]):
            loss = diff.training_loss(net, batcher.next(), amp, g) / tc["grad_accum"]
            loss.backward()
            loss_acc += loss.detach()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        opt.step()
        ema.update(model)
        step += 1

        if step % tc["log_every"] == 0:
            dt = time.time() - t0
            rec = {"step": step, "loss": float(loss_acc) / tc["log_every"], "grad_norm": float(gn),
                   "it_s": tc["log_every"] / dt, "ema_decay": ema.current_decay(), "lr": opt.param_groups[0]["lr"]}
            print(json.dumps(rec), flush=True)
            log_f.write(json.dumps(rec) + "\n"); log_f.flush()
            t0, loss_acc = time.time(), 0.0
        if step % tc["ckpt_every"] == 0 or step == tc["total_steps"]:
            save_ckpt(last, model, ema, opt, step, cfg)
        if step % tc["sample_every"] == 0 or step == tc["total_steps"]:
            sample_grid(diff, ema.model, os.path.join(out, f"ema_step{step:07d}.png"))
            if step == tc["total_steps"]:
                model.eval(); sample_grid(diff, model, os.path.join(out, f"raw_step{step:07d}.png")); model.train()
            t0 = time.time()
    print("done")


if __name__ == "__main__":
    main()
