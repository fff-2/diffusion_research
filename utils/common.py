"""Shared helpers: checkpoint loading, row registry, eps-scale lookup."""
import json
import os

import torch
import yaml

from diffusion.ddpm import GaussianDiffusion
from models.unet import build_model
from utils.config import load_yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.abspath(os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results")))
EPS_CHOICES = os.path.join(RESULTS, "eps_scale_choices.json")


def load_rows(path=os.path.join(ROOT, "configs", "eval_rows.yaml")):
    with open(path) as f:
        return yaml.safe_load(f)["rows"]


def load_trained(run_or_cfg, ckpt_dir=None, device="cuda", use_ema=True, compile_model=True):
    """Return (model[eval, maybe compiled], diffusion, cfg) for a trained run."""
    cfg_path = run_or_cfg if run_or_cfg.endswith(".yaml") else os.path.join(ROOT, "configs", f"{run_or_cfg}.yaml")
    cfg = load_yaml(cfg_path)
    ckpt_dir = ckpt_dir or cfg["train"]["ckpt_dir"]
    path = os.path.join(ROOT, ckpt_dir, cfg["run_name"], "last.pt")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    cfg = sd.get("cfg", cfg)
    model = build_model(cfg)
    model.load_state_dict(sd["ema"]["model"] if use_ema else sd["model"])
    model = model.to(device).eval().requires_grad_(False)
    if compile_model and cfg["sample"].get("compile", True):
        model = torch.compile(model)
    diff = GaussianDiffusion.from_config(cfg, device)
    return model, diff, cfg, sd["step"]


def eps_scale_for(row_name, row, nfe, allow_untuned=False):
    """Returns eps-scale spec dict or None."""
    if row["eps_scale"] == "none":
        return None
    key = f"{row_name}@{nfe}"
    if os.path.exists(EPS_CHOICES):
        with open(EPS_CHOICES) as f:
            ch = json.load(f)
        if key in ch:
            return ch[key]["best"]
    if allow_untuned:
        print(f"[warn] no tuned eps scale for {key}; using lambda=1.0")
        return {"b": 1.0, "k": 0.0}
    raise KeyError(f"No tuned eps-scale for {key}. Run tune_eps_scale.py first.")
