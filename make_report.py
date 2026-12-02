"""Assemble results/: summary_metrics.csv, FID-vs-NFE plot, distribution-mismatch plots, grid montage."""
import argparse
import glob
import json
import os

import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from utils.common import ROOT, RESULTS, load_rows

NFES = [1000, 500, 100, 50, 20]
# Validated reference categorical palette, slots 1-8 in fixed order. Color follows the row (entity), never
# its rank. 10 rows > 8 slots, so figures are split so that no figure shows more than 8 series:
#   MAIN_ROWS     -> fid_vs_nfe.png, mismatch_comparison_nfe*.png
#   ABLATION_ROWS -> fid_vs_nfe_ablation.png  (single attempts vs pairs vs all three)
# The pair rows reuse slots 2/7 (DDIM rows), which never appear in the ablation figure.
ROW_COLOR = {
    "baseline_ddpm": "#257de0", "baseline_ddim": "#f47230", "attempt1_cosine": "#00b894",
    "attempt2_ip": "#f2a600", "attempt3_es": "#ee7fac", "combined_ddpm": "#008a17", "combined_ddim": "#6a4ce2",
    "pair12_cos_ip": "#f47230", "pair13_cos_es": "#6a4ce2", "pair23_ip_es": "#ec4647",
}
MAIN_ROWS = ["baseline_ddpm", "baseline_ddim", "attempt1_cosine", "attempt2_ip", "attempt3_es",
             "combined_ddpm", "combined_ddim"]
ABLATION_ROWS = ["baseline_ddpm", "attempt1_cosine", "attempt2_ip", "attempt3_es",
                 "pair12_cos_ip", "pair13_cos_es", "pair23_ip_es", "combined_ddpm"]
SEQ_BLUES = ["#0b3d7a", "#1a5fb4", "#3f86d8", "#7fb1ea", "#b9d5f5"]  # NFE 1000 -> 20 (dark -> light)
FLOOR = "#9a9a9a"
METRIC_LABELS = {
    "mean_rms": "Mean gap  ||μp − μq|| / √D",
    "var_diff": "Variance excess  mean(σ²p − σ²q)",
    "norm_diff": "L2-norm gap  (E||xp|| − E||xq||) / √D",
    "mmd2": "MMD² (RBF)",
    "swd": "Sliced Wasserstein-1",
}

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#888888",
                     "font.size": 9.5, "axes.titlesize": 10.5, "lines.linewidth": 2})


def build_tables(res):
    rows = load_rows()
    recs = [json.load(open(p)) for p in glob.glob(os.path.join(res, "metrics", "*.json"))]
    if not recs:
        print("no metrics yet"); return None
    long = pd.DataFrame(recs)
    long.to_csv(os.path.join(res, "summary_metrics_long.csv"), index=False)
    table = []
    for name, row in rows.items():
        r = {"Method": row["label"]}
        for k in NFES:
            m = long[(long.row == name) & (long.nfe == k)]
            r[f"FID@{k}"] = round(float(m.fid.iloc[0]), 2) if len(m) else ""
        for k in NFES:
            m = long[(long.row == name) & (long.nfe == k)]
            v = m.sec_per_batch.iloc[0] if len(m) else None
            r[f"Time@{k}(s/batch)"] = round(float(v), 3) if v is not None and not pd.isna(v) else ""
        for k in NFES:
            m = long[(long.row == name) & (long.nfe == k)]
            r[f"IS@{k}"] = round(float(m.is_mean.iloc[0]), 2) if len(m) and "is_mean" in m else ""
        table.append(r)
    df = pd.DataFrame(table)
    df.to_csv(os.path.join(res, "summary_metrics.csv"), index=False)
    meta = long.iloc[0]
    print(f"summary_metrics.csv written (n_samples={meta.n_samples}, batch={meta.batch_size})")
    print(df.to_string(index=False))
    return long


def plot_fid(long, res, names=MAIN_ROWS, fname="fid_vs_nfe.png", title="FID vs NFE"):
    rows = load_rows()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    labels = []
    for name in names:
        if name not in rows:
            continue
        row, c = rows[name], ROW_COLOR[name]
        m = long[long.row == name].sort_values("nfe")
        if not len(m):
            continue
        # secondary encoding: DDIM dashed; pairs get distinct dash patterns (orange/red are close for all-pairs ΔE)
        ls = {"pair12_cos_ip": "-.", "pair13_cos_es": (0, (5, 1.5, 1, 1.5, 1, 1.5)),
              "pair23_ip_es": ":"}.get(name, "--" if row["sampler"] == "ddim" else "-")
        ax.plot(m.nfe, m.fid, linestyle=ls, color=c, marker="o", ms=5, label=row["label"])
        labels.append([row["label"], float(m.nfe.iloc[0]), float(m.fid.iloc[0])])
    # direct labels at the leftmost point, nudged apart in log-y so neighbours never collide
    labels.sort(key=lambda l: l[2])
    ys = [np.log10(l[2]) for l in labels]
    gap = 0.022
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    for (txt, x, y), ly in zip(labels, ys):
        ax.annotate(txt, (x, y), xytext=(x / 1.08, 10 ** ly), textcoords="data",
                    ha="right", va="center", fontsize=7, color="#333333")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(6, 1400)  # room left of NFE 20 for the direct labels (keeps them off the y tick labels)
    ax.set_xticks(NFES); ax.set_xticklabels(NFES)
    lo, hi = ax.get_ylim()
    yt = [v for v in (2, 3, 5, 7, 10, 15, 20, 30, 40, 60, 100, 200) if lo <= v <= hi]
    ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("NFE (sampling steps)"); ax.set_ylabel("FID (lower is better)")
    ax.set_title(f"{title}  ({int(long.n_samples.iloc[0])} samples vs CIFAR-10 train)")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(res, fname), dpi=150); plt.close(fig)


def _load_mm(res):
    out = {}
    for p in glob.glob(os.path.join(res, "mismatch", "*.npz")):
        d = np.load(p, allow_pickle=True)
        out[(str(d["row"]), int(d["nfe"]))] = d
    return out


def _panel(ax, d, metric, color, label, floor=False):
    t = d["t"].astype(float)
    keep = t >= 0  # t=-1 is the final x0 vs data comparison; plotted at t=0 marker
    ax.plot(t[keep], d[metric][keep], color=color, label=label, lw=1.6)
    ax.plot([0], [d[metric][~keep][0]], "o", color=color, ms=5)
    if floor:
        ax.plot(t[keep], d[f"floor_{metric}"][keep], ":", color=FLOOR, lw=1.4, label="q vs q floor")


def plot_mismatch(res):
    mm = _load_mm(res)
    if not mm:
        print("no mismatch data yet"); return
    metrics = list(METRIC_LABELS)
    # (1) Baseline DDPM across NFE  -> distribution_mismatch.png
    base = sorted([k for k in mm if k[0] == "baseline_ddpm"], key=lambda k: -k[1])
    if base:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
        for ax, metric in zip(axes.flat, metrics):
            for i, key in enumerate(base):
                _panel(ax, mm[key], metric, SEQ_BLUES[min(i, 4)], f"NFE {key[1]}", floor=(i == 0))
            ax.set_title(METRIC_LABELS[metric]); ax.set_xlabel("timestep t  (sampling runs right → left)")
            ax.invert_xaxis()
            if metric == "mmd2":
                ax.set_yscale("symlog", linthresh=1e-4)
            elif metric == "swd":
                ax.set_yscale("log")
            if metric in ("var_diff", "norm_diff"):
                ax.axhline(0, color="#555555", lw=0.8)
        axes.flat[0].legend(fontsize=9, frameon=False)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0, 0.5, "q(x_t): real x0 + fresh noise\np_θ(x_t): reverse-chain states at visited t\n"
                           "dot at t=0: final sample vs data\nfloor: two independent q draws",
                           fontsize=10, va="center", color="#333333")
        fig.suptitle("Exposure bias of Baseline DDPM: q(x_t) vs p_θ(x_t)")
        fig.tight_layout(); fig.savefig(os.path.join(res, "distribution_mismatch.png"), dpi=150); plt.close(fig)
    # (2) Method comparison at each NFE
    all_rows = load_rows()
    rows = {n: all_rows[n] for n in MAIN_ROWS if n in all_rows}
    for nfe in sorted({k[1] for k in mm}, reverse=True):
        keys = [(n, nfe) for n in rows if (n, nfe) in mm]
        if not keys:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(11, 6.8))
        for ax, metric in zip(axes.flat, metrics):
            for name, row in rows.items():
                if (name, nfe) in mm:
                    _panel(ax, mm[(name, nfe)], metric, ROW_COLOR[name], row["label"], floor=(name, nfe) == keys[0])
            ax.set_title(METRIC_LABELS[metric]); ax.set_xlabel("timestep t"); ax.invert_xaxis()
            if metric == "mmd2":
                ax.set_yscale("symlog", linthresh=1e-4)
            elif metric == "swd":
                ax.set_yscale("log")
            if metric in ("var_diff", "norm_diff"):
                ax.axhline(0, color="#555555", lw=0.8)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=4, fontsize=9.5, frameon=False)
        # bar of final-sample MMD per method
        ax = axes.flat[-1]
        names = [n for n, _ in keys]
        vals = [mm[k]["mmd2"][-1] for k in keys]
        cols = [ROW_COLOR[n] for n in names]
        ax.barh([rows[n]["label"] for n in names], vals, color=cols, height=0.6)
        ax.set_title("Final-sample MMD² vs data"); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        fig.suptitle(f"q(x_t) vs p_θ(x_t) by method, NFE={nfe}")
        fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(os.path.join(res, f"mismatch_comparison_nfe{nfe}.png"), dpi=150)
        plt.close(fig)


def grid_montage(res):
    rows = load_rows()
    present = [(n, r) for n, r in rows.items() if glob.glob(os.path.join(res, "grids", f"{n}_nfe*.png"))]
    if not present:
        return
    nfes = [k for k in NFES if glob.glob(os.path.join(res, "grids", f"*_nfe{k}.png"))]
    fig, axes = plt.subplots(len(present), len(nfes), figsize=(2.6 * len(nfes) + 1.4, 2.7 * len(present) + 0.6),
                             squeeze=False)
    for i, (name, row) in enumerate(present):
        for j, k in enumerate(nfes):
            ax = axes[i, j]; ax.axis("off")
            p = os.path.join(res, "grids", f"{name}_nfe{k}.png")
            if os.path.exists(p):
                ax.imshow(Image.open(p))
            if i == 0:
                ax.set_title(f"NFE {k}")
            if j == 0:
                ax.text(-0.04, 0.5, row["label"], transform=ax.transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle("Fixed-noise 8x8 samples (same x_T and step noise for every method)")
    fig.tight_layout(rect=(0.08, 0, 1, 0.97)); fig.savefig(os.path.join(res, "grids_montage.png"), dpi=130); plt.close(fig)


def sample_compare(res, names=("baseline_ddpm", "baseline_ddim", "attempt1_cosine", "attempt3_es", "combined_ddpm"),
                   nfes=(1000, 100, 20), n=4, pad=2, px=32):
    """Top-left n x n crop of each fixed-noise grid: same x_T for every cell, so columns compare methods
    and rows compare NFE on identical noise."""
    rows = load_rows()
    names = [m for m in names if m in rows]
    fig, axes = plt.subplots(len(nfes), len(names), figsize=(2.05 * len(names) + 0.6, 2.15 * len(nfes) + 0.5),
                             squeeze=False)
    crop = pad + n * (px + pad)
    for i, k in enumerate(nfes):
        for j, name in enumerate(names):
            ax = axes[i, j]; ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            p = os.path.join(res, "grids", f"{name}_nfe{k}.png")
            if os.path.exists(p):
                ax.imshow(np.asarray(Image.open(p).convert("RGB"))[:crop, :crop], interpolation="nearest")
            else:
                ax.text(0.5, 0.5, "not evaluated", ha="center", va="center", fontsize=9, color="#999999",
                        transform=ax.transAxes)
            if i == 0:
                ax.set_title(rows[name]["label"], fontsize=10)
            if j == 0:
                ax.set_ylabel(f"NFE {k}", fontsize=11)
    fig.suptitle("Fixed-noise samples (same x_T and step noise in every cell)", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(res, "samples_compare.png"), dpi=130); plt.close(fig)


def plot_followup(res):
    """Follow-up (baseline model): reverse-variance sweep, DDIM eta sweep, and lambda sensitivity at NFE 20."""
    path = os.path.join(res, "followup", "results.json")
    if not os.path.exists(path):
        return
    r = json.load(open(path))
    shades = ["#0b3d7a", "#3f86d8", "#9cc3f0"]  # ordered setting: small -> large (dark -> light)
    nfes = [20, 50, 100]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.6))
    panels = [
        (axs[0], "A", "ddpm", [("posterior", 0.0, "β̃ (default)"), ("interp:0.5", 0.0, "midpoint"), ("beta", 0.0, "β")],
         "① DDPM reverse variance"),
        (axs[1], "B", "ddim", [("posterior", 0.0, "η = 0 (DDIM)"), ("posterior", 0.5, "η = 0.5"),
                                ("posterior", 1.0, "η = 1 (= DDPM β̃)")], "② DDIM stochasticity η"),
    ]
    for ax, exp, smp, sets, title in panels:
        for (var, eta, lab), c in zip(sets, shades):
            ks = [f"{exp}|{smp}|{var}|eta{eta}|nfe{n}" for n in nfes]
            if not all(k in r and "es" in r[k] for k in ks):
                continue
            ax.plot(nfes, [r[k]["no_es"]["fid"] for k in ks], "-o", color=c, ms=5, label=f"{lab}")
            ax.plot(nfes, [r[k]["es"]["fid"] for k in ks], "--s", color=c, ms=4.5, label=f"{lab} + ES (λ*)")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(nfes); ax.set_xticklabels(nfes)
        lo, hi = ax.get_ylim()
        yt = [v for v in (10, 12, 15, 20, 30, 50, 100, 200) if lo <= v <= hi]
        ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("NFE"); ax.set_ylabel("FID (10k, lower is better)"); ax.set_title(title)
        ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax = axs[2]
    for eta, c in zip((0.0, 0.5, 1.0), shades):
        k = f"B|ddim|posterior|eta{eta}|nfe20"
        if k not in r:
            continue
        sw = [s for s in r[k]["sweep"] if s["b"] <= 1.06]
        ax.plot([s["b"] for s in sw], [s["fid"] for s in sw], "-o", color=c, ms=4, label=f"η = {eta:g}")
        b = min(sw, key=lambda s: s["fid"])
        ax.plot([b["b"]], [b["fid"]], "*", color=c, ms=12, mec="white", mew=0.8)
    ax.axvline(1.0, color="#888888", lw=0.8, ls=":")
    ax.set_yscale("log")
    yt = [20, 30, 50, 80, 120]
    ax.set_yticks(yt); ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("λ  (ε̂ ← ε̂ / λ)"); ax.set_ylabel("FID (2k sweep set)")
    ax.set_title("λ sensitivity at NFE 20 (★ = λ*)")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.suptitle("Follow-up on the Baseline model: solid = no ES, dashed = ES with tuned λ*", fontsize=10.5)
    fig.tight_layout(); fig.savefig(os.path.join(res, "followup.png"), dpi=140); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=RESULTS)
    a = p.parse_args()
    long = build_tables(a.results)
    if long is not None:
        plot_fid(long, a.results)
        plot_fid(long, a.results, ABLATION_ROWS, "fid_vs_nfe_ablation.png", "Ablation: single / pairs / all three")
    plot_mismatch(a.results)
    grid_montage(a.results)
    sample_compare(a.results)
    plot_followup(a.results)


if __name__ == "__main__":
    main()
