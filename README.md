# DDPM Exposure Bias: CIFAR-10 study

This project trains and evaluates DDPM variants on CIFAR-10. It measures the train/inference distribution mismatch (exposure bias) as the number of sampling steps (NFE) shrinks, and tests three ways to reduce it:

| Row | Model (trained) | Sampler | ε-scaling |
|---|---|---|---|
| Baseline(DDPM) | linear β, ε-pred | ancestral, respaced | – |
| Baseline(DDIM) | same | DDIM η=0 | – |
| Attempt1(Cosine) | cosine β (clip 0.999) | ancestral | – |
| Attempt2(IP) | linear β, Input Perturbation γ=0.1 | ancestral | – |
| Attempt3(EpsScale) | Baseline checkpoint (no retraining) | ancestral | tuned λ |
| Pair(1+2) Cos+IP | Combined checkpoint (cosine + IP) | ancestral | – |
| Pair(1+3) Cos+ES | Cosine checkpoint | ancestral | tuned λ |
| Pair(2+3) IP+ES | IP checkpoint | ancestral | tuned λ |
| Combined(1+2+3) | cosine + IP | ancestral | tuned λ |
| Combined(DDIM) | cosine + IP | DDIM η=0 | tuned λ |

The three pair rows need no extra training, because each one reuses a checkpoint from the table and only changes the inference setting. They are evaluated only at NFE 100, 50, and 20, where exposure bias is largest, to keep evaluation time down. [`fid_vs_nfe_ablation.png`](results/fid_vs_nfe_ablation.png) compares each method alone, the pairs, and all three together.

## Setup
```bash
conda create -n ddpm python=3.11 -y && conda activate ddpm
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # sm_120 (RTX 50xx)
pip install -r requirements.txt
```

## Layout
```
models/unet.py          DDPM U-Net (ch128, mult 1-2-2-2, attn@16, dropout .1, 35.7M params)
diffusion/schedules.py  linear / cosine betas, evenly spaced timestep subset, beta respacing
diffusion/ddpm.py       q_sample, (IP-)loss, respaced ancestral sampler, ε-scaling hook
diffusion/ddim.py       DDIM sampler (η configurable, default 0), shared sample() dispatcher
train.py                bf16 autocast + torch.compile, EMA 0.9999 (with warmup), resumable
evaluate.py             FID/IS (torch-fidelity, cifar10-train stats), sec/batch, fixed-noise grids
tune_eps_scale.py       per-(row, NFE) λ sweep on a small FID set
followup.py             follow-up experiments: DDPM reverse variance, DDIM η (baseline model)
analyze_mismatch.py     q(x_t) vs p_θ(x_t) metrics per visited timestep
make_report.py          summary_metrics.csv and all figures
benchmark.py            throughput, used to choose total_steps
run_dryrun.sh           1-epoch end-to-end pipeline test
configs/*.yaml          base + per-run configs (inherit), eval_rows.yaml = table rows
```
All scripts accept `--set key.sub=value` (train) or CLI flags. Every run uses seed 42.

## Workflow
```bash
python benchmark.py                                        # measure it/s, choose total_steps
./run_dryrun.sh                                            # end-to-end smoke test -> results_dryrun/
python train.py --config configs/baseline.yaml --set train.total_steps=N   # same N for all 4 runs
python train.py --config configs/cosine.yaml   --set train.total_steps=N
python train.py --config configs/ip.yaml       --set train.total_steps=N
python train.py --config configs/combined.yaml --set train.total_steps=N
python tune_eps_scale.py --rows attempt3_es combined_ddpm combined_ddim --n 2000
python evaluate.py --rows all --fid-samples 10000          # quick: --fid-samples 1000 --nfe 20 50
python analyze_mismatch.py --rows all --nfe 1000 100 20
python followup.py                                         # follow-up: reverse variance, DDIM eta (NFE 20/50/100)
python make_report.py
```

## Design decisions
- **Respacing.** A reduced-NFE chain uses an evenly spaced subset S of {0..999} that includes both endpoints. Its betas are recomputed as β'_k = 1 − ᾱ_{S_k}/ᾱ_{S_{k−1}}, so each step's marginal matches q exactly.
- **Reverse variance.** Every DDPM row uses β̃ (the posterior variance). `sample.var_type: beta` switches to β, but must then be changed for all rows together.
- **x̂₀ clipping.** x̂₀ is clipped to [−1, 1] and ε is recomputed from the clipped x̂₀, the same way for DDPM and DDIM.
- **Precision.** Only the network runs under bf16 autocast. Schedules are float64 and sampler arithmetic is float32.
- **Cosine schedule, not Zero-Terminal SNR.** With ε-prediction, ZT-SNR makes t=T ill-posed: x_T contains no signal, so x̂₀ = (x_T − √(1−ᾱ_T)ε̂)/√ᾱ_T divides by 0.
- **Input Perturbation.** IP perturbs only the network input: x_t = √ᾱ x₀ + √(1−ᾱ)(ε + γε′). The regression target stays ε (Ning et al., 2023).
- **ε-scaling.** The sampler uses ε̂/λ_t with λ_t = b + k·t. λ is not hard-coded. It is swept per (row, NFE) on 2k samples drawn with a different noise seed than evaluation, and the choices are stored in `results/eps_scale_choices.json`.
- **Common random numbers.** All rows share the same x_T and step noise (per-shard seeds). The 8x8 grids use one fixed seed (1234).
- **FID sample size.** FID is computed on 10k samples against the 50k CIFAR-10 train statistics. This is biased upward relative to the usual 50k-sample FID, so the numbers are comparable within this table only.
- **Training budget.** The total budget is about one day. All four models get the same number of steps, chosen from `benchmark.py`. That is well below the paper's 800k steps, so absolute FIDs will be higher than published values.

## Verification
- **`python -m tests.sanity_check`.** Checks q(x_T) ≈ N(0, I), exact ᾱ after respacing, DDIM determinism, λ=1 matching the baseline bit for bit, and IP with γ=0 matching the baseline loss.
- **`python -m tests.oracle_check`.** Replaces the network with the analytic optimal ε* for Gaussian data. At NFE 1000, both samplers on both schedules sit at the q-vs-q noise floor at every t, which confirms the sampler code and timestep indexing.
- **Finding from the oracle at low NFE.** Even the *exact* ε* gives variance shrinkage at low NFE:

  | Setting at NFE 20 | Final std (target 0.50) |
  |---|---|
  | Linear schedule, DDPM | 0.39 |
  | Linear schedule, DDIM | 0.43 |
  | Cosine schedule, DDPM | 0.43 |
  | Cosine schedule, DDIM | 0.46 |

  Low-NFE mismatch therefore has two sources: (a) discretization error that exists even with a perfect model, and (b) exposure bias proper. ε-scaling with λ > 1 enlarges ‖x̂₀‖, so it partly compensates for (a). The mismatch plots should be read with this in mind.
- **`./run_dryrun.sh`.** Runs the full pipeline (train, tune, FID, grids, mismatch, report) for one epoch.

## Results
All four models were trained for 90k steps (batch 128, EMA weights used for sampling). FID uses 10k samples against the CIFAR-10 train statistics (see *FID sample size* above). Full table: `results/summary_metrics.csv`. Per-(row, NFE) λ choices: `results/eps_scale_choices.json`.

### FID (lower is better)
| Method | NFE 1000 | 500 | 100 | 50 | 20 |
|---|---|---|---|---|---|
| Baseline(DDPM) | 10.94 | 11.64 | 17.03 | 21.42 | 31.03 |
| Baseline(DDIM) | – | – | 12.59 | 13.93 | 16.85 |
| Attempt1(Cosine) | 7.93 | 8.38 | 10.99 | 13.95 | 21.07 |
| Attempt2(IP) | 10.35 | 10.89 | 15.49 | 18.97 | 27.60 |
| Attempt3(EpsScale) | 10.57 | 10.61 | 12.26 | 12.25 | 11.96 |
| Pair(1+2) Cos+IP | – | – | 10.34 | 12.66 | 18.78 |
| Pair(1+3) Cos+ES | – | – | 8.99 | **9.46** | **9.92** |
| Pair(2+3) IP+ES | – | – | 11.95 | 12.10 | 12.52 |
| **Combined(1+2+3)** | **7.30** | **7.80** | **8.89** | 9.82 | 9.99 |
| Combined(DDIM) | – | – | 10.87 | 11.95 | 17.90 |

"–" means the cell was not planned: DDIM rows only cover NFE ≤ 100, and the pair rows only cover NFE 100/50/20.

![FID vs NFE for the main rows](results/fid_vs_nfe.png)

![Ablation: each method alone, the pairs, and all three](results/fid_vs_nfe_ablation.png)

![Fixed-noise samples: Baseline DDPM/DDIM, Cosine, EpsScale and Combined at NFE 1000, 100 and 20](results/samples_compare.png)

*Top-left 4x4 of each fixed-noise grid. Every cell uses the same x_T and step noise. Cosine and Combined are different trained models, so their images differ in content from Baseline. Baseline(DDIM) has no NFE 1000 cell because DDIM was evaluated only at NFE ≤ 100. Full 8x8 grids for every row and NFE: [`results/grids_montage.png`](results/grids_montage.png).*

**Inception Score.** Combined(1+2+3) gets 8.45 / 8.40 / 8.25 / 8.05 / 8.25, against 7.99 / 7.93 / 7.85 / 7.72 / 7.22 for Baseline(DDPM).

**Speed.** The methods add no inference cost: sec/batch at a given NFE is the same for every row (about 51 s at NFE 1000, 5.1 s at NFE 100 and 1.25 s at NFE 20 for a batch of 128). Attempt2's 62 s at NFE 1000 is a GPU slowdown during that run, not a property of IP.

**Chosen λ (ε-scaling, constant b with k = 0).** Larger λ is chosen at lower NFE:
| Row | NFE 1000 | 500 | 100 | 50 | 20 |
|---|---|---|---|---|---|
| Attempt3 | 1.004 | 1.015 | 1.03 | 1.05 | 1.05 |
| Combined | 1.004 | 1.004 | 1.015 | 1.02 | 1.03 |
| Pair(1+3) | – | – | 1.015 | 1.03 | 1.05 |
| Pair(2+3) | – | – | 1.03 | 1.03 | 1.05 |
| Combined(DDIM) | – | – | 0.995 | 0.995 | 0.995 |

Combined(DDIM) picks λ < 1 at every NFE.

### Findings
1. **Exposure bias grows sharply as NFE shrinks.** `distribution_mismatch.png` shows the Baseline DDPM chain against the q-vs-q noise floor.
   - At NFE 1000 the chain stays on the floor at every t.
   - At NFE 100 the chain leaves the floor only near t ≈ 0.
   - At NFE 20 the chain leaves the floor from t ≈ 450. The final samples are under-dispersed (variance −0.09, ‖x‖ gap −0.095) and FID nearly triples (10.9 → 31.0).
   - Per the oracle check above, part of this gap is discretization error that exists even with a perfect ε, so it is not all exposure bias.

   ![Baseline DDPM: q(x_t) vs p_θ(x_t) at NFE 1000, 100 and 20](results/distribution_mismatch.png)
2. **ε-scaling is the strongest single fix at low NFE.** It needs no retraining. It cuts FID at NFE 20 from 31.0 to 12.0, and FID becomes almost flat in NFE. At NFE 1000 it barely helps (10.9 → 10.6), which is consistent with there being little bias left to correct there.
3. **The cosine schedule is the strongest single fix at high NFE.** It improves the model itself (NFE 1000: 10.9 → 7.9) and also helps at low NFE (31.0 → 21.1 at NFE 20).
4. **Input Perturbation alone helps only modestly** (31.0 → 27.6 at NFE 20, 10.9 → 10.4 at NFE 1000) with γ = 0.1 and this training budget.
5. **Cosine and ε-scaling are complementary; IP adds little on top.**
   - Pair(1+3) and Combined(1+2+3) are within about 0.4 FID of each other at NFE 100/50/20, which is inside the run-to-run noise of a 10k-sample FID.
   - Combined is clearly best at NFE 1000 and 500.
   - Pair(2+3) is close to ε-scaling alone.
6. **DDIM.** For the baseline model, DDIM beats ancestral DDPM at low NFE (NFE 20: 16.9 vs 31.0). In the main table it is beaten by every ε-scaled DDPM row. On the cosine-schedule Combined model, ε-scaling fails with DDIM: the sweep picks λ = 0.995, and Combined(DDIM) at NFE 20 (17.9) is far worse than Combined(DDPM) (10.0). We first read this as "ε-scaling does not transfer to DDIM". The follow-up below shows that this was wrong: on the baseline (linear-schedule) model, ε-scaling works with DDIM and gives the best baseline-model result. The failure is specific to the cosine model.

### Follow-up experiments (inference only, Baseline model)
Two questions raised by the results above, each tested without retraining (`python followup.py`; results in `results/followup/results.json`). For each setting and NFE, λ is swept on 2k samples (seed 7), then FID is measured on 10k samples (seed 42) at λ = 1 and at the chosen λ*. "Var ratio" is the mean per-pixel variance of the generated samples divided by that of CIFAR-10 train.

![Follow-up: DDPM reverse variance, DDIM eta, and lambda sensitivity](results/followup.png)

**① Is low-NFE degradation caused by too little sampler variance?** The oracle check and the mismatch plots show that samples are under-dispersed at low NFE (var ratio 0.65 at NFE 20). If that were the cause, using a larger reverse variance (β instead of β̃) should help.

| DDPM reverse variance | NFE 20: no ES → ES (λ*) | NFE 50 | NFE 100 | Var ratio, NFE 20 (no ES) |
|---|---|---|---|---|
| β̃ (default) | 31.0 → **12.0** (1.05) | 21.4 → **12.2** (1.05) | 17.0 → **12.3** (1.03) | 0.65 |
| midpoint (log-interp.) | 63.8 → 63.7 (1.01) | 26.6 → 26.6 (1.00) | 12.9 → 12.5 (0.99) | 0.75 |
| β | 197.6 → 196.2 (1.02) | 91.8 → 91.4 (1.01) | 49.3 → 49.2 (1.01) | 1.02 |

- **At low NFE the hypothesis is rejected.** At NFE 20, β brings the variance ratio to 1.02 but FID collapses to 198. Matching pixel variance by injecting more noise adds unstructured high-frequency noise that the few remaining steps cannot remove. Under-dispersion is a symptom, not the cause.
- **At NFE 100 it partly holds.** The midpoint variance alone takes FID from 17.0 to 12.9, about as good as ε-scaling (12.3). With enough steps, extra variance and ε-scaling fix the same problem in different ways.
- **ε-scaling only helps with the low-noise β̃ sampler.** With the larger variances λ* ≈ 1 and ES changes nothing. ε-scaling and the sampler variance interact; they are not independent knobs.
- ε-scaling reaches a similar variance ratio (0.74 at NFE 20) as the midpoint variance (0.75) but with 5× lower FID. It works by shrinking the over-large ε̂ and so correcting the mean path (x̂₀), not by restoring variance.

**② Does ε-scaling need sampler stochasticity?** Our first conclusion (Finding 6) was that ES does not work with deterministic DDIM. DDIM with η interpolates between DDIM (η = 0) and the ancestral β̃ sampler (η = 1).

| DDIM η | NFE 20: no ES → ES (λ*) | NFE 50 | NFE 100 |
|---|---|---|---|
| 0 (DDIM) | 16.8 → **10.9** (1.005) | 13.9 → 11.2 (1.005) | 12.6 → 11.5 (1.005) |
| 0.5 | 19.2 → 11.1 (1.01) | 15.2 → **11.1** (1.01) | 13.2 → **10.9** (1.01) |
| 1 (= DDPM β̃) | 31.0 → 12.0 (1.05) | 21.4 → 12.2 (1.05) | 17.0 → 12.3 (1.03) |

- **ε-scaling works for every η and NFE.** After ES, all settings land at FID 10.9–12.3. DDIM η = 0.5 with ES (10.9) is the best result for the baseline model. The earlier "ES fails on DDIM" holds only for the cosine Combined model, likely tied to its tiny ᾱ_T (see Caveats).
- **λ* is set by the amount of injected noise, not by NFE.** λ* ≈ 1.005 at η = 0, 1.01 at η = 0.5 and 1.03–1.05 at η = 1, almost the same at every NFE. The more noise the sampler adds, the more ε̂ has to be shrunk.
- **Deterministic sampling is far more sensitive to λ** (right panel). At η = 0, moving λ by 0.005 from the optimum costs several FID points and λ = 1.05 gives FID 122 on the sweep set; at η = 1 the curve is broad. Without step noise, the ε error accumulates unchanged across steps.
- Sanity checks: η = 1 reproduces Baseline(DDPM) exactly (FID 31.03, 21.42, 17.03), and η = 0 reproduces Baseline(DDIM) (16.84, 13.92, 12.58).

### Caveats
- **Pixel-space mismatch metrics and FID disagree for some rows.** At NFE 20, Combined(DDPM) still ends under-dispersed (variance −0.089, final MMD² 0.018, about the same as Baseline) even though its FID is 3× better.
  - ε-scaling mostly inflates variance mid-chain (peak +0.065 for Combined, +0.09 for Attempt3) rather than fixing the final variance.
  - So ε-scaling improves perceptual statistics without closing the pixel-space gap. Read the mismatch figures as diagnostics, not as a quality score.

  ![q(x_t) vs p_θ(x_t) for every method at NFE 20](results/mismatch_comparison_nfe20.png)
- **Cosine-schedule rows that use ε-scaling or DDIM overshoot variance at the first reverse steps** ([NFE 100](results/mismatch_comparison_nfe100.png), NFE 20 above). Combined(DDIM) stays about +0.09 to +0.10 above q all the way to t = 0.
  - A likely cause, not verified, is that ᾱ_T is very small under the cosine schedule. Small ε errors are then strongly amplified in x̂₀ and saturated by the [−1, 1] clip.
- **The λ sweeps are noisy.** They use 1k–2k-sample FIDs, whose absolute values (about 25–35) are not comparable to the 10k-sample table. At NFE 1000/500 the whole sweep spans less than 0.5 FID, so λ is effectively 1 there.
- **Absolute FIDs are high because of the training budget.** Every model was trained for 90k steps against the paper's 800k (about one day for all four models), and FID uses 10k samples. Only the relative differences within this table are meaningful.

### Figures
All figures are in `results/`. Regenerate them with `python make_report.py`.

| File | Content |
|---|---|
| [`fid_vs_nfe.png`](results/fid_vs_nfe.png) | FID vs NFE for the 7 main rows |
| [`fid_vs_nfe_ablation.png`](results/fid_vs_nfe_ablation.png) | Each method alone, the pairs, and all three |
| [`distribution_mismatch.png`](results/distribution_mismatch.png) | Baseline DDPM mismatch at NFE 1000/100/20 |
| [`mismatch_comparison_nfe1000.png`](results/mismatch_comparison_nfe1000.png) | Mismatch per method at NFE 1000 |
| [`mismatch_comparison_nfe100.png`](results/mismatch_comparison_nfe100.png) | Mismatch per method at NFE 100 |
| [`mismatch_comparison_nfe20.png`](results/mismatch_comparison_nfe20.png) | Mismatch per method at NFE 20 |
| [`followup.png`](results/followup.png) | Follow-up: DDPM reverse variance, DDIM η, λ sensitivity |
| [`samples_compare.png`](results/samples_compare.png) | Fixed-noise samples, 5 methods × 3 NFEs (4x4 crop) |
| [`grids_montage.png`](results/grids_montage.png) | Full fixed-noise 8x8 grids, every row × NFE |
| `grids/<row>_nfe<k>.png` | The individual 8x8 grids |
