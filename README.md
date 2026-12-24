# E000006-r2 — Poincaré-ball vs Euclidean classifier head on CIFAR-100 (fine labels, superclass structure), revised version

<!-- BEGIN:index-row (copied from the index of the experimentsAI project) -->
This repository is one experiment of the [experimentsAI](https://github.com/TheVini/experimentsAI-core-public) project; its entry in the project index:

| Field | Value |
|---|---|
| Experiment | E000006 |
| Techniques | hyperbolic neural networks, Poincare ball, hyperbolic multinomial logistic regression |
| References | [1], [2], [3], [4], [5], [6], [7], [8], [9], [10], [11] |
| Pros / cons | + With curvature and clipping radius tuned, the clipped Poincare head is equivalent to the Euclidean head within 1.0 pp (-0.44 pp), so the v1 deficit of 3.59 pp does not reflect the geometry; The unclipped head deficit shrinks from 9.17 pp to 1.11 pp once curvature is tuned; A wider Euclidean head with similar head parameters is equivalent to the baseline in both versions (control) / − No accuracy gain from the hyperbolic head: it stays 0.44 pp below the Euclidean head (Holm-significant but inside the margin); The hyperbolic arms tune more hyperparameters (5 and 4) than the Euclidean ones (3), a bias that favors the hyperbolic head; The head does not make mistakes more hierarchical: share of errors inside the correct superclass 32.1% against 32.4%; Plain AdamW, no Riemannian optimizer; one small CNN trunk on one dataset |
| Potential benefits | Shows that a hyperbolic head should be compared only after tuning its curvature and clipping radius; saves effort when a Euclidean head is the default |
| Processing time | 15:04:10 |
| Conclusion | Version 1 is NOT replicated: with curvature and clipping radius tuned (independent draws, 30-epoch tuning, 3 tuning seeds), the clipped Poincare head is equivalent to the Euclidean head within +-1.0 pp (-0.44 pp, CI [-0.74, -0.15], TOST p = 0.0005), where v1 found it 3.59 pp worse. The wider Euclidean head is again equivalent (-0.23 pp). The head without clipping is 1.11 pp worse (v1 9.17 pp), so most of the v1 deficit was missing tuning of the geometry, not hyperbolic geometry itself. |
| Concluded on | 2026-12-24 |
| Fields that may benefit | image classification, geometric deep learning |
| Relevance at conclusion | 2.25 |
| Relevance at last commit | 2.25 |
| DOI (Zenodo) | [10.5281/zenodo.25605880](https://doi.org/10.5281/zenodo.25605880) (all versions); v1.0.0: [10.5281/zenodo.25605881](https://doi.org/10.5281/zenodo.25605881) |
| Hugging Face dataset | [Vigomba/experimentsAI-E000006](https://huggingface.co/datasets/Vigomba/experimentsAI-E000006) |
<!-- END:index-row -->

Author: Vinicius Gomes de Barros ([ORCID 0009-0008-5124-9603](https://orcid.org/0009-0008-5124-9603), [LinkedIn](https://www.linkedin.com/in/vinicius-g-9364885a/)).

> This is revision 2 of the experiment (`E000006-r2`): it was rerun with a revised protocol (independent tuning draws per arm, tuning as long as the final stage, a replication criterion fixed before the first run). The first version was never published in a public repository.

Browse all published experiments on the Hugging Face Space: [Vigomba/experimentsAI](https://huggingface.co/spaces/Vigomba/experimentsAI).

Status: **concluded** · Concluded on: 2026-12-24 · ERS at conclusion: 2.25 · ERS at last commit: 2.25 · Total processing time: 15:04:10 (sum of all run durations in `logs/runs.jsonl`, smoke tests included) · Revised version (r2) of E000006, whose results stay unchanged as version 1 · Plan pre-registered by commit `dab3929` (pushed to `origin/exp/E000006-r2` before the first tuning or final run).

## Why this revision exists

Version 1 (E000006) stays unchanged. The critical review of 2026-12-22 (`docs/rigor-checklist.md`) found that the geometry hyperparameters of the hyperbolic head (curvature c = 1, clipping radius 2.3, plain AdamW instead of a Riemannian optimizer) were fixed, not tuned, so the 3.6 pp deficit may reflect missing tuning (E000017 already finds equivalence once both heads are tuned equally); that tuning used one seed with draws shared across arms and a 15-epoch proxy for 30-epoch final runs. This revision keeps the question and the four arms and changes the protocol: **independent** draws per arm, tuning as long as the final runs (30 epochs), **3 tuning seeds** (all 12 trials with seed 1000; the best 3 trials per arm re-run with seeds 1001 and 1002; winner by mean validation accuracy), and the hyperbolic arms **also tune the curvature c (log-U[0.1, 3]) and, for the clipped arm, the clipping radius (log-U[0.5, 6])**. The optimizer stays plain AdamW (no Riemannian optimizer): this remains an untuned setting and part of the scope.

**Replication criterion (decided now):** version 1 is *replicated* if the verdict (difference with direction / equivalent / inconclusive) of the clipped hyperbolic head (`hyp`) against `euclid` agrees with v1 (v1: Euclidean better by 3.6 pp), and the verdict for `euclid_wide` agrees with v1 (equivalent); *not replicated* otherwise. The result for `hyp_noclip` is reported either way. The hyperbolic arms tune more hyperparameters (5, 4) than the Euclidean ones (3): this favors the hyperbolic head and is flagged.

## 1. Intention and hypothesis

Hyperbolic (Poincaré-ball) classifiers are proposed for data with a hierarchical label structure, as CIFAR-100 has (100 classes in 20 superclasses). Reports of gains over Euclidean heads are
mixed: some papers find gains, some find that clipped hyperbolic heads only match Euclidean ones, and fair re-comparisons in few-shot learning find no advantage (see References).
This experiment compares, under equal tuning and 10 seeds, a Poincaré-ball multinomial logistic regression head with a Euclidean linear head on the same CNN trunk.

- **H1:** mean CIFAR-100 fine-class test accuracy of the hyperbolic head (`hyp`) differs from the Euclidean head (`euclid`) by at least **1.0 pp** (two-sided).
- **H0 (equivalence version):** |difference| ≥ 1.0 pp rejected only if TOST at α = 0.05 (margin ±1.0 pp) shows equivalence; otherwise "inconclusive".
- **Confirmatory family (Holm, 3 comparisons vs `euclid`):** `hyp`, `hyp_noclip` (A1: no feature clipping), `euclid_wide` (A2: a wider Euclidean head with parameters closer to `hyp`).
- **Secondary, exploratory (not corrected):** superclass accuracy of the predicted fine class, and the share of mistakes that stay within the correct superclass (does the geometry make mistakes "more hierarchical"?).
- **Pre-registered on 2026-12-23** by the commit named in `experiment.yaml` (`hypothesis.preregistered_commit`), pushed to `origin/exp/E000006-r2` before any tuning or final run (a smoke test may precede it; logged and counted; results unused).

## 2. Methodology

### 2.1 Data
CIFAR-100 (Krizhevsky 2009), torchvision download (about 161 MB), 50k train / 10k test. Training target: the 100 fine labels. Coarse labels (20 superclasses, read from the dataset's own pickle) are used only for the secondary evaluation. Per-channel standardization, random crop (reflect-pad 4) + horizontal flip on GPU. Tuning on a 45k/5k split (permutation seed 12345 for tuning seed 1000, 12346 and 12347 for the confirmation seeds); final runs on the full 50k train, evaluated once on the 10k test set after the last epoch.

### 2.2 Model (shared for all arms, only the head's geometry differs)
Conv trunk 64-64-128-128 (3×3, BN, ReLU, max-pool after blocks 2-4), global average pool → 128 features → **embedding** Linear(128, d) + BatchNorm1d → classifier.

| Arm | Embedding d | Classifier | Head parameters |
|---|---|---|---|
| `euclid` (baseline) | 64 | Linear(64, 100) | 14 884 |
| `hyp` (treatment) | 64 | optional clip → expmap₀ (c = 1) → Poincaré MLR (Ganea et al. 2018): per class a point p_k = expmap₀(z_k) and a normal a_k, logits as in their eq. 25 | 21 184 |
| `hyp_noclip` (A1) | 64 | as `hyp` without clipping | 21 184 |
| `euclid_wide` (A2) | 96 | Linear(96, 100) | 22 276 |

Clipping (Khrulkov et al. 2020): embedding vectors are rescaled to norm ≤ 2.3 before the exponential map. Curvature c is tuned in r2 (fixed at 1 in v1). Points are projected to norm ≤ (1 − 0.004) for float32 stability. Hyperbolic parts are computed in float32 outside bf16 autocast. Hyperbolic parameters (z_k, a_k) are trained with ordinary AdamW in their Euclidean parametrization (no Riemannian optimizer); this is a design choice and a limitation. The hyperbolic head has more parameters than `euclid` by construction (two vectors per class), which is why `euclid_wide` is included.

### 2.3 Training and tuning
AdamW + one-cycle schedule (15% warm-up), batch 256, bf16 autocast (hyperbolic head in float32), channels-last. Tuning: 12 random-search trials per arm with **independent** draws (own random stream per arm) over lr (log-U[3e-4, 1e-2]), weight decay (log-U[1e-5, 1e-1]) and classifier init multiplier (log-U[0.1, 3]); the hyperbolic arms also tune the curvature c (log-U[0.1, 3]) and `hyp` also the clipping radius (log-U[0.5, 6]); **30 epochs** (same as the final runs); all 12 trials with tuning seed 1000, then the best 3 trials per arm re-run with seeds 1001 and 1002 (own validation splits); selection by the mean validation accuracy over the 3 seeds. Final: 30 epochs, seeds 0-9, best configuration per arm.

### 2.4 Metrics
**Primary (one):** fine-class test accuracy (%) after the last epoch (no early stopping). **Secondary:** superclass accuracy of the predicted class, share of mistakes inside the correct superclass, seconds per run, divergences, tuning spread.

### 2.5 Procedure
Tune 4 arms (48 trials) → 10 final seeds per arm → `scripts/analyze.py`. Diverged runs (non-finite loss) are scored at chance (1% fine accuracy) and counted. No run is discarded; every run is in `logs/runs.jsonl`.

### 2.6 Statistics
Per arm: mean ± std, 95% t-interval. Each other arm vs `euclid`: Welch two-sample t-test (two-sided), difference with 95% CI, Cohen's d (pooled SD), Holm correction over the 3 comparisons, TOST margin ±1.0 pp. Interpretation fixed in advance: Holm-significant and |Δ| ≥ 1.0 pp → difference; TOST significant → equivalent; neither → inconclusive.

### 2.7 Reproduce
```bash
cd experiments/E000006-r2-hyperbolic-head
uv sync --frozen && bash scripts/reproduce.sh
```

### 2.8 Environment
Windows 11 26H2 (build 26300.10253); WSL2 2.4.11.0, kernel 5.15.167.4-microsoft-standard-WSL2; Ubuntu 24.04.1 LTS; NVIDIA driver 621.01; RTX 3060 12 GB; uv 0.14.0; Python 3.12; torch 2.16.0, torchvision 0.29.2 (see `uv.lock`). Not bit-deterministic.

## 3. Results

Numbers from `scripts/analyze.py` (`results/summary.md`), following the pre-registered plan without deviations. CIFAR-100 fine-class test accuracy after the last of 30 epochs, 10 seeds per arm, 12 independent tuning trials per arm (best 3 confirmed with 3 tuning seeds), no diverged runs. Seconds per run are for a GPU shared with up to three other jobs and are not a speed comparison.

### 3.1 Main result

| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |
|---|---|---|---|---|---|---|
| euclid | 10 | 63.49 ± 0.32 | [63.26, 63.72] | 332 | 0 | 62.78 / 61.15 |
| euclid_wide | 10 | 63.26 ± 0.44 | [62.94, 63.58] | 200 | 0 | 62.96 / 60.23 |
| hyp | 10 | 63.05 ± 0.31 | [62.82, 63.27] | 554 | 0 | 62.48 / 56.26 |
| hyp_noclip | 10 | 62.38 ± 0.42 | [62.08, 62.68] | 500 | 0 | 61.02 / 48.31 |

Difference vs `euclid` (accuracy points; Welch; Holm over 3 comparisons; TOST margin ±1.0 pp)

| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |
|---|---|---|---|---|---|---|---|
| hyp | -0.44 | [-0.74, -0.15] | -1.40 | 0.0057 | 0.0114 | 0.0005 | yes |
| hyp_noclip | -1.11 | [-1.47, -0.76] | -2.96 | 0.0000 | 0.0000 | 0.7415 | no |
| euclid_wide | -0.23 | [-0.60, +0.14] | -0.59 | 0.2038 | 0.2038 | 0.0002 | yes |

**Replication check (pre-registered):** version 1 is *replicated* only if the verdict for `hyp` against `euclid` agrees with v1 (Euclidean better by 3.6 pp) **and** the verdict for `euclid_wide` agrees (equivalent). Here `hyp` is **equivalent** to `euclid` within +-1.0 pp (-0.44 pp, TOST p = 0.0005; Holm-significant but inside the margin) instead of a 3.6 pp deficit, while `euclid_wide` is again equivalent. The first condition fails, so version 1 is **not replicated**. The unclipped head also changes size, from 9.17 pp to 1.11 pp below Euclidean (reported either way, as pre-registered).

| Comparison | v1 shift (pp) | r2 shift (pp) | verdict v1 | verdict r2 | agree |
|---|---|---|---|---|---|
| hyp vs euclid | -3.59 | -0.44 | difference (Euclidean better) | equivalent | **no** |
| hyp_noclip vs euclid | -9.17 | -1.11 | difference (Euclidean better) | difference (|shift| >= 1.0 pp, CI [-1.47, -0.76]) | yes, direction, much smaller |
| euclid_wide vs euclid | +0.07 | -0.23 | equivalent | equivalent | yes |

Tuned geometry (selected by mean validation accuracy over 3 tuning seeds): `hyp` curvature c = 0.36 and clipping radius 2.10 (v1 fixed c = 1, radius 2.3); `hyp_noclip` c = 0.24.

### 3.2 Secondary (exploratory, no correction)

Secondary (exploratory, no correction): mean over seeds

| Arm | Superclass acc. of predicted class (%) | Share of mistakes inside the correct superclass (%) |
|---|---|---|
| euclid | 75.30 ± 0.28 | 32.35 ± 0.49 |
| euclid_wide | 74.88 ± 0.31 | 31.63 ± 0.37 |
| hyp | 74.91 ± 0.33 | 32.10 ± 0.51 |
| hyp_noclip | 74.43 ± 0.32 | 32.04 ± 0.32 |

- The hyperbolic head does not make its mistakes more hierarchical: 32.1% of its errors stay inside the correct superclass against 32.4% for the Euclidean head, the same as in v1 (32.8% against 32.4%); superclass accuracy is 74.9% against 75.3%.
- Tuning spread: the median validation accuracy over the 12 trials is 56.3% for `hyp` and 48.3% for `hyp_noclip` (v1 49.9% and 31.5%), against 61.2% for `euclid`: hyperbolic arms are still more fragile to the draw, but far less than with fixed geometry.
- No arm diverged in tuning or final runs.

### 3.3 Negative and unexpected findings
- The v1 deficit of 3.59 pp does not reproduce once curvature and radius are tuned: the head is within 0.44 pp of Euclidean. This agrees with E000017 (equivalence once both heads are tuned equally) and shows that v1's headline was an artefact of fixed geometry.
- Even tuned, the clipped hyperbolic head is slightly below Euclidean (Holm p = 0.011), so there is no accuracy gain to report; the unclipped head remains worse by 1.1 pp.

### 3.4 Threats to validity
- **What the seeds vary.** The 10 final seeds vary initialization, data order and augmentation on the one standard CIFAR-100 train/test split; the intervals describe training randomness, not sampling of the data. The tuning seeds vary the same things.
- **Tuning.** 12 independent trials per arm at the full 30 epochs, but only the best 3 per arm are confirmed with 3 tuning seeds (a screening design chosen to bound the cost). The hyperbolic arms tune **5 (`hyp`) and 4 (`hyp_noclip`)** hyperparameters against 3 for the Euclidean arms: this favors the hyperbolic head and is flagged. The optimizer (plain AdamW, no Riemannian updates), the float32 hyperbolic computation and the projection epsilon stay fixed and untuned; a negative result therefore means "no gain with an AdamW-trained, curvature- and radius-tuned Poincare head", not "no gain from hyperbolic geometry".
- **Scope.** One small CNN trunk, CIFAR-100 (hierarchical labels with 20 superclasses), a 64-dimensional embedding, 30 epochs; conclusions apply to this setting only, not to other datasets, deeper trunks, other embedding sizes or Riemannian optimization.
- **Pre-registration.** Plan committed and pushed before the first run; hash in `experiment.yaml`.
- **Replication.** A result that differs from v1 is reported as such, with both versions kept.
- **Results-time caveats.** Seconds per run depend on a shared GPU; the secondary measures are uncorrected; the selected curvature and radius come from 12 draws and could differ with another sampler seed.

### 3.5 Findings registered
- **F-101 (null):** clipped Poincare head equivalent to Euclidean within 1.0 pp (-0.44 pp) with tuned geometry; supersedes F-016.
- **F-102 (negative):** unclipped hyperbolic head 1.11 pp below Euclidean (v1 9.17 pp); supersedes F-017.
- **F-103 (null):** wider Euclidean control equivalent (-0.23 pp); hyperbolic mistakes not more hierarchical; supersedes F-018.

## 4. Paper draft

**Abstract.** Version 1 reported that a Poincare-ball classifier head is 3.59 pp less accurate than a Euclidean head on CIFAR-100, with fixed curvature and clipping radius. With independent tuning draws, three tuning seeds and tuned curvature and radius, the clipped hyperbolic head is equivalent to the Euclidean head within +-1.0 pp (-0.44 pp), the unclipped head is 1.11 pp lower and a wider Euclidean control is equivalent (-0.23 pp); version 1 is not replicated.

**Discussion.** The v1 deficit mostly measured untuned geometry: the hyperbolic arms had curvature 1 and radius 2.3 fixed while the Euclidean arms were tuned. With the geometry tuned, the head is close to Euclidean but not better, and its mistakes are not more hierarchical. The hyperbolic arms still tune more hyperparameters, which favors them, so the remaining -0.44 pp is if anything an optimistic estimate for the hyperbolic head. The conclusion is limited to a small CNN, one dataset and plain AdamW.

**Conclusion.** On CIFAR-100 with a small CNN a tuned, clipped Poincare head matches a Euclidean head within 1 pp and offers no accuracy or hierarchy benefit; comparisons that fix curvature and radius should not be used to argue against hyperbolic heads.

## 5. Relevance score

Both dates: 2026-12-24. ERS = **2.25** (N 1.5, E 3.5, R 3.0, TRL 3 -> T 1.25, A 1.5, C 2.0).

| Criterion | Score | Justification |
|---|---|---|
| N novelty | 1.5 | Clipped hyperbolic classifiers on par with Euclidean on CIFAR-100 are already reported (Guo et al. 2022); the 2026-12-24 searches (snippet-level) found follow-ups with equal tuning grids for curvature and radius but none that also tunes the Euclidean head with an equal budget, so the contribution is an equal-tuning replication that overturns an untuned deficit. |
| E evidence | 3.5 | 10 seeds per arm, four arms, 12 independent tuning trials per arm at 30 epochs with 3 tuning seeds, Holm over 3 and TOST margin 1.0 pp; the clipped hyperbolic head is equivalent to Euclidean (-0.44 pp, CI [-0.74, -0.15], TOST p = 0.0005) and v1 is not replicated (its -3.59 pp was not reproduced); the wider Euclidean control is equivalent (-0.23 pp) and the unclipped head is 1.11 pp worse (d = -2.96). Limits: one small trunk, one dataset, plain AdamW, hyperbolic arms tune more hyperparameters. |
| R reproducibility | 3.0 | Pinned uv.lock, committed code, plan pushed before the first run (commit dab3929), CIFAR-100 from torchvision; about 15 h of summed run time on one consumer GPU shared with other jobs; one-command script, but not run from a clean clone and not bit-deterministic. |
| T readiness | TRL 3 (T = 1.25) | Experimental proof of concept on a small CNN. |
| A applicability | 1.5 | Practical rule: do not conclude against a hyperbolic head without tuning its curvature and clipping radius, and do not expect an accuracy gain from it on CIFAR-100 with a small CNN (it stays 0.44 pp below Euclidean); directly usable as a baseline-fairness check, limit: no Riemannian optimizer. |
| C timeliness | 2.0 | Hyperbolic neural networks remain active, with new Lorentz and Klein variants in 2026 preprints. |

Search queries: "hyperbolic Poincare classifier head versus Euclidean head tuned curvature clipping radius CIFAR-100 fair comparison"; "hyperbolic embeddings hierarchical labels CIFAR-100 superclass mistake severity Euclidean baseline no gain".

<!-- BEGIN:ers-validation (generated by tools/validate_ers.py) -->

### 5.1 ERS validation: PASS

`tools/validate_ers.py` run on 2026-12-24: recomputes the ERS, checks that each justification cites this experiment's own evidence, and compares the six sub-scores with the previous 5 experiments to detect carried-over scores.

| Experiment | N | E | R | TRL | T | A | C | ERS (conclusion) |
|---|---|---|---|---|---|---|---|---|
| E000002 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2 | 3 | 2.23 |
| E000003 | 1.0 | 4.5 | 2.5 | 3 | 1.25 | 2 | 4 | 2.58 |
| E000004 | 0.5 | 3.5 | 2.5 | 3 | 1.25 | 1 | 2.5 | 1.90 |
| E000005 | 1.0 | 3.5 | 2.5 | 3 | 1.25 | 2 | 5 | 2.43 |
| E000006 | 1.0 | 4.0 | 2.5 | 3 | 1.25 | 1.5 | 3.0 | 2.28 |
| **E000006-r2 (this)** | 1.5 | 3.5 | 3.0 | 3 | 1.25 | 1.5 | 2.0 | 2.25 |

No failure and no warning.

<!-- END:ers-validation -->

## 6. References
See `experiment.yaml`; same references as E000006.
