# Falsification test: sharpness-aware hybrid model learning (arXiv 2602.06837), Duffing oscillator

**Verdict: INCONCLUSIVE.** My reimplementation failed its own fidelity gate, so I make no claim about the paper (details below).

**Claim (card).** "On the Duffing oscillator hybrid neural ODE, SAM-based training estimates α with RMSE 1.32 ± 0.65
(×10⁻², sam and fsam), versus 13.4 ± 2.41 for p-reg, 18.7 ± 3.67 for f-reg and 30.8 ± 2.25 for erm, while test
prediction error stays the same or slightly better (6.43 vs 6.45–6.75 ×10⁻²)."

**Criterion (card).** "With each method's hyperparameter tuned, sam/fsam's mean α-error over 5 seeds is not clearly
below p-reg's and f-reg's (for example, not at least ~3x smaller, or the SD intervals overlap), or the SAM runs lose
their advantage once the hyperparameter is chosen by validation prediction error instead of θ-error."

**Why test it.** Appendix E of the paper says that every reported number uses the hyperparameter "that achieved the
best θ-error averaged over the random seeds". In other words, the selection uses the true α. The authors state that
this is not available in practice. The criterion's second clause asks what remains when the selection uses only
validation prediction error.

**Reimplementation.** The authors' code is not public. `falsify/sam_bench.py` follows Appendix D.3 and E; its
docstring lists every choice the paper leaves open:
- **Initial-condition range.** Calibrated with the paper's own Appendix F.6 numbers. With half-range a = 0.85, the residual's least-squares α̃ is 1.427 (paper ≈1.42) and its RMS at α = 1 is 0.227 (paper ≈0.22).
- **Integrator.** RK4 with 2 steps per Δt. Its error against the RK45 reference is 4.6e-7, which is far below the data noise of 0.01.
- **Training.** float32. Weight decay 1e-6. Initial α̃ = 0.5.
- **fsam.** Uses a diagonal-Fisher approximation.

## Context from the review (OpenReview forum jeJb9vl2gZ)

A reviewer asked for exactly this test: Table 1 "using a deployable checkpoint rule (validation y-error or fixed-budget early stopping) instead of oracle θ-error". The author answered that training stops at a fixed budget, but that "λp, λf, and ρ are chosen based on the oracle θ-error for all the methods", and the reviewer noted that model selection therefore "uses the ground-truth theta one level up". The validation-selected numbers were not reported. The author also confirmed that in Appendix D.3 β is −1, not 1 (my data use β = −1).

## Decision rule (written and pushed before any training run)

Grid (updated before any training run, after reading the arXiv v2 HTML figures): the exact values legible on the paper's Figure 5(c) for Duffing. λp ∈ {0.03, 0.1, 0.3, 1, 3, 10, 30, 100}; λf ∈ {0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1}; ρ ∈ {0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2} for sam and fsam; ρ ∈ {0.1, …, 20} (8 values) for asam. asam is reported but does not enter the rule (the card's claim is about sam and fsam). 5 seeds (0–4), 20000 iterations, the same data for every run. (My first grid had 7 values per method on the figure's axis ranges; no run had been made with it.)

1. **Fidelity gate.** I select each method's hyperparameter by mean θ-error, the paper's selection.
   - The paper's ordering must reappear in my runs: sam and fsam at least 3x below both p-reg and f-reg, and erm the worst.
   - If it does not, my reimplementation has not reproduced the paper, and the verdict is **INCONCLUSIVE** (I report it as such and claim nothing).
2. **Deciding test.** I select each method's hyperparameter by mean validation RMSE, without the true α. For each of sam and fsam, I compare against the better of p-reg and f-reg under the same selection.
   - "Better" means the lower mean θ-error at its own validation-selected hyperparameter. Validation RMSE is `val_rmse` (one-step-ahead targets with noise, the data a user would have). SD is the sample SD (ddof = 1) over the 5 seeds.
   - The SAM method keeps its advantage only if its mean θ-error is at least 3x smaller **and** its mean ± SD interval does not overlap the baseline's.
   - A hyperparameter value with any diverged seed (non-finite loss or α) is not selectable under either selection; the number of diverged runs is reported. `python falsify/sam_bench.py --mode verdict --out <merged results>` applies steps 1–3 mechanically and refuses to give a verdict unless all 215 runs are present.
   - The data are the same for every seed (fixed data seed), so the seed SD reflects initialisation noise only. The initial-condition range a = 0.85 is fixed from calibration (`results/calib.json`) before any training run.
3. **FALSIFIED** if the gate passes and both sam and fsam lose their advantage in step 2.
   - **PARTIALLY FALSIFIED** if exactly one of them loses it.
   - **NOT FALSIFIED** if both keep it.

## Result of run 1: INCONCLUSIVE (the fidelity gate failed)

All 215 runs finished: 7 CPU VMs, 0 errors, 0 diverged. `--mode verdict` on the merged runs gives the same output on the VM and on my machine (`results/run1/verdict.txt`).

| method | θ-selection: hp, θ-error ×1e-2 | val-selection: hp, θ-error ×1e-2 | paper ×1e-2 |
|---|---|---|---|
| erm | 0, 49.46 ± 0.28 | 0, 49.46 ± 0.28 | 30.8 |
| p-reg | 100, 36.75 ± 0.28 | 0.03, 39.53 ± 0.55 | 13.4 |
| f-reg | 0.002, 2.66 ± 0.75 | 0.001, 7.17 ± 2.16 | 18.7 |
| sam | 2, 21.98 ± 11.78 | 0.1, 38.05 ± 1.03 | 1.32 |
| fsam | 2, 21.90 ± 11.71 | 0.1, 38.07 ± 1.10 | 1.32 |
| asam | 10, 26.65 ± 1.30 | 5, 28.44 ± 2.29 | 3.22 |

**The gate failed.** Even under the paper's own selection (the hyperparameter chosen by θ-error), sam and fsam are not 3x below the regularised baselines. f-reg is the best method in my runs, by far. My reimplementation therefore does not reproduce Table 1.

Under the pre-registered rule, that makes the verdict INCONCLUSIVE, and I claim nothing about the paper. The step-2 lines (sam and fsam lose their advantage under validation selection) are printed by the script but do not count.

Notes:
- At ρ = 2, sam and fsam vary strongly across seeds (SD ≈ 0.12): some seeds reach a low θ-error, others do not.
- The VM ran the script as it stood before commit 49f8f70 (`results/run1/sam_bench_as_run.py`). The only difference is that 49f8f70 also treats as diverged any older result file that lacks the `diverged` field. All 215 files here have the field, so the result is unaffected.

## Agent trace

Raw Claude Code session (personal data removed): [Foysal348/neurips26-falsification-trace](https://huggingface.co/datasets/Foysal348/neurips26-falsification-trace). The runs were executed on Lor CPU VMs (`docs/LOR_PROMPT_S1.txt`, outputs in `results/run1/`).

## Reproduce the verdict

`pip install -r requirements.txt`, then `python falsify/sam_bench.py --mode verdict --out results/run1` (or `docker build -t sam . && docker run sam`). `results.json` holds the headline numbers.

## Layout

```
falsify/sam_bench.py   data, model, the five methods, the parallel grid runner and the summary
results/calib.json     the initial-condition calibration
```
