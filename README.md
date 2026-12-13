# Falsification test: sharpness-aware hybrid model learning (arXiv 2602.06837), Duffing oscillator

Work in progress. The results will be added when the run finishes.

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

## Decision rule (written and pushed before any training run)

Grid: 7 values per hyperparameter (λp 0.1–100, λf 0.001–1, ρ 0.01–1, as on the paper's Figure 5 axes), 5 seeds (0–4), 20000 iterations, the same data for every run.

1. **Fidelity gate.** I select each method's hyperparameter by mean θ-error, the paper's selection.
   - The paper's ordering must reappear in my runs: sam and fsam at least 3x below both p-reg and f-reg, and erm the worst.
   - If it does not, my reimplementation has not reproduced the paper, and the verdict is **INCONCLUSIVE** (I report it as such and claim nothing).
2. **Deciding test.** I select each method's hyperparameter by mean validation RMSE, without the true α. For each of sam and fsam, I compare against the better of p-reg and f-reg under the same selection.
   - The SAM method keeps its advantage only if its mean θ-error is at least 3x smaller **and** its mean ± SD interval does not overlap the baseline's.
3. **FALSIFIED** if the gate passes and both sam and fsam lose their advantage in step 2.
   - **PARTIALLY FALSIFIED** if exactly one of them loses it.
   - **NOT FALSIFIED** if both keep it.

## Layout

```
falsify/sam_bench.py   data, model, the five methods, the parallel grid runner and the summary
results/calib.json     the initial-condition calibration
```
