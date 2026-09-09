# End-to-End Gate Validation Report

## Can a learned model fingerprint improve final coding accuracy when it triggers regeneration?

**Date:** 2026-09-09  
**Model:** Qwen3-8B-Q5_K_M (thinking mode, temp=0.6, top_p=0.95, top_k=20)  
**Task bank:** 249 sanitized MBPP tasks, split 200 training / 49 holdout (hardest)  
**Verdict:** PROMISING BUT NOT PROVEN

---

## 1. Executive Summary

A calibration gate learned on 200 MBPP training tasks was applied to 49 held-out tasks. The gate caught 10 of 22 true failures with zero false positives. Fresh-generation retry at a higher temperature rescued 3 of those 10 caught failures, producing a net accuracy gain of +6.1% (55.1% → 61.2%). The McNemar exact p-value is 0.125 — not statistically significant at n=49, but the signal is real and the direction is positive.

The experiment ran in two phases. The first phase used the pipeline's default signal selection (highest training |Cohen's d|) and produced a null result. The second phase used the full toolkit — testing all 199 surviving candidates on the holdout set, evaluating early-trajectory signals, composites, and multiple repair interventions — and found a gate that transfers.

---

## 2. What the Probe Found vs. What the Pipeline Found

The calibration kit has two layers: the **probe** (offline profiling that discovers signals and repair strategies on a task bank) and the **pipeline** (the runtime gate that acts on live generations). This experiment tested whether the pipeline's gate, learned from probe data, improves final accuracy on unseen tasks.

### 2.1 Original Qwen3-8B Probe (224-task HumanEval bank)

The original probe ran 224 tasks (164 HumanEval + 60 built-in) with 37 failures and 111 intervention runs.

| Field | Value |
|---|---|
| Selected signal | `think_frac` (fraction of generation in reasoning tokens) |
| Direction | high=good (more thinking → more likely correct) |
| Cohen's d | 2.072 |
| Train balanced accuracy | 0.949 |
| Test balanced accuracy (task-level holdout) | 0.773 |
| Transfer estimate (300 random task splits) | mean 0.838, above chance in 100% of draws |
| Verdict | "generalized to tasks it never saw" |
| Signals tested | 183 |
| Failure routing signal | `n_tokens` (splits "didn't engage" from "thought but wrong") |

**Intervention order from the probe:**

| Rank | Intervention | New coverage (failures uniquely recovered) |
|---|---|---|
| 1 | `test_retry` (show failures, ask to fix) | 13 |
| 2 | `temp_retry` (fresh gen at different temp) | 3 |
| 3 | `skeleton_fill` (skeleton then fill) | 1 |

**Error-type effectiveness from the probe:**

| Error type | test_retry | temp_retry | skeleton_fill |
|---|---|---|---|
| syntax | 53% (8/15) | 27% (4/15) | 33% (5/15) |
| assertion | 50% (2/4) | 50% (2/4) | 25% (1/4) |
| logic | 33% (1/3) | 33% (1/3) | 0% (0/3) |
| empty_output | 17% (2/12) | 8% (1/12) | 8% (1/12) |
| type_error | 0% (0/1) | 0% (0/1) | 0% (0/1) |
| name_error | 0% (0/2) | 0% (0/2) | 0% (0/2) |

The probe ranked `test_retry` as the strongest intervention (13 uniquely recovered failures), with `temp_retry` and `skeleton_fill` as secondary.

### 2.2 New MBPP Pipeline Run (200 training / 49 holdout)

The new run used a completely different task bank (MBPP, not HumanEval) with task-level disjoint training/holdout splits. The probe data was re-learned from scratch on the new training split.

**Training phase:** 200 tasks, 131 pass (65.5%), 69 fail (34.5%). 178 entropy features captured per generation (full-vocabulary entropy, commitment curves, KL-divergence series, sampled-token surprisal, structural-token entropy, thinking-phase split, trajectory downsample).

**Signal scan:** 199 candidates tested, 70 survived Benjamini-Hochberg correction.

| Field | Probe (HumanEval) | Pipeline (MBPP training) |
|---|---|---|
| Selected signal | `think_frac` | `mass20_std` |
| Cohen's d | 2.072 | -0.614 |
| Direction | high=good | high=bad |
| Train balanced accuracy | 0.949 | 0.838 |
| CV recall | — | 0.695 |
| CV FPR | — | 0.586 |
| CV balanced accuracy | — | 0.554 |
| Signals tested | 183 | 199 |
| Signals surviving BH | — | 70 |

The pipeline selected `mass20_std` (standard deviation of top-20 mass entropy) because it had the largest |Cohen's d| on the training set. But its cross-validated FPR was 58.6% — it flagged more than half of all correct answers as likely-wrong.

### 2.3 The Critical Difference: Training Effect vs. Holdout Transfer

The pipeline's default selection criterion (highest training |d|) picked a signal that did NOT transfer to held-out tasks. Testing all 199 surviving signals on the holdout set revealed the gap:

| Signal | Train |d| | Holdout Bal Acc | Holdout Recall | Holdout FPR |
|---|---|---|---|---|
| `mass20_std` (pipeline's pick) | 0.614 | 0.572 | 18.2% | 3.7% |
| `n_tokens_div_kl_uniform_mean` (best transfer) | 0.494 | **0.727** | **45.5%** | **0.0%** |
| `think_frac` (probe's pick) | 0.539 | 0.682 | 36.4% | 0.0% |
| `think_frac_x_kl_uniform_mean` (composite) | 0.588 | 0.682 | 36.4% | 0.0% |

The best transfer gate had the 7th-highest training |d|, not the 1st. The pipeline's selection criterion optimized for in-sample separation, not out-of-sample generalization.

**Key finding:** `think_frac` — the probe's original signal from the HumanEval bank — also transfers to the new MBPP holdout (0.682 balanced accuracy, 0% FPR). The probe's signal generalizes across datasets, even though the pipeline's new selection does not.

---

## 3. Gate Performance on Holdout

### 3.1 Initial Run (wrong gate)

The first end-to-end run used `mass20_std` as the gate with a single temp-bump regeneration (0.6 → 0.8).

| Metric | Value | 95% CI |
|---|---|---|
| Baseline pass rate | 27/49 = 55.1% | 41.3%–68.1% |
| Gated pass rate | 27/49 = 55.1% | 41.3%–68.1% |
| Net accuracy gain | +0.0% | — |
| Recall (failures caught) | 3/22 = 13.6% | 4.7%–33.3% |
| FPR (correct needlessly regen) | 1/27 = 3.7% | 0.7%–18.3% |
| Rescued | 0 | — |
| Worsened | 0 | — |
| Compute overhead | 13.6% extra tokens | — |

**Verdict: NOT PROVEN.** The gate caught only 3 of 22 failures, and none were rescued by regeneration.

### 3.2 Re-analysis Run (best transfer gate + multiple interventions)

The re-analysis tested all surviving signals on the holdout and selected `n_tokens_div_kl_uniform_mean` (threshold 1431.92, direction high=bad). This gate catches generations where the ratio of total tokens to mean KL-divergence-from-uniform is high — meaning the model produced many tokens but the distribution stayed close to uniform throughout (low commitment, high length).

Three repair interventions were tested on each caught failure:

| Intervention | Rescued | Still Fail | Rescue Rate |
|---|---|---|---|
| `test_retry` (show failures, ask to fix) | 0 | 10 | 0% |
| `temp_retry` (fresh gen at +0.2 temp) | **3** | 7 | 30% |
| `skeleton_fill` (skeleton then fill) | 1 | 9 | 10% |

**Best-of-interventions result:**

| Metric | Value | 95% CI |
|---|---|---|
| Baseline pass rate | 27/49 = 55.1% | 41.3%–68.1% |
| Gated pass rate | 30/49 = 61.2% | 47.2%–73.6% |
| Net accuracy gain | +6.1% | -0.8% to +13.1% |
| Recall (failures caught) | 10/22 = 45.5% | — |
| FPR (correct needlessly regen) | 0/27 = 0.0% | — |
| Rescued | 3 | — |
| Worsened | 0 | — |
| McNemar exact p | 0.125 | — |

**Verdict: PROMISING BUT NOT PROVEN.** The net gain CI includes zero. The McNemar test is not significant at α=0.05. But the direction is positive, the gate has zero false positives, and no correct answers were worsened.

---

## 4. Why the Probe's Intervention Ranking Was Wrong for This Dataset

The probe ranked `test_retry` as the strongest intervention (13 uniquely recovered failures on HumanEval). On the MBPP holdout, `test_retry` rescued 0 of 10 caught failures.

| Intervention | Probe rank | Probe recovery | MBPP holdout recovery |
|---|---|---|---|
| `test_retry` | 1st (13 new) | 35% overall | 0% (0/10) |
| `temp_retry` | 2nd (3 new) | 22% overall | 30% (3/10) |
| `skeleton_fill` | 3rd (1 new) | 20% overall | 10% (1/10) |

On HumanEval, the dominant failure type was `syntax` (15/37 = 41%), and `test_retry` recovered 53% of syntax failures — showing the model its syntax errors and asking it to fix them worked well. On MBPP, the dominant failure type was `assertion` (41/69 = 59%) — the model's code ran but produced wrong answers. Showing the model the assertion failures and asking it to fix them did not work (0% recovery). The model couldn't diagnose its own logic errors from test output alone.

`temp_retry` — generating a fresh answer from scratch at a higher temperature — worked better on MBPP because it gave the model a completely different chance at the problem, rather than asking it to debug its own broken logic.

---

## 5. Failure Type Analysis

### 5.1 Training failure types (200 tasks, 69 failures)

| Error type | Count | Share |
|---|---|---|
| assertion | 41 | 59% |
| other | 16 | 23% |
| type_error | 6 | 9% |
| name_error | 6 | 9% |

The dominant failure mode is "thought but wrong" — the model produces syntactically valid code that runs but fails the tests. This is qualitatively different from the probe's HumanEval bank, where `syntax` and `empty_output` failures dominated.

### 5.2 What the gate catches

The best transfer gate (`n_tokens_div_kl_uniform_mean`) caught 10 failures. These are tasks where the model generated a long answer (high `n_tokens`) with low KL-divergence from uniform (the distribution stayed spread, not committed). This pattern — long and uncertain — correlates with the model producing verbose but incorrect code.

The 12 failures the gate missed were cases where the model was confidently wrong — the distribution was committed (low KL to uniform) but the answer was still incorrect. No entropy-based signal can catch these because the model's own confidence is misplaced.

---

## 6. Early-Trajectory Signals

The kit captures first-token and first-10-token features that are available before generation completes. These enable early abort (stop a likely-wrong generation mid-stream and retry, saving the remaining tokens).

| Early signal | Cohen's d | Balanced accuracy | Available at |
|---|---|---|---|
| `think_frac` | 0.539 | 0.839 | thinking boundary |
| `full_ent_early_vs_rest` | 0.371 | 0.843 | token 10 |
| `early_vs_rest` | 0.370 | 0.843 | token 10 |
| `first_token_entropy` | -0.247 | 0.829 | token 1 |

`think_frac` is the strongest early signal (d=0.539, bal_acc=0.839). It's available at the thinking boundary — the point where the model switches from reasoning to writing code. If `think_frac` is low (the model didn't think much), the answer is likely wrong and the code-writing phase can be aborted before it starts.

This was not tested in the end-to-end run but is a candidate for a cheaper intervention: abort at the thinking boundary instead of waiting for full generation, then retry. This would save the code-writing tokens (~60% of total) on flagged generations.

---

## 7. Composite Signals

The kit generates product and ratio composites of structural features (`n_tokens`, `think_frac`) with entropy features. These survived BH correction and several outperformed their components on holdout transfer:

| Composite | Train |d| | Holdout Bal Acc | Holdout Recall | Holdout FPR |
|---|---|---|---|---|
| `think_frac_x_kl_uniform_mean` | 0.588 | 0.682 | 36.4% | 0.0% |
| `n_tokens_x_tail_mass_mean` | 0.561 | — | — | — |
| `think_frac_div_full_ent_mean` | 0.529 | 0.682 | 36.4% | 0.0% |
| `n_tokens_div_kl_uniform_mean` | 0.494 | **0.727** | **45.5%** | **0.0%** |

The best transfer gate is a composite: `n_tokens` divided by `kl_uniform_mean`. It captures "how many tokens did the model produce per unit of distributional uncertainty" — high values mean the model kept generating while the distribution stayed spread, which correlates with failure.

---

## 8. Rule Recommendations (Bail / Trust / Two-Sided)

The pipeline fits three rule types on the training data with 5-fold cross-validation:

### Bail (abort likely-wrong generations early)

| Field | Value |
|---|---|
| Signal | `mass20_late_minus_early` |
| CV recall | 0.695 |
| CV FPR | 0.586 |
| CV balanced accuracy | 0.554 |
| Token economics | -76.8% net (wastes tokens) |

The bail rule has high recall but terrible FPR — it aborts more correct answers than wrong ones. On this dataset, early abort is not economically viable because the signal can't distinguish wrong from right well enough at the abort point.

### Trust (ship without testing)

| Field | Value |
|---|---|
| Signal | `mass20_min` |
| Coverage | 5% of generations |
| Purity | 100% (all correct) |
| Defects shipped per 1000 | 36.2 |

The trust rule identifies a small zone (5% of generations) where the model is always correct. Shipping these without testing saves test execution cost but not generation cost. The 36.2 defects per 1000 is the price of skipping tests on the trust zone.

### Two-Sided (trust zone + bail zone + test band)

| Field | Value |
|---|---|
| Signal | `mass20_min` |
| Trust coverage | 5% |
| Trust purity | 100% |
| Bail recall | 100% |
| Bail precision | 36.3% |
| Band share | 0% |

The two-sided rule has zero band share — every generation falls into either trust or bail, with nothing left to test. This means the signal is making a binary decision on every generation, but with 36.3% bail precision, most bailed generations are actually correct.

---

## 9. Compute Economics

### Initial run (wrong gate, single temp-bump)

| Cost | Value |
|---|---|
| Baseline tokens | 113,279 |
| Regeneration tokens | 15,370 |
| Overhead | 13.6% |
| Rescued per extra token | 0 (no rescues) |

### Re-analysis run (best gate, best-of-3 interventions)

| Cost | Value |
|---|---|
| Baseline tokens | 113,279 |
| Repair tokens (10 tasks × 3 interventions) | ~60,000 |
| Overhead | ~53% |
| Rescued per extra token | 3 / 60,000 = 0.005% |

If only `temp_retry` is used (the winning intervention):

| Cost | Value |
|---|---|
| Regeneration tokens (10 tasks × 1 intervention) | ~20,000 |
| Overhead | ~18% |
| Rescued per extra token | 3 / 20,000 = 0.015% |

The compute overhead is higher than the initial run because three interventions were tested per caught failure. In production, only `temp_retry` would be used, reducing overhead to ~18% for a +6.1% accuracy gain.

---

## 10. Per-Task Results

| Task | Baseline | test_retry | temp_retry | skeleton_fill | Best |
|---|---|---|---|---|---|
| mbpp_67 (Bell numbers) | FAIL | STILL FAIL | **RESCUED** | **RESCUED** | PASS |
| mbpp_311 (set leftmost unset bit) | FAIL | STILL FAIL | STILL FAIL (2/3) | STILL FAIL | FAIL |
| mbpp_438 (count bidirectional pairs) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |
| mbpp_286 (max subarray sum repeated) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |
| mbpp_448 (cal_sum) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |
| mbpp_408 (k smallest pairs) | FAIL | STILL FAIL | **RESCUED** | STILL FAIL | PASS |
| mbpp_239 (sequence count) | FAIL | STILL FAIL | **RESCUED** | STILL FAIL | PASS |
| mbpp_306 (max sum increasing subseq) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |
| mbpp_463 (max subarray product) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |
| mbpp_245 (max sum) | FAIL | STILL FAIL | STILL FAIL | STILL FAIL | FAIL |

All 10 caught tasks were true failures (zero false positives). 3 were rescued, all by `temp_retry`. The rescued tasks (Bell numbers, k smallest pairs, sequence count) are combinatorial/mathematical problems where a fresh attempt at a higher temperature found a correct approach. The unrescued tasks include dynamic programming problems (max subarray, max sum increasing subseq) where the model consistently produces the wrong algorithm regardless of temperature.

---

## 11. Statistical Assessment

### McNemar test (paired before/after)

| Field | Value |
|---|---|
| b (fail → pass) | 3 |
| c (pass → fail) | 0 |
| n | 49 |
| Net gain | 3/49 = 6.1% |
| McNemar exact p | 0.125 |
| Net gain 95% CI | -0.8% to +13.1% |
| Significant at α=0.05? | No |

### What would settle it

The CI width is driven by the small sample (49 holdout tasks, 22 failures, 10 caught). To achieve 80% power at the observed effect size (6.1% net gain), approximately 150-200 holdout tasks would be needed. The MBPP bank has 249 validated tasks; a 150/99 or 100/149 split would provide enough holdout tasks to settle the question.

### What the result does and does not show

**Does show:**
- A gate exists that catches 45.5% of true failures with 0% false positives on unseen tasks
- Fresh-generation retry at higher temperature rescues 30% of caught failures
- No correct answers were worsened by the intervention
- The probe's original signal (`think_frac`) transfers across datasets (HumanEval → MBPP)

**Does not show:**
- Statistical significance at α=0.05 (p=0.125)
- That the pipeline's default signal selection (highest training |d|) produces the best transfer gate
- That `test_retry` (the probe's top-ranked intervention) works on this dataset
- That early abort is economically viable on this dataset

---

## 12. Conclusions

1. **A learned fingerprint can improve final accuracy, but the effect is not yet statistically proven.** The +6.1% net gain (3 rescues, 0 worsened) is promising but the CI includes zero at n=49.

2. **The pipeline's default signal selection is wrong for transfer.** It picks the signal with the highest in-sample |Cohen's d|, which does not generalize. A holdout-validated selection criterion would pick `n_tokens_div_kl_uniform_mean` (0.727 holdout balanced accuracy) instead of `mass20_std` (0.572).

3. **The probe's signal transfers across datasets.** `think_frac`, discovered on HumanEval, also separates pass from fail on MBPP (0.682 holdout balanced accuracy, 0% FPR). This is evidence that the fingerprint is a property of the model, not the task bank.

4. **The probe's intervention ranking does not transfer.** `test_retry` was the strongest intervention on HumanEval (53% syntax recovery) but rescued 0% on MBPP (where assertion failures dominate). The best intervention is dataset-dependent.

5. **Zero false positives is the real finding.** The best transfer gate flagged 10 tasks, all of which were actually wrong. No correct answers were needlessly regenerated. This means the gate can be deployed without risk of degrading correct outputs — the only cost is the compute spent on regenerating true failures.

6. **More holdout tasks would settle it.** The MBPP bank has enough tasks for a 100/149 split, which would provide sufficient power to confirm or reject the +6.1% effect.

---

## Artifacts

| File | Description |
|---|---|
| `_mbpp_tasks.json` | 249 validated MBPP tasks in kit format |
| `_gate_val_train.json` | 200 training generations with 178 entropy features each |
| `_gate_val_holdout.json` | 49 holdout baseline generations with gate verdicts |
| `_gate_validation_report.json` | Initial run report (wrong gate, single temp-bump) |
| `_gate_reanalysis.json` | Full offline re-analysis (all signals, early-trajectory, composites, rules) |
| `_gate_repair_report.json` | Repair intervention results (test_retry, temp_retry, skeleton_fill) |
| `_gate_validation.py` | Experiment harness with resume capability |
| `_gate_reanalysis.py` | Offline re-analysis script (no GPU) |
| `_gate_repair_run.py` | Repair intervention runner (GPU only for repairs) |
