# Ablation results — train on dataset A / test on dataset B

Rows A1–A4 correspond to Table 5 of the paper. Scores on dataset B are
mean ± std over seeds 42, 43 and 44. FNR is computed from the confusion
matrix pooled over the three seeds (see `confusion_matrices.csv`).

- Seeds: 42, 43, 44 · epochs ≤ 80 · batch 32 · patience 15 (validation F1)
- Protocol: cross-entropy · AdamW + cosine annealing · gradient clip 5.0 ·
  no data augmentation
- FAG: residual gain ∈ [0.6, 1.4] + gate-separation loss (λ = 0.1, gap = 0.15)
- A-test columns are internal development metrics and are **not reported in
  the paper**; ΔAcc(A−B) quantifies the cross-subset drop.
- Dataset B shares some underlying rotor recordings with dataset A
  (paper, section 3.1): results measure generalisation across subsets, not
  across previously unheard rotor recordings.

## Summary

| ID | Model | Params | A-test Acc | A-test F1 | B Acc | B F1 | B AUC | B FNR (%) | ΔAcc(A−B) |
|----|-------|--------|------------|-----------|-------|------|-------|-----------|-----------|
| A1 | CNN | 287,138 | 0.9919 ± 0.0059 | 0.9858 ± 0.0102 | 0.9819 ± 0.0046 | 0.9836 ± 0.0043 | 0.9962 ± 0.0015 | 2.14 | +0.0100 |
| A2 | CNN + FAG | 295,650 | 0.9964 ± 0.0034 | 0.9936 ± 0.0060 | 0.9847 ± 0.0032 | 0.9861 ± 0.0029 | 0.9938 ± 0.0018 | 2.34 | +0.0117 |
| A3 | CNN + SE | 292,514 | 0.9910 ± 0.0092 | 0.9845 ± 0.0157 | 0.9878 ± 0.0036 | 0.9891 ± 0.0032 | 0.9925 ± 0.0022 | 1.12 | +0.0031 |
| A4 | CNN + FAG + SE (DACNN) | 301,026 | 0.9937 ± 0.0056 | 0.9891 ± 0.0095 | 0.9938 ± 0.0004 | 0.9944 ± 0.0004 | 0.9959 ± 0.0016 | 0.76 | −0.0001 |

Best cross-subset accuracy: A4 (B Acc = 0.9938 ± 0.0004).

## Files

- `ablation_per_seed.csv` — per-seed scores on dataset B
- `confusion_matrices.csv` — confusion matrices summed over the three seeds
