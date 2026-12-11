# Network Intrusion Detection — ORBYX ML Challenge 2

Physics-denoised, regime-routed multi-paradigm classification pipeline for imbalanced network flow telemetry, achieving **0.91036 5-Fold OOF Macro F1** and **0.89786–0.89845 Public LB**.

* **Competition:** ORBYX ML Challenge 2 *(Private Kaggle Competition)*
* **Task:** 7-Class Imbalanced Classification (`BENIGN`, `DOS`, `DDOS`, `PORT_SCAN`, `BRUTE_FORCE`, `BOT`, `WEB_BRUTE_FORCE`)
* **Evaluation Metric:** Macro F1-Score *(3 minority classes represent 4.6% of flows but 42.9% of the metric)*
* **Validation:** Locked 5-Fold Stratified CV (`seed=42`, Adversarial Validation AUC $\approx 0.50$)

---

## Key Challenges & Engineering Approach

1. **Exact Algebraic Telemetry Reconstruction:** Missingness occurs in 4 independent ~8% sensor-dropout blocks (`Flow IAT`, `Packet Max`, `Backward Length`, `Flow Rate`). Instead of blind imputation, row-wise flow conservation equations recover 100% of test missing values across 6 columns with zero error while retaining explicit dropout flags.
2. **Dual-View Physics Feature Engineering:** To cancel 3×–10× multiplicative sensor noise, the pipeline constructs two complementary feature matrices:
   * **View A (69 Features):** Reconstructed counters, TCP flag bitmasks, rounding-collapse indicators, noise-canceling timing/size ratios, and `log1p` heavy-tail transforms.
   * **View B (46 High-SNR Physics Features):** Strips redundant linear duplicates and noisy ratios while adding signed `IAT Max > Duration` anomalies, residual inter-arrival ratios, and exact noise-free directional packet-count bounds.
3. **Missing-Regime Specialist Routing:** Standard models split heavily on timing invariants and degrade sharply when `Flow IAT` drops out. Training block-masked specialists (`no_iat`, `no_pkt`, `no_bwd`, `core`) and blending via leak-free nested log-loss routing lifted GBDTs by `+0.00527` overall and lifted `TabICLv2` on IAT-dropout flows from `0.70869` to **`0.79276`**.
4. **Cross-Paradigm Ensembling & Post-Processing Audit:** Combines 4 model families (`LightGBM + CatBoost + XGBoost`, `TabICLv2`, `TabM`, and `RealMLP`) on the exact same 5 folds using strictly convex Multi-LogLoss optimization (`SLSQP` with analytic gradients). Out-of-fold post-processing audits confirmed calibrated **`Raw Argmax` (`0.91036`)** outperformed both prior-power scaling (`0.90959`) and coordinate-ascent multipliers (`0.90784`).

---

## Results Progression (Unified 5-Fold Stratified CV)

| Stage / Architecture | 5-Fold OOF Macro F1 | Gain vs. Baseline | Key Insight |
| :--- | :---: | :---: | :--- |
| 1. Base 3x GBDT (`LGB + Cat + XGB`, 69 feats) | `0.89124` | — | Strong baseline, degrades on IAT sensor dropouts |
| 2. Regime-Routed 3x GBDT Specialists | `0.89651` | `+0.00527` | Masking degraded blocks rescues dropout slices |
| 3. Deep Tabular Neural Nets (`TabM` / `RealMLP`) | `0.88402` / `0.88699` | — | Smooth-boundary architectural diversity |
| 4. `TabICLv2-32` (69-Feature View) | `0.90341` | `+0.01217` | Strong on complete flows (`0.9177`), weak on IAT dropouts (`0.7087`) |
| 5. Regime-Routed `TabICLv2-48` (46-Feat Physics) | `0.90951` | `+0.01827` | High-SNR physics + masked IAT specialist (`0.7922` on IAT dropouts) |
| **6. Final 2-Regime Convex Ensemble (`Raw Argmax`)** | **`0.91036`** | **`+0.01912`** | **Complete: `0.92019` · IAT-Dropout: `0.79220` · Fold Std: `±0.0071`** |

---

## Reproduction

> **Dataset Notice:** Because ORBYX ML Challenge 2 is a private Kaggle competition, raw CSV files are excluded from this repository.

1. Place `train.csv`, `test.csv`, and `sample_submission.csv` inside a local `./data/` directory (or run directly in a Kaggle Notebook with GPU enabled).
2. Install the required libraries:
   ```bash
   pip install numpy pandas scipy scikit-learn lightgbm xgboost catboost torch tabicl pytabkit matplotlib seaborn
   ```
3. Execute `solution.ipynb` top-to-bottom. Set `FAST_DEMO = True` for a faster smoke run, or keep `FORCE_RETRAIN = False` to reuse cached `.npy` out-of-fold predictions.
