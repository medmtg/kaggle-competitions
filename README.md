# Kaggle Competitions

A curated collection of end-to-end machine learning pipelines, feature engineering experiments, and tabular modeling solutions from Kaggle competitions.

## Competitions Index

| Project | Competition | Task & Metric | Key Models & Techniques | Best Validation Score |
| :--- | :--- | :--- | :--- | :---: |
| [Network Intrusion Detection](./network-intrusion-detection/) | ORBYX ML Challenge 2 *(Private)* | 7-Class Classification (`Macro F1`) | Physics reconstruction, Regime-Routed GBDTs (`LGB`, `CatBoost`, `XGBoost`), `TabICLv2`, `TabM`, `RealMLP` | `0.91036` (5-Fold OOF) |

---

## Repository Conventions

* **Self-Contained Subfolders:** Each competition lives in its own directory containing a cleaned notebook (`solution.ipynb`) and a dedicated `README.md` documenting validation strategy, feature engineering, and experiment progression.
* **No Raw Data Committed:** Competition `.csv` files and cached model artifacts are excluded via `.gitignore` to keep the repository lightweight and respect competition data rules.
