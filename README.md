# Predicting Concrete Compressive Strength with Physics-Informed Machine Learning

A reproducible Python workflow that predicts the compressive strength of structural concrete from its mixture
design and curing age, leveraging domain-driven feature engineering, a leakage-free scikit-learn pipeline,
and a rigorous cross-validation protocol.

> **Bottom line up front:** The selected Gradient Boosting model predicts
> holdout compressive strength with RMSE = 4.36 MPa and
> R² = 0.936. It outperforms the linear regression baseline
> (RMSE = 6.83 MPa, R² = 0.816).
>
> Water-to-binder ratio and curing age are among the most
> influential predictive features, consistent with established
> concrete hydration and water-to-binder relationships.

> **Bottom Line Up Front:**
>
> **Finding:** The Gradient Boosting model predicts concrete compressive strength with a holdout MAE of 2.99 MPa, RMSE of 4.36 MPa, and R² of 0.936.
>
> **Methodology:** Selected through 5-fold cross-validation on 804 training observations and evaluated once on 201 independent holdout observations. Cross-validation RMSE (4.45 ± 0.26 MPa) closely matches holdout RMSE, indicating consistent performance under the random-split evaluation. CV RMSE was approximately 35% lower than Linear Regression (6.83 MPa) and 13% lower than Random Forest (5.01 MPa).
>
> **Validity:** This model identifies curing age, water-to-binder ratio, and water-to-cement ratio as the strongest predictive features. These relationships align with established hydration kinetics and Abrams' law.
>
> **Limitation:** Evaluation uses a single laboratory dataset and a random row-wise split. Because specimens from the same mixture design appear at multiple curing ages, performance on unfamiliar mixture designs may be lower.

---

## 1. Project Objective

Compressive strength is the primary acceptance criterion for structural concrete, traditionally measured only after standard curing intervals (typically 28 days).
A model that predicts strength from the mixture
proportions can support early screening of candidate mixes and reduce the number of physical trials.

This project answers three questions:

1. How well can strength be predicted from mixture composition and age using standard machine learning (ML) models?
2. Do physically motivated features (water/cement ratio, total binder content) enhance model interpretability and predictive fidelity?
3. Which variables most strongly drive predictions?

**Dataset.** UCI *Concrete Compressive Strength* (I-C. Yeh, 1998): 1,030 laboratory mixtures comprising seven
ingredients in kg per m³ of concrete (cement, blast-furnace slag, fly ash, water, superplasticizer, coarse
aggregate, fine aggregate), curing age (1 to 365 days), and measured compressive strength (MPa).

## 2. Physical Domain and Feature Engineering

| Feature | Definition | Physical rationale |
|---|---|---|
| `water_cement_ratio` | water / cement | **Abrams' law (1918):** strength ≈ A / B^(w/c). Fundamentally, strength is governed by capillary porosity. Excess water beyond what hydration consumes leaves capillary pores, causing strength to fall roughly exponentially as w/c rises. |
| `total_binder` | cement + slag + fly ash | The total reactive cementitious mass. Pozzolanic additions (slag, fly ash) often substitute for cement. Therefore, tracking total binder prevents underrepresenting the gel-forming capacity. |
| `water_binder_ratio` *(extra)* | water / total binder | Extends the porosity argument of Abrams' law to modern blended-cement formulations. |
| `log_age` *(extra)* | ln(age in days) | Strength gain from hydration is roughly linear in log-time over standard curing windows. This feature established parity for the linear baseline. |

**Data-quality and physical-anomaly validation protocol** (`src/features.py`):

* *Errors* (pipeline stops): Negative ingredient mass, zero or negative water, age, or strength.
* *Warnings* (reported, rows kept): Zero cement (undefined w/c values result in safe NaN, not `inf`), w/c outside 0.2 to 1.0 interval, total
  ingredient mass outside 2000 to 2700 kg/m³ (real fresh concrete is roughly 2200 to 2500 kg/m³), or strength above 150 MPa.
  Note: Slag- and fly-ash-rich mixes can exhibit unusual w/c, often falling outside of the w/c interval specified above.
* *Missing values* are reported; imputation happens inside the model pipeline (see below).
* *Exact duplicate rows* are detected **before** the split. Identical observations are detected and removed before the train/test split to prevent duplicate records from appearing in both partitions.

## 3. Modeling Pipeline and Validation Strategy

```
load + validate  →  physical checks  →  de-duplicate  →  engineer features
      →  80/20 split (random_state=42)
      →  5-fold CV on the 80% training set:  Linear Regression | Random Forest | Gradient Boosting
      →  select lowest mean CV RMSE  →  refit on full training set
      →  ONE evaluation on the 20% holdout set (RMSE, MAE, R²)  →  feature importances
```

| Design choice | Reason |
|---|---|
| Imputer (and scaler for the linear model) are **steps inside `sklearn.pipeline.Pipeline`** | They learn statistics (median, mean/std). Inside the pipeline they are re-fit on each CV training fold only (no information flows from validation or test rows). |
| Engineered features computed *outside* the pipeline | They are stateless, row-wise formulas (no learned statistics), so they cannot leak. |
| Model selected on CV only; holdout scored once | Scoring all candidates on the holdout set would turn it into a second validation set and bias the final estimate upward. |
| Identical seeded `KFold` for every model | Differences between models are paired, not an artefact of different folds. |
| No hyperparameter search | Reasonable defaults keep the comparison about model *families*. Nested CV is the natural extension. |
| Two importance measures | Impurity importance (built into trees, computed on training data, biased toward continuous features) and **permutation importance on the holdout set** (model-agnostic, measured on unseen data, reported as RMSE increase in MPa). |

Metrics: **RMSE** (MPa, penalises large errors), **MAE** (MPa, typical error), **R²** (fraction of variance explained).

## 4. Results

Environment: Python 3.9.6 | scikit-learn 1.6.1 | numpy 2.0.2 | pandas 2.3.3

Split Configuration: train = 804, test = 201

After removing 25 exact duplicate observations, 1,005 records remain. An 80/20 random split produces 804 training observations and 201 holdout observations.

### 5-fold cross-validation (training set)

| model | CV RMSE (MPa) | CV MAE (MPa) | CV R² |
| --- | --- | --- | --- |
| Gradient Boosting | 4.447 ± 0.257 | 3.044 ± 0.171 | 0.922 ± 0.009 |
| Random Forest | 5.012 ± 0.218 | 3.510 ± 0.192 | 0.901 ± 0.006 |
| Linear Regression | 6.830 ± 0.175 | 5.350 ± 0.252 | 0.816 ± 0.018 |

### Holdout test set (selected model, evaluated once)

| model | RMSE (MPa) | MAE (MPa) | R² |
| --- | --- | --- | --- |
| Gradient Boosting | 4.356 | 2.992 | 0.936 |

### Top feature importances

| feature | impurity | perm. ΔRMSE (MPa) | ± std |
| --- | --- | --- | --- |
| age | 0.1953 | 4.7549 | 0.2744 |
| water_binder_ratio | 0.2774 | 4.4996 | 0.3137 |
| log_age | 0.1733 | 4.0419 | 0.2603 |
| water_cement_ratio | 0.1007 | 3.4411 | 0.3403 |
| total_binder | 0.1405 | 2.0750 | 0.2252 |
| water | 0.0217 | 1.0795 | 0.1091 |
| cement | 0.0289 | 0.6103 | 0.1579 |
| fly_ash | 0.0132 | 0.5677 | 0.0711 |
| fine_aggregate | 0.0113 | 0.4456 | 0.1034 |
| blast_furnace_slag | 0.0128 | 0.4433 | 0.0694 |
| superplasticizer | 0.0130 | 0.2815 | 0.0744 |
| coarse_aggregate | 0.0117 | 0.2070 | 0.0505 |

### Figures

![Correlation heatmap](reports/figures/correlation_heatmap.png)
![Water-cement ratio vs strength](reports/figures/wc_ratio_vs_strength.png)
![Predicted vs actual](reports/figures/parity_plot.png)

## 5. Synthesis

1. **Non-linear models outperformed the linear model baseline.** Strength depends non-linearly on age and w/c, and on
   interactions between binder chemistry and age. A linear model cannot represent these.
2. **Generalization is stable.** The holdout RMSE (4.356) MPa closely tracks the cross-validation RMSE (4.447 MPa). This confirms that
   current performance is stable under the current random row-wise partition.
3. **The model confirms known physics.** Water/cement, water/binder ratio, and curing age are the most
   influential features, with a *negative* correlation between w/c and strength (Abrams' law) and a positive effect of
   age (continued hydration).
4. **Collinearity limits strength attribution for individual features.** Cement, water, `total_binder`, and the two ratios are mathematically
   related. The strongest interpretation of individual importance is as a *group* (the water/cement/binder family).

### Limitations

* **Optimistic split.** The same mixture design often appears at several curing ages. A random row-wise split can place sibling
  specimens on both sides, and therefore the holdout score is optimistic for predicting *new* mixes. A future grouped split by mixture would
  be a more comprehensive test.
* No hyperparameter tuning; nested cross-validation would quantify tuning gains.
* Single published laboratory study: results do not extend to field concrete, other cement types, or exposure conditions. Deployment would require re-calibration against field-grade aggregate sources and ambient curing parameters.
* Natural extensions: implementing monotonic constraints (enforcing inverse strength response to water-binder ratios), conformal uncertainty intervals, and SHAP value decomposition.

## 6. Setup and Execution

Requires Python 3.9+.

```bash
git clone https://github.com/isaiahvarghese/concrete-strength-ml.git
cd concrete-strength-ml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.train_evaluate        # full pipeline; prints README-ready tables, saves to reports/ and models/
jupyter lab notebooks/eda_and_results.ipynb             # plots and narrative
```

* The first run downloads the data through `ucimlrepo` (falling back to direct UCI URLs) and caches it in `data/raw/`.
  Later runs are offline. Use `--refresh` to re-download.
* **No network?** Download `Concrete_Data.xls` from the [UCI page](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)
  and run `python -m src.train_evaluate --data-path /path/to/Concrete_Data.xls`.
* Other options: `--keep-duplicates`, `--output-dir`, `--model-dir`. `python src/train_evaluate.py` also works.
* Runtime is on the order of a minute. Results are deterministic given the seed and library versions (printed in the console header).

### Repository layout

```
concrete-strength-ml/
├── README.md
├── requirements.txt
├── src/
│   ├── data_loader.py      # fetch (ucimlrepo → URL fallback → cache), schema normalisation, validation
│   ├── features.py         # physical-anomaly checks, w/c ratio, total binder, de-duplication
│   └── train_evaluate.py   # pipelines, 5-fold CV, holdout evaluation, feature importances, CLI
├── notebooks/
│   └── eda_and_results.ipynb
├── reports/                # generated metrics, predictions, figures
└── data/raw/               # cached dataset (git-ignored)
```

## 7. Reference

Yeh, I-C. (1998). *Modeling of strength of high-performance concrete using artificial neural networks.*
Cement and Concrete Research, 28(12), 1797-1808. Dataset: UCI Machine Learning Repository, id 165 (check the dataset page
for current license terms). Abrams, D. A. (1918). *Design of Concrete Mixtures*, Structural Materials Research Laboratory, Lewis Institute.
