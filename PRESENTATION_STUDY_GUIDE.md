# Used Car Price Prediction System

## Part 1. Detailed study report

### 1. Introduction

Two used cars with the same badge can have very different asking prices. A three-year-old automatic Honda City and a ten-year-old manual City belong to the same model family, yet age, power, transmission, and kilometres driven help explain why buyers see different prices. Even two cars with identical recorded specifications can differ in condition, location, and seller expectations. This project learns pricing patterns from Indian CarDekho listings and presents a rupee estimate with a range and an explanation.

The project is **supervised regression**. Each training example pairs a feature vector `x`, the recorded car specifications, with a continuous target `y`, the advertised selling price in INR. A regressor learns a function `f(x)` that predicts the target for another car. Its **residual** is the difference between the observed target and the prediction. The **generalization error** is the error on examples outside the data used to fit the model, estimated here with a held-out test set from the same dataset.

| Term | Meaning in this project |
|---|---|
| Listing price | The advertised amount stored as `selling_price`. Negotiated transaction prices are outside the dataset. |
| Odometer vs. mileage | Odometer is total kilometres driven. `mileage` is fuel efficiency, expressed in km/L by the project. |
| Displacement vs. power | Engine size in cc measures cylinder displacement. Maximum power in bhp measures rated output. Turbocharging and tuning can give similar-size engines different outputs. |
| Depreciation | Decline in value with age. A cross-sectional age curve compares different cars at one snapshot, so it mixes age with differences between cohorts and listings. |
| Price skew | Most listings cluster at lower prices, with a long expensive tail. A few luxury listings can move the mean and squared error substantially. |
| Point estimate and prediction range | The model's single price and a range assessed by how often it contains individual observed listing prices across comparable test rows. |
| Lakh and crore | ₹1 lakh = ₹1,00,000. ₹1 crore = ₹1,00,00,000. |

An estimate can support a buyer's comparison or give a seller a starting asking price. The range communicates the variation left after the model accounts for the available specifications. The application is also an academic demonstration of the full ML workflow, from data auditing and exploratory analysis through candidate selection, validation and interactive inference. [Project brief](AGENTS.md) · [Project overview](README.md) · [Original report](reports/final_report.md)

### 2. Problem Statement

**Given eleven recorded specifications for a supported used car, estimate its advertised price in Indian rupees and provide an empirically assessed range for similar listing data.** The inputs are brand, model, vehicle age, odometer, seller type, fuel, transmission, fuel efficiency, engine displacement, rated power, and seats. The target is historical listing price. The scope is the market represented by the dataset and, for the public estimator, brand/model combinations and value ranges observed in training.

A single median is a useful reference. It ignores the car. A comparable-listings search can account for brand or model and age, but the comparables become sparse as more specifications must match. A simple depreciation rule is easy to explain but assumes a common pricing curve, even where price varies with brand, performance, and usage. A regression can use several inputs at once. A linear model over the given features offers a strong baseline, while boosted trees can learn thresholds and interactions from the same rows. Only the dummy and Ridge baselines were evaluated against the final model on the same test set. Manual appraisals, other websites, and live market prices were outside that comparison.

There are two distinct sources of error. A model may miss patterns that are present in the data, which supports comparing algorithms. Some variation is invisible to every algorithm using these inputs, since the CSV has no trim, city, inspection grade, accident or service history, or completed sale price. A powerful estimator still has to generalize from the characteristics it can see. [Dataset](data/raw/cardekho_dataset.csv) · [Evaluation summary](reports/evaluation_summary.md)

### 3. Objectives

| Objective | Why it supports the problem | Evidence |
|---|---|---|
| Produce a reliable model input table | Duplicates can inflate validation scores, while invalid or inconsistent values can make rules depend on artifacts of data collection. | [Audit notebook](notebooks/01_data_audit.ipynb), [cleaning log](reports/tables/cleaning_log.csv) |
| Understand how price and inputs vary | The price distribution guides the loss scale, and group differences and interactions motivate features and model families. | [EDA notebook](notebooks/02_eda.ipynb), [findings](reports/eda_findings.md) |
| Select and tune a regressor defensibly | Comparison on shared training folds gives a fair starting point and protects the held-out partition from model selection. | [CV benchmark](reports/tables/cv_results.csv), [tuned parameters](models/best_params.json) |
| Measure accuracy and price-range coverage | Rupee error quantifies practical misses. Percentage error and segment coverage reveal when the estimate transfers poorly across price or age groups. | [Evaluation notebook](notebooks/03_model_evaluation.ipynb), [metrics](reports/tables/test_metrics.csv), [segment results](reports/tables/segment_errors.csv) |
| Make a prediction usable and explainable | Validation, a range, per-car contributions, and comparable listings help a presenter or user interpret an estimate. | [Predictor](src/carprice/predict.py), [Streamlit entry point](app/Home.py), [worked examples](reports/predictions/worked_examples.csv) |
| Support reproducibility | Central settings, split indices, pinned dependencies, saved pipelines and evidence files make it possible to reproduce and inspect the work. | [Configuration](configs/config.yaml), [split indices](data/processed/split_indices.json), [reproduction audit](reports/reproducibility_check.md) |

### 4. Methodology

#### 4.1 Architecture and responsibilities

The solution maps the eleven measurements of a car to a price using a fitted preprocessing and regression pipeline. The offline workflow builds the estimator and records its evidence. The online workflow uses the saved artifacts to price a new input.

```mermaid
flowchart LR
    A[Read-only CarDekho CSV] --> B[Audit and clean]
    B --> C[Clean listing table]
    C --> D[Descriptive EDA and Market Explorer]
    C --> E[Price-quintile 80/20 split]
    E --> F[Training partition]
    E --> G[Held-out test partition]
    F --> H[Fold-local preprocessing, CV and Optuna]
    H --> I[Refit winning pipeline and save OOF residual quantiles]
    I --> J[Saved pipeline and model card]
    F --> K[Input schema, spec defaults and comparable listings]
    J --> L[Test metrics, coverage and error segments]
    G --> L
    J --> M[Streamlit and CLI predictor]
    K --> M
    L --> N[Model Performance page]
```

| Layer | What the repository uses |
|---|---|
| Data and settings | Python 3.11 in a virtual environment, pandas and NumPy, with YAML loaded through typed settings. |
| Analysis | Jupyter for audit, EDA, and evaluation narratives. Reusable logic sits under `src/carprice`. Matplotlib and seaborn produce static plots. |
| Modeling | scikit-learn pipelines, preprocessing, and baselines. XGBoost and LightGBM implement two boosted-tree candidates. Optuna searches hyperparameters. |
| Evaluation and explainability | scikit-learn metrics and permutation importance, bootstrap and Wilson intervals, and TreeExplainer SHAP. The app uses XGBoost's native TreeSHAP contributions. |
| Delivery | Joblib stores the fitted preprocessor plus estimator. JSON records the model and input constraints. Streamlit and Plotly handle inputs and interactive plots. |

[Dependencies](requirements.txt) · [Configuration](configs/config.yaml) · [Build targets](tasks.py) · [Model card](models/model_card.json)

#### 4.2 Audit and cleaning

The raw CSV has **15,411 rows and 14 columns**. Its schema audit found **zero nulls**. That still leaves invalid seats, anomalous odometers, and questionable fuel labels. The clean table has **15,244 rows and 13 columns** after dropping two identifier columns and adding one odometer audit flag. The split files add `log_selling_price` for analysis alongside the original target. The raw table remains the source of record.

| Step | What the implementation did | Why and what to defend |
|---|---|---|
| Schema check | Checked expected fields, dtypes and nulls and checked cleaned ranges for the physical inputs and price. | Fast failure keeps parsing or invalid values from silently corrupting the pipeline. Logical audit flags such as unusual mileage are a separate judgment. |
| Strip identifiers | Dropped the exported row index and `car_name`. The audit matched every name to brand plus model. | The index distinguishes records artificially. The name repeats information retained in the model inputs. |
| Normalize categories | Trimmed whitespace and applied title case, affecting 3,344 rows. | Prevents case and whitespace variants from splitting one category into several. The distinct brand count changed from 32 raw to 31 clean. |
| Exact row deduplication | Kept the first exact duplicate after removing identifiers and normalizing text. Removed 167 rows, about 1.08%. The equality check includes price. | A repeated record can appear on both sides of a random split. The audit also identified 2,148 rows under its identical-specs/different-price check. They were retained because equal recorded inputs can have different asking prices. |
| Repair seats | Replaced two zero-seat entries, Honda City and Nissan Kicks, using the modal valid seat count within brand/model, with a five-seat fallback. The decision log records five for both repairs. | Zero is physically inappropriate here. A specification-based repair preserves the listings. The mode is a documented whole-dataset preprocessing exception. |
| Repair fuel | Recoded four Electric-labeled Camry hybrid rows to Petrol following the audit. | This is a dataset-specific classification of those records. It also means the fitted app has no separate hybrid or pure-EV valuation. |
| Limit odometer leverage | Capped 12 entries above 5,00,000 km and wrote `km_was_capped`. | Retains observations while limiting leverage. The model sees the capped odometer, and the audit flag stays outside selected model columns. |
| Keep genuine extremes | Kept high-priced listings and flagged plausible but unusual values during the audit. | A high price can be valid. Removing the luxury tail would change the market the project claims to cover. |

The cleaning log records rule-by-rule row counts. The configured guard stops a drop above 2%. The 18 repaired values in the derived evidence count refer to seat, fuel and odometer repair events. [Schema audit](reports/tables/audit_schema.csv) · [Duplicate audit](reports/tables/audit_duplicates.csv) · [Logical checks](reports/tables/audit_logical_checks.csv) · [Cleaning log](reports/tables/cleaning_log.csv) · [Cleaning implementation](src/carprice/data.py) · [Decisions D-003–D-008 and D-022](decisions.md#d-022)

#### 4.3 Split, leakage controls, and the target

1. Bin cleaned prices into five quantile strata for the outer 80/20 split with seed 42. Save **12,195 training** and **3,049 test** rows plus the original cleaned-row indices. The strata guide assignment, preserving the price distribution approximately. The fold split inside training is **shuffled five-fold KFold**, a separate procedure.
2. For each CV fold, fit the preprocessor and regressor on the four fold-training parts, then transform and score the validation part. An **out-of-fold (OOF)** prediction is made by a model that excluded that row during fitting.
3. Select features and hyperparameters with training CV. Refit the final pipeline on the full training partition. Compute held-out metrics on the fixed test rows after selection. The test partition also supports post-selection diagnostics.
4. Keep both price columns out of `X`. During benchmarking, fit on `z = ln(1 + y)`. The saved `TransformedTargetRegressor` handles this internally and returns `price_hat = exp(z_hat) − 1` at inference.

Why logs? A miss from ₹5 lakh to ₹6 lakh is a 20% overshoot. A miss from ₹25 lakh to ₹26 lakh is 4%, despite the same rupee gap. For large positive prices, the log error approximates the log price ratio, so the objective pays more attention to relative misses across segments than raw squared error would. Skewness fell from **10.11** for cleaned prices to **0.56** for cleaned log prices. Back-transformed log predictions have a geometric-scale interpretation and are not guaranteed to estimate the conditional arithmetic mean in rupees. There is no separate retransformation bias adjustment in the saved pipeline.

The strict leakage boundary is around **fitted model preprocessing and selection**. The descriptive EDA sees the full cleaned snapshot. Seat repair uses full-data brand/model modes for two rows without prices, and the fixed luxury-brand list can be discussed as a domain choice informed by familiarity with the market. The full-data price-derived tier mapping stays in reporting and the GUI. Remaining identical-spec listings may cross the split because rows are randomized. A grouped split by reliable vehicle identity, or a time split on later listings, would test harder forms of generalization. The dataset has no reliable vehicle or listing timestamp field for those tests. [Split and feature code](src/carprice/features.py) · [Training code](src/carprice/train.py) · [D-022 leakage assessment](decisions.md#d-022) · [Derived figures](reports/tables/report_key_figures.csv)

#### 4.4 Feature engineering and preprocessing

| Input block | Transformation | Why |
|---|---|---|
| Six numeric inputs | Median imputation. The linear and KNN preprocessing branch also uses standardization, `(x − mean) / standard_deviation`, fitted on fold-training rows. | Median imputation is a pipeline safeguard. Comparable scales help penalized linear models and distance calculations. Tree decisions can use thresholds in the original units. |
| Four low-cardinality categories | For brand, fuel, seller and transmission, group levels appearing fewer than 20 times in the fitting partition into Other, then one-hot encode. The one-hot stage ignores unmatched levels. | Reduces unstable category splits and avoids an invented numerical ordering between category names. |
| Model name | Fit a smoothed continuous `TargetEncoder` with its own shuffled five-fold cross-fitting on the log target. | Compresses a high-cardinality feature into one column while letting model families with different typical values stay distinguishable. |
| Extra audit data | `ColumnTransformer(remainder="drop")` passes the chosen columns onward. | A field listed in the training frame, such as `km_was_capped`, can still be absent from the fitted tree inputs. |

Target encoding is like replacing a car-model label with an estimate of that model's typical log price. Conceptually, `TE(c) = (n_c × category_mean + m × global_mean) / (n_c + m)`, a blend of the category and global means. Here sklearn learns smoothing with `smooth="auto"`, so the smoothing weight `m` is illustrative. For training, the encoder calculates each row's value from other inner folds, preventing a one-row category from simply repeating its own price. For the outer validation fold and inference, it uses mappings fitted from the whole relevant training partition. Unseen model names would fall back internally to an overall mean, while the public predictor rejects unsupported brand/model pairs.

| Engineered feature | Exact rule | Interpretation |
|---|---|---|
| `km_per_year` | `km_driven / max(vehicle_age, 1)` | Usage intensity with a safe denominator for age zero. |
| `power_per_litre` | `max_power / max(engine / 1000, 0.5)` | Rated output per litre, a rough measure of performance density. |
| `is_luxury_brand` | Membership in the configured list of luxury makes. | A fixed binary marque indicator. The separate multi-level brand tier is for reporting. |
| `age_x_power` | `vehicle_age * max_power` | Exposes different combined age/power patterns to the model. |

The Ridge feature screen kept a candidate if it improved training CV log RMSE by at least **0.0001**. The largest individual gain came from age × power, from **0.2020** to **0.1925**. All kept features together scored **0.1903** in that screen. Log odometer replacement and power × automatic missed the threshold. The retained model encoding is supported by a separate comparison. Target encoding beat the one-hot alternative for tuned XGBoost (**0.1654 vs. 0.1673**), while one-hot won for the Ridge probe (**0.1895 vs. 0.2020**). Those Ridge probe values use a different feature setup from the final test baseline. [Feature code](src/carprice/features.py) · [Feature screen](reports/tables/feature_checks.csv) · [Encoder comparison](reports/tables/encoder_comparison.csv)

#### 4.5 Candidate models, tuning, and final fit

The untuned benchmark uses the same five training folds throughout. Lower log RMSE is better. The values are mean fold scores, with configurations defined in the YAML.

| Candidate | How it works and what it tests | Untuned CV log RMSE |
|---|---|---:|
| Histogram gradient boosting | Bins feature values before searching for tree splits and adds trees sequentially. A fast nonlinear sklearn option. | 0.1667 |
| XGBoost | Adds regularized trees using loss gradients and curvature. Models nonlinear combinations of age, specification and model identity. | 0.1668 |
| LightGBM | Histogram-based boosting that typically grows the leaf with the highest available gain. | 0.1678 |
| Random forest | Averages many randomized trees. Bagging and feature randomness reduce variance relative to a single tree. | 0.1745 |
| Linear regression | Fits a weighted sum of the encoded and engineered inputs on the log target. Tests whether an additive model is sufficient. | 0.1903 |
| Ridge | Adds a squared coefficient penalty to the linear loss. Shrinks unstable coefficients in correlated variables. | 0.1903 |
| Lasso | Adds an absolute coefficient penalty. It can push some coefficients to zero. | 0.1905 |
| K-nearest neighbours | Predicts from nearby training cars in transformed feature space, with distance weighting. Mixed feature scales and categories make closeness harder to define. | 0.1955 |
| Single decision tree | Recursively partitions the feature space. Easy to illustrate, with higher variance and abrupt thresholds. | 0.2004 |
| Median dummy | Predicts one training median on the log scale for every car. Establishes the value of looking at specifications. | 0.6921 |

**Boosting intuition.** Start with a simple estimate. The first tree can capture broad price differences such as economy versus expensive models. Later trees add corrections where the current ensemble still misses. A schematic update is `F_t(x) = F_(t−1)(x) + η × h_t(x)`, where `h_t` is the new tree and `η` is the learning rate. For squared error, the negative gradient has the direction of the residual. XGBoost uses both first- and second-order derivatives to score corrections, and regularizes leaf weights. L1 penalizes absolute weights and L2 penalizes squared weights. Tree depth bounds interaction complexity. Row and column subsampling let different trees fit on different subsets. The candidate benchmark shows that all three boosters were competitive on this dataset.

**Optuna tuning.** A seeded TPE sampler used previous trials to propose parameter settings whose scores looked promising. The implementation prepares feature matrices once per CV fold by fitting on that fold's training rows. The matrices can be reused because the search varies estimator settings. The saved logs show **35 completed trials per family** for histogram boosting, XGBoost and LightGBM. The configured timeout was one hour per study. Tuning minimized the mean fold log RMSE. The winner was **XGBoost, 0.1654**, compared with **0.1660** for each of the other two after rounding. The gap is small. The winning fit used **200 trees**, **depth 6**, **learning rate ≈ 0.0501**, **min child weight 3**, row subsampling **≈ 0.864**, column subsampling **≈ 0.675**, and small L1/L2 penalties (**≈ 0.00449** and **≈ 0.00339**). The project also refitted and saved a Ridge baseline with alpha 1.

The tuning objective averages fold RMSE values. The model card's OOF score is computed by combining all OOF residuals and taking one RMSE. Both round to 0.1654 for the winner here. The CV folds were reused during model selection, so the chosen CV score can benefit from selection. The independent test result is the stronger check. [CV table](reports/tables/cv_results.csv) · [Candidate rationale](reports/tables/model_candidates.csv) · [Trial history](reports/tables/tuning_trials_xgboost.csv) · [Best parameters](models/best_params.json) · [Training code](src/carprice/train.py)

#### 4.6 Price range and metric definitions

For every training row, the tuned family produces an OOF log estimate. The project computes `r_i = ln(1 + actual_i) − predicted_log_i`, then saves the 10th and 90th empirical percentiles, **−0.1903 and +0.1915**. At the point estimate (hat y) the bounds are

```text
z_hat = log1p(y_hat)
lower = expm1(z_hat - 0.1903)
upper = expm1(z_hat + 0.1915)
```

The central residual mass between those percentiles motivates the **nominal 80%** range. With a hypothetical ₹5,00,000 estimate, the band would be about ₹4.13–₹6.06 lakh. Because the log shifts are constant, the range is roughly constant in proportional width and wider in rupees for higher prices. It is asymmetric in rupees. The method requires no normality assumption. Its empirical coverage is a property of a group of exchangeable or similar future listings and may change by age, price or market period. The project uses OOF residuals after choosing parameters, with no separate untouched calibration partition or formal finite-sample conformal guarantee. [Model card](models/model_card.json) · [Predictor code](src/carprice/predict.py) · [D-020](decisions.md#d-020)

For `n` test listings and errors `e_i = predicted_i − actual_i`, the following measures answer different questions.

| Metric | Definition and interpretation |
|---|---|
| MAE | Mean of `abs(error)`. Typical in the arithmetic-average sense, in rupees. |
| RMSE | Square root of the mean squared error. More sensitive to big misses than MAE. Use log residuals for log RMSE. |
| R² | `1 - SSE / SST`, where SST is variation about the evaluation target mean on the relevant scale. A constant predictor can have negative R². R² is not a percentage of correct prices. |
| Adjusted R² | `1 - (1 - R²)(n - 1)/(n - p - 1)` with `p` from estimator input width. A descriptive supplement here. Feature count does not capture the effective complexity of a boosted ensemble. |
| MAPE and MdAPE | Mean and median of `100 * abs(error) / actual`. The median resists unusually large percentages. Small denominators make MAPE sensitive to cheap cars. |
| Within 10% or 20% | Fraction satisfying `abs(error) / actual <= threshold`. For ₹5 lakh, within 10% means a prediction between ₹4.5 and ₹5.5 lakh. |
| Median signed % error | Median of `100 * (predicted - actual) / actual`. Negative indicates typical underprediction. The log residual used for range construction has the opposite sign convention. |
| Interval coverage | Fraction whose actual price lies between the predicted bounds. Coverage and width should both be discussed because a very wide interval can cover almost everything. |

Bootstrap intervals use 1,000 seeded resamples of test rows with replacement to quantify sampling variability in metrics. The final-versus-Ridge interval is paired, preserving both predictions for each sampled car. The overall coverage interval uses the Wilson binomial method on interval successes. These intervals describe metric uncertainty given this sample and model. They do not quantify year-to-year market drift or retraining variation. [Evaluation code](src/carprice/evaluate.py) · [Bootstrap intervals](reports/tables/bootstrap_ci.csv) · [Interval coverage](reports/tables/interval_coverage.csv)

#### 4.7 Inference, architecture of the GUI, and explanatory tools

```text
OFFLINE
audit -> clean -> split into train and test
screen features and benchmark estimators on train folds
tune boosters using cached, fold-local feature matrices
fit winning pipeline on all train rows
derive OOF residual quantiles and save pipeline, model card and schema
score the held-out rows and save metrics, explanations and segment reports

ONLINE
normalize the inputs and collect validation errors
transform the validated row with the saved preprocessing steps
predict log price and invert to rupees
apply saved log-residual quantiles and generate any cautions
show the estimate, range, explanations and comparable listings
```

The public schema was derived from training data. It validates the brand/model combination, fuel/transmission/seller categories, numeric finiteness, integer fields, observed seat counts, and numeric ranges. For example, it accepts age 0–29 years and odometers 100–5,00,000 km at the predictor level, while the GUI age slider is capped at 20. Cautions cover age of at least nine years, high values or luxury makes, and thin training support. A caution still allows an estimate for a valid car. Batch input can score valid CSV rows while returning problems for invalid rows. The app caches the predictor with `st.cache_resource` and tables with `st.cache_data`.

| Current screen or tool | What it does |
|---|---|
| Home and Price estimator | The showroom leads into the same estimator available as its own page. Choose a brand to restrict the model list. Training-derived modes prefill typical specifications. Edit the fields for the exact car, then estimate. The batch tab accepts a CSV and supports downloading results. |
| Why this price | XGBoost's native TreeSHAP gives local contributions for engineered and encoded inputs. The app groups encoded columns, selects the largest effects, and converts each `φ` to `100 × expm1(φ)`. |
| Similar listings and Compare | Similar listings look for the same brand/model within ±1 year and summarize the middle half of prices if there are at least 10 training listings, with a same-brand fallback. Compare uses a same-brand, same-age peer median. Both provide market context alongside the model range. |
| What if | Sweeps a chosen input while holding other original fields fixed. Engineered inputs recompute, so changing age also changes annual kilometres and age × power. |
| Market explorer | Filters the full cleaned snapshot for descriptive charts, including observations that also belong to the held-out partition. |
| Model performance and Compare the algorithms | Shows saved test evidence. A linked subpage shows the ten-model untuned CV benchmark in the wheel and table, with the tuned winner's scores reported separately. |
| About and data | Explains provenance, data corrections, modeling approach, and limitations. |

For SHAP, think of a baseline log prediction plus credits and debits. The base value plus **all** contributions equals the prediction on the log scale. On the original scale, each contribution multiplies price-plus-one by `exp(φ)`. Displayed percentages are therefore multiplicative and the shown top factors omit the smaller contributions. A contribution can exceed 100% and still be valid. These are attributions for the fitted model, so correlated inputs can share credit and none should be read as an intervention effect.

[App entry point](app/Home.py) · [Estimator](app/estimator.py) · [Input schema](models/input_schema.json) · [Explanations and comparables](src/carprice/insights.py) · [Algorithm comparison page](app/pages/4_compare_algorithms.py)

### 5. Results and Discussion

#### 5.1 Exploratory analysis and what it changed

| Level | Result | Interpretation and consequence |
|---|---|---|
| Univariate | Median listing price **₹5.59 lakh**, mean **₹7.75 lakh**, upper quartile **₹8.25 lakh**, maximum **₹3.95 crore**. Median age **6 years**, median odometer **50,000 km**. | A high mean relative to the median signals an expensive tail. The paired raw/log histograms make the reason for log training visible. |
| Univariate | Maruti and Hyundai make up **51.73%** of clean rows. There are **31 brands**, **120 model names**, and **13 brands below 30 listings** by the EDA reporting definition. About **79.34%** are manuals and **83.76%** have five seats. | A random test set largely reflects mainstream inventory. Rare subgroups need counts alongside any error rate. |
| Bivariate | Spearman price correlation is **+0.72** for power, **+0.64** for displacement, **−0.48** for age, and **−0.17** for kilometres. Age and kilometres have **+0.58** rank correlation. | More powerful cars tend to list higher and older cars lower. Odometer alone is weaker, partly because its variation overlaps with age. Scatter plots with binned medians expose changing slopes that a single correlation hides. |
| Bivariate | Median automatic **₹10.50 lakh** versus manual **₹5.00 lakh**. Median diesel **₹7.00 lakh** versus petrol **₹4.60 lakh**. Dealer **₹5.90 lakh** versus individual **₹5.10 lakh**. | Different groups contain different mixtures of models, ages and power. A raw median gap measures association with the category. |
| Bivariate | Seven-seat cars had a median price of **₹8.75 lakh** versus **₹5.25 lakh** for five seats. | Seats can stand in for body style. Two-seat cars include sports models and have a much smaller sample, so their median is fragile. |
| Multivariate | Within the four power quartiles, automatic medians still exceed manual medians. In the lowest bin they are **₹4.495 lakh vs. ₹3.40 lakh**, in the highest **₹16.50 lakh vs. ₹8.75 lakh**. Each Mann–Whitney test reports **p < 0.001**, with rank-biserial effects about **0.26–0.61**. | Binning addresses one confounder coarsely. The remaining gap can still reflect brand, trim and other factors. The p-value addresses evidence against the null hypothesis. Effect size describes the separation between groups. |
| Multivariate | Fuel-by-age facets show diesel listing above petrol, and the three-fuel Kruskal–Wallis test reports **H = 2527.5**, **p < 0.001**. Engine and power have Pearson **r = 0.81**, with VIF **6.41** and **4.56**, respectively. | A significant Kruskal–Wallis result says at least one group distribution differs. Collinearity makes linear coefficients harder to attribute individually and supports regularization and careful interpretation of importance. |
| Multivariate | Cross-sectional depreciation fits across the five most common brands give annual decreases from **9.39%** for Mahindra to **12.89%** for Hyundai. | Brand-specific curves motivate nonlinear and interaction-capable models. These fitted patterns do not measure the future depreciation of the same car. |

Pearson correlation measures linear association. Spearman applies Pearson to ranks and captures monotonic association even where slopes change. **VIF** is `1 / (1 - R²_j)`, where `R²_j` comes from predicting numeric feature `j` from the other numeric inputs. A large VIF means much of that feature's variation is shared. Ridge reduces the instability of the corresponding coefficients. Trees can still use correlated predictors effectively, though the predictors may substitute for one another and complicate importance.

Open the price/log histogram first, then the power/transmission interaction, and finish with the heatmap. Describe what varies in each plot, the pattern, and one limitation. [EDA narrative and supporting tables](reports/eda_findings.md) · [Raw/log price distributions](reports/figures/eda_01_selling_price_raw_vs_log.png) · [Power and transmission](reports/figures/eda_24_interaction_power_transmission.png) · [Correlation heatmaps](reports/figures/eda_23_correlation_heatmaps.png) · [Rank tests](reports/tables/eda_hypothesis_tests.csv) · [VIF table](reports/tables/eda_vif_summary.csv)

![The log transform compresses the long upper tail of CarDekho listing prices.](reports/figures/eda_01_selling_price_raw_vs_log.png)

#### 5.2 Held-out accuracy versus the baselines

All columns below use the same **3,049 held-out rows**. The dummy learns a constant training median on the log scale. Ridge is the regularized linear benchmark.

| Test metric | Tuned XGBoost | Ridge | Dummy |
|---|---:|---:|---:|
| MAE in INR | ₹94,648 | ₹1,15,850 | ₹3,85,255 |
| RMSE in INR | ₹2,02,801 | ₹2,66,575 | ₹8,07,416 |
| R² in INR | 0.9328 | 0.8839 | −0.0654 |
| Log MAE | 0.1247 | 0.1457 | 0.5016 |
| Log RMSE | 0.1648 | 0.1881 | 0.6732 |
| Log R² | 0.9399 | 0.9216 | −0.0036 |
| MAPE | 12.70% | 14.86% | 53.67% |
| Median absolute percentage error | 9.75% | 12.04% | 37.08% |
| Within 10% of listed price | 50.97% | 42.93% | 14.43% |
| Within 20% of listed price | 82.09% | 75.11% | 29.94% |
| Median signed percentage error | −0.34% | −0.65% | +1.08% |

- **Value added.** Compared with Ridge, rupee MAE is **18.30% lower**, test log RMSE is **12.39% lower**, and the share within 10% rises by **8.04 percentage points**. The paired bootstrap 95% interval for the rupee MAE improvement is **₹14,851 to ₹28,252**. Subtracting the rounded headline MAEs gives ₹21,202. The saved bootstrap table's ₹21,250 is the average of the resampled differences.
- **Typical error versus large misses.** The median percentage error is about a tenth, and about half the rows are within 10%. RMSE is more than double MAE in rupees, consistent with a concentration of large misses. The 95% bootstrap interval for MAE is **₹88,440 to ₹1,01,444** and for within 10% is **49.23% to 52.71%**.
- **Generalization evidence.** In-sample log RMSE **0.1387**, training OOF **0.1654**, and test **0.1648**. The tighter fit on training is expected. Test and OOF are close for this split, which argues against a large additional test penalty here. It says little about performance on a later market or a new geography.
- **How to read the charts.** In predicted-versus-actual, the diagonal is perfect agreement. Distance from it indicates error. The residual-vs-fit chart asks whether residuals center around zero or form patterns across price. The log Q–Q plot compares residual quantiles to a normal reference. Its tail deviations agree with measured excess kurtosis **1.875**. The near-zero overall median signed percentage error can coexist with segment bias.

[Test metrics](reports/tables/test_metrics.csv) · [Derived comparisons](reports/tables/report_key_figures.csv) · [Bootstrap results](reports/tables/bootstrap_ci.csv) · [Train versus test](reports/tables/train_vs_test.csv) · [Predicted versus actual](reports/figures/eval_01_predicted_vs_actual.png) · [Residual chart](reports/figures/eval_02_residuals_vs_predicted.png) · [Q–Q plot](reports/figures/eval_03_residual_qq.png)

#### 5.3 Calibration, weak segments, and material errors

The nominal 80% range contained **2,438 of 3,049 prices (79.96%)**. The Wilson 95% interval is **78.50–81.34%**. **10.07%** of listings fell below the range and **9.97%** above. The median width was **38.44% of the predicted price**. Overall coverage is close to nominal and misses on either side balance. The table shows why this must be qualified by subgroup.

| Test segment | Rows | Within 10% | Median absolute % error | Range coverage |
|---|---:|---:|---:|---:|
| Age 0–2 years | 265 | 61.89% | 7.66% | 92.45% |
| Age 9–11 years | 451 | 33.92% | 14.39% | 65.41% |
| Age 12+ years | 168 | 32.74% | 18.90% | 52.38% |
| BMW | 76 | 34.21% | 14.94% | 68.42% |
| Cheapest training-defined quintile | 650 | 39.23% | 12.96% | 68.92% |
| Above ₹20 lakh | 136 | 41.18% | 12.18% | 71.32% |
| ₹20 lakh or below | 2,913 | 51.42% | 9.68% | 80.36% |
| LPG | 11 | 27.27% | 24.31% | 45.45% |

The published worst-segment ranking requires **at least 30 test rows**. LPG still appears in the table but has too few rows for the ranking. Older cars have more room for unrecorded differences in repairs and condition. The cheapest quintile was typically overpredicted (**+7.26%** signed error) and the above-₹20-lakh group underpredicted (**−5.76%**). Pull toward typical observations is a plausible explanation. Richer vehicle data would be needed to investigate the causes directly. The 20 largest rupee misses accounted for **12.04%** of total absolute rupee error and **0.66%** of test rows. Eighteen were luxury marques and 17 had listed above ₹20 lakh. The segment chart is useful for showing how averages hide variation.

[Coverage table](reports/tables/interval_coverage.csv) · [Segment metrics](reports/tables/segment_errors.csv) · [Segment chart](reports/figures/eval_05_segment_within10.png) · [Largest errors](reports/tables/top_errors.csv) · [Error concentration](reports/tables/top_error_patterns.csv)

![The share of estimates within 10% of actual price varies across test segments.](reports/figures/eval_05_segment_within10.png)

#### 5.4 What the model uses

Permutation importance shuffles one original input across rows while keeping the fitted model fixed, then measures how much prediction quality drops. The largest increases in test log RMSE were **age +0.2854**, **model +0.2788** and **maximum power +0.1170**. If ranked by increase in rupee MAE, model leads age. Importance depends on the score and on how shuffling breaks dependencies. For example, a randomly shuffled model name can be inconsistent with brand and power. The zero importance of the cap flag agrees with the pipeline's dropping it.

The TreeExplainer SHAP analysis on a seeded sample of up to 2,000 test rows gives **model 30.41%**, **age 20.35%**, **power 12.78%**, and **engine 8.16%** of the sum of mean absolute contributions. These shares describe the size of contributions on the log scale across the sample. A SHAP beeswarm places features by average absolute impact, shows direction along the horizontal axis, and uses color for value. Raw transmission groups differ strongly in EDA, yet conditional model attribution to transmission accounts for **5.15%** of SHAP importance. That is consistent with the model also using power, model, and engine size. The different rankings answer different questions.

[Permutation table](reports/tables/permutation_importance.csv) · [SHAP importance table](reports/tables/shap_importance.csv) · [SHAP summary plot](reports/figures/shap_01_summary.png) · [Explainability code](src/carprice/evaluate.py)

#### 5.5 Worked examples and demo interpretation

| Test car | Listed | Estimated | Range | Signed error |
|---|---:|---:|---:|---:|
| Honda City, 3 years, automatic petrol | ₹11,50,000 | ₹10,72,861 | ₹8,86,946–₹12,99,304 | −6.71% |
| Maruti Eeco, 8 years, CNG | ₹3,25,000 | ₹2,98,398 | ₹2,46,689–₹3,61,380 | −8.19% |
| Hyundai Santro, 13 years | ₹1,20,000 | ₹1,42,660 | ₹1,17,938–₹1,72,770 | +18.88% |
| Volkswagen Polo, 3 years, 189 bhp | ₹8,75,000 | ₹21,47,143 | ₹17,75,067–₹26,00,329 | +145.39% |

The City illustrates a modest miss within the empirical range. The older Santro also lands inside its range, yet its fairly large percentage error is consistent with weaker segment performance. The Polo's estimate misses even the displayed range. Its unusually high reported power for a Polo is a model driver. A variant difference, data error, or condition could explain the unusual listing, and the dataset cannot settle which. This row illustrates why validation of numerical ranges and model consistency still leaves uncertainty about the specific car.

The Swift Dzire what-if grid at 10,000 km gives **₹7,66,034 at age 1**, **₹7,77,892 at age 2**, and **₹3,12,029 at age 12**. The long-run drop agrees with the EDA. The small early rise shows that the learned curve has no enforced monotonicity. Sweeping a field gives model sensitivity on synthetic inputs. A car cannot literally age while accumulating exactly the same kilometres in every scenario. [Worked examples](reports/predictions/worked_examples.csv) · [Demo fields](reports/demo_script.md) · [What-if grid](reports/predictions/whatif_age_km.csv) · [What-if plot](reports/figures/whatif_age_km.png)

#### 5.6 Reproducibility, speed, and discrepancies to know

- **Timing scope.** The saved predictor benchmark reports a warmed single-car median of **20.508–24.887 ms** and p95 of **27.586–33.704 ms** across the best/worst recorded runs. Predictor load took **0.335–0.419 s** and library imports **3.413–8.766 s**, measured separately. The single-car benchmark does not include browser rendering, app startup, or the full comparison/explanation interaction. A presenter can say steady-state inference was measured in tens of milliseconds on the benchmark hardware. [Timing table](reports/tables/predictor_timing.csv)
- **Reproducibility.** The Phase 8 audit reports 187 passing tests in its final fresh-clone check and documents fixes to cross-platform tooling and artifact stability. It reports an initial 99/102 artifact match, with no numeric difference in the matching tables, and explains the remaining artifacts. These are historical checks. The current app adds showroom and algorithm-comparison screens after that phase. [Reproduction audit](reports/reproducibility_check.md) · [Decision log updates](decisions.md)
- **Full clean data vs. training.** D-030's prose uses 30 brands and 119 models when describing cleaned data. Those numbers are the **training** counts. The derived table lists **31 brands and 120 model names** in the full clean set. [Dataset scope figures](reports/tables/report_key_figures.csv) · [D-030](decisions.md#d-030)
- **Evaluation scope vs. input eligibility.** The offline test scores all held-out rows, including one Mercedes-AMG C whose make is absent from the inferred training schema. The public app refuses that pair. Keep the published denominator of 3,049 for headline metrics and explain the distinction if asked. [Prediction export](reports/predictions/test_predictions.csv) · [Input validation decision](decisions.md#d-030)
- **“Worst” depends on the metric.** The worked examples and older demo call the Polo the worst prediction. It has the largest **percentage** miss in the selection, **145.39%**. The largest **rupee** miss is the Mercedes-AMG C, **₹35,88,363**. [Worked examples](reports/predictions/worked_examples.csv) · [Top absolute rupee errors](reports/tables/top_errors.csv)
- **Metrics and inference language.** Some narrative passages say the close CV/test result proves absence of overfitting, or attribute misses to condition. The measured evidence is a small observed CV/test gap and larger misses in certain segments. Condition, trim, city and listing quality are explanations to investigate. [Evaluation narrative](reports/evaluation_summary.md) · [Error segments](reports/tables/segment_errors.csv)
- **The demo script reflects an earlier UI.** It remains useful for exact input specifications. Current routing includes Home and the linked Compare the algorithms page. The Compare panel looks up the same brand and age, and its chart is separate from the model-level similar-listings range. [Demo script](reports/demo_script.md) · [Current routing](app/Home.py) · [Estimator](app/estimator.py)

### 6. Conclusion

The project delivers a working academic pricing workflow for Indian used-car listings. Its evidence covers schema and cleaning decisions, all three levels of EDA, a common-fold comparison of ten candidate regressors, tuning of three boosted ensembles, held-out evaluation against two baselines, and an interactive estimator. Tuned XGBoost achieved **₹94,648 MAE**, **9.75% median absolute percentage error**, and **79.96% overall coverage** for its nominal 80% range. The test results support use as a first estimate for listings broadly similar to the training market, with visible caution for old, rare or expensive cars.

The most valuable extensions address limitations demonstrated in the results. Capture trim, location, condition, mileage conventions across fuels, ownership or service history, and a listing date. For transaction appraisal, collect actual closing prices. Validate on a later snapshot, and where reliable vehicle IDs exist, use grouped validation to keep repeated vehicles together. Use independent calibration data and compare age- or price-dependent intervals with the current global residual method. Quantile models or conformalized quantile regression could adapt width to the car and support formal marginal coverage under stated assumptions. Evaluate conditional coverage explicitly because even marginal guarantees can leave weak groups. If consistent depreciation behavior is required in the interface, test monotonic constraints against held-out accuracy and ensure the engineered age and odometer interactions do not undermine the intended behavior.

[Project requirement traceability](reports/requirements_traceability.md) · [Limitations and scope decisions](decisions.md#d-042) · [Original report and future work](reports/final_report.md#limitations-ethical-considerations-and-future-work)

## Part 2. Presentation preparation

### Concepts to be able to explain from memory

| Concept | One-sentence explanation |
|---|---|
| Supervised regression | Learn a prediction for a numeric outcome by comparing predictions with known labels in training data. |
| Right skew and log loss | Extreme expensive prices stretch the raw scale. Logging compresses prices and makes errors closer to proportional. |
| Hold-out vs. CV vs. OOF | Hold-out tests the chosen model. CV selects settings within training. OOF predictions score every training row using a fold fit that excluded it. |
| Pipeline | The saved sequence that applies the same fitted preprocessing followed by prediction, on every input. |
| Cross-fitted target encoding | Approximate a category's expected log price using other rows for each training encoding and smoothing toward the overall mean. |
| Bagging vs. boosting | A forest averages randomized trees. Boosting adds trees in sequence to correct the ensemble's current errors. |
| Hyperparameter vs. parameter | Tree depth and learning rate are chosen settings. Split thresholds and leaf scores are learned in fitting. |
| Calibration vs. sharpness | Coverage measures how often the range contains actual prices. Width measures how informative the range is. |
| Permutation importance vs. SHAP | Shuffling measures the score lost when an input is disrupted. SHAP attributes a fitted prediction to inputs relative to a baseline. |
| Statistical association vs. causation | A correlation, significance test, or model sensitivity can reflect other differences between the cars being compared. |

### Evaluator questions and suggested answers

#### Fundamentals and data

1. **What exactly does the system predict, and who might use it?**
   It predicts the advertised CarDekho selling-price field in ₹ for a supported set of vehicle details. A buyer can use it to contextualize a listing and a seller can use it as an initial price reference. Closing prices and physical inspection grades were never observed, so neither can be inferred directly from the model's test results.

2. **Why is it regression rather than classification?**
   Price varies continuously. Regression preserves differences such as ₹5.0 lakh versus ₹5.4 lakh, even if the cars occupy the same budget band. Quintiles appear in sampling and evaluation as groups. The model still predicts one numerical amount.

3. **What makes a duplicate? Why retain vehicles with matching features but different prices?**
   A duplicate matches all retained fields including price after identifier removal and normalization. Identical input columns can describe different vehicles, unrecorded trims or sellers with different expectations. Deleting all matches would erase genuine observed price variation. Repeated or near-repeated vehicles across train and test remain a limitation of row-level sampling.

4. **Why cap kilometres and keep expensive cars?**
   The 12 unusually large odometer values could exert leverage on numerical features and linear fits. Capping preserves their rows and avoids treating very large readings as precise. Expensive prices are plausible market observations and were retained. Log-price modeling reduces their disproportionate influence without dropping the luxury segment.

5. **Why recode the Electric rows? Does the app handle EVs?**
   The audit identified four Camry hybrid entries recorded as Electric and grouped them under Petrol. That decision applies to those records. The input schema supports the observed Petrol, Diesel, CNG, and LPG classes. An EV extension would need genuine EV data and likely features such as battery condition and range.

6. **What does a significant automatic premium show?**
   Automatic listings tend to cost more in this dataset and the association persists within broad power bands. The Mann–Whitney test checks the rank distributions. Age, trim, brand, and the composition of the power groups can still contribute to the gap. To estimate the effect of changing only transmission, a stronger design would need closely comparable variants or a credible causal analysis.

#### Model pipeline and selection

7. **Walk through the system in 30 seconds.**
   Audit and clean historical listings, split by price quintiles, and fit preprocessing inside training folds. Compare ten regressors on log price and tune the three strongest model families. Refit the winner, measure it on held-out listings, and use OOF log residuals to build the price band. A validated app input goes through the saved pipeline, which returns rupees.

8. **Where could target leakage occur?**
   `selling_price` or its logarithm in the feature matrix would directly give the answer. A target encoder fit before making folds would mix validation targets into category means. Learning imputation, scaling or rare-category statistics on all rows would give preprocessing access to validation distributions. The code removes both target columns and fits model preprocessors within training folds. The pre-split seat mode and whole-dataset descriptive EDA are disclosed boundaries.

9. **Why use price quintiles for the outer split? Is using the target there leakage?**
   Quintiles distribute prices roughly proportionally between train and test, reducing the chance that the tail is seriously underrepresented by chance. The bins enter the sampling procedure only. They are neither inputs to the regressor nor estimates of future car prices. The internal KFold splits are shuffled within the training partition.

10. **Why are there two kinds of folds around target encoding?**
    The outer folds predict validation prices to compare candidate models. Inside each outer training set, encoder folds create training features without each row's own target. The encoder stores mappings from that outer training partition for its validation rows. This is cross-fitting of a transformation, distinct from nested CV for independent hyperparameter evaluation.

11. **Why not one-hot encode the model name as well?**
    It is a defensible alternative. One-hot separates identities and does not use labels, but creates many columns and leaves sparse categories with little evidence. The project compared both. One-hot helped the Ridge probe, while target encoding improved tuned XGBoost from 0.1673 to 0.1654 CV log RMSE. Encoder preference depends on the learner and feature setup.

12. **How is Ridge different from Lasso, and why include both?**
    Ridge adds an L2 penalty to shrink large coefficients and stabilize estimates when features overlap. Lasso uses an L1 penalty and can set coefficients to zero. They are benchmarks for how far a regularized additive model can go. Better boosted-tree scores suggest useful nonlinear structure in this dataset.

13. **Why did XGBoost win if histogram boosting leads the first table?**
    The first table uses untuned candidate settings and ranks histogram boosting first at 0.1667 against XGBoost's 0.1668. After tuning, XGBoost led at 0.1654 against 0.1660 for the other boosters to four decimals. The evidence supports this project selecting XGBoost under its CV rule. It is too small a margin for a general algorithm ranking.

14. **What does Optuna tune, and what does precomputing folds buy you?**
    It proposes hyperparameters such as depth, learning rate, number of trees, subsampling and regularization, then observes mean validation log RMSE. Each fold's encoders and imputers depend on the training rows and targets, not on the estimator hyperparameters being searched. Precomputing the fold matrices once avoids repeating that work for each trial. Fresh estimators still fit on the fold-training matrices.

15. **Why don't trees need numeric scaling? What does scaling do for KNN?**
    Monotone rescaling preserves the order of values that a tree threshold uses. A distance-based model can let kilometres dominate if they are measured in tens of thousands while age is measured in single digits. Standardizing continuous variables puts their numerical variations on comparable scales. Scaling is also helpful when a linear penalty compares coefficient magnitudes.

16. **What are the limitations of predicting on log price?**
    Log training largely values multiplicative error and reduces the leverage of expensive listings. After inversion the estimate is not automatically an unbiased mean in rupees. `exp(E[log(1 + price)]) - 1` generally differs from `E[price]`. If the objective changes to minimizing expected rupee loss, evaluate training with a rupee-scale loss or a justified calibration adjustment on independent data.

#### Evaluation, uncertainty, and deployment

17. **Does R² = 0.9399 mean 94% accuracy?**
    The reported 0.9399 is test R² on the log scale. It describes squared error relative to the variation about the mean log price. A more intuitive user-facing statement is that about 51% of held-out estimates were within 10% of their listing price, and about 82% were within 20%. The ₹94,648 MAE expresses expected magnitude in rupees across that sample.

18. **Why can the median percent error be 9.75% when MAPE is 12.70%?**
    The median is the 50th percentile. MAPE is an arithmetic average and responds to large misses. A ₹50,000 miss on a ₹1 lakh listing produces a 50% error, while the same miss on a ₹10 lakh listing gives 5%. Both measures describe different parts of performance.

19. **How is the 80% price range generated? Does it guarantee the quote?**
    Use training OOF predictions to estimate log residual quantiles at 10% and 90%, add them to the new log prediction, and invert the endpoints. On held-out listings the resulting band covered 79.96% overall. The same global band reached only 52.38% for 12+ year cars. It expresses observed group-level uncertainty under this data and can miss any particular listing.

20. **What is the difference between the forecast range and the reported 95% intervals?**
    For a single car, the 80% range concerns its unknown listing price. A 95% bootstrap interval for MAE concerns how precisely this sample estimates average absolute error. A 95% Wilson interval for coverage concerns the estimated population coverage under similar sampling. All three have different quantities as their target.

21. **What do train, CV, and test scores say about overfitting?**
    Training log RMSE is 0.1387, with CV 0.1654 and independent test 0.1648. Fitting reduces in-sample error as expected. Generalization looks comparable to CV on this hold-out. A time-based or external-market test is needed to support claims about drift or new markets.

22. **How would you explain a prediction to someone without an ML background?**
    Show the estimated price and plausible range, then discuss the strongest contributions relative to the model's baseline. For the Honda City demo, age and maximum power push the estimate upward relative to that baseline, while it still comes in 6.71% under the advertised listing. Comparable training listings give a separate contextual check.

23. **What happens if someone enters a Tesla or an unseen model?**
    The public predictor validates training-supported brand/model pairs and returns a field-level error. Internally an unknown encoded model could use a global mean fallback. The one exploratory evaluation row for a make absent from training was scored offline under the broader model test scope, separately from the validated app path.

24. **Does the what-if graph prove the price drops whenever mileage or age increases?**
    It shows the prediction under a changed specification, with other raw fields held fixed. Age and kilometres also affect derived features. Boosted trees can produce steps and local reversals, as the year-one to year-two Swift Dzire result illustrates. A causal forecast of how a particular car will depreciate would require longitudinal evidence.

25. **What would you improve first if you had one more week?**
    Focus on a weakness already measured. Gather richer variant and condition information in the old and expensive segments, then re-evaluate from a fresh split. With the current dataset, test a segment-dependent calibration approach using separate calibration data and compare interval width and coverage by age. Preserve a final untouched test partition for the comparison.

26. **How do you know the GUI uses the trained model instead of a fixed formula?**
    The cached `PricePredictor` loads the saved `final_pipeline.joblib`, model card, and train-derived validation schema. It calls the fitted estimator with preprocessed vehicle details. The estimate changes when the user changes a specification. In contrast, Model Performance reads saved evidence tables about the offline test.

### Live presentation sequence

1. **Open with objective and evidence.** “We estimate Indian used-car asking prices from eleven specifications, and show an empirically checked range.” Display the raw/log histogram and name the reason for training on logs.
2. **Show the architecture and split.** Point out train-fitted encoders, five-fold tuning, and the locked test set. Give the post-cleaning size and train/test counts. Mention the two seat repairs before splitting if asked about the strict boundary.
3. **Start the local app.** On Windows, with the existing virtual environment and generated artifacts, run the command below from the repository root. For a fresh clone, the reproduction instructions cover dependency setup and rebuilding those artifacts. [README](README.md) · [Reproduction audit](reports/reproducibility_check.md)

   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/Home.py
   ```

4. **Demo one realistic input.** Use Honda City, 3 years, 40,000 km, Dealer, Petrol, Automatic, 1,498 cc, 119.35 bhp, 18.4 km/L, five seats. Expect ₹10,72,861 with ₹8,86,946–₹12,99,304 as the range. Compare with its ₹11,50,000 listing. After choosing the model, verify the exact specs because prefilled values are typical defaults.
5. **Show both the comparison and the failure mode.** In Model Performance, give the baseline comparison and age breakdown. On the linked algorithm page, distinguish the untuned benchmark from the tuned result. If you show the Polo, call it the largest percentage miss and use its exact fields from the saved example.
6. **Close with the use case.** The strongest support is for a first price estimate informed by comparable listings. Explain that old or expensive cars need more vehicle-specific information. [Saved examples](reports/predictions/worked_examples.csv) · [Demo script](reports/demo_script.md)

## Part 3. Final presentation recap

### 1. Introduction

- A supervised regression system estimates Indian used-car listing prices in rupees from eleven vehicle and seller fields.
- It gives a point estimate, an 80% nominal range, and a per-car explanation.

### 2. Problem Statement

- Cars with similar visible specifications can list at different prices because age, model, power and unrecorded condition matter.
- The target is the advertised price in the CarDekho snapshot. The app operates on training-supported specifications.

### 3. Objectives

- Audit and justify data repairs, use EDA to understand the market, and compare and tune candidate models.
- Evaluate held-out performance, reveal weak segments, and demonstrate usable predictions through Streamlit.

### 4. Methodology with Problem Statement

- Clean **15,411 → 15,244** listings and use a price-stratified split of **12,195 train / 3,049 test**.
- Fit feature engineering and encoding within training folds, compare ten regressors and tune three boosters on log price. Refit **XGBoost** and use OOF log residual quantiles for the price range.

### 5. Results

- Test **MAE ₹94,648**, **median absolute % error 9.75%**, **50.97% within 10%**, **82.09% within 20%**.
- The range covered **79.96% overall** and **52.38% for cars aged 12+ years**. Model identity, age and power were leading drivers.

### 6. Conclusion

- A first price guide for mainstream listings, with stronger caution for old, rare and expensive cars.
- Richer trim and condition data, later-market validation and adaptive ranges address the main measured weaknesses.
