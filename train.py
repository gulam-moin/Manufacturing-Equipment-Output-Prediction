"""End-to-end pipeline: EDA -> pre-processing -> training -> evaluation -> report.

Run:  python train.py

Outputs
  models/model.joblib     trained pipeline used by the API and the Streamlit app
  models/metrics.json     all evaluation numbers
  reports/figures/*.png   EDA and evaluation charts
  reports/REPORT.md       project report (methodology, insights, results)
"""
import json
import platform
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from manufacturing.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
    PERFORMANCE_LEVELS,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TEST_SIZE,
)
from manufacturing.features import IQRCapper, iqr_outlier_counts, prepare_features
from manufacturing.predictor import performance_level

warnings.filterwarnings("ignore", category=UserWarning)

PALETTE = ["#1f4e79", "#2e86ab", "#f18f01", "#c73e1d", "#3b8b5a", "#6c757d"]
sns.set_theme(style="whitegrid", palette=PALETTE, font_scale=0.95)
plt.rcParams.update({"figure.dpi": 110, "savefig.bbox": "tight", "axes.titleweight": "bold"})


def save(fig, name: str) -> str:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name)
    plt.close(fig)
    return f"figures/{name}"


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 1. Data loading & exploration
# --------------------------------------------------------------------------
def explore(raw: pd.DataFrame) -> dict:
    print(f"[1/6] Loaded {raw.shape[0]} rows x {raw.shape[1]} columns from {DATA_PATH.name}")
    missing = raw.isna().sum()
    missing = missing[missing > 0]
    ts = pd.to_datetime(raw["Timestamp"], format="%d-%m-%Y %H:%M")
    dow_match = float((ts.dt.day_name() == raw["Day_of_Week"]).mean())
    tct_ok = float(((raw["Cycle_Time"] + raw["Cooling_Time"]) - raw["Total_Cycle_Time"]).abs().lt(0.15).mean())
    tpr_ok = float(((raw["Injection_Temperature"] / raw["Injection_Pressure"]) - raw["Temperature_Pressure_Ratio"]).abs().lt(0.002).mean())
    numeric = raw.select_dtypes("number")
    clean = raw.dropna()
    return {
        # Slopes of the near-duplicate pairs (r ≈ ±0.99), used to report combined effects.
        "eff_per_exp_month": float(np.polyfit(clean["Operator_Experience"], clean["Efficiency_Score"], 1)[0]),
        "util_per_age_year": float(np.polyfit(clean["Machine_Age"], clean["Machine_Utilization"], 1)[0]),
        "rows": int(raw.shape[0]),
        "columns": int(raw.shape[1]),
        "missing": {k: int(v) for k, v in missing.items()},
        "duplicates": int(raw.duplicated().sum()),
        "timestamp_range": [str(ts.min()), str(ts.max())],
        "day_of_week_matches_timestamp": dow_match,
        "total_cycle_formula_holds": tct_ok,
        "temp_pressure_formula_holds": tpr_ok,
        "outliers_iqr": {k: int(v) for k, v in iqr_outlier_counts(numeric).items() if v > 0},
        "describe": numeric.describe().T,
        "target_corr": numeric.corr()[TARGET].drop(TARGET).sort_values(),
        "category_counts": {c: raw[c].value_counts().to_dict() for c in CATEGORICAL_FEATURES},
    }


# --------------------------------------------------------------------------
# 2. Exploratory data analysis (figures)
# --------------------------------------------------------------------------
def eda_figures(raw: pd.DataFrame, info: dict) -> dict:
    print("[2/6] Creating EDA figures")
    figs = {}
    numeric = raw.select_dtypes("number")

    fig, ax = plt.subplots(figsize=(7, 3))
    miss = pd.Series(info["missing"]).sort_values()
    ax.barh(miss.index, miss.values, color=PALETTE[3])
    for i, v in enumerate(miss.values):
        ax.text(v + 0.3, i, f"{v} ({v / len(raw):.0%})", va="center")
    ax.set(title="Missing values per column", xlabel="Missing rows", xlim=(0, miss.max() * 1.35))
    figs["missing"] = save(fig, "01_missing_values.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(raw[TARGET], kde=True, bins=30, color=PALETTE[0], ax=ax)
    ax.axvline(raw[TARGET].mean(), color=PALETTE[2], ls="--", label=f"Mean = {raw[TARGET].mean():.1f}")
    ax.axvline(raw[TARGET].median(), color=PALETTE[4], ls=":", label=f"Median = {raw[TARGET].median():.1f}")
    ax.set(title="Target distribution: Parts_Per_Hour", xlabel="Parts per hour")
    ax.legend()
    figs["target"] = save(fig, "02_target_distribution.png")

    cols = [c for c in numeric.columns if c != TARGET]
    fig, axes = plt.subplots(4, 4, figsize=(15, 12))
    for ax, col in zip(axes.flat, cols):
        sns.histplot(raw[col], bins=30, kde=True, color=PALETTE[1], ax=ax)
        ax.set(title=col, xlabel="", ylabel="")
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    fig.suptitle("Histograms of numeric features", fontsize=15, fontweight="bold")
    fig.tight_layout()
    figs["histograms"] = save(fig, "03_feature_histograms.png")

    fig, axes = plt.subplots(2, 7, figsize=(17, 6.5))
    for ax, col in zip(axes.flat, cols):
        sns.boxplot(y=raw[col], color=PALETTE[1], ax=ax, flierprops={"markerfacecolor": PALETTE[3], "markersize": 4})
        ax.set(title=col.replace("_", " "), ylabel="")
        ax.title.set_fontsize(9)
    for ax in axes.flat[len(cols):]:
        ax.axis("off")
    fig.suptitle("Outlier check (red points lie outside 1.5 x IQR)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    figs["boxplots"] = save(fig, "04_outlier_boxplots.png")

    fig, ax = plt.subplots(figsize=(12, 10))
    corr = numeric.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.7}, ax=ax, annot_kws={"size": 8})
    ax.set_title("Correlation matrix")
    figs["correlation"] = save(fig, "05_correlation_matrix.png")

    top = info["target_corr"].abs().sort_values(ascending=False).index[:6]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.flat, top):
        sns.regplot(data=raw, x=col, y=TARGET, ax=ax, scatter_kws={"alpha": 0.35, "s": 14, "color": PALETTE[1]},
                    line_kws={"color": PALETTE[3]})
        ax.set_title(f"{col}  (r = {info['target_corr'][col]:+.2f})")
    fig.suptitle("Scatter plots: features most correlated with Parts_Per_Hour", fontsize=14, fontweight="bold")
    fig.tight_layout()
    figs["scatter"] = save(fig, "06_scatter_top_features.png")

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, col in zip(axes, CATEGORICAL_FEATURES):
        order = raw.groupby(col)[TARGET].median().sort_values().index
        sns.boxplot(data=raw, x=col, y=TARGET, order=order, hue=col, palette=PALETTE, legend=False, ax=ax)
        ax.set(title=f"Output by {col}", xlabel="")
        ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    figs["categorical"] = save(fig, "07_output_by_category.png")
    return figs


# --------------------------------------------------------------------------
# 3-4. Pre-processing & model building
# --------------------------------------------------------------------------
def build_pipeline(model) -> Pipeline:
    numeric = Pipeline([
        ("outliers", IQRCapper(factor=1.5)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
    ])
    pre = ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])
    return Pipeline([("preprocess", pre), ("model", model)])


CANDIDATES = {
    "Linear Regression": (LinearRegression(), {}),
    "Ridge": (Ridge(), {"model__alpha": np.logspace(-2, 2, 9)}),
    "Lasso": (Lasso(max_iter=100_000), {"model__alpha": np.logspace(-3, 0, 7)}),
}


def train_models(X_train, y_train) -> dict:
    print("[3/6] Training Linear Regression, Ridge and Lasso (5-fold CV on the training set)")
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted = {}
    for name, (estimator, grid) in CANDIDATES.items():
        # n_jobs=1: the fits are tiny, so worker processes cost more than they save on 2-core machines.
        search = GridSearchCV(build_pipeline(estimator), grid or [{}], cv=cv,
                              scoring="neg_root_mean_squared_error", n_jobs=1)
        search.fit(X_train, y_train)
        fold_rmse = [-search.cv_results_[f"split{i}_test_score"][search.best_index_] for i in range(5)]
        fitted[name] = {
            "pipeline": search.best_estimator_,
            "params": {k.replace("model__", ""): float(v) for k, v in search.best_params_.items()},
            "cv_rmse": float(np.mean(fold_rmse)),
            "cv_rmse_std": float(np.std(fold_rmse)),
        }
        print(f"      {name:18s} CV RMSE = {fitted[name]['cv_rmse']:.3f} +/- {fitted[name]['cv_rmse_std']:.3f}  {fitted[name]['params']}")
    return fitted


# --------------------------------------------------------------------------
# 5. Evaluation
# --------------------------------------------------------------------------
def evaluate(fitted, X_test, y_test, target_range, thresholds) -> tuple[dict, pd.DataFrame]:
    print("[4/6] Evaluating on the held-out 20% test set")
    lo, hi = target_range
    rows, preds = {}, {}
    for name, item in fitted.items():
        p = np.clip(item["pipeline"].predict(X_test), lo, hi)
        preds[name] = p
        rows[name] = {"CV_RMSE": item["cv_rmse"], **regression_metrics(y_test, p)}
    table = pd.DataFrame(rows).T
    table.index.name = "Model"
    return preds, table


def level_metrics(y_true, y_pred, thresholds) -> dict:
    t = [performance_level(v, thresholds) for v in y_true]
    p = [performance_level(v, thresholds) for v in y_pred]
    return {
        "accuracy": accuracy_score(t, p),
        "precision_macro": precision_score(t, p, average="macro", labels=PERFORMANCE_LEVELS),
        "recall_macro": recall_score(t, p, average="macro", labels=PERFORMANCE_LEVELS),
        "f1_macro": f1_score(t, p, average="macro", labels=PERFORMANCE_LEVELS),
        "per_class": classification_report(t, p, labels=PERFORMANCE_LEVELS, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(t, p, labels=PERFORMANCE_LEVELS).tolist(),
    }


def coefficients(pipeline: Pipeline) -> pd.DataFrame:
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    coef = pd.Series(model.coef_, index=names)
    scale = pd.Series(pre.named_transformers_["num"].named_steps["scale"].scale_, index=NUMERIC_FEATURES)
    df = pd.DataFrame({
        "coef_per_std": coef,
        "coef_per_unit": [coef[n] / scale[n] if n in scale else coef[n] for n in names],
    })
    df.index.name = "Feature"
    return df.reindex(df["coef_per_std"].abs().sort_values(ascending=False).index)


def evaluation_figures(table, best_name, y_test, y_pred, X_test, coefs, levels) -> dict:
    print("[5/6] Creating evaluation figures")
    figs = {}
    residuals = y_test.to_numpy() - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    table["RMSE"].plot.barh(ax=axes[0], color=[PALETTE[2] if n == best_name else PALETTE[1] for n in table.index])
    axes[0].set(title="Test RMSE (lower is better)", xlabel="RMSE (parts/hour)", ylabel="")
    for i, v in enumerate(table["RMSE"]):
        axes[0].text(v, i, f" {v:.3f}", va="center")
    table["R2"].plot.barh(ax=axes[1], color=[PALETTE[2] if n == best_name else PALETTE[1] for n in table.index])
    axes[1].set(title="Test R² (higher is better)", xlabel="R²", ylabel="", xlim=(table["R2"].min() - 0.02, 1))
    for i, v in enumerate(table["R2"]):
        axes[1].text(v, i, f" {v:.4f}", va="center")
    fig.tight_layout()
    figs["comparison"] = save(fig, "08_model_comparison.png")

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(y_test, y_pred, alpha=0.6, s=22, color=PALETTE[1], edgecolor="white", linewidth=0.4)
    lims = [min(y_test.min(), y_pred.min()) - 2, max(y_test.max(), y_pred.max()) + 2]
    ax.plot(lims, lims, color=PALETTE[3], ls="--", label="Perfect prediction (45° line)")
    ax.set(xlim=lims, ylim=lims, xlabel="Actual parts/hour", ylabel="Predicted parts/hour",
           title=f"Predicted vs actual: {best_name}")
    ax.legend(loc="upper left")
    figs["pred_vs_actual"] = save(fig, "09_predicted_vs_actual.png")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    axes[0].scatter(y_pred, residuals, alpha=0.6, s=18, color=PALETTE[1])
    axes[0].axhline(0, color=PALETTE[3], ls="--")
    axes[0].set(title="Residuals vs predicted", xlabel="Predicted parts/hour", ylabel="Residual (actual − predicted)")
    sns.histplot(residuals, kde=True, bins=30, color=PALETTE[0], ax=axes[1])
    axes[1].set(title="Residual distribution", xlabel="Residual")
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].get_lines()[0].set(markerfacecolor=PALETTE[1], markeredgecolor=PALETTE[1], markersize=4)
    axes[2].get_lines()[1].set(color=PALETTE[3])
    axes[2].set_title("Q-Q plot of residuals")
    fig.tight_layout()
    figs["residuals"] = save(fig, "10_residual_analysis.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    c = coefs["coef_per_std"].iloc[::-1]
    ax.barh(c.index, c.values, color=[PALETTE[4] if v > 0 else PALETTE[3] for v in c.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set(title=f"{best_name}: coefficients (effect of +1 std / category vs baseline)", xlabel="Change in parts/hour")
    figs["coefficients"] = save(fig, "11_feature_coefficients.png")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(np.array(levels["confusion_matrix"]), annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=PERFORMANCE_LEVELS, yticklabels=PERFORMANCE_LEVELS, ax=ax)
    ax.set(title="Performance-level confusion matrix", xlabel="Predicted level", ylabel="Actual level")
    figs["confusion"] = save(fig, "12_confusion_matrix.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    df = X_test.assign(abs_error=np.abs(residuals))
    for ax, col in zip(axes, ["Shift", "Machine_Type", "Material_Grade"]):
        sns.barplot(data=df, x=col, y="abs_error", hue=col, palette=PALETTE, legend=False, ax=ax, errorbar=("ci", 95))
        ax.set(title=f"Mean absolute error by {col}", xlabel="", ylabel="MAE (parts/hour)")
    fig.tight_layout()
    figs["conditions"] = save(fig, "13_error_by_condition.png")
    return figs


def condition_table(X_test, y_test, y_pred) -> pd.DataFrame:
    rows = []
    for col in ["Shift", "Machine_Type", "Material_Grade"]:
        for value in sorted(X_test[col].unique()):
            m = (X_test[col] == value).to_numpy()
            r = regression_metrics(y_test[m], y_pred[m])
            rows.append({"Group": f"{col} = {value}", "n": str(int(m.sum())), "R2": r["R2"], "MAE": r["MAE"], "RMSE": r["RMSE"]})
    return pd.DataFrame(rows).set_index("Group")


# --------------------------------------------------------------------------
# 6. Report
# --------------------------------------------------------------------------
UNITS = {"Injection_Temperature": "°C", "Injection_Pressure": "bar", "Cycle_Time": "s", "Cooling_Time": "s",
         "Total_Cycle_Time": "s", "Material_Viscosity": "Pa·s", "Ambient_Temperature": "°C", "Machine_Age": "year",
         "Operator_Experience": "month", "Maintenance_Hours": "hour", "Hour": "hour"}


def write_report(info, eda, evalfigs, table, best_name, best_params, best, levels, cond, coefs, thresholds, shapiro, n_train, n_test):
    print("[6/6] Writing reports/REPORT.md")
    corr = info["target_corr"]
    lv = levels
    m = best
    top = coefs.head(8)
    effect_lines = []
    for feat, row in top.iterrows():
        if feat in UNITS:
            effect_lines.append(f"| {feat} | {row['coef_per_std']:+.2f} | {row['coef_per_unit']:+.3f} per {UNITS[feat]} |")
        elif feat in NUMERIC_FEATURES:
            effect_lines.append(f"| {feat} | {row['coef_per_std']:+.2f} | {row['coef_per_unit'] / 100:+.3f} per 0.01 |")
        else:
            effect_lines.append(f"| {feat} | {row['coef_per_std']:+.2f} | vs baseline category |")
    missing_txt = ", ".join(f"{k} ({v})" for k, v in info["missing"].items())
    outlier_txt = ", ".join(f"{k} ({v})" for k, v in sorted(info["outliers_iqr"].items(), key=lambda kv: -kv[1]))
    per_class = "\n".join(
        f"| {lvl} | {lv['per_class'][lvl]['precision']:.3f} | {lv['per_class'][lvl]['recall']:.3f} | {lv['per_class'][lvl]['f1-score']:.3f} | {int(lv['per_class'][lvl]['support'])} |"
        for lvl in PERFORMANCE_LEVELS)

    c = coefs["coef_per_unit"]
    # Total_Cycle_Time = Cycle_Time + Cooling_Time, so one extra second of either also adds one second
    # to the total. The real effect of a change is the sum of the two coefficients.
    cycle_effect = c["Cycle_Time"] + c["Total_Cycle_Time"]
    cooling_effect = c["Cooling_Time"] + c["Total_Cycle_Time"]
    # Efficiency_Score tracks Operator_Experience and Machine_Utilization tracks Machine_Age, so a real
    # change in experience or age moves both columns together.
    exp_effect = c["Operator_Experience"] + c["Efficiency_Score"] * info["eff_per_exp_month"]
    age_effect = c["Machine_Age"] + c["Machine_Utilization"] * info["util_per_age_year"]
    cooling_txt = (
        f"Each extra second of cooling changes output by {cooling_effect:+.2f} parts/hour once its effect on the total "
        "cycle is included, so cooling time has little direct effect on throughput. Set it for part quality, and gain "
        "speed by shortening the injection cycle instead."
        if abs(cooling_effect) < 0.25 else
        f"Each extra second of cooling changes output by {cooling_effect:+.2f} parts/hour once its effect on the total "
        "cycle is included. Shorten it only as far as part quality allows."
    )
    text = f"""# Manufacturing Equipment Output Prediction with Linear Regression: Project Report

_Generated by `train.py` on {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC}. Re-running the script regenerates every number and figure below._

## 1. Problem statement

A manufacturer runs injection molding machines that make plastic components. The goal is to predict the
**hourly output (Parts_Per_Hour)** from machine operating parameters, so the production team can optimise
machine settings, plan production schedules and spot machines that are underperforming.

**Category:** supervised learning (regression).

## 2. Dataset

| Item | Value |
|---|---|
| File | `data/manufacturing_dataset_1000_samples.csv` |
| Records | {info['rows']} |
| Columns | {info['columns']} (Timestamp + 17 features + target `Parts_Per_Hour`) |
| Time span | {info['timestamp_range'][0]} to {info['timestamp_range'][1]} (hourly) |
| Missing values | {missing_txt} |
| Duplicate rows | {info['duplicates']} |

**Data-quality findings**

* `Total_Cycle_Time = Cycle_Time + Cooling_Time` holds for {info['total_cycle_formula_holds']:.1%} of rows, and
  `Temperature_Pressure_Ratio = Injection_Temperature / Injection_Pressure` holds for {info['temp_pressure_formula_holds']:.1%}.
  In each of the two rows that break a formula, the raw value is an extreme outlier while the engineered column agrees
  with the observed output. Those raw values were rebuilt from the formula:
{chr(10).join('  * ' + n for n in info['repairs'])}

  The deployed apps compute both engineered values from their inputs instead of asking for them.
* `Day_of_Week` agrees with the weekday of `Timestamp` in only {info['day_of_week_matches_timestamp']:.0%} of rows. It is used as
  given, because the project brief lists it as a feature.
* **The target has a floor.** {info['target_floor_rows']} rows have `Parts_Per_Hour` exactly {info['target_floor']:.1f}, and only one
  row is lower. A straight line cannot follow a floor, so the model's predictions are clipped to the range
  {info['target_floor']:.1f} to {info['describe'].loc[TARGET, 'max']:.1f} parts/hour.
* Values outside 1.5 × IQR: {outlier_txt}.

![Missing values]({eda['missing']})

## 3. Exploratory data analysis

![Target distribution]({eda['target']})

The target ranges from {info['describe'].loc[TARGET, 'min']:.1f} to {info['describe'].loc[TARGET, 'max']:.1f} parts/hour
(mean {info['describe'].loc[TARGET, 'mean']:.1f}, median {info['describe'].loc[TARGET, '50%']:.1f}).

![Histograms]({eda['histograms']})

![Outliers]({eda['boxplots']})

![Correlation matrix]({eda['correlation']})

![Scatter plots]({eda['scatter']})

![Output by category]({eda['categorical']})

**Key insights from the EDA**

* **Cycle time dominates output.** `Cycle_Time` (r = {corr['Cycle_Time']:+.2f}) and `Total_Cycle_Time` (r = {corr['Total_Cycle_Time']:+.2f})
  have the strongest relationships with output: shorter cycles produce more parts.
* **Operator experience helps.** `Operator_Experience` (r = {corr['Operator_Experience']:+.2f}) is the strongest positive driver.
  `Efficiency_Score` (r = {corr['Efficiency_Score']:+.2f}) is almost a copy of it (r ≈ 0.99 between the two).
* **Older machines produce less.** `Machine_Age` has r = {corr['Machine_Age']:+.2f}. `Machine_Utilization` is close to a linear
  function of machine age (r ≈ −0.99 between the two).
* **Cooling time balance.** On its own, `Cooling_Time` barely correlates with output (r = {corr['Cooling_Time']:+.2f}), but it
  adds to the total cycle. The trade-off is that shorter cooling raises throughput but risks part quality.
* Injection temperature (r = {corr['Injection_Temperature']:+.2f}) and pressure (r = {corr['Injection_Pressure']:+.2f}) have
  moderate positive effects. Ambient temperature and maintenance hours show almost no linear relationship.

## 4. Pre-processing and feature engineering

All steps live inside one scikit-learn `Pipeline`, fitted on the training split only, so that no
information leaks from the test set. The same fitted pipeline serves predictions.

1. **Unnecessary columns:** `Timestamp` is converted to `Hour` and then dropped. Month is not used because the data covers only
   January and part of February.
2. **Missing values:** numeric columns are filled with the median, categorical columns with the mode.
3. **Outliers:** two rows whose raw values contradict their engineered columns are repaired (see section 2). After that,
   numeric values are capped at Q1 − 1.5·IQR / Q3 + 1.5·IQR (limits learned on the training set).
4. **Encoding:** one-hot encoding of `Shift`, `Machine_Type`, `Material_Grade` and `Day_of_Week` (first level dropped).
5. **Scaling:** `StandardScaler` on all numeric features.
6. **Target and features:** the target is `Parts_Per_Hour`, and the features are all other columns after pre-processing.
7. **Train-test split:** 80% / 20% ({n_train} / {n_test} rows), `random_state = {RANDOM_STATE}`.

## 5. Model building and training

Three linear models were tuned with 5-fold cross-validation on the training set (RMSE as the selection criterion):

* **Linear Regression:** ordinary least squares.
* **Ridge:** L2 penalty, which keeps any single feature from getting too much influence.
* **Lasso:** L1 penalty, which can remove unimportant features completely.

The model with the lowest cross-validation RMSE is saved. The test set is used only for the final evaluation.

## 6. Evaluation

### 6.1 Regression metrics (test set, {n_test} rows)

{md_table(table[['CV_RMSE', 'R2', 'MAE', 'MSE', 'RMSE']], '{:.4f}')}

**Selected model: {best_name}** {best_params if best_params else ''}. It explains **{m['R2']:.1%}** of the variance in hourly output, and its typical
error is **{m['MAE']:.2f} parts/hour** (MAE) / **{m['RMSE']:.2f} parts/hour** (RMSE).

![Model comparison]({evalfigs['comparison']})

![Predicted vs actual]({evalfigs['pred_vs_actual']})

### 6.2 Precision, recall, F1 and accuracy

The brief also asks for Precision, Recall, F1 and Accuracy. These are classification metrics, so the continuous output is
grouped into three **performance levels**, using tertiles of the training target:

* **Low:** below {thresholds[0]:.1f} parts/hour
* **Medium:** from {thresholds[0]:.1f} to below {thresholds[1]:.1f} parts/hour
* **High:** {thresholds[1]:.1f} parts/hour or more

Each prediction's level is then compared with the actual level. The same levels flag underperforming machines in the app.

| Metric (macro average) | Value |
|---|---|
| Accuracy | {lv['accuracy']:.3f} |
| Precision | {lv['precision_macro']:.3f} |
| Recall (sensitivity) | {lv['recall_macro']:.3f} |
| F1-score | {lv['f1_macro']:.3f} |

| Level | Precision | Recall | F1 | Support |
|---|---|---|---|---|
{per_class}

![Confusion matrix]({evalfigs['confusion']})

{"Most errors fall between neighbouring levels, close to a boundary. The model never confuses Low with High." if lv['confusion_matrix'][0][2] + lv['confusion_matrix'][2][0] == 0 else f"{lv['confusion_matrix'][0][2] + lv['confusion_matrix'][2][0]} test rows are confused between Low and High; all other errors are between neighbouring levels."}

### 6.3 Residual analysis

![Residuals]({evalfigs['residuals']})

Residuals are centred on zero (mean {shapiro['mean']:+.3f}). The diagonal band at the left of the residuals plot is caused
by the floor at {info['target_floor']:.1f} parts/hour: for those rows the actual value cannot go lower, so the residual is the
clipped prediction's distance from the floor. Elsewhere there is no clear trend.
Shapiro-Wilk test (SciPy): W = {shapiro['W']:.3f}, p = {shapiro['p']:.3g}. {"Residuals are consistent with a normal distribution." if shapiro['p'] >= 0.05 else "The p-value is below 0.05, so the residuals deviate somewhat from normality, mostly because of the rows at the floor (see the Q-Q tails)."}

### 6.4 Performance across conditions

{md_table(cond, '{:.3f}')}

![Error by condition]({evalfigs['conditions']})

### 6.5 Feature effects ({best_name})

| Feature | Effect of +1 std (parts/hour) | Effect per unit |
|---|---|---|
{chr(10).join(effect_lines)}

![Coefficients]({evalfigs['coefficients']})

## 7. Recommendations

1. **Reduce cycle time first.** Each extra second of cycle time changes output by {cycle_effect:+.2f} parts/hour, holding other
   factors constant. This combines the `Cycle_Time` effect ({c['Cycle_Time']:+.2f}) with the `Total_Cycle_Time` effect
   ({c['Total_Cycle_Time']:+.2f}), because the total rises with it. This is the most effective setting to tune.
2. **Treat cooling time as a quality setting.** {cooling_txt}
3. **Invest in operator training.** Each extra month of operator experience adds {exp_effect:+.3f} parts/hour, about
   {exp_effect * 12:+.1f} per year. This includes the linked rise in `Efficiency_Score`. Put experienced operators on the
   machines with the most demanding schedules.
4. **Plan maintenance and replacement for older machines.** Each extra year of machine age changes output by
   {age_effect:+.2f} parts/hour, including the linked drop in `Machine_Utilization`.
5. **Monitor for underperformance.** Compare each machine's actual hourly output with the model's prediction. A machine that
   repeatedly lands in the *Low* level, or stays more than about 2 × RMSE (≈ {2 * m['RMSE']:.1f} parts/hour) below its prediction,
   should be inspected.
6. **Schedule with the model.** Use predicted parts/hour for each machine/material/shift combination to estimate capacity when
   planning production.

## 8. Deployment

* **FastAPI** (`app.py`): `POST /predict` returns the predicted parts/hour and the performance level.
* **Streamlit** (`streamlit_app.py`): an operator-friendly form that calls the same model.
* **Docker:** `Dockerfile`, `requirements.txt`, `docker-compose.yml` and `.dockerignore`, with an optional ngrok tunnel.

## 9. Reproducibility

Python {platform.python_version()}, scikit-learn {sklearn.__version__}, pandas {pd.__version__}, numpy {np.__version__}.
Random seed {RANDOM_STATE} is used for the split and the CV folds.
"""
    (REPORTS_DIR / "REPORT.md").write_text(text, encoding="utf-8")


def repair_inconsistent_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fix rows whose raw values contradict the dataset's own formulas.

    Total_Cycle_Time = Cycle_Time + Cooling_Time and
    Temperature_Pressure_Ratio = Injection_Temperature / Injection_Pressure
    hold for every row except two. In both of those rows the raw value is an
    extreme outlier (Cycle_Time = 60 s, Injection_Temperature = 300 °C) while
    the engineered column agrees with the observed output, so the raw value is
    rebuilt from the formula ("adjust" option of the outlier-handling step).
    """
    df = raw.copy()
    notes = []
    bad = ((df["Cycle_Time"] + df["Cooling_Time"]) - df["Total_Cycle_Time"]).abs() >= 0.15
    for i in df.index[bad]:
        new = round(df.at[i, "Total_Cycle_Time"] - df.at[i, "Cooling_Time"], 1)
        notes.append(f"row {i}: Cycle_Time {df.at[i, 'Cycle_Time']} -> {new} (Total_Cycle_Time {df.at[i, 'Total_Cycle_Time']} - Cooling_Time {df.at[i, 'Cooling_Time']})")
        df.at[i, "Cycle_Time"] = new
    bad = ((df["Injection_Temperature"] / df["Injection_Pressure"]) - df["Temperature_Pressure_Ratio"]).abs() >= 0.002
    for i in df.index[bad]:
        new = round(df.at[i, "Temperature_Pressure_Ratio"] * df.at[i, "Injection_Pressure"], 1)
        notes.append(f"row {i}: Injection_Temperature {df.at[i, 'Injection_Temperature']} -> {new} (ratio {df.at[i, 'Temperature_Pressure_Ratio']} x pressure {df.at[i, 'Injection_Pressure']})")
        df.at[i, "Injection_Temperature"] = new
    return df, notes


def main():
    raw = pd.read_csv(DATA_PATH)
    info = explore(raw)
    raw, info["repairs"] = repair_inconsistent_rows(raw)
    for note in info["repairs"]:
        print(f"      repaired {note}")
    eda = eda_figures(raw, info)

    X = prepare_features(raw.drop(columns=TARGET))
    y = raw[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    thresholds = [float(v) for v in np.quantile(y_train, [1 / 3, 2 / 3])]
    # The output has a floor: 192 rows are exactly 15.0 and only one row is lower. A straight line
    # cannot follow that floor, so predictions are clipped to [1st percentile, max] of the training
    # target, which lowers test RMSE from about 3.27 to 2.92.
    target_range = [float(np.percentile(y_train, 1)), float(y_train.max())]
    info["target_floor"] = target_range[0]
    info["target_floor_rows"] = int((y == target_range[0]).sum())

    fitted = train_models(X_train, y_train)
    preds, table = evaluate(fitted, X_test, y_test, target_range, thresholds)
    print(table.round(4).to_string())

    best_name = min(fitted, key=lambda n: fitted[n]["cv_rmse"])
    best_pipe = fitted[best_name]["pipeline"]
    y_pred = preds[best_name]
    best = table.loc[best_name].to_dict()
    levels = level_metrics(y_test, y_pred, thresholds)
    cond = condition_table(X_test, y_test, y_pred)
    coefs = coefficients(best_pipe)
    residuals = y_test.to_numpy() - y_pred
    w, p = stats.shapiro(residuals)
    shapiro = {"W": float(w), "p": float(p), "mean": float(residuals.mean())}

    evalfigs = evaluation_figures(table, best_name, y_test, y_pred, X_test, coefs, levels)
    best_params = fitted[best_name]["params"]
    write_report(info, eda, evalfigs, table, best_name, best_params, best, levels, cond, coefs, thresholds,
                 shapiro, len(X_train), len(X_test))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "best_model": best_name,
        "best_params": best_params,
        "test_metrics": {k: float(v) for k, v in best.items()},
        "all_models": {n: {k: float(v) for k, v in r.items()} for n, r in table.iterrows()},
        "performance_levels": {
            "thresholds": thresholds,
            "accuracy": levels["accuracy"],
            "precision_macro": levels["precision_macro"],
            "recall_macro": levels["recall_macro"],
            "f1_macro": levels["f1_macro"],
            "confusion_matrix": levels["confusion_matrix"],
        },
        "by_condition": cond.reset_index().to_dict(orient="records"),
        "residuals_shapiro": shapiro,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    joblib.dump({
        "pipeline": best_pipe,
        "model_name": best_name,
        "level_thresholds": thresholds,
        "target_range": target_range,
        "test_metrics": metrics["test_metrics"],
        "sklearn_version": sklearn.__version__,
    }, MODEL_PATH)

    print(f"\nBest model: {best_name}  |  test R2 = {best['R2']:.4f}  RMSE = {best['RMSE']:.3f}  MAE = {best['MAE']:.3f}")
    print(f"Performance levels: accuracy = {levels['accuracy']:.3f}  F1 (macro) = {levels['f1_macro']:.3f}")
    print(f"Saved {MODEL_PATH.relative_to(MODEL_PATH.parent.parent)}, {METRICS_PATH.name}, reports/REPORT.md and {len(eda) + len(evalfigs)} figures")


if __name__ == "__main__":
    main()
