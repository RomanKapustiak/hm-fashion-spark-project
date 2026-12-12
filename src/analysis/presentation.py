"""Helpers for the presentation notebooks (src/notebooks/roman_*.ipynb).

- profile_table: documentation of every column of a feature table together with
  its actual values (missing share, range or categories);
- plotting functions with Ukrainian labels and one consistent style.

The modelling itself (split, preprocessing, tuning, metrics) comes from common.py.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from pyspark.ml.feature import Bucketizer, HashingTF, RegexTokenizer, StopWordsRemover
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.analysis.common import LABEL_COL, positive_probability

# categorical slots in fixed order, text inks and a recessive grid
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED = "#ec4647"
REFERENCE = "#9c9c9c"
TEXT, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e3e3e3"
SERIES = (BLUE, ORANGE, AQUA)
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])

NUMERIC_TYPES = ("double", "float", "int", "bigint")


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "lines.markersize": 6,
    })


# ---------------------------------------------------------------------------
# Feature table documentation
# ---------------------------------------------------------------------------

def _fmt(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def profile_table(df: DataFrame, docs: Dict[str, Tuple[str, str]], max_top_distinct: int = 1000) -> pd.DataFrame:
    """One row per column: group, meaning (from `docs`), type, share of missing values
    and the actual values: min / median / max for numbers, number of categories and
    the most frequent one for strings. Fails if a column is not documented."""
    undocumented = [c for c in df.columns if c not in docs]
    unknown = [c for c in docs if c not in df.columns]
    if undocumented or unknown:
        raise ValueError(f"undocumented columns: {undocumented}; documented but missing: {unknown}")

    types = dict(df.dtypes)
    numeric = [c for c in df.columns if types[c] in NUMERIC_TYPES]
    strings = [c for c in df.columns if types[c] == "string"]

    aggs = [F.count(F.lit(1)).alias("__rows")]
    for c in df.columns:
        aggs.append(F.sum(F.col(c).isNull().cast("long")).alias(f"{c}__null"))
    for c in numeric:
        aggs += [F.min(c).alias(f"{c}__min"), F.percentile_approx(c, 0.5).alias(f"{c}__med"), F.max(c).alias(f"{c}__max")]
    for c in strings:
        aggs.append(F.approx_count_distinct(c).alias(f"{c}__nd"))
    stats = df.agg(*aggs).first()
    rows_total = stats["__rows"]

    records = []
    for c in df.columns:
        group, meaning = docs[c]
        if c in numeric:
            values = f"{_fmt(stats[c + '__min'])} … {_fmt(stats[c + '__med'])} … {_fmt(stats[c + '__max'])}"
        else:
            distinct = stats[c + "__nd"]
            if distinct <= max_top_distinct:
                top = df.groupBy(c).count().orderBy(F.desc("count")).first()
                values = f"≈{distinct} значень, найчастіше «{top[c]}» ({top['count'] / rows_total:.0%})"
            else:
                values = f"≈{distinct:,} різних значень".replace(",", " ")
        records.append({
            "колонка": c,
            "група": group,
            "значення поля": meaning,
            "тип": types[c],
            "пропуски": f"{stats[c + '__null'] / rows_total:.1%}",
            "фактичні значення (мін … медіана … макс)": values,
        })
    return pd.DataFrame(records)


def show_table(table: pd.DataFrame):
    """Left-aligned table without the index, readable in a notebook."""
    return (
        table.style.hide(axis="index")
        .set_properties(**{"text-align": "left", "vertical-align": "top"})
        .set_table_styles([{"selector": "th", "props": [("text-align", "left")]}])
    )


# ---------------------------------------------------------------------------
# Common charts
# ---------------------------------------------------------------------------

def _label_bars(ax, bars, texts: Iterable[str]) -> None:
    for bar, text in zip(bars, texts):
        ax.annotate(text, (bar.get_x() + bar.get_width() / 2, bar.get_height()), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=8, color=TEXT)


def plot_tuning(table: pd.DataFrame, metric: str, metric_label: str, title: str):
    """Train (dashed) vs validation (solid) metric against regParam, one colour per elasticNetParam."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    zero = table[table["regParam"] == 0]
    for colour, (mix, part) in zip(SERIES, table[table["regParam"] > 0].groupby("elasticNetParam")):
        part = pd.concat([zero.assign(elasticNetParam=mix), part]).sort_values("regParam")
        ax.plot(part["regParam"], part[f"valid_{metric}"], color=colour, marker="o",
                label=f"valid, elasticNetParam = {mix:g}")
        ax.plot(part["regParam"], part[f"train_{metric}"], color=colour, linestyle="--", alpha=0.6,
                label=f"fit, elasticNetParam = {mix:g}")
    ax.set_xscale("symlog", linthresh=1e-4)
    ax.set_xlabel("regParam (сила регуляризації, симетрична лог-шкала)")
    ax.set_ylabel(metric_label)
    ax.set_title(title)
    ax.legend(ncol=2)
    return fig


def plot_loss(history: Sequence[float], title: str):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(range(1, len(history) + 1), history, color=BLUE)
    ax.set_xlabel("ітерація оптимізатора")
    ax.set_ylabel("функція втрат + регуляризація")
    ax.set_title(title)
    return fig


def plot_weights(names: Sequence[str], values: Sequence[float], title: str, top: int = 15):
    """Largest |coefficients|: positive in blue, negative in red, values printed next to the bars."""
    pairs = sorted(zip(names, values), key=lambda p: abs(p[1]), reverse=True)[:top][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(pairs) + 1.2))
    bars = ax.barh([p[0] for p in pairs], [p[1] for p in pairs], height=0.7,
                   color=[BLUE if p[1] >= 0 else RED for p in pairs])
    for bar, (_, value) in zip(bars, pairs):
        ax.annotate(f"{value:+.3g}", (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if value >= 0 else "right", va="center", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.18)
    ax.set_title(title)
    return fig


def plot_metric_bars(model: Dict[str, float], baseline: Dict[str, float], metrics: Sequence[Tuple[str, str]],
                     title: str, model_label: str, baseline_label: str):
    """Grouped bars: the model vs the trivial baseline on the same test set."""
    labels = [label for _, label in metrics]
    x = np.arange(len(metrics))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for offset, colour, values, name in ((-0.2, BLUE, model, model_label), (0.2, REFERENCE, baseline, baseline_label)):
        heights = [values.get(key) or 0.0 for key, _ in metrics]
        bars = ax.bar(x + offset, heights, width=0.38, color=colour, label=name)
        _label_bars(ax, bars, [f"{h:.3g}" for h in heights])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="x", visible=False)
    ax.margins(y=0.12)
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    return fig


# ---------------------------------------------------------------------------
# Classification charts
# ---------------------------------------------------------------------------

def plot_class_balance(counts: pd.DataFrame):
    """counts: columns split, label, rows. Share of buyers in train and test."""
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    pivot = counts.pivot(index="split", columns="label", values="rows").loc[["train", "test"]]
    x = np.arange(len(pivot))
    for offset, (label, colour, name) in zip((-0.2, 0.2), ((0.0, REFERENCE, "0: не купив"), (1.0, BLUE, "1: купив"))):
        bars = ax.bar(x + offset, pivot[label], width=0.38, color=colour, label=name)
        shares = pivot[label] / pivot.sum(axis=1)
        _label_bars(ax, bars, [f"{v:,.0f}\n{s:.1%}".replace(",", " ") for v, s in zip(pivot[label], shares)])
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index)
    ax.set_ylabel("клієнтів, тис.")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}".replace(",", " ")))
    ax.margins(y=0.2)
    ax.grid(axis="x", visible=False)
    ax.set_title("Ціль: купив у 26.08–22.09.2020 чи ні")
    ax.legend()
    return fig


def plot_threshold(thresholds: pd.DataFrame, best: float):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for colour, column in zip(SERIES, ("precision", "recall", "f1")):
        ax.plot(thresholds["threshold"], thresholds[column], color=colour, label=column)
    ax.axvline(0.5, color=REFERENCE, linestyle=":", linewidth=1.5, label="стандартний поріг 0.5")
    ax.axvline(best, color=TEXT_SECONDARY, linestyle="--", linewidth=1.5, label=f"максимум F1: {best:.2f}")
    ax.set_xlabel("поріг на P(покупка)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision, recall і F1 залежно від порогу (valid)")
    ax.legend()
    return fig


def plot_roc_pr(curves: pd.DataFrame, metrics: Dict[str, float], threshold: float):
    positive_rate = (metrics["tp"] + metrics["fn"]) / (metrics["tp"] + metrics["fp"] + metrics["fn"] + metrics["tn"])
    roc = curves.sort_values(["fpr", "recall"])
    pr = curves[curves["tp"] + curves["fp"] > 0].sort_values("recall")
    point = curves.iloc[(curves["threshold"] - threshold).abs().argsort()[:1]].iloc[0]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax_roc.plot(roc["fpr"], roc["recall"], color=BLUE, label=f"логістична регресія, AUC = {metrics['roc_auc']:.3f}")
    ax_roc.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", label="випадковий прогноз, AUC = 0.5")
    ax_roc.set(xlabel="частка хибних тривог (FPR)", ylabel="частка знайдених покупців (recall)", title="ROC-крива")
    ax_pr.plot(pr["recall"], pr["precision"], color=BLUE, label=f"логістична регресія, AUC = {metrics['pr_auc']:.3f}")
    ax_pr.axhline(positive_rate, color=REFERENCE, linestyle="--",
                  label=f"випадковий прогноз, precision = {positive_rate:.3f}")
    ax_pr.set(xlabel="частка знайдених покупців (recall)", ylabel="точність (precision)", title="Крива precision–recall")
    for ax, (px, py) in ((ax_roc, (point["fpr"], point["recall"])), (ax_pr, (point["recall"], point["precision"]))):
        ax.scatter([px], [py], s=60, color=ORANGE, edgecolor="white", linewidth=2, zorder=3,
                   label=f"обраний поріг {threshold:.2f}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right" if ax is ax_roc else "upper right")
    fig.suptitle("Якість ранжування на test", color=TEXT)
    return fig


def plot_confusion(metrics: Dict[str, float], threshold: float):
    cells = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    total = cells.sum()
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.imshow(cells, cmap=BLUES)
    names = [["вірно: не купить", "хибна тривога"], ["пропущений покупець", "вірно: купить"]]
    for i in range(2):
        for j in range(2):
            value = cells[i, j]
            ax.text(j, i, f"{names[i][j]}\n{value:,}\n{value / total:.1%}".replace(",", " "), ha="center", va="center",
                    color="white" if value > total / 3 else TEXT, fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["прогноз 0", "прогноз 1"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["факт 0", "факт 1"])
    ax.grid(False)
    ax.set_title(f"Матриця помилок на test, поріг {threshold:.2f}")
    return fig


def score_sample(predictions: DataFrame) -> pd.DataFrame:
    """label and P(buy) of every test example as pandas (two numeric columns)."""
    return predictions.select(LABEL_COL, positive_probability().alias("p_buy")).toPandas()


def plot_score_distribution(scores: pd.DataFrame, threshold: float):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bins = np.linspace(0, 1, 51)
    for label, colour, name in ((0.0, REFERENCE, "не купили"), (1.0, BLUE, "купили")):
        ax.hist(scores.loc[scores[LABEL_COL] == label, "p_buy"], bins=bins, density=True, alpha=0.65,
                color=colour, label=name, edgecolor="white", linewidth=0.5)
    ax.axvline(threshold, color=TEXT_SECONDARY, linestyle="--", linewidth=1.5, label=f"поріг {threshold:.2f}")
    ax.set_xlabel("прогнозована ймовірність покупки")
    ax.set_ylabel("щільність")
    ax.set_title("Розподіл прогнозованої ймовірності для тих, хто купив і не купив (test)")
    ax.legend()
    return fig


def decile_table(predictions: DataFrame) -> pd.DataFrame:
    """Customers split into 10 equal groups by P(buy); share of actual buyers in each group."""
    scored = predictions.select(LABEL_COL, positive_probability().alias("p_buy"))
    cuts = scored.approxQuantile("p_buy", [i / 10 for i in range(1, 10)], 0.001)
    splits = [-float("inf")] + sorted(set(cuts)) + [float("inf")]
    buckets = Bucketizer(splits=splits, inputCol="p_buy", outputCol="bucket").transform(scored)
    table = (
        buckets.groupBy("bucket")
        .agg(F.count(F.lit(1)).alias("клієнтів"), F.avg(LABEL_COL).alias("частка покупців"),
             F.min("p_buy").alias("P від"), F.max("p_buy").alias("P до"))
        .orderBy(F.desc("bucket"))
        .toPandas()
    )
    table.insert(0, "група", [f"{i * 10}–{(i + 1) * 10}%" for i in range(len(table))])
    return table.drop(columns="bucket")


def plot_deciles(table: pd.DataFrame, base_rate: float):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    bars = ax.bar(table["група"], table["частка покупців"], color=BLUE, width=0.7)
    _label_bars(ax, bars, [f"{v:.0%}" for v in table["частка покупців"]])
    ax.axhline(base_rate, color=REFERENCE, linestyle="--", label=f"середня частка покупців {base_rate:.1%}")
    ax.set_xlabel("групи клієнтів за спаданням прогнозованої ймовірності")
    ax.set_ylabel("частка тих, хто справді купив")
    ax.margins(y=0.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("Хто купує: 10 рівних груп клієнтів за прогнозом моделі (test)")
    ax.legend()
    return fig


# ---------------------------------------------------------------------------
# Regression charts
# ---------------------------------------------------------------------------

def plot_price_distribution(prices: pd.Series):
    upper = prices.quantile(0.995)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(prices[prices <= upper], bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    ax.axvline(prices.mean(), color=ORANGE, linestyle="--", label=f"середнє {prices.mean():.4f}")
    ax.axvline(prices.median(), color=TEXT_SECONDARY, linestyle=":", label=f"медіана {prices.median():.4f}")
    ax.set_xlabel("середня ціна продажу товару (без 0,5% найдорожчих)")
    ax.set_ylabel("товарів")
    ax.set_title("Розподіл цільової змінної")
    ax.legend()
    return fig


def plot_group_bars(table: pd.DataFrame, category: str, value: str, title: str, xlabel: str, fmt: str = "{:.4f}"):
    table = table.sort_values(value)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(table) + 1.2))
    bars = ax.barh(table[category], table[value], color=BLUE, height=0.65)
    for bar, v in zip(bars, table[value]):
        ax.annotate(fmt.format(v), (v, bar.get_y() + bar.get_height() / 2), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax.margins(x=0.15)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    return fig


def plot_regression_diagnostics(sample: pd.DataFrame, metrics: Dict[str, float]):
    """sample: label and prediction columns (pandas)."""
    residuals = sample[LABEL_COL] - sample["prediction"]
    upper = float(sample[LABEL_COL].quantile(0.995))
    fig, (ax_fit, ax_res) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax_fit.scatter(sample[LABEL_COL], sample["prediction"], s=4, alpha=0.25, color=BLUE, linewidths=0)
    ax_fit.plot([0, upper], [0, upper], color=REFERENCE, linestyle="--", label="ідеальний прогноз")
    ax_fit.set(xlim=(0, upper), ylim=(0, upper), xlabel="фактична ціна", ylabel="прогноз моделі",
               title=f"Прогноз проти факту: R² = {metrics['r2']:.3f}")
    ax_fit.legend(loc="upper left")
    low, high = residuals.quantile(0.005), residuals.quantile(0.995)
    ax_res.hist(residuals[(residuals >= low) & (residuals <= high)], bins=80, color=BLUE, edgecolor="white", linewidth=0.5)
    ax_res.axvline(0, color=REFERENCE, linestyle="--")
    ax_res.set(xlabel="залишок = факт − прогноз (центральні 99%)", ylabel="товарів",
               title=f"Залишки: середнє {residuals.mean():+.4f}, std {residuals.std():.4f}")
    fig.suptitle("Діагностика лінійної регресії на test", color=TEXT)
    return fig


def text_buckets(raw: DataFrame, preprocessing) -> Tuple[HashingTF, Dict[int, List[Tuple[str, int]]]]:
    """Words of every HashingTF bucket, most frequent first: (hasher, {bucket: [(word, occurrences), ...]}).
    Several words can share a bucket (hash collisions); the most frequent one names it."""
    words = raw
    for stage in preprocessing.stages:
        if isinstance(stage, (RegexTokenizer, StopWordsRemover)):
            words = stage.transform(words)
    hasher = next(s for s in preprocessing.stages if isinstance(s, HashingTF))
    counts = words.select(F.explode(hasher.getInputCol()).alias("word")).groupBy("word").count().collect()
    buckets: Dict[int, List[Tuple[str, int]]] = {}
    for row in counts:
        buckets.setdefault(hasher.indexOf(row["word"]), []).append((row["word"], row["count"]))
    for entries in buckets.values():
        entries.sort(key=lambda p: -p[1])
    return hasher, buckets


def bucket_label(entries: List[Tuple[str, int]]) -> str:
    if not entries:
        return "(порожній кошик)"
    return entries[0][0] + (f" (+{len(entries) - 1} рідш.)" if len(entries) > 1 else "")


def readable_feature(name: str) -> str:
    """'club_member_status__ohe_ACTIVE' -> 'club_member_status = ACTIVE'."""
    return name.replace("__ohe_", " = ")


def split_weights(names: Sequence[str], values: Sequence[float], numeric: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """Coefficients grouped by the kind of feature: their scales differ, so they are compared within a group."""
    table = pd.DataFrame({"ознака": list(names), "коефіцієнт": list(values)})
    kind = np.where(table["ознака"].isin(list(numeric)), "числові (стандартизовані)",
                    np.where(table["ознака"].str.contains("__ohe_"), "категорії (0/1)", "слова з тексту (TF-IDF)"))
    table["ознака"] = table["ознака"].map(readable_feature)
    return {k: part.drop(columns="вид") for k, part in table.assign(вид=kind).groupby("вид")}


def top_by_abs(table: pd.DataFrame, column: str = "коефіцієнт", top: Optional[int] = 10) -> pd.DataFrame:
    order = table[column].abs().sort_values(ascending=False).index
    return table.loc[order].head(top)
