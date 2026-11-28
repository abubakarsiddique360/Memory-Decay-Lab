"""Figures 1-4. Every number is read from ``results/``; nothing is typed in."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

CHURN_COLOURS = {"slow": "#4c72b0", "medium": "#dd8452", "fast": "#c44e52"}


def decay_curves(summary: pd.DataFrame, metrics: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    curve = summary[(~summary["prune"]) & summary["policy"].str.startswith("decay-")]
    curve = curve[~curve["interference"]]
    for churn in ("slow", "medium", "fast"):
        block = curve[curve["churn"] == churn].sort_values("lam")
        ax.plot(block["lam"], block["accuracy"], "o-", ms=3, lw=1.5,
                color=CHURN_COLOURS[churn], label=churn)
        star = metrics["lambda_star"].get(f"{churn}|False")
        if star:
            ax.plot([star["lam_star"]], [star["peak_accuracy"]], "*", ms=12,
                    color=CHURN_COLOURS[churn], markeredgecolor="black", markeredgewidth=0.4)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("decay rate lambda (tau = 30 days)")
    ax.set_ylabel("answer accuracy")
    ax.set_title("Accuracy against decay rate")
    ax.legend(frameon=False, fontsize=8, title="churn", title_fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def retention_curve(queries: pd.DataFrame, metrics: dict, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    rows = queries[(queries["churn"] == "fast") & (~queries["prune"])]
    star = metrics["lambda_star"]["fast|False"]["lam_star"]
    bins = [0, 5, 15, 30, 60, 120, 240, 480, 1000]
    for lam, colour, label in ((0.0, "#888888", "lambda = 0"), (star, "#c44e52", f"lambda = {star:g}")):
        block = rows[np.isclose(rows["lam"], lam)]
        binned = pd.cut(block["age_days"], bins)
        curve = block.groupby(binned, observed=True)["correct"].mean()
        centres = [interval.mid for interval in curve.index]
        ax.plot(centres, curve.values, "o-", ms=3, lw=1.5, color=colour, label=label)
    ax.set_xscale("log")
    ax.set_xlabel("age of the correct fact (days)")
    ax.set_ylabel("accuracy")
    ax.set_title("Retention curve, fast churn")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def lambda_star_surface(metrics: dict, scale: dict | None, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    stars = metrics["lambda_star"]
    levels = ["slow", "medium", "fast"]
    for ax, interference in zip(axes, (False, True)):
        values, lows, highs = [], [], []
        for churn in levels:
            star = stars[f"{churn}|{interference}"]
            values.append(star["lam_star"])
            lows.append(star["lam_star"] - star["lo"])
            highs.append(star["hi"] - star["lam_star"])
        ax.errorbar(range(len(levels)), values, yerr=[lows, highs], fmt="o", capsize=3,
                    color="#4c72b0")
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlabel("churn")
        ax.set_ylabel("optimal lambda")
        ax.set_title("interference " + ("on" if interference else "off"))
    fig.suptitle("Optimal decay rate moves with churn", fontsize=10)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)

    if scale:
        fig, ax = plt.subplots(figsize=(4.4, 3.2))
        sizes = sorted(scale, key=lambda k: int(k))
        xs = [int(s) for s in sizes]
        best = [max(scale[s]["accuracy"].values()) for s in sizes]
        at_zero = [scale[s]["accuracy"]["0.0"] for s in sizes]
        ax.plot(xs, best, "o-", color="#c44e52", label="best decay")
        ax.plot(xs, at_zero, "s--", color="#888888", label="lambda = 0")
        ax.set_xscale("log")
        ax.set_xlabel("facts in store")
        ax.set_ylabel("accuracy")
        ax.set_title("Decay at production scale")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out.with_name("fig4_scale.png"))
        plt.close(fig)
    return out


def policy_bars(summary: pd.DataFrame, out: Path) -> Path:
    keep = ["decay-0", "decay-0.005", "eviction-0.9", "eviction-0.95", "recency-first",
            "consolidation"]
    frame = summary[(summary["interference"]) & summary["policy"].isin(keep)]
    frame = frame.groupby(["churn", "policy"])["accuracy"].mean().unstack()
    frame = frame.reindex(["slow", "medium", "fast"])
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    width = 0.13
    x = np.arange(len(frame.index))
    for i, policy in enumerate(keep):
        if policy not in frame:
            continue
        ax.bar(x + (i - len(keep) / 2) * width, frame[policy], width,
               label=policy.replace("decay-", "Î»").replace("eviction-", "evict "),
               color=plt.cm.viridis(i / len(keep)))
    ax.set_xticks(x, frame.index)
    ax.set_ylabel("accuracy")
    ax.set_title("Policies at the same token budget")
    ax.legend(frameon=False, fontsize=6.5, ncol=3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def build_all(results: Path, figures: Path) -> list[Path]:
    summary = pd.read_csv(results / "summary.csv")
    queries = pd.read_csv(results / "queries.csv.gz")
    metrics = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    scale_path = results / "scale.json"
    scale = json.loads(scale_path.read_text(encoding="utf-8")) if scale_path.exists() else None
    made = [decay_curves(summary, metrics, figures / "fig1_decay.png"),
            retention_curve(queries, metrics, figures / "fig2_retention.png"),
            policy_bars(summary, figures / "fig3_policies.png"),
            lambda_star_surface(metrics, scale, figures / "fig4_lambda_star.png")]
    return made


if __name__ == "__main__":
    for path in build_all(Path("results"), Path("figures")):
        print("wrote", path)
