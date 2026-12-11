#!/usr/bin/env python
"""
Per region: the change predicted by BrainChart, the in-house growth chart and the best diffusion model, against
the observed change (top), and the paired error difference with BrainChart (bottom), by starting age.

Input: change_per_pair_label_growth.csv written by growth_baseline.py (run with --brainchart_csv).
Top row: annualised change (% per year = change / interval in years), mean over a child's pairs, then over
children, per starting-age bin; band = 95% child-bootstrap CI of the observed change.
Bottom row: |error| of a predictor minus |error| of BrainChart (pp), per pair, averaged per child, 95% CI;
filled markers: CI excludes 0; below 0 = better than BrainChart.

python plot_brainchart_regions.py --csv $L/eval_s0.8/growth/change_per_pair_label_growth.csv \
    --cond nohist --out_dir $L/eval_s0.8/growth
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"GM": "Cortical GM", "WM": "White matter", "CSFv": "Ventricles"}
BLUE, GREY, INK, MUTED, DARK, BC = "#2a7ae2", "#8a8a8a", "#222222", "#666666", "#3d3d3d", "#b07cc6"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})


def boot(v, n_boot=1000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), np.nan, np.nan
    b = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--cond", default="nohist", help="best model condition (nohist = start scan)")
    p.add_argument("--cond_label", default="Diffusion model (start scan)")
    p.add_argument("--role", default="test")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    d = pd.read_csv(a.csv)
    d = d[(d.role == a.role) & d.label_name.isin(NAMES)]
    edges = list(range(12, 85, 12))
    bins = [f"{lo}-{hi}" for lo, hi in zip(edges[:-1], edges[1:])]
    edges[0], edges[-1] = -1, 999
    d["age_bin"] = pd.cut(d.starting_age_bef_norm, edges, labels=bins).astype(str)
    d["years"] = d.delta_age / 12.0
    bins = [b for b in bins if b in set(d.age_bin)]
    x = np.arange(len(bins))
    nkid = d[d.cond == "copy"].groupby("age_bin").subject_key.nunique().reindex(bins).fillna(0).astype(int)

    preds = [("brainchart", "BrainChart (share of cerebrum)", BC, "-"), ("growth", "Growth chart (training)", GREY, "--"),
             (a.cond, a.cond_label, BLUE, "-")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.9), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1], "hspace": 0.12, "wspace": 0.28})
    rows = []
    for j, lab in enumerate(NAMES):
        top, bot = axes[0, j], axes[1, j]
        g = d[d.label_name == lab]
        # observed (from any condition's true_change; copy rows hold one per pair)
        obs = g[g.cond == "copy"].assign(v=lambda t: t.true_change / t.years)
        st = [boot(obs[obs.age_bin == b].groupby("subject_key").v.mean(), a.n_boot) for b in bins]
        m, lo, hi = map(np.array, zip(*st))
        top.fill_between(x, lo, hi, color=INK, alpha=0.08, lw=0)
        top.plot(x, m, color=INK, lw=1.8, marker="o", ms=3.4, mec="white", mew=0.5, label="Observed")
        for c, name, col, ls in preds:
            gc = g[g.cond == c].assign(v=lambda t: t.pred_change / t.years)
            if gc.empty:
                continue
            mm = [gc[gc.age_bin == b].groupby("subject_key").v.mean().mean() for b in bins]
            top.plot(x, mm, color=col, ls=ls, lw=1.5, marker="o", ms=3.0, mec="white", mew=0.5, label=name)
        top.axhline(0, color=MUTED, lw=0.6)
        top.set_title(NAMES[lab], fontsize=8, color=INK, loc="left")
        top.spines[["top", "right"]].set_visible(False)
        top.grid(axis="y", color="#e3e3e3", lw=0.6)
        # paired error difference vs BrainChart
        w = g.pivot_table(index=["age_bin", "subject_key", "pair_id"], columns="cond", values="err")
        bot.axhline(0, color=INK, lw=0.8)
        for k, (c, name, col, ls) in enumerate(preds[1:]):
            if c not in w or "brainchart" not in w:
                continue
            dd = (w[c] - w["brainchart"]).dropna().reset_index()
            off = (k - 0.5) * 0.18
            for i, b in enumerate(bins):
                v = dd[dd.age_bin == b].groupby("subject_key")[0].mean()
                mm, lo_, hi_ = boot(v, a.n_boot)
                sig = (hi_ < 0) or (lo_ > 0)
                bot.plot([i + off, i + off], [lo_, hi_], color=col, lw=1.5)
                bot.plot(i + off, mm, "o", ms=4, color=col, mfc=col if sig else "white", mec=col, mew=1.1,
                         label=name if i == 0 else None)
                rows.append({"region": NAMES[lab], "age_bin": b, "comparison": f"{c} - brainchart",
                             "children": len(v), "diff": mm, "lo": lo_, "hi": hi_})
        bot.spines[["top", "right"]].set_visible(False)
        bot.grid(axis="y", color="#e3e3e3", lw=0.6)
        bot.set_xticks(x)
        bot.set_xticklabels([f"{b}\nn={n}" for b, n in zip(bins, nkid)], fontsize=6.3)
    axes[0, 0].set_ylabel("change (% per year)")
    axes[1, 0].set_ylabel("|error| - |error BrainChart|\n(pp; < 0 = better)")
    for ax in axes[1]:
        ax.set_xlabel("starting age (months)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=6.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out_dir, f"fig_brainchart_regions_{a.cond}.{ext}"), bbox_inches="tight", dpi=300)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(a.out_dir, f"brainchart_regions_{a.cond}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    print(f"[done] {a.out_dir}/fig_brainchart_regions_{a.cond}.pdf")


if __name__ == "__main__":
    main()
