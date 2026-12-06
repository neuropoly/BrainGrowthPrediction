#!/usr/bin/env python
"""
Per-region results for all SIAM labels (not only GM / WM / ventricles).

Reads change_per_pair_label.csv written by analyze_predictions.py run with --labels <all regions>
(see ac/13_all_regions.sh) and writes, for one role:
  fig_regions_<role>_<cond>.pdf/png     (a) error per region: no change, model, AE round trip
                                        (b) paired difference model - no change (filled = CI excludes 0)
                                        (c) within-region r(predicted, observed change): model vs AE
  fig_regions_by_age_<role>_<cond>.pdf/png   model - no change per region x starting-age bin (heatmap)
  table_regions_<role>_<cond>.tex / regions_<role>_<cond>.csv

Errors are averaged per child, then over children; 95% CIs from bootstrap resampling of children.

python plot_regions.py --change_csv $EV/analysis_allregions/change_per_pair_label.csv \
    --out_dir $EV/figures_allregions --cond nohist
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap

NAMES = {"GM": "Cortical GM", "WM": "White matter", "CSF": "External CSF", "CSFv": "Ventricles",
         "cerGM": "Cerebellar GM", "Thal": "Thalamus", "Pal": "Pallidum", "Put": "Putamen",
         "Caud": "Caudate", "Accu": "Accumbens", "Amyg": "Amygdala", "Hippo": "Hippocampus"}
ORDER = list(NAMES)
BLUE, ORANGE, GREY, INK, MUTED = "#2a7ae2", "#f26b2a", "#8a8a8a", "#222222", "#666666"
plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "pdf.fonttype": 42})


def child_boot(per_child, n_boot=1000, seed=0):
    """mean over children and 95% bootstrap CI (per_child: 1-D array of child means)."""
    x = np.asarray(per_child, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def region_stats(d, cond, n_boot):
    rows = []
    for lab in [l for l in ORDER if l in set(d.label_name)] + sorted(set(d.label_name) - set(ORDER)):
        g = d[d.label_name == lab]
        w = g.pivot_table(index=["subject_key", "pair_id"], columns="cond", values="err")
        if cond not in w or "copy" not in w:
            continue
        w = w.dropna(subset=[cond, "copy"])
        child = w.groupby(level="subject_key").mean()
        r = {"label": lab, "region": NAMES.get(lab, lab), "children": len(child), "pairs": len(w)}
        for c, key in [("copy", "copy"), (cond, "model"), ("ae_roundtrip", "ae")]:
            if c in child:
                r[f"{key}"], r[f"{key}_lo"], r[f"{key}_hi"] = child_boot(child[c], n_boot)
        r["diff"], r["diff_lo"], r["diff_hi"] = child_boot(child[cond] - child["copy"], n_boot)
        gp = g.pivot_table(index="pair_id", columns="cond", values=["pred_change", "true_change"])
        for c, key in [(cond, "r_model"), ("ae_roundtrip", "r_ae")]:
            if ("pred_change", c) in gp:
                x = gp[[("pred_change", c), ("true_change", c)]].dropna()
                r[key] = np.corrcoef(x.iloc[:, 0], x.iloc[:, 1])[0, 1] if len(x) > 2 else np.nan
        r["mean_abs_true_change"] = g[g.cond == "copy"].true_change.abs().mean()
        rows.append(r)
    return pd.DataFrame(rows)


def fig_regions(t, cond_label, out, title):
    n = len(t)
    y = np.arange(n)[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 0.24 * n + 1.0), sharey=True,
                             gridspec_kw={"width_ratios": [1.3, 1.0, 0.8], "wspace": 0.08})
    a, b, c = axes
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#e3e3e3", lw=0.6)
        ax.set_axisbelow(True)
    off = 0.22
    for dy, key, col, lab, ls in [(off, "copy", GREY, "No change", "-"), (0, "model", BLUE, cond_label, "-"),
                                  (-off, "ae", GREY, "Autoencoder round trip", ":")]:
        if key not in t:
            continue
        a.errorbar(t[key], y + dy, xerr=[(t[key] - t[f"{key}_lo"]).clip(lower=0).fillna(0),
                                         (t[f"{key}_hi"] - t[key]).clip(lower=0).fillna(0)], fmt="o",
                   color=col, ms=3.5, mec=col if ls == ":" else "white", mew=0.9 if ls == ":" else 0.5,
                   elinewidth=1.4, capsize=0, label=lab, mfc=col if ls == "-" else "white")
    a.set_yticks(y)
    a.set_yticklabels([f"{r}" for r in t.region])
    a.set_xlabel("|error| in volume change (pp)")
    a.set_xlim(left=0)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="upper center",
               ncol=3, bbox_to_anchor=(0.5, 0.985))
    a.set_title("(a) error", loc="left", fontsize=7.5)

    sig = (t.diff_hi < 0) | (t.diff_lo > 0)
    b.axvline(0, color=INK, lw=0.8)
    for yy, (_, r), s in zip(y, t.iterrows(), sig):
        col = BLUE if r["diff"] < 0 else ORANGE
        b.plot([r.diff_lo, r.diff_hi], [yy, yy], color=col, lw=1.6)
        b.plot(r["diff"], yy, "o", ms=4, color=col, mfc=col if s else "white", mec=col, mew=1)
    b.set_xlabel("model - no change (pp)\nnegative = model better")
    b.set_title("(b) paired difference", loc="left", fontsize=7.5)

    c.axvline(0, color=INK, lw=0.8)
    if "r_model" in t:
        c.plot(t.r_model, y, "o", ms=3.5, color=BLUE, mec="white", mew=0.5, label=cond_label)
    if "r_ae" in t:
        c.plot(t.r_ae, y, "o", ms=3.5, color=GREY, mfc="white", mew=1, label="AE round trip")
    c.set_xlim(-0.3, 1.0)
    c.set_xlabel("r(predicted, observed change)")
    c.set_title("(c) individual signal", loc="left", fontsize=7.5)
    fig.suptitle(title, fontsize=7.5, color=INK, y=1.03)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def fig_by_age(d, cond, order, out, title, n_boot):
    if "age_bin" not in d:
        return
    bins = [b for b in pd.unique(d.age_bin.dropna())]
    bins = sorted(bins, key=lambda s: float(str(s).split("-")[0]))
    M = np.full((len(order), len(bins)), np.nan)
    S = np.zeros_like(M, dtype=bool)
    ncld = {}
    for i, lab in enumerate(order):
        for j, bn in enumerate(bins):
            g = d[(d.label_name == lab) & (d.age_bin == bn)]
            w = g.pivot_table(index=["subject_key", "pair_id"], columns="cond", values="err")
            if cond not in w or "copy" not in w:
                continue
            ch = (w[cond] - w["copy"]).dropna().groupby(level="subject_key").mean()
            m, lo, hi = child_boot(ch, n_boot)
            M[i, j], S[i, j] = m, (hi < 0) | (lo > 0)
            ncld[bn] = len(ch)
    lim = np.nanmax(np.abs(M)) if np.isfinite(M).any() else 1
    lim = lim if lim > 0 else 1
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
    fig, ax = plt.subplots(figsize=(0.62 * len(bins) + 1.6, 0.24 * len(order) + 0.9))
    im = ax.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:+.1f}" + ("*" if S[i, j] else ""), ha="center", va="center",
                        fontsize=6, color=INK)
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{b}\nn={ncld.get(b, 0)}" for b in bins], fontsize=6.3, color=MUTED)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([NAMES.get(l, l) for l in order])
    ax.set_xlabel("starting age (children per bin)")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label("model - no change (pp)\nblue = model better", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_title(title + "   (* 95% CI excludes 0)", fontsize=7, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def write_table(t, cond_label, path):
    f = lambda m, lo, hi: f"{m:.2f} {{\\scriptsize [{lo:.2f}, {hi:.2f}]}}"
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Error in volume change per region (test; pp; child-level mean [95\% CI]). "
             r"$r$: correlation between predicted and observed change within the region.}\label{tab:regions}",
             r"\setlength{\tabcolsep}{3pt}\scriptsize", r"\begin{tabular}{lccccc}", r"\toprule",
             rf"Region & No change & {cond_label} & Model $-$ no change & $r$ model & $r$ AE \\", r"\midrule"]
    for _, r in t.iterrows():
        lines.append(f"{r.region} & {f(r['copy'], r.copy_lo, r.copy_hi)} & {f(r.model, r.model_lo, r.model_hi)} & "
                     f"{f(r['diff'], r.diff_lo, r.diff_hi)} & {r.get('r_model', np.nan):.2f} & "
                     f"{r.get('r_ae', np.nan):.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--change_csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--role", default="test")
    p.add_argument("--cond", default="nohist")
    p.add_argument("--cond_label", default=None)
    p.add_argument("--n_boot", type=int, default=1000)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    label = a.cond_label or {"nohist": "Start scan", "hist": "Start + previous scan",
                             "hist_diff": "Self-referenced"}.get(a.cond, a.cond)
    d = pd.read_csv(a.change_csv)
    d = d[d.role == a.role].copy()
    if a.cond not in set(d.cond):
        print(f"[skip] condition {a.cond} not in {a.change_csv}")
        return
    d["err"] = (d.pred_change - d.true_change).abs()
    t = region_stats(d, a.cond, a.n_boot)
    tag = f"{a.role}_{a.cond}"
    t.to_csv(os.path.join(a.out_dir, f"regions_{tag}.csv"), index=False)
    pd.set_option("display.width", 200)
    print(t[["region", "children", "pairs", "mean_abs_true_change", "copy", "model", "ae", "diff", "diff_lo",
             "diff_hi", "r_model", "r_ae"]].round(3).to_string(index=False))
    n_ch = d.subject_key.nunique()
    fig_regions(t, label, os.path.join(a.out_dir, f"fig_regions_{tag}"),
                f"Error in volume change per region ({a.role}, {n_ch} children; mean, 95% CI)")
    fig_by_age(d, a.cond, list(t.label), os.path.join(a.out_dir, f"fig_regions_by_age_{tag}"),
               f"{label} - no change, by region and starting age", a.n_boot)
    write_table(t, label, os.path.join(a.out_dir, f"table_regions_{tag}.tex"))
    print(f"[done] {a.out_dir}")


if __name__ == "__main__":
    main()