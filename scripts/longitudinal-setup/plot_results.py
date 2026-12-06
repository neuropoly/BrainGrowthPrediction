#!/usr/bin/env python
"""
Paper figures and LaTeX tables from analyze_predictions.py outputs (LNCS text width, PDF + PNG).

  fig_main_error.pdf      error in volume change per condition (test, child-level mean, 95% CI),
                          copy and autoencoder round-trip shown as references
  fig_error_by_bin.pdf    error by interval and by starting age, main conditions
  fig_pred_vs_true.pdf    predicted vs observed change per region (main model), coloured by cohort
  fig_paired.pdf          paired differences (history, cohort, model vs references), 0 = no effect
  fig_examples.pdf        start / true follow-up / prediction / |error| slices for 3 test pairs
                          (needs the NIfTIs; skipped with --no_examples)
  table_main.tex, table_cohort.tex, table_consistency.tex

python plot_results.py --analysis_dir $EV/analysis --eval_dir $EV --ae_recon_dir $E/recon_nifti/baseline_pre \
    --out_dir $EV/figures
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# validated categorical slots (light mode), in fixed order; references in neutral gray
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
REF = "#8a8a8a"
INK, INK2, GRID = "#191919", "#666666", "#e4e3dd"

NAMES = {
    "copy": "No change (copy)",
    "pop": "Covariates only",
    "edit": "Start scan edited by stage 1",
    "edit_diff": "Edited, self-referenced",
    "nohist_diff": "Start scan, self-referenced",
    "hist_diff": "Start + prev., self-referenced",
    "nohist_nocohort": "Start scan, cohort hidden",
    "nohist": "Start scan",
    "hist_masked": "History model, no prev. scan",
    "hist": "Start + previous scan",
    "nohist_oracle": "Start scan + true volumes",
    "hist_oracle": "Start + prev. + true volumes",
    "nohist_chain": "Start scan, chained",
    "ae_roundtrip": "Autoencoder round-trip",
}
COHORT = {"hc-bcp": "BCP", "hc-calgary-preschool": "Calgary", "hc-new-england": "New England",
          "hc-masivar": "MASiVar"}
LABEL = {"GM": "Cortical GM", "WM": "White matter", "CSFv": "Ventricles"}
TEXTWIDTH = 4.8   # LNCS text width in inches (12.2 cm)


def style():
    plt.rcParams.update({
        "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 300, "font.family": "DejaVu Sans",
    })


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] {name}")


def cond_color(c):
    return REF if c in ("copy", "ae_roundtrip") else C1


# ---------------------------------------------------------------------------
def fig_main(a, out, role):
    t = pd.read_csv(os.path.join(a, "summary_overall.csv"))
    t = t[(t.role == role) & (t.cond != "nohist_chain") & ~t.cond.str.endswith("_self")]
    order = [c for c in NAMES if c in set(t.cond)]
    t = t.set_index("cond").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 0.26 * len(t) + 0.6))
    y = np.arange(len(t))[::-1]
    ax.grid(axis="y", visible=False)
    for yi, r in zip(y, t.itertuples()):
        col = cond_color(r.cond)
        ax.plot([r.lo, r.hi], [yi, yi], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.err_mean, yi, "o", ms=6, color=col, mec="white", mew=1.2, zorder=3)
        ax.text(r.hi, yi, f"  {r.err_mean:.2f}", va="center", fontsize=6.5, color=INK2)
    ae = t[t.cond == "ae_roundtrip"]
    if len(ae):
        ax.axvline(ae.err_mean.iloc[0], color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.set_yticks(y, [NAMES[c] for c in t.cond])
    ax.set_xlabel("|predicted − observed| volume change (percentage points)")
    ax.set_xlim(left=0)
    n = t.children.max()
    ax.set_title(f"Error in volume change, GM / WM / ventricles ({role}, {n} children; mean, 95% CI)",
                 loc="left")
    save(fig, out, f"fig_main_error_{role}")


def fig_bins(a, out, role, conds):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.0), sharey=True,
                             gridspec_kw={"width_ratios": [4, 6]})
    for ax, (fname, col, title) in zip(axes, [("summary_by_interval.csv", "dt_bin", "By interval (months)"),
                                              ("summary_by_start_age.csv", "age_bin", "By starting age (months)")]):
        t = pd.read_csv(os.path.join(a, fname))
        t = t[t.role == role]
        bins = bin_order(t[col])
        x = np.arange(len(bins))
        cols = {c: k for c, k in zip([c for c in conds if c not in ("copy", "ae_roundtrip")], [C1, C2, C3])}
        cols.update({"copy": REF, "ae_roundtrip": REF})
        for c in conds:
            g = t[t.cond == c].set_index(col).reindex(bins)
            if g.err_mean.isna().all():
                continue
            ls = (0, (2, 2)) if c == "ae_roundtrip" else ("-" if c != "copy" else (0, (5, 2)))
            ax.plot(x, g.err_mean, color=cols[c], lw=2, ls=ls, marker="o", ms=4, mec="white", mew=1,
                    label=NAMES[c])
            if c not in ("copy", "ae_roundtrip"):
                ax.fill_between(x, g.lo, g.hi, color=cols[c], alpha=0.12, lw=0)
        ns = t[t.cond == conds[0]].set_index(col).reindex(bins).children
        short = [b.replace(" mo", "") for b in bins]
        ax.set_xticks(x, [f"{b}\nn={int(nv)}" if pd.notna(nv) else b for b, nv in zip(short, ns)], fontsize=6)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("|error| in change (pp)")
    axes[0].set_ylim(bottom=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, out, f"fig_error_by_bin_{role}")


def fig_scatter(a, out, role, cond):
    t = pd.read_csv(os.path.join(a, "change_per_pair_label.csv"))
    t = t[(t.role == role) & (t.cond == cond) & t.label_name.isin(LABEL)]
    if t.empty:
        return
    present = set(t.dataset)
    cohorts = [c for c in COHORT if c in present] + sorted(present - set(COHORT))
    ccol = {c: k for c, k in zip(cohorts, [C1, C2, C3] + [REF] * 10)}   # max 3 hues, rest gray
    labs = [l for l in LABEL if l in set(t.label_name)]
    fig, axes = plt.subplots(1, len(labs), figsize=(TEXTWIDTH, 1.75))
    axes = np.atleast_1d(axes)
    for ax, lab in zip(axes, labs):
        g = t[t.label_name == lab]
        lim = np.nanpercentile(np.r_[g.true_change, g.pred_change], [1, 99])
        pad = 0.08 * (lim[1] - lim[0] + 1e-9)
        lim = (lim[0] - pad, lim[1] + pad)
        ax.plot(lim, lim, color=REF, lw=0.8, ls=(0, (2, 2)), zorder=1)
        ax.axhline(0, color=GRID, lw=0.8, zorder=0)
        for c in cohorts:
            h = g[g.dataset == c]
            ax.scatter(h.true_change, h.pred_change, s=9, color=ccol[c], edgecolors="white",
                       linewidths=0.4, alpha=0.85, label=COHORT.get(c, c), zorder=2)
        r = g[["true_change", "pred_change"]].corr().iloc[0, 1]
        ax.text(0.03, 0.97, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_title(LABEL[lab], loc="left")
        ax.set_xlabel("observed change (%)")
    axes[0].set_ylabel(f"predicted change (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.1),
               title=f"{NAMES.get(cond, cond)}, each point = one test pair", title_fontsize=6.5)
    save(fig, out, f"fig_pred_vs_true_{role}_{cond}")


def fig_paired(a, out, role):
    t = pd.read_csv(os.path.join(a, "paired_differences.csv"))
    t = t[(t.role == role) & ~t.comparison.str.contains("copy|ae_roundtrip")].reset_index(drop=True)
    if t.empty:
        return
    nice = lambda s: " − ".join(NAMES.get(x.strip(), x.strip()) for x in s.split(" - "))
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 0.26 * len(t) + 0.6))
    y = np.arange(len(t))[::-1]
    ax.grid(axis="y", visible=False)
    ax.axvline(0, color=INK2, lw=0.8)
    for yi, r in zip(y, t.itertuples()):
        sig = (r.hi < 0) or (r.lo > 0)
        ax.plot([r.lo, r.hi], [yi, yi], color=C1, lw=2, solid_capstyle="round")
        ax.plot(r.err_diff_pp, yi, "o", ms=6, color=C1 if sig else "white", mec=C1, mew=1.2, zorder=3)
    ax.set_yticks(y, [f"{nice(c)}\n({p}, {n} children)" for c, p, n in zip(t.comparison, t.pairs, t.children)],
                  fontsize=6)
    ax.set_xlabel("difference in |error| (pp); negative = first condition better")
    ax.set_title(f"Paired differences, same pairs and noise ({role}; filled = 95% CI excludes 0)",
                 loc="left")
    save(fig, out, f"fig_paired_{role}")


def fig_diagnostics(a, out, role, cond):
    """Per region and starting-age bin: correlation of predicted with observed change (individual
    signal) and mean signed error (bias), for the model, its self-referenced version and the AE bound."""
    f = os.path.join(a, "diagnostics_by_region.csv")
    if not os.path.exists(f):
        return
    t = pd.read_csv(f)
    t = t[t.role == role]
    conds = [c for c in [cond, f"{cond}_diff", "ae_roundtrip"] if c in set(t.cond)]
    labs = [l for l in LABEL if l in set(t.label_name)]
    bins = bin_order(t.age_bin)
    cols = {cond: C1, f"{cond}_diff": C2, "ae_roundtrip": REF}
    fig, axes = plt.subplots(2, len(labs), figsize=(TEXTWIDTH, 3.2), sharex=True, sharey="row")
    axes = np.atleast_2d(axes)
    x = np.arange(len(bins))
    for j, lab in enumerate(labs):
        for c in conds:
            g = t[(t.cond == c) & (t.label_name == lab)].set_index("age_bin").reindex(bins)
            ls = (0, (2, 2)) if c == "ae_roundtrip" else "-"
            kw = dict(color=cols[c], lw=2, ls=ls, marker="o", ms=4, mec="white", mew=1, label=NAMES.get(c, c))
            axes[0, j].plot(x, g.r_pred_true, **kw)
            axes[1, j].plot(x, g.mean_signed_err, **kw)
        axes[0, j].set_title(LABEL[lab], loc="left")
        axes[0, j].axhline(0, color=INK2, lw=0.6)
        axes[1, j].axhline(0, color=INK2, lw=0.6)
        n = (t[(t.cond == conds[0]) & (t.label_name == lab)].set_index("age_bin")
             .reindex(bins).n_pairs)
        axes[1, j].set_xticks(x, [f"{b.replace(' mo', '')}\nn={int(v)}" if pd.notna(v) else b.replace(" mo", "")
                                  for b, v in zip(bins, n)], fontsize=5.5)
        axes[1, j].set_xlabel("starting age (months)")
        for ax in axes[:, j]:
            ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("r (predicted vs\nobserved change)")
    axes[1, 0].set_ylabel("bias (pp)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), frameon=False, bbox_to_anchor=(0.5, 1.06))
    save(fig, out, f"fig_diagnostics_{role}_{cond}")


def bin_order(values):
    """Sort labels like '12-24 mo', '<=6 mo', '>24 mo' by their first number."""
    import re
    def key(b):
        m = re.search(r"\d+", str(b))
        return (int(m.group()) if m else 0, str(b).startswith(">"))
    return sorted([v for v in pd.unique(values) if isinstance(v, str)], key=key)


def fig_examples(eval_dir, a, out, role, cond, ae_recon_dir, n=3):
    import nibabel as nib
    t = pd.read_csv(os.path.join(a, "change_per_pair_label.csv"))
    t = t[(t.role == role) & (t.cond == cond)]
    per_pair = t.groupby(["pair_id", "dataset"]).err.mean().reset_index()
    if per_pair.empty:
        return
    # one pair per cohort, at that cohort's median error (typical, not cherry-picked)
    picks = []
    for d, g in per_pair.groupby("dataset"):
        g = g.sort_values("err")
        picks.append(g.iloc[len(g) // 2])
    picks = picks[:n]
    man = pd.read_csv(os.path.join(eval_dir, "recon_manifest.csv"))
    pairs = pd.read_csv(os.path.join(eval_dir, "pairs_evaluated.csv")).set_index("pair_id")
    cols = ["Start (input)", "Follow-up (AE recon.)", "Prediction", "|Prediction − follow-up|*"]
    fig, axes = plt.subplots(len(picks), 4, figsize=(TEXTWIDTH, 1.25 * len(picks) + 0.35),
                             layout="constrained")
    axes = np.atleast_2d(axes)
    for i, p in enumerate(picks):
        m = man[(man.pair_id == p.pair_id) & (man.arm == cond) & (man.k == 0)].iloc[0]
        r = pairs.loc[p.pair_id]
        st_in = os.path.join(os.path.dirname(m.input_path), f"{r.starting_scan_id}.nii.gz")
        fu_rec = os.path.join(ae_recon_dir, f"{r.followup_scan_id}.nii.gz") if ae_recon_dir else m.input_path
        if not os.path.exists(fu_rec):
            fu_rec = m.input_path
        def robust(v):
            """Scale to the 1st-99th percentile of the brain (non-zero) voxels, so that a global
            intensity offset between scans is not shown as a difference."""
            nz = v[v > 0.02]
            lo, hi = (np.percentile(nz, [1, 99]) if nz.size else (0, 1))
            return np.clip((v - lo) / (hi - lo + 1e-8), 0, 1) * (v > 0.02)
        vols = [robust(nib.load(f).get_fdata()) for f in (st_in, fu_rec, m.recon_path)]
        vols.append(np.abs(vols[2] - vols[1]))
        z = vols[0].shape[2] // 2
        for j, v in enumerate(vols):
            ax = axes[i, j]
            sl = np.rot90(v[:, :, z])
            if j < 3:
                ax.imshow(sl, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(sl, cmap="magma", vmin=0, vmax=0.3)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(cols[j], fontsize=6.5)
        axes[i, 0].set_ylabel(f"{COHORT.get(p.dataset, p.dataset)}\n{r.starting_age_bef_norm:.0f}→"
                              f"{r.starting_age_bef_norm + r.delta_age:.0f} mo", fontsize=6.5)
    fig.suptitle(f"{NAMES.get(cond, cond)}: test pairs at each cohort's median error (axial, mid-slice)\n"
                 "*each image scaled to its own brain intensity range (1st-99th percentile) first",
                 fontsize=7)
    save(fig, out, f"fig_examples_{role}_{cond}")


# ---------------------------------------------------------------------------
def tex_table(df, path, caption, label):
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\\label{" + label + "}\n")
        f.write("\\setlength{\\tabcolsep}{4pt}\n")
        f.write(df.to_latex(index=False, escape=False, column_format="l" + "c" * (df.shape[1] - 1)))
        f.write("\\end{table}\n")
    print(f"[tex] {os.path.basename(path)}")


def ci(m, lo, hi, nd=2):
    return f"{m:.{nd}f} {{\\scriptsize [{lo:.{nd}f}, {hi:.{nd}f}]}}"


def tables(a, out, role):
    t = pd.read_csv(os.path.join(a, "summary_overall.csv"))
    t = t[t.role.isin(["test", "external_hc"]) & ~t.cond.str.endswith("_self")]
    order = [c for c in NAMES if c in set(t.cond)]
    rows = []
    for c in order:
        row = {"Condition": NAMES[c]}
        for r_, col in [("test", "Test"), ("external_hc", "MASiVar")]:
            g = t[(t.cond == c) & (t.role == r_)]
            row[col] = ci(g.err_mean.iloc[0], g.lo.iloc[0], g.hi.iloc[0]) if len(g) else "--"
        rows.append(row)
    tex_table(pd.DataFrame(rows), os.path.join(out, "table_main.tex"),
              "Absolute error in regional volume change (percentage points; mean over cortical GM, WM and "
              "ventricles; child-level mean [95\\% CI]).", "tab:main")

    t = pd.read_csv(os.path.join(a, "summary_by_cohort.csv"))
    t = t[(t.role == "test") & ~t.cond.str.endswith("_self")]
    present = set(t.dataset)
    cohorts = [c for c in COHORT if c in present] + sorted(present - set(COHORT))
    # column header: children per cohort from the no-change reference (all pairs), so that a
    # condition evaluated on fewer pairs (chained) does not create a second set of columns
    ref = t[t.cond == "copy"].set_index("dataset").children
    head = {d: f"{COHORT.get(d, d)} (n={int(ref[d]) if d in ref else 0})" for d in cohorts}
    rows = []
    for c in order:
        row = {"Condition": NAMES[c]}
        for d in cohorts:
            g = t[(t.cond == c) & (t.dataset == d)]
            row[head[d]] = f"{g.err_mean.iloc[0]:.2f}" if len(g) and pd.notna(g.err_mean.iloc[0]) else "--"
        rows.append(row)
    tex_table(pd.DataFrame(rows), os.path.join(out, "table_cohort.tex"),
              "Error in volume change per test cohort (percentage points; n = children).", "tab:cohort")

    f = os.path.join(a, "temporal_consistency.csv")
    if os.path.exists(f):
        t = pd.read_csv(f)
        t = t[t.role == "test"]
        rows = [{"Region": LABEL.get(r.label_name, r.label_name), "Pairs": int(r.pairs),
                 "|direct − chained| (pp)": ci(r.abs_direct_minus_chained_pp, r.lo, r.hi)}
                for r in t.itertuples()]
        if rows:
            tex_table(pd.DataFrame(rows), os.path.join(out, "table_consistency.tex"),
                      "Temporal consistency: difference between direct and chained predictions of the same "
                      "follow-up (percentage points).", "tab:consistency")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--analysis_dir", required=True)
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--role", default="test")
    p.add_argument("--main_cond", default="hist", help="model shown in the scatter and example figures")
    p.add_argument("--bin_conds", nargs="+", default=["copy", "nohist", "hist", "ae_roundtrip"])
    p.add_argument("--ae_recon_dir", default=None,
                   help="folder with AE reconstructions of the real scans (<scan_id>.nii.gz)")
    p.add_argument("--no_examples", action="store_true")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    style()
    A = a.analysis_dir
    fig_main(A, a.out_dir, a.role)
    fig_bins(A, a.out_dir, a.role, a.bin_conds)
    fig_scatter(A, a.out_dir, a.role, a.main_cond)
    fig_paired(A, a.out_dir, a.role)
    fig_diagnostics(A, a.out_dir, a.role, a.main_cond)
    if not a.no_examples:
        fig_examples(a.eval_dir, A, a.out_dir, a.role, a.main_cond, a.ae_recon_dir)
    tables(A, a.out_dir, a.role)


if __name__ == "__main__":
    main()