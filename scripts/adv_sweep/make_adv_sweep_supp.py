"""Supplementary table (.tex) and figure (.png/.pdf) of the cohort-adversary sweep, from step C's output only
(no W&B needed). Rows without a finished evaluation (e.g. runs 4-5 still training) are simply absent.

  python make_adv_sweep_supp.py --eval_csv $HOME/scratch/bgp/adv_sweep_eval/adv_sweep_eval.csv \
                                --out_dir  $HOME/scratch/bgp/adv_sweep_eval/supp

Figure: cohort probe (a) and scanner probe (b) after age removal against SSIM, mean and 95% CI over children;
dotted line = probe given age alone. Table: probes, age MAE, SSIM, and whether the adversary's training
cross-entropy fell below the prior-only classifier (from the W&B curves, step D; edit BEATS_PRIOR if needed).
"""
import argparse
from pathlib import Path

import pandas as pd

ORDER = ["baseline_pre", "adv_pre", "grl_conv_k1_lam0.01", "grl_conv_k1_lam0.1", "grl_conv_k1_lam1",
         "confusion_mlp_k5_lam0.1", "confusion_mlp_k5_lam1"]
LABEL = {"baseline_pre": "No adversary",
         "adv_pre": r"Paper adversary, $\lambda$ 0.01",
         "grl_conv_k1_lam0.01": r"Own optimizer, $\lambda$ 0.01",
         "grl_conv_k1_lam0.1": r"Own optimizer, $\lambda$ 0.1",
         "grl_conv_k1_lam1": r"Own optimizer, $\lambda$ 1",
         "confusion_mlp_k5_lam0.1": r"MLP head, 5 steps, $\lambda$ 0.1",
         "confusion_mlp_k5_lam1": r"MLP head, 5 steps, $\lambda$ 1"}
# adversary CE below the prior-only classifier during training? (paper run: Fig. 5a; sweep runs: step D curves)
BEATS_PRIOR = {"baseline_pre": "--", "adv_pre": "no", "grl_conv_k1_lam0.01": "yes",
               "grl_conv_k1_lam0.1": "yes", "grl_conv_k1_lam1": "yes"}
COLOR = {"baseline_pre": "#555555", "adv_pre": "#E07B39", "grl_conv_k1_lam0.01": "#9ECAE1",
         "grl_conv_k1_lam0.1": "#4292C6", "grl_conv_k1_lam1": "#08519C",
         "confusion_mlp_k5_lam0.1": "#A1D99B", "confusion_mlp_k5_lam1": "#238B45"}
MARKER = {"baseline_pre": "s", "adv_pre": "D"}


def ci(v, lo, hi):
    return f"{v:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(a.eval_csv)
    ev = ev[ev.name.isin(ORDER)].copy()
    ev["o"] = ev.name.map(ORDER.index)
    ev = ev.sort_values("o")
    age_coh, age_scn = ev.cohort_bacc_age_only.iloc[0], ev.scanner_bacc_age_only.iloc[0]
    n_scn = int(ev.n_scanners.iloc[0])

    # ---------------- table ----------------
    rows = []
    for _, r in ev.iterrows():
        rows.append(" & ".join([LABEL[r["name"]], BEATS_PRIOR.get(r["name"], "--"),
                                ci(r.cohort_bacc, r.cohort_lo, r.cohort_hi),
                                ci(r.scanner_bacc, r.scanner_lo, r.scanner_hi),
                                f"{r.age_mae:.1f}", f"{r.ssim:.3f}"]) + r" \\")
    tex = r"""\begin{table}[htbp]
\floatconts
  {tab:adv-sweep}
  {\caption{Cohort-adversary sweep, fine-tuned models at epoch 149 (150 epochs); $\lambda$: adversary
  weight. All heads are the paper's convolutional head. Own optimizer: the head is updated at every step with its own optimizer on a buffer of recent latents, whereas
  the paper's head shares the autoencoder's optimizer. Beats prior: the adversary's training cross-entropy
  fell below that of a classifier knowing only cohort frequencies. Probes: balanced accuracy on the frozen
  latents after age removal, internal test set, mean [95\% CI over children]; age alone """ + \
        f"{age_coh:.2f} (cohort) and {age_scn:.2f} (scanner); chance 0.20 and {1 / n_scn:.2f}." + r"""}}
  {\footnotesize
  \begin{tabular}{lccccc}
  \toprule
  Model & Beats prior & Cohort probe & Scanner probe & Age MAE (mo) & SSIM \\
  \midrule
  """ + "\n  ".join(rows) + r"""
  \bottomrule
  \end{tabular}}
\end{table}
"""
    (out / "tab_adv_sweep.tex").write_text(tex)

    # ---------------- figure ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), sharex=True, gridspec_kw={"wspace": 0.18})
    panels = [("cohort", "(a) cohort probe", age_coh, 0.20),
              ("scanner", f"(b) scanner probe ({n_scn} scanners)", age_scn, 1 / n_scn)]
    for ax, (k, title, age_ref, chance) in zip(axes, panels):
        for _, r in ev.iterrows():
            v, lo, hi = r[f"{k}_bacc"], r[f"{k}_lo"], r[f"{k}_hi"]
            dx = {"baseline_pre": -0.002, "adv_pre": 0.002}.get(r["name"], 0.0)   # same SSIM: dodge
            ax.errorbar(r.ssim + dx, v, yerr=[[v - lo], [hi - v]], fmt=MARKER.get(r["name"], "o"), ms=7,
                        color=COLOR[r["name"]], capsize=3, lw=1.2,
                        label=LABEL[r["name"]].replace(r"$\lambda$", "λ"))
        ax.axhline(age_ref, color="#777", lw=1, ls=":")
        ax.text(0.01, age_ref, " age alone", transform=ax.get_yaxis_transform(), va="bottom", fontsize=9,
                color="#555")
        ax.axhline(chance, color="#bbb", lw=0.8, ls="--")
        ax.text(0.01, chance, " chance", transform=ax.get_yaxis_transform(), va="bottom", fontsize=9, color="#888")
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("SSIM, internal test (higher = better)")
        if k == "cohort":
            ax.set_ylabel("balanced accuracy after age removal\n(lower = less information)")
        ax.set_ylim(0, 1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=3, fontsize=9, frameon=False)
    for e in ("png", "pdf"):
        fig.savefig(out / f"fig_adv_sweep_supp.{e}", dpi=300, bbox_inches="tight")
    print(ev[["name", "cohort_bacc", "scanner_bacc", "age_mae", "ssim"]].round(3).to_string(index=False))
    print("saved", out / "tab_adv_sweep.tex", out / "fig_adv_sweep_supp.png")


if __name__ == "__main__":
    main()
