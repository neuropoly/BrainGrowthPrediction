"""Step D of the adversary sweep: one table and one figure from step C (adv_sweep_eval.csv) and the W&B training
curves of each run (adversary cross-entropy vs the prior-only classifier).

  table  adv_sweep_summary.csv / .tex : per model, did the adversary beat the prior during training, cohort and
                                        scanner probe after age removal (95% CI), age MAE, SSIM
  figure fig_adv_sweep.png / .pdf      : (a) adversary CE minus prior CE during training, per run
                                         (b) cohort probe vs SSIM: does any setting remove cohort information,
                                             and at what cost in fidelity?

W&B: each training folder contains wandb_run_id.txt ("<id> <name>"); the history is read with the W&B API
(run on the login node, which has internet; `wandb login` once). Without W&B, use --no_wandb.

Usage
  python collect_adv_sweep.py --eval_csv $EVAL_OUT/adv_sweep_eval.csv --out_dir $EVAL_OUT \
      --run baseline_pre=$BASE/ae_midl/baseline_pretrained_s0 adv_pre=$BASE/ae_midl/adv_pretrained_s0 \
            grl_conv_k1_lam0.01=$BASE/adv_sweep/grl_conv_k1_lam0.01 ... \
      --wandb_entity <your W&B user or team>
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PRIOR_CE_PAPER = 1.416        # prior-only CE of the paper's runs (cohorts under the 1/sqrt(n) sampler)
LABEL = {"baseline_pre": "fine-tuned, no adversary", "adv_pre": "paper adversary (λ 0.01, head ×0.01)",
         "grl_conv_k0_lam0.01": "replica of the paper", "grl_conv_k1_lam0.01": "conv, full-rate head, λ 0.01",
         "grl_conv_k1_lam0.1": "conv, full-rate head, λ 0.1", "grl_conv_k1_lam1": "conv, full-rate head, λ 1",
         "confusion_mlp_k5_lam0.1": "MLP, 5 head steps, λ 0.1", "confusion_mlp_k5_lam1": "MLP, 5 head steps, λ 1"}


def wandb_history(run_dir, entity, project, epoch_steps=None):
    import wandb
    rid, _ = open(Path(run_dir) / "wandb_run_id.txt").read().split()
    run = wandb.Api().run(f"{entity}/{project}/{rid}")
    keys = ["Train/Site/ce_loss", "Train/Site/prior_ce", "Train/Site/ce_minus_prior", "_step"]
    h = pd.DataFrame(list(run.scan_history(keys=keys)))
    if h.empty:
        return h
    if "Train/Site/prior_ce" not in h:                                  # paper runs (v1): not logged
        h["Train/Site/prior_ce"] = PRIOR_CE_PAPER
    h["ce_minus_prior"] = h["Train/Site/ce_loss"] - h["Train/Site/prior_ce"]
    return h.dropna(subset=["Train/Site/ce_loss"]).sort_values("_step")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--run", nargs="*", default=[], help="name=training output folder (for the W&B curves)")
    ap.add_argument("--wandb_entity", default=None)
    ap.add_argument("--project_paper", default="ae-midl", help="W&B project of baseline_pre / adv_pre")
    ap.add_argument("--project_sweep", default="ae-midl-adv-sweep")
    ap.add_argument("--no_wandb", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ev = pd.read_csv(a.eval_csv)
    runs = dict(kv.split("=", 1) for kv in a.run)

    hist = {}
    if not a.no_wandb and runs:
        for name, d in runs.items():
            proj = a.project_paper if name in ("baseline_pre", "adv_pre", "adv_scratch") else a.project_sweep
            try:
                h = wandb_history(d, a.wandb_entity, proj)
                if len(h):
                    hist[name] = h
                    print(f"[wandb] {name}: {len(h)} points")
            except Exception as e:                                        # noqa: BLE001 - report and go on
                print(f"[wandb] {name}: {e}")
    # did the adversary ever beat the prior? (last 20% of training, smoothed)
    ev["adv_ce_minus_prior_end"] = np.nan
    ev["adv_beats_prior"] = ""
    for name, h in hist.items():
        tail = h.ce_minus_prior.iloc[int(0.8 * len(h)):]
        v = float(tail.rolling(5, min_periods=1).mean().min())
        ev.loc[ev.name == name, "adv_ce_minus_prior_end"] = v
        ev.loc[ev.name == name, "adv_beats_prior"] = "yes" if v < -0.02 else "no"
    ev["model"] = ev.name.map(LABEL).fillna(ev.name)
    ev.round(4).to_csv(out / "adv_sweep_summary.csv", index=False)

    # LaTeX table
    lines = []
    for _, r in ev.iterrows():
        coh = f"{r.cohort_bacc:.3f} [{r.cohort_lo:.3f}, {r.cohort_hi:.3f}]"
        scn = f"{r.scanner_bacc:.3f}" if "scanner_bacc" in r and pd.notna(r.scanner_bacc) else "--"
        ssim = f"{r.ssim:.3f}" if "ssim" in r and pd.notna(r.ssim) else "--"
        beat = r.adv_beats_prior or "--"
        lines.append(f"{r.model} & {beat} & {coh} & {scn} & {r.age_mae:.1f} & {ssim} \\\\")
    ref = ev.iloc[0]
    tex = r"""\begin{table}[htbp]
\floatconts
  {tab:adv-sweep}
  {\caption{Cohort-adversary sweep (fine-tuned, 150 epochs). Adversary beats prior: its training cross-entropy fell
  below that of a classifier knowing only cohort frequencies. Probes on the frozen latents after age removal
  (balanced accuracy, internal test set, 95\% CI over children; age alone: """ + f"{ref.cohort_bacc_age_only:.2f}" + \
        r"""; chance 0.20).}}
  {\small
  \begin{tabular}{lccccc}
  \toprule
  Model & Adv.\ beats prior & Cohort probe & Scanner probe & Age MAE (mo) & SSIM \\
  \midrule
  """ + "\n  ".join(lines) + r"""
  \bottomrule
  \end{tabular}}
\end{table}
"""
    (out / "adv_sweep_summary.tex").write_text(tex)

    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"wspace": 0.35})
    cmap = plt.get_cmap("tab10")
    col = {n: cmap(i % 10) for i, n in enumerate(ev.name)}
    for name, h in hist.items():
        x = (h["_step"] - h["_step"].min()) / max(h["_step"].max() - h["_step"].min(), 1)
        a1.plot(x, h.ce_minus_prior.rolling(9, min_periods=1).mean(), color=col.get(name, "#555"), lw=1.1,
                label=LABEL.get(name, name))
    a1.axhline(0, color="#222", lw=0.8, ls="--")
    a1.text(1.0, 0.0, " prior only", va="bottom", fontsize=7, transform=a1.get_yaxis_transform())
    a1.set_xlabel("fraction of training"); a1.set_ylabel("adversary CE − prior CE (nats)")
    a1.set_title("(a) does the adversary read the cohort?", loc="left", fontsize=8)
    for _, r in ev.iterrows():
        if "ssim" not in r or pd.isna(r.ssim):
            continue
        a2.errorbar(r.ssim, r.cohort_bacc, yerr=[[r.cohort_bacc - r.cohort_lo], [r.cohort_hi - r.cohort_bacc]],
                    fmt="o", color=col[r["name"]], ms=5, capsize=2, lw=0.9)
        a2.annotate(r.model, (r.ssim, r.cohort_bacc), xytext=(4, 3), textcoords="offset points", fontsize=6)
    a2.axhline(ref.cohort_bacc_age_only, color="#777", lw=0.8, ls=":")
    a2.text(0.0, ref.cohort_bacc_age_only, " age only", va="bottom", fontsize=7, color="#555",
            transform=a2.get_yaxis_transform())
    a2.set_xlabel("SSIM, internal test (higher = better)"); a2.set_ylabel("cohort probe after age removal")
    a2.set_title("(b) cohort information vs fidelity", loc="left", fontsize=8)
    for ax in (a1, a2):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    if hist:
        a1.legend(fontsize=6, frameon=False, loc="upper right")
    for e in ("png", "pdf"):
        fig.savefig(out / f"fig_adv_sweep.{e}", dpi=300, bbox_inches="tight")
    pd.set_option("display.width", 220)
    print(ev[["model", "adv_beats_prior", "cohort_bacc", "cohort_lo", "cohort_hi"] +
             [c for c in ("scanner_bacc", "age_mae", "ssim") if c in ev]].round(3).to_string(index=False))
    print("saved", out / "adv_sweep_summary.csv", out / "adv_sweep_summary.tex", out / "fig_adv_sweep.png")


if __name__ == "__main__":
    main()
