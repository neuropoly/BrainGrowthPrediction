#!/usr/bin/env python
"""
Volume-change evaluation of the predictions, after SIAM has segmented them
(volumes_per_scan_label.csv of the prediction folder: vol_input = TRUE follow-up, vol_recon = PREDICTED).

For each pair and label:
  true change      = 100 (V_fu - V_start) / V_start                     on the preprocessed inputs
  predicted change = 100 (mean_k V_pred - V_start_rec) / V_start_rec    in autoencoder output space
                     (start = reconstruction of the starting scan, so the AE's own volume bias cancels)
  references       copy            predicted change = 0
                   ae_roundtrip    100 (V_fu_rec - V_start_rec) / V_start_rec : the TRUE follow-up latent
                                   decoded, i.e. the best any latent model can do
  error            |predicted - true| in percentage points; also |V_pred - V_fu| / V_fu in %
Aggregation: per pair -> mean over a child's pairs -> mean over children, 95% CI by bootstrapping children;
overall, per cohort, per interval bin and per starting-age bin. Paired differences between conditions
(same pairs, same noise) with child-bootstrap CIs. Temporal consistency: chained vs direct predictions.

python analyze_predictions.py --pred_volumes $EV/dice/volumes_per_scan_label.csv \
   --pred_manifest $EV/recon_manifest.csv --pairs $EV/pairs_evaluated.csv \
   --ref_volumes $E/dice/volumes_per_scan_label.csv --ae_arm baseline_pre --out_dir $EV/analysis
"""
import argparse
import os

import numpy as np
import pandas as pd

DT_BINS = [0, 6, 12, 24, 999]
DT_LABELS = ["<=6 mo", "6-12 mo", "12-24 mo", ">24 mo"]
AGE_MIN, AGE_MAX = 12, 84          # months


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pred_volumes", required=True)
    p.add_argument("--pred_manifest", required=True)
    p.add_argument("--pairs", required=True)
    p.add_argument("--ref_volumes", nargs="+", required=True,
                   help="volumes_per_scan_label.csv with inputs + AE reconstructions of the real scans")
    p.add_argument("--ae_arm", default="baseline_pre")
    p.add_argument("--labels", nargs="+", default=["GM", "WM", "CSFv"])
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--age_bin_width", type=int, default=12,
                   help="width of the starting-age bins in months (12 = 12-24, 24-36, ..., 72-84)")
    p.add_argument("--age_bins", nargs="+", type=int, default=None,
                   help="explicit bin edges in months, overrides --age_bin_width, e.g. 12 24 36 48 84")
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


def boot_children(per_child, n_boot, seed=0):
    v = per_child.to_numpy(float)
    if len(v) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summarize(err, by, n_boot):
    """err: rows = pair x label x cond with column 'err' and 'subject_key'."""
    out = []
    for key, g in err.groupby(by, dropna=False):
        pc = g.groupby("subject_key").err.mean()
        lo, hi = boot_children(pc, n_boot)
        key = key if isinstance(key, tuple) else (key,)
        out.append({**dict(zip(by, key)), "children": len(pc), "pairs": g.pair_id.nunique(),
                    "err_mean": pc.mean(), "lo": lo, "hi": hi})
    return pd.DataFrame(out)


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pairs = pd.read_csv(a.pairs)

    # reference volumes of the real scans: input and AE reconstruction, per scan_id x label
    ref = pd.concat([pd.read_csv(f) for f in a.ref_volumes], ignore_index=True)
    ref = ref[(ref.arm == a.ae_arm) & ref.label_name.isin(a.labels)]
    ref = ref.drop_duplicates(["image_uid", "label_name"])
    v_in = ref.set_index(["image_uid", "label_name"]).vol_input_ml
    v_rec = ref.set_index(["image_uid", "label_name"]).vol_recon_ml

    # predicted volumes: mean (and SD) over samples per pair x condition x label
    pv = pd.read_csv(a.pred_volumes)
    pv = pv[pv.label_name.isin(a.labels)]
    man = pd.read_csv(a.pred_manifest)[["image_uid", "pair_id", "k"]]
    pv = pv.merge(man, on="image_uid", how="left")
    pred = (pv.groupby(["arm", "pair_id", "label_name"]).vol_recon_ml
            .agg(pred_ml="mean", pred_sd="std", n_samples="count").reset_index()
            .rename(columns={"arm": "cond"}))

    # self-referenced change: V(prediction, sample k) vs V(same model and noise at the STARTING age, k)
    # cancels the generation bias of each region; averaged over samples
    diff_rows = []
    arms = set(pv.arm)
    for base_c in ["nohist", "hist", "edit"]:
        if base_c in arms and f"{base_c}_self" in arms:
            w = pv[pv.arm.isin([base_c, f"{base_c}_self"])].pivot_table(
                index=["pair_id", "label_name", "k"], columns="arm", values="vol_recon_ml").dropna()
            w["chg"] = 100 * (w[base_c] - w[f"{base_c}_self"]) / w[f"{base_c}_self"]
            g = w.groupby(level=["pair_id", "label_name"]).chg.agg(["mean", "std", "count"]).reset_index()
            g["cond"] = f"{base_c}_diff"
            diff_rows.append(g)
    selfdiff = (pd.concat(diff_rows, ignore_index=True).rename(columns={"mean": "self_change", "std": "self_sd",
                                                                        "count": "n_samples"})
                if diff_rows else None)

    # one row per pair x label with the true and reference quantities
    base = pairs[["pair_id", "subject_key", "role", "dataset", "delta_age", "starting_age_bef_norm",
                  "has_prev", "start_visit", "followup_visit", "starting_scan_id", "followup_scan_id"]]
    rows = base.loc[base.index.repeat(len(a.labels))].reset_index(drop=True)
    rows["label_name"] = np.tile(a.labels, len(base))
    get = lambda s, ids, labs: s.reindex(list(zip(ids, labs))).to_numpy()
    rows["st_in"] = get(v_in, rows.starting_scan_id, rows.label_name)
    rows["fu_in"] = get(v_in, rows.followup_scan_id, rows.label_name)
    rows["st_rec"] = get(v_rec, rows.starting_scan_id, rows.label_name)
    rows["fu_rec"] = get(v_rec, rows.followup_scan_id, rows.label_name)
    n_miss = rows[["st_in", "fu_in", "st_rec", "fu_rec"]].isna().any(axis=1).sum()
    if n_miss:
        print(f"[warn] {n_miss} pair x label rows without reference volumes (dropped)")
    rows = rows.dropna(subset=["st_in", "fu_in", "st_rec", "fu_rec"])
    rows["true_change"] = 100 * (rows.fu_in - rows.st_in) / rows.st_in

    # predictions of every condition + the two references, in one long table
    long = rows.merge(pred, on=["pair_id", "label_name"], how="inner")
    long["pred_change"] = 100 * (long.pred_ml - long.st_rec) / long.st_rec
    long["fu_vol_err_pct"] = 100 * (long.pred_ml - long.fu_in).abs() / long.fu_in
    copy = rows.assign(cond="copy", pred_ml=rows.st_in, pred_sd=np.nan, n_samples=1, pred_change=0.0,
                       fu_vol_err_pct=100 * (rows.st_in - rows.fu_in).abs() / rows.fu_in)
    ae = rows.assign(cond="ae_roundtrip", pred_ml=rows.fu_rec, pred_sd=np.nan, n_samples=1,
                     pred_change=100 * (rows.fu_rec - rows.st_rec) / rows.st_rec,
                     fu_vol_err_pct=100 * (rows.fu_rec - rows.fu_in).abs() / rows.fu_in)
    parts = [long, copy, ae]
    if selfdiff is not None:
        sd = rows.merge(selfdiff, on=["pair_id", "label_name"], how="inner")
        sd = sd.assign(pred_change=sd.self_change, pred_ml=sd.st_in * (1 + sd.self_change / 100),
                       pred_sd=sd.self_sd * sd.st_rec / 100)
        sd["fu_vol_err_pct"] = 100 * (sd.pred_ml - sd.fu_in).abs() / sd.fu_in
        parts.append(sd.drop(columns=["self_change", "self_sd"]))
    long = pd.concat(parts, ignore_index=True)
    long["err"] = (long.pred_change - long.true_change).abs()
    long["dt_bin"] = pd.cut(long.delta_age, DT_BINS, labels=DT_LABELS)
    if a.age_bins:
        edges = list(a.age_bins)
    else:
        edges = list(range(AGE_MIN, AGE_MAX + 1, a.age_bin_width))
        if edges[-1] < AGE_MAX:
            edges.append(AGE_MAX)
    labels = [f"{lo}-{hi} mo" for lo, hi in zip(edges[:-1], edges[1:])]
    edges[0], edges[-1] = -1, 999            # keep scans exactly at the limits
    long["age_bin"] = pd.cut(long.starting_age_bef_norm, edges, labels=labels)
    long.to_csv(os.path.join(a.out_dir, "change_per_pair_label.csv"), index=False)

    order = ["copy", "pop", "edit", "edit_diff", "nohist_nocohort", "nohist", "nohist_diff", "hist_masked", "hist", "hist_diff", "nohist_oracle", "hist_oracle", "nohist_chain",
             "nohist_self", "hist_self", "edit_self",
             "ae_roundtrip"]
    conds = [c for c in order if c in set(long.cond)] + sorted(set(long.cond) - set(order))
    long["cond"] = pd.Categorical(long.cond, conds, ordered=True)

    # mean over labels (one error per pair), and per label
    pair_err = (long.groupby(["cond", "role", "dataset", "subject_key", "pair_id", "dt_bin", "age_bin",
                              "has_prev"], observed=True).err.mean().reset_index())
    tables = {
        "summary_overall": summarize(pair_err, ["role", "cond"], a.n_boot),
        "summary_by_cohort": summarize(pair_err, ["role", "dataset", "cond"], a.n_boot),
        "summary_by_interval": summarize(pair_err, ["role", "dt_bin", "cond"], a.n_boot),
        "summary_by_start_age": summarize(pair_err, ["role", "age_bin", "cond"], a.n_boot),
        "summary_by_label": summarize(long, ["role", "label_name", "cond"], a.n_boot),
        "summary_fu_volume_error": summarize(long.assign(err=long.fu_vol_err_pct), ["role", "cond"], a.n_boot),
    }

    # paired comparisons on the same pairs (child bootstrap of the per-child mean difference)
    comps = [("nohist", "copy", None), ("hist", "copy", None), ("edit", "copy", None),
             ("nohist_diff", "copy", None), ("hist_diff", "copy", None), ("nohist_diff", "nohist", None), ("nohist", "pop", None), ("nohist", "nohist_nocohort", None),
             ("hist", "hist_masked", 1), ("hist", "nohist", 1), ("nohist", "ae_roundtrip", None),
             ("nohist_oracle", "nohist", None), ("hist_oracle", "hist", None)]
    pw = pair_err.pivot_table(index=["role", "subject_key", "pair_id", "has_prev"], columns="cond",
                              values="err", observed=True).reset_index()
    prow = []
    for c1, c2, need_prev in comps:
        if c1 not in pw or c2 not in pw:
            continue
        for role, g in pw.groupby("role"):
            g = g.dropna(subset=[c1, c2])
            if need_prev:
                g = g[g.has_prev == 1]
            if g.empty:
                continue
            d = (g[c1] - g[c2]).groupby(g.subject_key).mean()
            lo, hi = boot_children(d, a.n_boot)
            prow.append({"role": role, "comparison": f"{c1} - {c2}",
                         "pairs": "with history" if need_prev else "all", "children": len(d),
                         "n_pairs": len(g), "err_diff_pp": d.mean(), "lo": lo, "hi": hi})
    tables["paired_differences"] = pd.DataFrame(prow)

    # model vs copy within each starting-age and interval bin (where does the model add something?)
    brow = []
    for bcol in ["age_bin", "dt_bin"]:
        pwb = pair_err.pivot_table(index=["role", "subject_key", "pair_id", bcol], columns="cond",
                                   values="err", observed=True).reset_index()
        for c1 in ["nohist", "hist", "edit", "nohist_diff", "hist_diff", "edit_diff"]:
            if c1 not in pwb or "copy" not in pwb:
                continue
            for (role, b), g in pwb.groupby(["role", bcol], observed=True):
                g = g.dropna(subset=[c1, "copy"])
                if g.empty:
                    continue
                d = (g[c1] - g["copy"]).groupby(g.subject_key).mean()
                lo, hi = boot_children(d, a.n_boot)
                brow.append({"role": role, "bin_type": bcol, "bin": b, "comparison": f"{c1} - copy",
                             "children": len(d), "n_pairs": len(g), "err_diff_pp": d.mean(), "lo": lo, "hi": hi})
    tables["paired_vs_copy_by_bin"] = pd.DataFrame(brow)

    # bias / variance / signal diagnostics per condition and starting-age bin
    diag = (long[long.cond != "copy"].assign(signed=long.pred_change - long.true_change,
                                             sd_change=100 * long.pred_sd / long.st_rec)
            .groupby(["role", "cond", "age_bin"], observed=True)
            .apply(lambda g: pd.Series({
                "children": g.subject_key.nunique(), "n_pairs": g.pair_id.nunique(),
                "mean_true_change": g.true_change.mean(), "mean_pred_change": g.pred_change.mean(),
                "mean_signed_err": g.signed.mean(), "mean_abs_true_change": g.true_change.abs().mean(),
                "r_pred_true": g[["pred_change", "true_change"]].corr().iloc[0, 1],
                "mean_sample_sd": g.sd_change.mean()}))
            .reset_index())
    tables["diagnostics_bias_variance"] = diag
    # same per region: r pooled over regions can reflect between-region differences, not individuals
    diag_l = (long[long.cond != "copy"].assign(signed=long.pred_change - long.true_change,
                                               sd_change=100 * long.pred_sd / long.st_rec)
              .groupby(["role", "cond", "age_bin", "label_name"], observed=True)
              .apply(lambda g: pd.Series({
                  "children": g.subject_key.nunique(), "n_pairs": len(g),
                  "mean_true_change": g.true_change.mean(),
                  "mean_pred_change": g.pred_change.mean(), "mean_signed_err": g.signed.mean(),
                  "sd_true_change": g.true_change.std(),
                  "r_pred_true": g[["pred_change", "true_change"]].corr().iloc[0, 1],
                  "mean_sample_sd": g.sd_change.mean()}))
              .reset_index())
    tables["diagnostics_by_region"] = diag_l

    # temporal consistency: chained vs direct prediction of the same pairs
    if "nohist_chain" in set(long.cond.astype(str)):
        w = long[long.cond.isin(["nohist", "nohist_chain"])].pivot_table(
            index=["role", "subject_key", "pair_id", "label_name"], columns="cond",
            values="pred_change", observed=True).dropna().reset_index()
        w["gap"] = (w.nohist_chain - w.nohist).abs()
        cons = summarize(w.rename(columns={"gap": "err"}), ["role", "label_name"], a.n_boot)
        cons = cons.rename(columns={"err_mean": "abs_direct_minus_chained_pp"})
        tables["temporal_consistency"] = cons

    # calibration of the sample spread: does |error| grow with the SD over samples?
    m = long.dropna(subset=["pred_sd"])
    if len(m):
        sd_change = 100 * m.pred_sd / m.st_rec
        tables["spread_vs_error"] = (m.assign(sd_change=sd_change)
                                     .groupby(["role", "cond"], observed=True)
                                     .apply(lambda g: pd.Series({"spearman_sd_err":
                                                                 g[["sd_change", "err"]].corr("spearman").iloc[0, 1],
                                                                 "mean_sd_pp": g.sd_change.mean()}))
                                     .reset_index())

    pd.set_option("display.width", 220, "display.max_columns", 20)
    for name, t in tables.items():
        t.to_csv(os.path.join(a.out_dir, f"{name}.csv"), index=False)
    print("Absolute error in volume change (percentage points, mean over GM/WM/CSFv, per child):")
    print(tables["summary_overall"].round(3).to_string(index=False))
    ab = tables["summary_by_start_age"]
    ab = ab[ab.cond.astype(str).isin(["copy", "nohist", "nohist_diff", "hist", "hist_diff", "ae_roundtrip"])]
    print("\nBy starting age (children and pairs per bin; error in pp, mean [95% CI]):")
    print(ab.round(3).to_string(index=False))
    ib = tables["summary_by_interval"]
    ib = ib[ib.cond.astype(str).isin(["copy", "nohist", "nohist_diff", "hist", "hist_diff", "ae_roundtrip"])]
    print("\nBy interval:")
    print(ib.round(3).to_string(index=False))
    print("\nPaired differences (negative = first is better):")
    print(tables["paired_differences"].round(3).to_string(index=False))
    print("\nModel - copy by bin (negative = model better):")
    print(tables["paired_vs_copy_by_bin"].round(3).to_string(index=False))
    print("\nBias / variance / signal (pred and true change in %, sample SD in pp):")
    print(tables["diagnostics_bias_variance"].round(3).to_string(index=False))
    dl = tables["diagnostics_by_region"]
    print("\nPer region, main conditions (r within one region = individual signal):")
    print(dl[dl.cond.astype(str).isin(["nohist", "nohist_diff", "hist", "hist_diff", "edit", "ae_roundtrip"])].round(3).to_string(index=False))
    if "temporal_consistency" in tables:
        print("\nTemporal consistency |direct - chained| (pp):")
        print(tables["temporal_consistency"].round(3).to_string(index=False))
    print(f"\n[done] tables in {a.out_dir}")


if __name__ == "__main__":
    main()