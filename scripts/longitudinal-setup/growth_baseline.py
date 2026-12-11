#!/usr/bin/env python
"""
Population growth baseline: predict each child's regional volume change from AGE ALONE, with growth curves
fitted on the training children, and compare it with no change and with the diffusion model.

Two population models per region, fitted on role=train scans (input volumes, the same volumes that define the
true change), chosen on role=val pairs:
  chart   growth chart from all training scans (cross-sectional cohorts included):
          log V = cohort offset + sex offset + poly_d(log age)      -> change = exp(f(a_f) - f(a_s)) - 1
          (offsets cancel in the change, so only the age curve is used)
  rate    longitudinal rate from all forward within-child training pairs:
          log(V_f / V_s) / dt = poly_d(log mid-age)                  -> change = exp(rate * dt) - 1
Each child gets equal weight. Degree d in 1..4 and the model are picked by the validation error.

Then, on the evaluated pairs of an eval folder (change_per_pair_label.csv written by analyze_predictions.py),
adds the condition 'growth' and reports, per role, the error overall and per starting-age bin, and paired
differences (child bootstrap) between growth, copy and the model conditions.

python growth_baseline.py --ref_volumes $E/dice/volumes_per_scan_label.csv $E2/dice/volumes_per_scan_label.csv \
   --ae_arm baseline_pre --change_csv $L/eval_s0.8/analysis/change_per_pair_label.csv --out_dir $L/eval_s0.8/growth
"""
import argparse
import os

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ref_volumes", nargs="+", required=True)
    p.add_argument("--ae_arm", default="baseline_pre")
    p.add_argument("--change_csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--labels", nargs="+", default=["GM", "WM", "CSFv"])
    p.add_argument("--compare_conds", nargs="+", default=["nohist", "hist", "hist_diff", "nohist_diff"])
    p.add_argument("--min_gap", type=float, default=1.0, help="months, as for the training pairs")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--brainchart_csv", default=None,
                   help="BrainChart medians from export_brainchart.R; adds the external reference 'brainchart'")
    p.add_argument("--brainchart_mode", default="proportion", choices=["proportion", "absolute"],
                   help="proportion: change of the region's share of cerebral volume (GMV+WMV+sGMV), for volumes "
                        "measured after affine normalisation, which removes global growth; absolute: raw volume")
    return p.parse_args()


BC_MAP = {"GM": "GMV", "WM": "WMV", "CSFv": "Ventricles"}


def sex_key(v):
    v = str(v).strip().lower()
    if v in {"m", "male", "1", "boy", "1.0"}:
        return "Male"
    if v in {"f", "female", "0", "2", "girl", "0.0", "2.0"}:
        return "Female"
    return None


def brainchart_change(bc, lab, a_s, a_f, sex, mode="proportion"):
    """change predicted by the BrainChart median curve: 100 (M(a_f) / M(a_s) - 1), ages in postnatal months;
    sex-specific median, mean of both sexes when sex is unknown. Log-linear interpolation in age.
    mode='proportion' uses M = region / (GMV + WMV + sGMV): affine normalisation to a template removes global
    brain growth, so only the change of the region's share of the cerebrum is comparable."""
    col = BC_MAP[lab]
    x = np.log(bc.age_months_postnatal.clip(lower=0) + 9.2)          # interpolation axis (~log post-conception)
    val = bc[col].to_numpy(float)
    if mode == "proportion":
        val = val / (bc.GMV + bc.WMV + bc.sGMV).to_numpy(float)
    curves = {s: (x[bc.sex == s].to_numpy(), np.log(val[(bc.sex == s).to_numpy()])) for s in ["Female", "Male"]}

    def logm(a, s):
        xa = np.log(np.asarray(a, float) + 9.2)
        if s in curves:
            return np.interp(xa, *curves[s])
        return 0.5 * (np.interp(xa, *curves["Female"]) + np.interp(xa, *curves["Male"]))
    return np.array([100 * (np.exp(logm(f, s) - logm(i, s)) - 1) for i, f, s in zip(a_s, a_f, sex)]).ravel()


# ----------------------------------------------------------------------------- population models
def basis(age, d, ref):
    x = (np.log(np.asarray(age, float)) - ref[0]) / ref[1]
    return np.column_stack([x ** k for k in range(1, d + 1)])


def wlstsq(X, y, w):
    sw = np.sqrt(w)[:, None]
    return np.linalg.lstsq(X * sw, y * sw[:, 0], rcond=None)[0]


def fit_chart(scans, lab, d, ref):
    s = scans[scans.label_name == lab]
    dummies = pd.get_dummies(s[["dataset", "sex"]].astype(str), drop_first=False).to_numpy(float)
    X = np.column_stack([dummies, basis(s.age, d, ref)])
    w = 1.0 / s.groupby("subject_id").subject_id.transform("size").to_numpy(float)
    beta = wlstsq(X, np.log(s.vol.to_numpy(float)), w)
    curve = beta[dummies.shape[1]:]
    return lambda a_s, a_f: 100 * (np.exp(basis(a_f, d, ref) @ curve - basis(a_s, d, ref) @ curve) - 1)


def fit_rate(pairs, lab, d, ref):
    p = pairs[pairs.label_name == lab]
    X = np.column_stack([np.ones(len(p)), basis((p.a_s + p.a_f) / 2, d, ref)])
    w = 1.0 / p.groupby("subject_id").subject_id.transform("size").to_numpy(float)
    beta = wlstsq(X, np.log(p.v_f / p.v_s).to_numpy(float) / (p.a_f - p.a_s).to_numpy(float), w)

    def pred(a_s, a_f):
        a_s, a_f = np.asarray(a_s, float), np.asarray(a_f, float)
        Xn = np.column_stack([np.ones(len(a_s)), basis((a_s + a_f) / 2, d, ref)])
        return 100 * (np.exp((Xn @ beta) * (a_f - a_s)) - 1)
    return pred


def forward_pairs(scans, min_gap):
    out = []
    for (sid, lab), g in scans.groupby(["subject_id", "label_name"]):
        g = g.sort_values("age")
        a, v = g.age.to_numpy(float), g.vol.to_numpy(float)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if a[j] - a[i] >= min_gap:
                    out.append((sid, lab, a[i], a[j], v[i], v[j]))
    return pd.DataFrame(out, columns=["subject_id", "label_name", "a_s", "a_f", "v_s", "v_f"])


def child_mean_err(df):
    """df: pair x label rows with subject_id/subject_key and err -> mean over a child's rows, then children."""
    key = "subject_key" if "subject_key" in df else "subject_id"
    return df.groupby(key).err.mean().mean()


# ----------------------------------------------------------------------------- statistics
def boot(per_child, n_boot, seed=0):
    v = np.asarray(per_child, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return v.mean() if len(v) else np.nan, np.nan, np.nan
    b = v[np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))].mean(1)
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def summary(d, by, n_boot):
    rows = []
    for key, g in d.groupby(by, observed=True):
        m, lo, hi = boot(g.groupby("subject_key").err.mean(), n_boot)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "children": g.subject_key.nunique(), "pairs": g.pair_id.nunique(),
                     "err": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def paired(d, a, b, by, n_boot):
    w = d[d.cond.isin([a, b])].pivot_table(index=["role", "age_bin", "subject_key", "pair_id", "label_name"],
                                           columns="cond", values="err", observed=True).dropna()
    if a not in w or b not in w:
        return pd.DataFrame()
    w = (w[a] - w[b]).rename("diff").reset_index()
    rows = []
    for key, g in w.groupby(by, observed=True):
        m, lo, hi = boot(g.groupby("subject_key")["diff"].mean(), n_boot)
        key = key if isinstance(key, tuple) else (key,)
        rows.append({**dict(zip(by, key)), "comparison": f"{a} - {b}", "children": g.subject_key.nunique(),
                     "pairs": g.pair_id.nunique(), "diff": m, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pd.set_option("display.width", 220)

    ref = pd.concat([pd.read_csv(f) for f in a.ref_volumes], ignore_index=True)
    ref = ref[(ref.arm == a.ae_arm) & ref.label_name.isin(a.labels)].drop_duplicates(["image_uid", "label_name"])
    if "sex" not in ref:
        ref["sex"] = "na"
    scans = ref.rename(columns={"age_bef_norm": "age", "vol_input_ml": "vol"})
    scans = scans[["image_uid", "subject_id", "dataset", "sex", "role", "age", "label_name", "vol"]].dropna(
        subset=["age", "vol"])
    scans = scans[scans.vol > 0]
    tr, va = scans[scans.role == "train"], scans[scans.role == "val"]
    print(f"[fit] train: {tr.image_uid.nunique()} scans, {tr.subject_id.nunique()} children; "
          f"val: {va.image_uid.nunique()} scans")
    lr = np.log(tr.age.to_numpy(float))
    agref = (lr.mean(), lr.std())
    trp, vap = forward_pairs(tr, a.min_gap), forward_pairs(va, a.min_gap)
    print(f"[fit] forward pairs: train {len(trp) // len(a.labels)}, val {len(vap) // len(a.labels)}")

    # choose model and degree on validation pairs
    rows, models = [], {}
    for kind in ["chart", "rate"]:
        for d in [1, 2, 3, 4]:
            f = {lab: (fit_chart(tr, lab, d, agref) if kind == "chart" else fit_rate(trp, lab, d, agref))
                 for lab in a.labels}
            v = vap.copy()
            v["pred"] = np.nan
            for lab in a.labels:
                m = v.label_name == lab
                v.loc[m, "pred"] = f[lab](v.loc[m, "a_s"], v.loc[m, "a_f"])
            v["err"] = (v.pred - 100 * (v.v_f - v.v_s) / v.v_s).abs()
            models[(kind, d)] = f
            rows.append({"model": kind, "degree": d, "val_err": child_mean_err(v)})
    vt = pd.DataFrame(rows)
    v0 = vap.assign(err=(100 * (vap.v_f - vap.v_s) / vap.v_s).abs())
    print(f"\nValidation error (pp, per child; no change = {child_mean_err(v0):.3f}):")
    print(vt.round(3).to_string(index=False))
    best = vt.loc[vt.val_err.idxmin()]
    f = models[(best.model, int(best.degree))]
    print(f"[chosen] {best.model}, degree {int(best.degree)}")
    vt.to_csv(os.path.join(a.out_dir, "growth_validation.csv"), index=False)

    # apply to the evaluated pairs
    ch = pd.read_csv(a.change_csv)
    ch = ch[ch.label_name.isin(a.labels)]
    base = ch[ch.cond == "copy"].copy()
    base["a_s"] = base.starting_age_bef_norm
    base["a_f"] = base.starting_age_bef_norm + base.delta_age
    base["cond"] = "growth"
    for lab in a.labels:
        m = base.label_name == lab
        base.loc[m, "pred_change"] = f[lab](base.loc[m, "a_s"], base.loc[m, "a_f"])
    base["err"] = (base.pred_change - base.true_change).abs()
    extra = []
    if a.brainchart_csv:
        bc = pd.read_csv(a.brainchart_csv)
        sx = ref.drop_duplicates("image_uid").set_index("image_uid").sex.map(sex_key)
        start_uid = base.pair_id.str.split("__from__").str[1]
        sexes = start_uid.map(sx).tolist()
        print(f"[brainchart] {a.brainchart_csv} ({a.brainchart_mode}); "
              f"sex known for {pd.Series(sexes).notna().mean():.0%} of pair rows")
        b2 = base.copy()
        b2["cond"] = "brainchart"
        for lab in a.labels:
            m = (b2.label_name == lab).to_numpy()
            b2.loc[m, "pred_change"] = brainchart_change(bc, lab, b2.loc[m, "a_s"], b2.loc[m, "a_f"],
                                                         [x for x, k in zip(sexes, m) if k], a.brainchart_mode)
        b2["err"] = (b2.pred_change - b2.true_change).abs()
        extra = [b2.drop(columns=["a_s", "a_f"])]
    keep = ["copy", "growth"] + (["brainchart"] if extra else []) + ["ae_roundtrip"] + a.compare_conds
    d = pd.concat([ch[ch.cond.isin(keep)], base.drop(columns=["a_s", "a_f"])] + extra, ignore_index=True)
    d.to_csv(os.path.join(a.out_dir, "change_per_pair_label_growth.csv"), index=False)
    order = [c for c in keep if c in set(d.cond)]
    d["cond"] = pd.Categorical(d.cond, order, ordered=True)
    edges = list(range(12, 85, 12))
    labels = [f"{lo}-{hi} mo" for lo, hi in zip(edges[:-1], edges[1:])]
    edges[0], edges[-1] = -1, 999
    d["age_bin"] = pd.cut(d.starting_age_bef_norm, edges, labels=labels).astype(str)

    s1 = summary(d, ["role", "cond"], a.n_boot)
    s2 = summary(d, ["role", "age_bin", "cond"], a.n_boot)
    d["dt_bin"] = pd.cut(d.delta_age, [0, 6, 12, 24, 999], labels=["<=6 mo", "6-12 mo", "12-24 mo", ">24 mo"]).astype(str)
    s3 = summary(d, ["role", "dt_bin", "cond"], a.n_boot)
    comps = [("growth", "copy")] + [(c, "growth") for c in a.compare_conds if c in order]
    if "brainchart" in order:
        comps += [("brainchart", "copy"), ("brainchart", "growth")] + \
                 [(c, "brainchart") for c in a.compare_conds if c in order]
    p1 = pd.concat([paired(d, x, y, ["role"], a.n_boot) for x, y in comps], ignore_index=True)
    p2 = pd.concat([paired(d, x, y, ["role", "age_bin"], a.n_boot) for x, y in comps], ignore_index=True)
    print("\nError in volume change (pp, mean over regions, per child):")
    print(s1.round(3).to_string(index=False))
    print("\nBy starting age:")
    print(s2.round(3).to_string(index=False))
    print("\nPaired differences (negative = first better):")
    print(p1.round(3).to_string(index=False))
    print("\nPaired differences by starting age:")
    print(p2.round(3).to_string(index=False))
    # individual signal beyond the population curve: does (prediction - growth) track (truth - growth)?
    ind = []
    w = d[d.cond.isin(["growth"] + a.compare_conds)].pivot_table(
        index=["role", "subject_key", "pair_id", "label_name"], columns="cond", values="pred_change", observed=True)
    tr_ = d[d.cond == "growth"].set_index(["role", "subject_key", "pair_id", "label_name"]).true_change
    w["resid_true"] = tr_.reindex(w.index) - w["growth"]
    rng = np.random.default_rng(0)
    for c in [c for c in a.compare_conds if c in w]:
        for (role, lab), g in w.reset_index().groupby(["role", "label_name"]):
            g = g.dropna(subset=[c, "growth", "resid_true"])
            if len(g) < 5:
                continue
            x, y = (g[c] - g.growth).to_numpy(), g.resid_true.to_numpy()
            kids = g.subject_key.to_numpy(); uk = np.unique(kids)
            idx = {k: np.where(kids == k)[0] for k in uk}
            bs = []
            for _ in range(a.n_boot):
                sel = np.concatenate([idx[k] for k in rng.choice(uk, len(uk))])
                if np.std(x[sel]) > 0 and np.std(y[sel]) > 0:
                    bs.append(np.corrcoef(x[sel], y[sel])[0, 1])
            ind.append({"role": role, "cond": c, "label_name": lab, "children": len(uk), "pairs": len(g),
                        "r_beyond_growth": np.corrcoef(x, y)[0, 1],
                        "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    ind = pd.DataFrame(ind)
    print("\nIndividual signal beyond the population curve: r(prediction - growth, truth - growth), child bootstrap:")
    print(ind.round(3).to_string(index=False))
    ind.to_csv(os.path.join(a.out_dir, "growth_individual_signal.csv"), index=False)

    print("\nBy interval:")
    print(s3.round(3).to_string(index=False))
    for t, n in [(s1, "summary_overall"), (s2, "summary_by_age"), (s3, "summary_by_interval"),
                 (p1, "paired_overall"), (p2, "paired_by_age")]:
        t.to_csv(os.path.join(a.out_dir, f"growth_{n}.csv"), index=False)
    print(f"\n[done] {a.out_dir}")


if __name__ == "__main__":
    main()
