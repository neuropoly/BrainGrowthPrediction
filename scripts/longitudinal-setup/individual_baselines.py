#!/usr/bin/env python
"""
Does the diffusion model know anything about the individual child beyond what simple statistics know?

References, all fitted on role=train scans/pairs (input volumes, the volumes that define the true change):
  growth     growth chart: log V = cohort + sex offsets + poly_d(log age); change from the two ages only
  stat       growth chart + the child's own volumes: the start scan's deviation from the chart in all three
             regions (regression to the mean, catch-up growth), d and d * interval, and, where a previous scan
             exists, the child's own residual growth rate * interval (a random-slope surrogate). Linear
             regression of the log-ratio residual on these features, the feature set chosen on role=val pairs.
Shrinkage of the model towards a reference:
  shrink_<ref>_<cond> = ref + lambda * (model - ref), lambda in [0, 1] per region (and per starting-age bin
             with --per_age), fitted on VALIDATION predictions (--val_change, from an eval run on role=val);
             without --val_change, 5-fold cross-validation over test children (reported as exploratory).
Individual signal: r(model - ref, truth - ref) per region with child-bootstrap CI: what the model predicts
about the child that the reference does not.

python individual_baselines.py --ref_volumes $E/dice/volumes_per_scan_label.csv $E2/dice/volumes_per_scan_label.csv \
   --test_change $L/eval_s0.8/analysis/change_per_pair_label.csv \
   --val_change  $L/eval_val_s0.8/analysis/change_per_pair_label.csv --out_dir $L/eval_s0.8/individual
"""
import argparse
import os

import numpy as np
import pandas as pd

from growth_baseline import basis, boot, wlstsq

LABELS = ["GM", "WM", "CSFv"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ref_volumes", nargs="+", required=True)
    p.add_argument("--ae_arm", default="baseline_pre")
    p.add_argument("--test_change", required=True)
    p.add_argument("--val_change", default=None)
    p.add_argument("--conds", nargs="+", default=["nohist", "hist"])
    p.add_argument("--chart_degree", type=int, default=1, help="1 was chosen on validation by growth_baseline.py")
    p.add_argument("--per_age", action="store_true", help="also fit lambda per starting-age bin")
    p.add_argument("--min_gap", type=float, default=1.0)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--out_dir", required=True)
    return p.parse_args()


# ----------------------------------------------------------------------------- chart with offsets
class Chart:
    def __init__(self, scans, d):
        self.d = d
        lr = np.log(scans.age.to_numpy(float))
        self.ref = (lr.mean(), lr.std())
        self.cohorts = sorted(scans.dataset.astype(str).unique())
        self.sexes = sorted(scans.sex.astype(str).unique())
        self.beta = {}
        for lab in LABELS:
            s = scans[scans.label_name == lab]
            X = self.design(s)
            w = 1.0 / s.groupby("subject_id").subject_id.transform("size").to_numpy(float)
            self.beta[lab] = wlstsq(X, np.log(s.vol.to_numpy(float)), w)

    def design(self, s):
        C = np.column_stack([(s.dataset.astype(str) == c).to_numpy(float) for c in self.cohorts])
        S = np.column_stack([(s.sex.astype(str) == x).to_numpy(float) for x in self.sexes[1:]]) \
            if len(self.sexes) > 1 else np.zeros((len(s), 0))
        unknown = C.sum(1) == 0                      # unseen site (e.g. MASiVar): mean cohort offset
        C[unknown] = 1.0 / len(self.cohorts)
        return np.column_stack([C, S, basis(s.age, self.d, self.ref)])

    def curve(self, lab, age):
        b = self.beta[lab]
        return basis(np.atleast_1d(np.asarray(age, float)), self.d, self.ref) @ b[-self.d:]

    def deviation(self, lab, s):
        """log V - fitted log V (offsets included) for the scans in s (rows of one label)."""
        return np.log(s.vol.to_numpy(float)) - self.design(s) @ self.beta[lab]


# ----------------------------------------------------------------------------- pair features
def pair_table(scans, pairs, chart):
    """pairs: subject_id, start_uid, fu_uid (+ ages from scans). Adds per region: y (log ratio), chart diff,
    deviation at start, previous-scan residual rate. One row per pair with columns per region."""
    sc = scans.set_index(["image_uid", "label_name"])
    by_child = scans.drop_duplicates("image_uid")[["image_uid", "subject_id", "age"]]
    out = pairs.copy()
    for lab in LABELS:
        st = sc.reindex(list(zip(out.start_uid, [lab] * len(out))))
        fu = sc.reindex(list(zip(out.fu_uid, [lab] * len(out))))
        out[f"vs_{lab}"], out[f"vf_{lab}"] = st.vol.to_numpy(), fu.vol.to_numpy()
        stf = st.reset_index()
        out[f"dev_{lab}"] = np.nan
        ok = stf.vol.notna().to_numpy()
        out.loc[ok, f"dev_{lab}"] = chart.deviation(lab, stf[ok])
        out[f"chart_{lab}"] = chart.curve(lab, out.a_f) - chart.curve(lab, out.a_s)
        out[f"y_{lab}"] = np.log(out[f"vf_{lab}"] / out[f"vs_{lab}"])
    # previous scan: the latest scan of the child before the start (gap >= min 1 month)
    prev = []
    for sid, a_s in zip(out.subject_id, out.a_s):
        g = by_child[(by_child.subject_id == sid) & (by_child.age < a_s - 1.0)]
        prev.append(g.sort_values("age").image_uid.iloc[-1] if len(g) else None)
    out["prev_uid"] = prev
    out["has_prev"] = out.prev_uid.notna().astype(float)
    age_of = by_child.set_index("image_uid").age
    out["a_p"] = out.prev_uid.map(age_of)
    for lab in LABELS:
        vp = sc.reindex(list(zip(out.prev_uid.fillna("none"), [lab] * len(out)))).vol.to_numpy()
        rate = (np.log(out[f"vs_{lab}"].to_numpy() / vp) - (chart.curve(lab, out.a_s) - chart.curve(lab, out.a_p.fillna(out.a_s)))) \
            / (out.a_s - out.a_p).to_numpy()
        out[f"prate_{lab}"] = np.where(out.has_prev == 1, rate, 0.0)
    return out


FEATURE_SETS = {
    "chart": lambda t, lab: np.zeros((len(t), 0)),
    "own": lambda t, lab: np.column_stack([t[f"dev_{lab}"], t[f"dev_{lab}"] * t.dt]),
    "all": lambda t, lab: np.column_stack([t[f"dev_{l}"] for l in LABELS] + [t[f"dev_{l}"] * t.dt for l in LABELS]),
    "all+prev": lambda t, lab: np.column_stack([t[f"dev_{l}"] for l in LABELS] + [t[f"dev_{l}"] * t.dt for l in LABELS]
                                               + [t[f"prate_{lab}"] * t.dt, t.has_prev]),
}


def fit_stat(train, fs):
    coefs = {}
    for lab in LABELS:
        t = train.dropna(subset=[f"y_{lab}"] + [f"dev_{l}" for l in LABELS])
        F = FEATURE_SETS[fs](t, lab)
        X = np.column_stack([np.ones(len(t)), t.dt, F])
        w = 1.0 / t.groupby("subject_id").subject_id.transform("size").to_numpy(float)
        coefs[lab] = wlstsq(X, (t[f"y_{lab}"] - t[f"chart_{lab}"]).to_numpy(float), w)
    return coefs


def predict_stat(t, coefs, fs):
    out = {}
    for lab in LABELS:
        F = FEATURE_SETS[fs](t, lab)
        X = np.column_stack([np.ones(len(t)), t.dt, F])
        out[lab] = 100 * (np.exp(t[f"chart_{lab}"].to_numpy() + X @ coefs[lab]) - 1)
    return out


def child_err(t, pred):
    e = np.mean([np.abs(pred[lab] - 100 * (np.exp(t[f"y_{lab}"]) - 1)) for lab in LABELS], axis=0)
    return pd.Series(e, index=t.index).groupby(t.subject_id).mean().mean()


# ----------------------------------------------------------------------------- shrinkage
GRID = np.round(np.arange(0, 1.0001, 0.05), 2)


def fit_lambda(df, base, cond, per_age):
    """df: long rows (pair x label) with columns base, cond, true, subject_key, label_name, age_bin."""
    lam = {}
    for lab, g in df.groupby("label_name"):
        keys = [(lab, "all")]
        groups = {"all": g}
        if per_age:
            for b, gb in g.groupby("age_bin"):
                if gb.subject_key.nunique() >= 10:
                    groups[b] = gb
        for k, gg in groups.items():
            errs = [((gg[base] + l * (gg[cond] - gg[base]) - gg.true).abs().groupby(gg.subject_key).mean().mean())
                    for l in GRID]
            lam[(lab, k)] = float(GRID[int(np.argmin(errs))])
    return lam


def apply_lambda(df, base, cond, lam):
    l = np.array([lam.get((lab, b), lam[(lab, "all")]) for lab, b in zip(df.label_name, df.age_bin)])
    return df[base] + l * (df[cond] - df[base]), l


# ----------------------------------------------------------------------------- main
def age_bins(a):
    edges = list(range(12, 85, 12))
    labels = [f"{lo}-{hi} mo" for lo, hi in zip(edges[:-1], edges[1:])]
    edges[0], edges[-1] = -1, 999
    return pd.cut(a, edges, labels=labels).astype(str)


def long_from_change(path, conds):
    ch = pd.read_csv(path)
    ch = ch[ch.label_name.isin(LABELS)]
    w = ch.pivot_table(index=["role", "subject_key", "pair_id", "label_name"], columns="cond", values="pred_change")
    base = ch[ch.cond == "copy"].drop_duplicates(["pair_id", "label_name"]).set_index(
        ["role", "subject_key", "pair_id", "label_name"])[["true_change", "starting_age_bef_norm", "delta_age"]]
    d = base.join(w[[c for c in conds if c in w]]).reset_index()
    d["start_uid"] = d.pair_id.str.split("__from__").str[1]
    d["fu_uid"] = d.pair_id.str.split("__from__").str[0]
    return d.rename(columns={"true_change": "true"})


def add_refs(d, scans, chart, coefs, fs):
    """adds 'growth' and 'stat' predictions (in % change) to the long table d."""
    pairs = d.drop_duplicates("pair_id")[["pair_id", "start_uid", "fu_uid", "starting_age_bef_norm", "delta_age"]]
    sid = scans.drop_duplicates("image_uid").set_index("image_uid").subject_id
    pairs = pairs.assign(subject_id=pairs.start_uid.map(sid), a_s=pairs.starting_age_bef_norm,
                         a_f=pairs.starting_age_bef_norm + pairs.delta_age, dt=pairs.delta_age)
    t = pair_table(scans, pairs, chart).set_index("pair_id")
    ps = predict_stat(t.fillna({f"dev_{l}": 0 for l in LABELS}), coefs, fs)
    for lab in LABELS:
        m = d.label_name == lab
        d.loc[m, "growth"] = (100 * (np.exp(t[f"chart_{lab}"]) - 1)).reindex(d.loc[m, "pair_id"]).to_numpy()
        d.loc[m, "stat"] = pd.Series(ps[lab], index=t.index).reindex(d.loc[m, "pair_id"]).to_numpy()
        d.loc[m, "has_prev"] = t.has_prev.reindex(d.loc[m, "pair_id"]).to_numpy()
    return d


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pd.set_option("display.width", 220)
    ref = pd.concat([pd.read_csv(f) for f in a.ref_volumes], ignore_index=True)
    ref = ref[(ref.arm == a.ae_arm) & ref.label_name.isin(LABELS)].drop_duplicates(["image_uid", "label_name"])
    if "sex" not in ref:
        ref["sex"] = "na"
    scans = ref.rename(columns={"age_bef_norm": "age", "vol_input_ml": "vol"})[
        ["image_uid", "subject_id", "dataset", "sex", "role", "age", "label_name", "vol"]].dropna(subset=["age", "vol"])
    scans = scans[scans.vol > 0]
    tr = scans[scans.role == "train"]
    chart = Chart(tr, a.chart_degree)

    def all_pairs(s):
        u = s.drop_duplicates("image_uid").sort_values("age")
        rows = []
        for sid, g in u.groupby("subject_id"):
            ids, ag = g.image_uid.tolist(), g.age.tolist()
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    if ag[j] - ag[i] >= a.min_gap:
                        rows.append((sid, ids[i], ids[j], ag[i], ag[j]))
        p = pd.DataFrame(rows, columns=["subject_id", "start_uid", "fu_uid", "a_s", "a_f"])
        return p.assign(dt=p.a_f - p.a_s)

    trp = pair_table(scans, all_pairs(tr), chart)
    vap = pair_table(scans, all_pairs(scans[scans.role == "val"]), chart)
    print(f"[stat] train pairs {len(trp)} ({int(trp.has_prev.sum())} with a previous scan), val pairs {len(vap)}")
    rows = []
    for fs in FEATURE_SETS:
        c = fit_stat(trp, fs)
        v = vap.dropna(subset=[f"y_{l}" for l in LABELS] + [f"dev_{l}" for l in LABELS])
        rows.append({"features": fs, "val_err": child_err(v, predict_stat(v, c, fs))})
    vt = pd.DataFrame(rows)
    fs = vt.loc[vt.val_err.idxmin(), "features"]
    print("\nStatistical baseline, validation error (pp, per child):")
    print(vt.round(3).to_string(index=False), f"\n[chosen] {fs}")
    coefs = fit_stat(trp, fs)

    test = add_refs(long_from_change(a.test_change, a.conds), scans, chart, coefs, fs)
    test["age_bin"] = age_bins(test.starting_age_bef_norm)
    mode = "validation"
    if a.val_change and os.path.exists(a.val_change):
        val = add_refs(long_from_change(a.val_change, a.conds), scans, chart, coefs, fs)
        val["age_bin"] = age_bins(val.starting_age_bef_norm)
    else:
        mode = "5-fold CV over test children (exploratory)"
        val = None
    print(f"\n[lambda] fitted on {mode}")

    lam_rows = []
    for base in ["growth", "stat"]:
        for cond in [c for c in a.conds if c in test]:
            name = f"shrink_{base}_{cond}"
            if val is not None:
                vv = val.dropna(subset=[base, cond, "true"])
                lam = fit_lambda(vv, base, cond, a.per_age)
                test[name], _ = apply_lambda(test, base, cond, lam)
            else:
                kids = test.subject_key.unique()
                fold = dict(zip(kids, np.random.default_rng(0).permutation(len(kids)) % 5))
                test[name] = np.nan
                lam = {}
                for f in range(5):
                    trn = test[test.subject_key.map(fold) != f].dropna(subset=[base, cond, "true"])
                    l_f = fit_lambda(trn, base, cond, a.per_age)
                    m = test.subject_key.map(fold) == f
                    test.loc[m, name], _ = apply_lambda(test[m], base, cond, l_f)
                    for k, v in l_f.items():
                        lam.setdefault(k, []).append(v)
                lam = {k: float(np.mean(v)) for k, v in lam.items()}
            for (lab, b), v in lam.items():
                lam_rows.append({"shrink": name, "label": lab, "age_bin": b, "lambda": v})
    lt = pd.DataFrame(lam_rows)
    print(lt.pivot_table(index=["shrink", "age_bin"], columns="label", values="lambda").round(2).to_string())

    # errors
    conds = ["growth", "stat"] + [c for c in a.conds if c in test] + [c for c in test if c.startswith("shrink_")]
    long = test.melt(id_vars=["role", "subject_key", "pair_id", "label_name", "age_bin", "true", "has_prev"],
                     value_vars=conds, var_name="cond", value_name="pred").dropna(subset=["pred", "true"])
    long["err"] = (long.pred - long.true).abs()
    long.to_csv(os.path.join(a.out_dir, "individual_per_pair_label.csv"), index=False)

    def summ(d, by):
        out = []
        for key, g in d.groupby(by):
            m, lo, hi = boot(g.groupby("subject_key").err.mean(), a.n_boot)
            key = key if isinstance(key, tuple) else (key,)
            out.append({**dict(zip(by, key)), "children": g.subject_key.nunique(), "pairs": g.pair_id.nunique(),
                        "err": m, "lo": lo, "hi": hi})
        return pd.DataFrame(out)

    def paired(d, x, y, by):
        w = d[d.cond.isin([x, y])].pivot_table(index=by + ["subject_key", "pair_id", "label_name"], columns="cond",
                                               values="err").dropna()
        if x not in w or y not in w:
            return pd.DataFrame()
        w = (w[x] - w[y]).rename("diff").reset_index()
        out = []
        for key, g in w.groupby(by):
            m, lo, hi = boot(g.groupby("subject_key")["diff"].mean(), a.n_boot)
            key = key if isinstance(key, tuple) else (key,)
            out.append({**dict(zip(by, key)), "comparison": f"{x} - {y}", "children": g.subject_key.nunique(),
                        "diff": m, "lo": lo, "hi": hi})
        return pd.DataFrame(out)

    s1 = summ(long, ["role", "cond"])
    s2 = summ(long, ["role", "age_bin", "cond"])
    comps = [("stat", "growth")]
    for c in [c for c in a.conds if c in test]:
        comps += [(c, "stat"), (f"shrink_growth_{c}", "growth"), (f"shrink_growth_{c}", c),
                  (f"shrink_stat_{c}", "stat"), (f"shrink_stat_{c}", c)]
    p1 = pd.concat([paired(long, x, y, ["role"]) for x, y in comps], ignore_index=True)
    p2 = pd.concat([paired(long, x, y, ["role", "age_bin"]) for x, y in comps], ignore_index=True)
    hp = long[long.has_prev == 1]
    p3 = pd.concat([paired(hp, x, y, ["role"]) for x, y in comps], ignore_index=True)

    # individual signal beyond each reference
    rng = np.random.default_rng(0)
    ind = []
    for refc in ["growth", "stat"]:
        for c in [c for c in a.conds if c in test]:
            for (role, lab), g in test.groupby(["role", "label_name"]):
                g = g.dropna(subset=[c, refc, "true"])
                if len(g) < 5:
                    continue
                x, y = (g[c] - g[refc]).to_numpy(), (g.true - g[refc]).to_numpy()
                kids = g.subject_key.to_numpy(); uk = np.unique(kids)
                idx = {k: np.where(kids == k)[0] for k in uk}
                bs = [np.corrcoef(x[s], y[s])[0, 1] for s in
                      (np.concatenate([idx[k] for k in rng.choice(uk, len(uk))]) for _ in range(a.n_boot))
                      if np.std(x[s]) > 0 and np.std(y[s]) > 0]
                ind.append({"role": role, "reference": refc, "cond": c, "label_name": lab, "children": len(uk),
                            "r": np.corrcoef(x, y)[0, 1], "lo": np.percentile(bs, 2.5), "hi": np.percentile(bs, 97.5)})
    ind = pd.DataFrame(ind)

    for title, t in [("Error in volume change (pp, mean over regions, per child)", s1),
                     ("By starting age", s2), ("Paired differences (negative = first better)", p1),
                     ("Paired differences by starting age", p2),
                     ("Paired differences, pairs WITH a previous scan only", p3),
                     ("Individual signal beyond the reference: r(model - ref, truth - ref)", ind)]:
        print(f"\n{title}:")
        print(t.round(3).to_string(index=False))
    for t, n in [(vt, "stat_validation"), (lt, "lambda"), (s1, "summary_overall"), (s2, "summary_by_age"),
                 (p1, "paired_overall"), (p2, "paired_by_age"), (p3, "paired_with_prev"), (ind, "individual_signal")]:
        t.to_csv(os.path.join(a.out_dir, f"{n}.csv"), index=False)
    print(f"\n[done] {a.out_dir}  (lambda: {mode})")


if __name__ == "__main__":
    main()
