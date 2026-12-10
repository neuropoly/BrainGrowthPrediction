#!/usr/bin/env python
"""
Paired comparison of conditions from DIFFERENT eval folders (same test pairs, different sampling settings),
e.g. the matched ablation: sampling from noise with K=5 latent averaging (eval_s1.0) vs starting from the
child's latent (eval_s0.8), vs eval_v1 (noise, K=3, volumes averaged).

Each run is tag=path/to/change_per_pair_label.csv. A condition is written tag:cond. Differences are per pair
and region, averaged per child, then over children, with child-bootstrap 95% CIs (pairs present in both runs).

python compare_evals.py --runs s08=$L/eval_s0.8/analysis/change_per_pair_label.csv \
                               s10=$L/eval_s1.0/analysis/change_per_pair_label.csv \
                               v1=$L/eval_v1/analysis/change_per_pair_label.csv \
   --show s08:copy v1:nohist s10:nohist s08:nohist s10:hist s08:hist s10:nohist_chain s08:nohist_chain \
   --compare s10:nohist,v1:nohist s08:nohist,s10:nohist s08:hist,s10:hist s10:nohist,s08:copy \
   --out_dir $L/compare_s10_s08
"""
import argparse
import os

import pandas as pd

from growth_baseline import boot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--show", nargs="+", default=[])
    p.add_argument("--compare", nargs="+", required=True)
    p.add_argument("--labels", nargs="+", default=["GM", "WM", "CSFv"])
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    pd.set_option("display.width", 220)

    parts = []
    for r in a.runs:
        tag, path = r.split("=", 1)
        d = pd.read_csv(path)
        d = d[d.label_name.isin(a.labels)]
        d["cond"] = tag + ":" + d.cond.astype(str)
        # same 12-month starting-age bins for every run (folders may have been analysed with other bins)
        edges = list(range(12, 85, 12))
        labels = [f"{lo}-{hi} mo" for lo, hi in zip(edges[:-1], edges[1:])]
        edges[0], edges[-1] = -1, 999
        d["age_bin"] = pd.cut(d.starting_age_bef_norm, edges, labels=labels).astype(str)
        parts.append(d[["role", "age_bin", "subject_key", "pair_id", "label_name", "cond", "err"]])
    d = pd.concat(parts, ignore_index=True)
    d["age_bin"] = d.age_bin.astype(str)
    w = d.pivot_table(index=["role", "age_bin", "subject_key", "pair_id", "label_name"], columns="cond",
                      values="err", aggfunc="mean")

    rows = []
    for c in a.show:
        if c not in w:
            print(f"[skip] {c} not found"); continue
        for (role,), g in w[[c]].dropna().reset_index().groupby(["role"]):
            m, lo, hi = boot(g.groupby("subject_key")[c].mean(), a.n_boot)
            rows.append({"role": role, "cond": c, "children": g.subject_key.nunique(),
                         "pairs": g.pair_id.nunique(), "err": m, "lo": lo, "hi": hi})
    s = pd.DataFrame(rows)

    rows = []
    for comp in a.compare:
        x, y = comp.split(",")
        if x not in w or y not in w:
            print(f"[skip] {comp}: missing condition"); continue
        dd = (w[x] - w[y]).dropna().rename("diff").reset_index()
        for by in (["role"], ["role", "age_bin"]):
            for key, g in dd.groupby(by):
                m, lo, hi = boot(g.groupby("subject_key")["diff"].mean(), a.n_boot)
                key = key if isinstance(key, tuple) else (key,)
                rows.append({**dict(zip(by, key)), "comparison": f"{x} - {y}", "children": g.subject_key.nunique(),
                             "pairs": g.pair_id.nunique(), "diff": m, "lo": lo, "hi": hi})
    c = pd.DataFrame(rows)
    if "age_bin" in c:
        c["age_bin"] = c.age_bin.fillna("all")
        c = c.sort_values(["role", "comparison", "age_bin"])[
            ["role", "comparison", "age_bin", "children", "pairs", "diff", "lo", "hi"]]
    print("Error (pp, per child):")
    print(s.round(3).to_string(index=False))
    print("\nPaired differences across runs (negative = first better):")
    print(c.round(3).to_string(index=False))
    s.to_csv(os.path.join(a.out_dir, "summary.csv"), index=False)
    c.to_csv(os.path.join(a.out_dir, "paired.csv"), index=False)
    print(f"\n[done] {a.out_dir}")


if __name__ == "__main__":
    main()
