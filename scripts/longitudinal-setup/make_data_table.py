#!/usr/bin/env python
"""
Data table for the paper: per cohort and split, children, scans, longitudinal pairs, starting age and
interval (median [range], months). Writes table_data.tex and prints the same table.

python make_data_table.py --scans_csv $L/scans.csv --pairs_csv $L/pairs.csv --out_dir $L/eval_v1/figures
"""
import argparse
import os

import pandas as pd

COHORT = {"hc-bcp": "BCP", "hc-calgary-preschool": "Calgary", "hc-new-england": "New England",
          "hc-ping": "PING", "hc-pixar": "Pixar", "hc-masivar": "MASiVar"}
ROLE = {"train": "Train", "val": "Validation", "test": "Test", "external_hc": "External"}


def mr(x):
    return f"{x.median():.0f} [{x.min():.0f}--{x.max():.0f}]" if len(x) else "--"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scans_csv", required=True)
    p.add_argument("--pairs_csv", required=True)
    p.add_argument("--out_dir", required=True)
    a = p.parse_args()
    s = pd.read_csv(a.scans_csv)
    q = pd.read_csv(a.pairs_csv)
    s = s[s.role.isin(ROLE)]
    rows = []
    for (role, ds), g in s.groupby(["role", "dataset"]):
        h = q[(q.role == role) & (q.dataset == ds)]
        rows.append({"Split": ROLE[role], "Cohort": COHORT.get(ds, ds),
                     "Children": g.subject_key.nunique(), "Scans": len(g),
                     "Age (mo)": mr(g.age_bef_norm),
                     "Pairs": len(h), "Children w/ pairs": h.subject_key.nunique(),
                     "Start age (mo)": mr(h.starting_age_bef_norm), "Interval (mo)": mr(h.delta_age)})
    t = pd.DataFrame(rows)
    t["_o"] = t.Split.map({v: i for i, v in enumerate(ROLE.values())})
    t = t.sort_values(["_o", "Cohort"]).drop(columns="_o")
    tot = t.groupby("Split", sort=False)[["Children", "Scans", "Pairs", "Children w/ pairs"]].sum()
    pd.set_option("display.width", 200)
    print(t.to_string(index=False))
    print("\nTotals per split:\n", tot.to_string())
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "table_data.tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{Data. Ages and intervals in months, median "
                "[range]. Pairs: all forward pairs of a child's scans.}\\label{tab:data}\n"
                "\\setlength{\\tabcolsep}{3pt}\n")
        f.write(t.to_latex(index=False, escape=False, column_format="ll" + "c" * (t.shape[1] - 2)))
        f.write("\\end{table}\n")
    print(f"[tex] {a.out_dir}/table_data.tex")


if __name__ == "__main__":
    main()