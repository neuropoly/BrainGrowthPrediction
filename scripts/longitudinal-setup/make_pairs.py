#!/usr/bin/env python
"""
Build longitudinal training pairs (and optional history scans) from a per-scan CSV,
in the column format expected by the BrLP-style ControlNet training script.

Every per-scan column X becomes starting_X and followup_X (and prev_X with --history),
so e.g. latent_path -> starting_latent_path / followup_latent_path,
age -> starting_age / followup_age, cerebral_cortex -> followup_cerebral_cortex.
Columns that are constant within a child (sex, split, dataset, ...) are copied once.

Example
-------
python make_pairs.py --scans_csv latents_baseline_pre.csv --out_csv pairs_all.csv \
    --subject_col subject_id --age_col age --mode all --history \
    --scanner_col scanner_key --group_cols dataset split
"""
import argparse
import sys

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--scans_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--subject_col", default="subject_id")
    p.add_argument("--age_col", default="age",
                   help="age used to order scans (any unit; --min_gap uses the same unit)")
    p.add_argument("--mode", choices=["consecutive", "all"], default="all",
                   help="consecutive visits only, or every forward pair (i<j)")
    p.add_argument("--min_gap", type=float, default=0.0,
                   help="drop pairs whose age difference is <= this (same unit as age_col)")
    p.add_argument("--history", action="store_true",
                   help="add prev_* columns: the scan just before the starting scan "
                        "(has_prev=0 and prev_* = starting_* when there is none)")
    p.add_argument("--scanner_col", default=None,
                   help="optional; adds same_scanner (1/0) for each pair")
    p.add_argument("--split_col", default="split",
                   help="column that must be constant within a child (e.g. role)")
    p.add_argument("--subject_level_cols", nargs="*", default=None,
                   help="columns constant within a child; default: auto-detect")
    p.add_argument("--group_cols", nargs="*", default=["split"],
                   help="columns used for the printed summary")
    return p.parse_args()


def main():
    a = parse_args()
    df = pd.read_csv(a.scans_csv)
    for c in [a.subject_col, a.age_col]:
        if c not in df.columns:
            sys.exit(f"column '{c}' not in {a.scans_csv}; columns: {list(df.columns)}")

    df = df.sort_values([a.subject_col, a.age_col]).reset_index(drop=True)

    # columns constant within each child are copied once, the rest are per-scan
    if a.subject_level_cols is None:
        nun = df.groupby(a.subject_col).nunique(dropna=False).max()
        subj_cols = [c for c in df.columns
                     if c != a.subject_col and c != a.age_col and nun.get(c, 2) <= 1]
    else:
        subj_cols = list(a.subject_level_cols)
    scan_cols = [c for c in df.columns if c not in subj_cols and c != a.subject_col]

    # a child must never appear in two splits (the AE split is by participant)
    if a.split_col in df.columns:
        bad = df.groupby(a.subject_col)[a.split_col].nunique()
        bad = bad[bad > 1]
        if len(bad):
            sys.exit(f"{len(bad)} children have scans in several splits, e.g. {list(bad.index[:5])}")

    rows = []
    for sid, g in df.groupby(a.subject_col, sort=False):
        g = g.reset_index(drop=True)
        n = len(g)
        if n < 2:
            continue
        if a.mode == "consecutive":
            idx = [(i, i + 1) for i in range(n - 1)]
        else:
            idx = [(i, j) for i in range(n) for j in range(i + 1, n)]
        kept = []
        for i, j in idx:
            gap = g.loc[j, a.age_col] - g.loc[i, a.age_col]
            if gap <= a.min_gap:
                continue
            r = {a.subject_col: sid}
            for c in subj_cols:
                r[c] = g.loc[0, c]
            for c in scan_cols:
                r[f"starting_{c}"] = g.loc[i, c]
                r[f"followup_{c}"] = g.loc[j, c]
            r["delta_age"] = gap
            r["start_visit"], r["followup_visit"], r["n_visits"] = i, j, n
            if a.history:
                k = i - 1  # most recent scan before the starting scan
                if k >= 0 and g.loc[i, a.age_col] - g.loc[k, a.age_col] > a.min_gap:
                    r["has_prev"] = 1
                    for c in scan_cols:
                        r[f"prev_{c}"] = g.loc[k, c]
                else:
                    r["has_prev"] = 0
                    for c in scan_cols:
                        r[f"prev_{c}"] = g.loc[i, c]
            if a.scanner_col:
                r["same_scanner"] = int(g.loc[i, a.scanner_col] == g.loc[j, a.scanner_col])
            kept.append(r)
        # weight so that each child counts once overall (take sqrt for the 1/sqrt(n) scheme)
        for r in kept:
            r["pair_weight"] = 1.0 / len(kept)
        rows.extend(kept)

    out = pd.DataFrame(rows)
    if out.empty:
        sys.exit("no pairs produced")
    out.to_csv(a.out_csv, index=False)

    # summary
    gcols = [c for c in (a.group_cols or []) if c in out.columns]
    print(f"wrote {len(out)} pairs from {out[a.subject_col].nunique()} children -> {a.out_csv}")
    agg = {"children": (a.subject_col, "nunique"), "pairs": ("delta_age", "size"),
           "gap_median": ("delta_age", "median"), "gap_min": ("delta_age", "min"),
           "gap_max": ("delta_age", "max")}
    if a.history:
        agg["with_prev"] = ("has_prev", "sum")
    if a.scanner_col:
        agg["same_scanner"] = ("same_scanner", "mean")
    if gcols:
        print(out.groupby(gcols).agg(**agg).to_string())
    n_vis = df.groupby(a.subject_col).size()
    print(f"children with >=2 scans: {(n_vis >= 2).sum()}, >=3 scans: {(n_vis >= 3).sum()}")


if __name__ == "__main__":
    main()
