#!/usr/bin/env python
"""
Reuse the latents that eval_autoencoder.py already computed (no re-encoding) and write the
per-scan CSV for the latent diffusion model (stage 1) and make_pairs.py (stage 2).

Inputs (all from eval_autoencoder.py / the dice .sh):
  <eval_dir>/latent_index.csv           row order of the latents (every role, train included)
  <eval_dir>/latents_<arm>.npy          z_mu of every scan, flattened, float16
  <dice_dir>/volumes_per_scan_label.csv SIAM volumes of the preprocessed INPUTS (one or several files:
                                        the existing test/external one + one for train/val)

Outputs (in --out_dir):
  latents/<scan_id>_latent.npz          key 'data', shape C x D x H x W (float32)
  scans.csv                             one row per scan; cohort one-hot FIRST, then age, sex, volumes
  volume_stats_train.csv                min/max/mean/std of each volume on role=train (replaces REGION_STATS)
  conditioning_variables.txt            covariate order for const.CONDITIONING_VARIABLES

Example
-------
E=$HOME/scratch/bgp/eval_all8_oldsplit
python export_latents.py --eval_dir $E --arm baseline_pre \
  --volumes_csv $E/dice/volumes_per_scan_label.csv $HOME/scratch/bgp/eval_trainval_basepre/dice/volumes_per_scan_label.csv \
  --volume_labels GM WM CSFv --out_dir $HOME/scratch/bgp/longit_baseline_pre
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--arm", default="baseline_pre")
    p.add_argument("--latent_shape", nargs=4, type=int, default=[3, 15, 18, 15],
                   help="C D H W of z_mu (the eval script flattened it)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--roles", nargs="+", default=["train", "val", "test", "external_hc", "external_tbi"])
    p.add_argument("--train_role", default="train")
    p.add_argument("--volumes_csv", nargs="*", default=[])
    p.add_argument("--volume_labels", nargs="*", default=["GM", "WM", "CSFv"],
                   help="SIAM label names to use as covariates (GM, WM, CSFv = ventricles, ...)")
    p.add_argument("--no_write", action="store_true", help="build the CSV only, do not write npz files")
    p.add_argument("--tag", default="", help="suffix of the output CSVs, e.g. _vol -> scans_vol.csv")
    return p.parse_args()


def main():
    a = parse_args()
    a.out_dir = os.path.abspath(a.out_dir)   # latent paths in the CSV must work from any folder
    os.makedirs(os.path.join(a.out_dir, "latents"), exist_ok=True)

    idx = pd.read_csv(os.path.join(a.eval_dir, "latent_index.csv"))
    Z = np.load(os.path.join(a.eval_dir, f"latents_{a.arm}.npy"))
    if len(Z) != len(idx):
        sys.exit(f"{len(Z)} latents but {len(idx)} rows in latent_index.csv")
    if Z.shape[1] != np.prod(a.latent_shape):
        sys.exit(f"latent size {Z.shape[1]} != prod({a.latent_shape})")
    if "scan_id" not in idx.columns:
        idx["scan_id"] = idx["image_uid"]
    if not idx["scan_id"].is_unique:
        sys.exit("scan_id not unique in latent_index.csv")

    # subject ids can repeat across cohorts (sub-01 ...): use dataset|subject_id as the child key
    idx["subject_key"] = idx["dataset"].astype(str) + "|" + idx["subject_id"].astype(str)
    idx["latent_path"] = [os.path.join(a.out_dir, "latents", f"{s}_latent.npz") for s in idx["scan_id"]]

    if not a.no_write:
        n_new = 0
        for z, path in zip(Z, idx["latent_path"]):
            if os.path.exists(path):       # never rewrite a latent a running job may be reading
                continue
            tmp = path[:-4] + ".tmp.npz"
            np.savez_compressed(tmp, data=z.astype(np.float32).reshape(a.latent_shape))
            os.replace(tmp, path)
            n_new += 1
        print(f"wrote {n_new} new latents from latents_{a.arm}.npy ({len(Z) - n_new} already there)")

    df = idx[idx["role"].isin(a.roles)].copy()

    # cohort one-hot over training cohorts, FIRST in the covariates; unseen cohorts -> cohort_missing
    train_cohorts = sorted(df.loc[df["role"] == a.train_role, "dataset"].unique())
    onehot = {f"cohort_{c}": (df["dataset"] == c).astype(int) for c in train_cohorts}
    onehot["cohort_missing"] = (~df["dataset"].isin(train_cohorts)).astype(int)
    df = pd.concat([pd.DataFrame(onehot, index=df.index), df], axis=1)

    vol_cols = []
    if a.volumes_csv:
        v = pd.concat([pd.read_csv(f) for f in a.volumes_csv], ignore_index=True)
        v = v[v["label_name"].isin(a.volume_labels)]
        # input volumes are identical for every arm: keep one value per scan x label
        v = v.drop_duplicates(["image_uid", "label_name"])
        w = v.pivot(index="image_uid", columns="label_name", values="vol_input_ml")
        w.columns = [f"vol_{c}" for c in w.columns]
        vol_cols = [f"vol_{c}" for c in a.volume_labels if f"vol_{c}" in w.columns]
        df = df.merge(w[vol_cols], left_on="scan_id", right_index=True, how="left")
        miss = df[vol_cols].isna().any(axis=1)
        print("scans without volumes, by role:", df.loc[miss, "role"].value_counts().to_dict() or "none")
        tr = (df["role"] == a.train_role) & ~miss
        if tr.sum() == 0:
            # train/val not segmented yet: keep the covariate layout, mark every volume as missing
            print("[warn] no training scans have volumes yet -> volumes_missing=1 for ALL scans "
                  "(rerun once train/val volumes exist)")
            miss[:] = True
            stats = pd.DataFrame({"min": 0.0, "max": 1.0, "mean": np.nan, "std": np.nan}, index=vol_cols)
        else:
            stats = df.loc[tr, vol_cols].agg(["min", "max", "mean", "std"]).T
        stats.to_csv(os.path.join(a.out_dir, f"volume_stats_train{a.tag}.csv"))
        for c in vol_cols:
            df[f"{c}_ml"] = df[c]
            df[c] = (df[c] - stats.loc[c, "min"]) / (stats.loc[c, "max"] - stats.loc[c, "min"])
        df["volumes_missing"] = miss.astype(int)
        df.loc[miss, vol_cols] = 0.0
        vol_cols = vol_cols + ["volumes_missing"]

    covariates = list(onehot) + ["age", "sex"] + vol_cols
    out_csv = os.path.join(a.out_dir, f"scans{a.tag}.csv")
    df.to_csv(out_csv, index=False)
    with open(os.path.join(a.out_dir, "conditioning_variables.txt"), "w") as f:
        f.write("\n".join(covariates) + "\n")
    print(f"wrote {len(df)} scans -> {out_csv}")
    print("covariate order (const.CONDITIONING_VARIABLES):", covariates)
    print(df.groupby(["role", "dataset"]).agg(scans=("scan_id", "size"),
                                              children=("subject_key", "nunique")).to_string())


if __name__ == "__main__":
    main()