"""Step C of the adversary sweep: encode each checkpoint and measure what its latent encodes, as in the paper.

For every checkpoint (--ckpt name=path, e.g. the five sweep runs + baseline_pre and adv_pre at epoch 149):
  * encode train / val / test scans deterministically (z = z_mu), reconstruct the test scans from z_mu, SSIM
  * cohort probe and scanner probe after age removal (balanced accuracy, test set), age-only reference probe
  * age probe (ridge on the PCs, MAE in months)
Same features as eval_autoencoder: flatten, standardise, 50 PCs, all fitted on TRAINING scans; age removed =
residuals of a cubic polynomial of (age - 48) / 24 fitted on training scans. 95% CIs: bootstrap over test children.

Inputs are read like the training script (image_path -> spacing -> pad/crop -> [0, 1]), so train, val and test
scans are all encoded the same way. The latents are written in the eval format (latent_index.csv +
latents_<name>.npy), so probe_adversary_head.py can be run on them afterwards.

Outputs (--out_dir): latent_index.csv, latents_<name>.npy, ssim_per_scan.csv, adv_sweep_eval.csv

Usage (GPU)
  python eval_adv_sweep.py --splits_csv $SPLITS --out_dir $OUT \
      --ckpt baseline_pre=/.../baseline_pretrained_s0/autoencoder-ep-149.pth adv_pre=/.../autoencoder-ep-149.pth ...
  python eval_adv_sweep.py --splits_csv $SPLITS --out_dir $OUT --stage probe     # probes only (CPU), latents exist
"""
import argparse
import functools
from pathlib import Path

import numpy as np
import pandas as pd

ROLES = ["train", "val", "test"]
COHORTS = ["hc-bcp", "hc-calgary-preschool", "hc-new-england", "hc-ping", "pixar_dataset"]


# ============================================================================= encode (GPU)
def encode(a, idx):
    import torch
    from tqdm import tqdm
    from monai import transforms
    from monai.metrics.regression import compute_ssim_and_cs, KernelType
    from bgp import const, init_autoencoder

    torch.load = functools.partial(torch.load, weights_only=False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([                                         # = base_transforms() of the training script
        transforms.CopyItemsD(keys={"image_path"}, names=["image"]),
        transforms.LoadImageD(image_only=True, keys=["image"]),
        transforms.EnsureChannelFirstD(keys=["image"]),
        transforms.SpacingD(pixdim=const.RESOLUTION, keys=["image"]),
        transforms.ResizeWithPadOrCropD(spatial_size=const.INPUT_SHAPE_AE, mode="minimum", keys=["image"]),
        transforms.ScaleIntensityD(minv=0, maxv=1, keys=["image"]),
    ])
    out = Path(a.out_dir)
    test = (idx.role == "test").to_numpy()
    ssim_rows = []
    for name, ck in a.ckpt.items():
        dst = out / f"latents_{name}.npy"
        if dst.exists() and not a.overwrite:
            print(f"[encode] {name}: {dst} exists, skipped (--overwrite to redo)")
            continue
        m = init_autoencoder(ck).to(dev).eval()
        print(f"[encode] {name}: {ck}")
        Z = None
        for i, r in enumerate(tqdm(idx.itertuples(), total=len(idx), desc=name)):
            x = tf({"image_path": r.image_path})["image"][None].to(dev)
            with torch.no_grad(), torch.autocast("cuda", enabled=dev == "cuda"):
                z_mu, _ = m.encode(x)
                rec = m.decode(z_mu) if test[i] else None
            z = z_mu.float().cpu().numpy()[0]
            if Z is None:
                Z = np.lib.format.open_memmap(dst.with_suffix(".tmp.npy"), mode="w+", dtype=np.float32,
                                              shape=(len(idx), *z.shape))
            Z[i] = z
            if rec is not None:
                s, _ = compute_ssim_and_cs(y_pred=rec.float().clamp(0, 1), y=x.float(), spatial_dims=3,
                                           kernel_size=(11, 11, 11), kernel_sigma=(1.5, 1.5, 1.5), data_range=1.0,
                                           kernel_type=KernelType.GAUSSIAN, k1=0.01, k2=0.03)
                ssim_rows.append({"name": name, "scan_id": r.scan_id, "dataset": r.dataset,
                                  "subject_id": r.subject_id, "ssim": float(s.mean())})
        Z.flush(); del Z
        dst.with_suffix(".tmp.npy").rename(dst)                     # only complete files get the final name
        del m
        torch.cuda.empty_cache()
    if ssim_rows:
        f = out / "ssim_per_scan.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        new = pd.DataFrame(ssim_rows)
        if len(old):
            old = old[~old.name.isin(new.name.unique())]
        pd.concat([old, new], ignore_index=True).to_csv(f, index=False)


# ============================================================================= probes (CPU)
def age_poly(age, train_mask=None):
    from sklearn.preprocessing import PolynomialFeatures
    m = train_mask if train_mask is not None else np.ones(len(age), bool)
    return PolynomialFeatures(3, include_bias=False).fit_transform(
        ((age - age[m].mean()) / age[m].std())[:, None])       # same scaling as plot_latents_paper.py


def boot_ci(per_child_fn, children, rng, n=1000):
    """95% CI of a test-set statistic, resampling test children."""
    u = np.unique(children)
    vals = []
    for _ in range(n):
        pick = rng.choice(u, len(u), replace=True)
        rows = np.concatenate([np.flatnonzero(children == c) for c in pick])
        v = per_child_fn(rows)
        if np.isfinite(v):
            vals.append(v)
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def probes(a, idx):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.preprocessing import StandardScaler

    out = Path(a.out_dir)
    rng = np.random.default_rng(0)
    tr, te = (idx.role == "train").to_numpy(), (idx.role == "test").to_numpy()
    age = idx.age_bef_norm.to_numpy(float)
    # A = age_poly(age)
    A = age_poly(age, tr)
    child = (idx.dataset.astype(str) + "|" + idx.subject_id.astype(str)).to_numpy()
    ychild_te = child[te]
    # labels: cohort; scanner = scanner_key with >= 8 training scans (as in the paper)
    y_coh = idx.dataset.to_numpy()
    sk = idx.scanner_key.astype(str).to_numpy() if "scanner_key" in idx else None
    if sk is not None:
        cnt = pd.Series(sk[tr]).value_counts()
        keep_sk = set(cnt[cnt >= 8].index)
    ssim = pd.read_csv(out / "ssim_per_scan.csv") if (out / "ssim_per_scan.csv").exists() else None

    def clf_bacc(F, y, mask_tr, mask_te):
        clf = LogisticRegression(max_iter=5000, class_weight="balanced").fit(F[mask_tr], y[mask_tr])
        pred = clf.predict(F[mask_te])
        yt = y[mask_te]
        est = balanced_accuracy_score(yt, pred)
        ch = child[mask_te]
        ci = boot_ci(lambda r: balanced_accuracy_score(yt[r], pred[r]) if len(set(yt[r])) > 1 else np.nan, ch, rng)
        return est, ci

    rows = []
    # age-only references (same for every checkpoint)
    ref_coh = clf_bacc(A, y_coh, tr, te)[0]
    ref_sk = np.nan
    if sk is not None:
        m_tr, m_te = tr & np.isin(sk, list(keep_sk)), te & np.isin(sk, list(keep_sk))
        ref_sk = clf_bacc(A, sk, m_tr, m_te)[0]
    for name in a.names:
        f = out / f"latents_{name}.npy"
        if not f.exists():
            print(f"[probe] {name}: no {f}, skipped"); continue
        Z = np.load(f, mmap_mode="r").reshape(len(idx), -1).astype(np.float32)
        sc = StandardScaler().fit(Z[tr])
        pca = PCA(min(a.n_pcs, int(tr.sum()) - 1), random_state=0).fit(sc.transform(Z[tr]))
        P = pca.transform(sc.transform(Z))
        P_res = P - LinearRegression().fit(A[tr], P[tr]).predict(A)
        r = {"name": name, "n_train": int(tr.sum()), "n_test": int(te.sum())}
        r["cohort_bacc"], (r["cohort_lo"], r["cohort_hi"]) = clf_bacc(P_res, y_coh, tr, te)
        r["cohort_bacc_age_only"] = ref_coh
        if sk is not None:
            r["scanner_bacc"], (r["scanner_lo"], r["scanner_hi"]) = clf_bacc(P_res, sk, m_tr, m_te)
            r["scanner_bacc_age_only"], r["n_scanners"] = ref_sk, len(keep_sk)
        ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(P[tr], age[tr])
        err = np.abs(ridge.predict(P[te]) - age[te])
        r["age_mae"] = float(err.mean())
        r["age_mae_lo"], r["age_mae_hi"] = boot_ci(lambda q: err[q].mean(), ychild_te, rng)
        if ssim is not None and (ssim.name == name).any():
            s = ssim[ssim.name == name]
            per_child = s.groupby(s.dataset.astype(str) + "|" + s.subject_id.astype(str)).ssim.mean()
            r["ssim"] = float(per_child.mean())
            bs = [per_child.sample(len(per_child), replace=True, random_state=k).mean() for k in range(1000)]
            r["ssim_lo"], r["ssim_hi"] = np.percentile(bs, [2.5, 97.5])
        rows.append(r)
        print(f"[probe] {name}: cohort {r['cohort_bacc']:.3f}  scanner {r.get('scanner_bacc', np.nan):.3f}  "
              f"age MAE {r['age_mae']:.2f}  SSIM {r.get('ssim', np.nan):.4f}")
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "adv_sweep_eval.csv", index=False)
    print("saved", out / "adv_sweep_eval.csv")


def scan_index(a):
    sp = pd.read_csv(a.splits_csv)
    sp = sp[sp.role.isin(ROLES) & sp.dataset.isin(COHORTS)].drop_duplicates(["dataset", "image_uid"])
    sp = sp.assign(scan_id=sp.dataset + "__" + sp.image_uid.astype(str)).reset_index(drop=True)
    cols = [c for c in ["scan_id", "dataset", "subject_id", "image_uid", "role", "age_bef_norm", "image_path",
                        "scanner_key", "site"] if c in sp]
    print("[scans]", sp.role.value_counts().to_dict())
    return sp[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits_csv", required=True, help="the split the paper's models were trained on")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ckpt", nargs="*", default=[], help="name=path/to/autoencoder-*.pth")
    ap.add_argument("--names", nargs="*", default=None, help="models to probe (default: all --ckpt names)")
    ap.add_argument("--stage", choices=["all", "encode", "probe"], default="all")
    ap.add_argument("--n_pcs", type=int, default=50)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    a.ckpt = dict(kv.split("=", 1) for kv in a.ckpt)
    a.names = a.names or list(a.ckpt)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    f = out / "latent_index.csv"
    if f.exists():
        idx = pd.read_csv(f)
    else:
        idx = scan_index(a)
        idx.to_csv(f, index=False)
    if a.stage in ("all", "encode"):
        encode(a, idx)
    if a.stage in ("all", "probe"):
        if not a.names:
            a.names = sorted(p.stem.replace("latents_", "") for p in out.glob("latents_*.npy") if ".tmp" not in p.name)
        probes(a, idx)


if __name__ == "__main__":
    main()
