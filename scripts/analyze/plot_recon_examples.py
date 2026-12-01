"""Qualitative figure: best and worst reconstructions of one model (default baseline_pre), by mean Dice.

For each selected scan: input, reconstruction, SIAM(input) and SIAM(reconstruction), in axial, coronal and
sagittal views, with mean Dice, HD95, SSIM, PSNR and L1 written above the block. Everything is read from the
evaluation folder; nothing is recomputed except the slice positions.

Inputs (all in $OUT = eval_all8_oldsplit)
  recon_manifest.csv                                     arm, image_uid, role, dataset, input_path, recon_path
  dice/A_siam_input_vs_recon/dice_per_scan_label.csv     Dice per scan x label (comparison A, the paper's)
  dice/A_siam_input_vs_recon/hd/hd_per_scan_label.csv    HD95 per scan x label (optional)
  recon_metrics_per_scan.csv                             ssim, psnr, l1 per scan_id x arm (+ age_bef_norm)
  segmentations: <image>_siamseg.nii.gz next to each input / reconstruction (dice_oldsplit.sh, stage seg)

Selection (held-out scans only: --roles, default test external_tbi external_hc)
  --pick best worst        best and worst mean Dice over the 12 regions (add "median" for a typical case)
  --per_group              one best + one worst per group (internal test, external mTBI cohorts, MASiVar)

Outputs: <out>.png / .pdf and <out>_cases.csv (metrics of the selected scans, per-region Dice included)

Usage
  python plot_recon_examples.py --eval_dir $OUT --arm baseline_pre --out $OUT/figs/fig_recon_examples
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

REGIONS = ["GM", "WM", "CSF", "CSFv", "cerGM", "Thal", "Caud", "Put", "Pal", "Accu", "Hippo", "Amyg"]
LABEL_ID = {"GM": 1, "WM": 2, "CSF": 3, "CSFv": 4, "cerGM": 5, "Thal": 6, "Pal": 7, "Put": 8, "Caud": 9,
            "Accu": 10, "Amyg": 11, "Hippo": 12}                     # SIAM model 2 (dice_oldsplit.sh)
REGION_NAME = {"GM": "cortical GM", "WM": "white matter", "CSF": "external CSF", "CSFv": "ventricles",
               "cerGM": "cerebellar GM", "Thal": "thalamus", "Caud": "caudate", "Put": "putamen",
               "Pal": "pallidum", "Accu": "accumbens", "Hippo": "hippocampus", "Amyg": "amygdala"}
# one colour per label (index = label id; 0 = background, transparent)
LABEL_COL = ["#000000", "#FDB863", "#B2ABD2", "#A6DBA0", "#2166AC", "#8C510A", "#E6550D", "#31A354",
             "#D62728", "#9467BD", "#E377C2", "#FFD92F", "#17BECF"]
GROUP = {"test": "internal test", "external_hc": "MASiVar"}         # external_tbi -> cohort name
COHORT = {"mtbi-koala": "KOALA", "mtbi-kaouenn": "KAOUENN", "hc-daufin": "DAUFIN", "hc-masivar": "MASiVar"}
ARM_NAME = {"baseline_pre": "baseline, fine-tuned", "baseline_scratch": "baseline, from scratch",
            "frozen_pretrained": "adult model as is"}
SEG_SUFFIX = "_siamseg"


# ----------------------------------------------------------------------------- tables
def load_tables(ev, arm, roles, seg_suffix):
    ev = Path(ev)
    man = pd.read_csv(ev / "recon_manifest.csv")
    man = man[(man.arm == arm) & man.role.isin(roles)].drop_duplicates("image_uid")
    seg = lambda p: str(p)[:-7] + f"{seg_suffix}.nii.gz"
    man["input_seg"], man["recon_seg"] = man.input_path.map(seg), man.recon_path.map(seg)

    dl = pd.read_csv(ev / "dice" / "A_siam_input_vs_recon" / "dice_per_scan_label.csv")
    dl = dl[(dl.arm == arm) & dl.label_name.isin(REGIONS)]
    dice = dl.pivot_table(index="image_uid", columns="label_name", values="dice")
    dice = dice.add_prefix("dice_")
    dice["mean_dice"] = dl.groupby("image_uid").dice.mean()
    t = man.merge(dice, left_on="image_uid", right_index=True, how="inner")

    hd_path = ev / "dice" / "A_siam_input_vs_recon" / "hd" / "hd_per_scan_label.csv"
    if hd_path.exists():
        h = pd.read_csv(hd_path)
        h = h[(h.arm == arm) & h.label_name.isin(REGIONS)]
        if "missing_label" in h:
            h = h[~h.missing_label.astype(bool)]
        t = t.merge(h.groupby("image_uid").hd95.mean().rename("mean_hd95"), left_on="image_uid",
                    right_index=True, how="left")
    else:
        print(f"[warn] {hd_path} not found: HD95 left out")
        t["mean_hd95"] = np.nan

    rm = pd.read_csv(ev / "recon_metrics_per_scan.csv")
    rm = rm[rm.arm == arm].drop_duplicates("scan_id")
    keep = ["scan_id"] + [c for c in ("ssim", "psnr", "l1", "age_bef_norm") if c in rm]
    t = t.merge(rm[keep].rename(columns={"scan_id": "image_uid"}), on="image_uid", how="left")
    for c in ("ssim", "psnr", "l1"):
        if c not in t or t[c].isna().all():
            print(f"[warn] no {c} in recon_metrics_per_scan.csv for {arm}")
    t["group"] = np.where(t.role == "external_tbi", t.dataset.map(COHORT).fillna(t.dataset),
                          t.role.map(GROUP).fillna(t.role))
    t["family"] = t.role.map({"test": "internal test", "external_tbi": "external mTBI cohorts",
                              "external_hc": "MASiVar"}).fillna(t.role)
    print(f"[load] {len(t)} scans of {arm} with Dice; by role: {t.role.value_counts().to_dict()}")
    return t


def select(t, picks, per_group):
    rows = []
    pools = [(f, g) for f, g in t.groupby("family", sort=False)] if per_group else [("all held-out", t)]
    for fam, g in pools:
        g = g.dropna(subset=["mean_dice"]).sort_values("mean_dice")
        for p in picks:
            r = (g.iloc[-1] if p == "best" else g.iloc[0] if p == "worst" else g.iloc[len(g) // 2]).copy()
            r["pick"], r["pool"] = p, fam
            rows.append(r)
    return pd.DataFrame(rows).reset_index(drop=True)


# ----------------------------------------------------------------------------- images
def load_vol(path):
    img = nib.as_closest_canonical(nib.load(path))                     # RAS: x left->right, y post->ant, z inf->sup
    return np.asarray(img.dataobj, dtype=np.float32)


def views(vol, centre):
    """axial, coronal, sagittal slices through `centre`, oriented with superior / anterior up."""
    i, j, k = centre
    return [np.rot90(vol[:, :, k]),                                     # axial: anterior up
            np.rot90(vol[:, j, :]),                                     # coronal: superior up
            np.rot90(vol[i, :, :])]                                     # sagittal: superior up, anterior right


def centre_of(seg):
    """centre slices: centroid of the brain labels, axial shifted up to pass through the deep grey matter."""
    m = seg > 0
    if not m.any():
        return tuple(s // 2 for s in seg.shape)
    deep = np.isin(seg, [LABEL_ID[r] for r in ("Thal", "Put", "Caud", "Pal")])
    c = np.array(np.nonzero(deep if deep.sum() > 50 else m)).mean(1).round().astype(int)
    return tuple(c)


def bbox(seg, margin=4):
    """bounding box of the brain labels (whole volume), shared by every image of the scan."""
    idx = np.nonzero(seg > 0)
    if not len(idx[0]):
        return tuple(slice(None) for _ in seg.shape)
    return tuple(slice(max(int(a.min()) - margin, 0), min(int(a.max()) + margin + 1, n))
                 for a, n in zip(idx, seg.shape))


def pad_square(sl, size, fill=0):
    """centre a 2D slice in a size x size canvas, so the three views have the same panel size."""
    out = np.full((size, size), fill, dtype=sl.dtype)
    h, w = sl.shape
    h0, w0 = (size - h) // 2, (size - w) // 2
    out[h0:h0 + h, w0:w0 + w] = sl[:size, :size]
    return out


def window(img, ref):
    lo, hi = np.percentile(ref[ref > 0], [0.5, 99.5]) if (ref > 0).any() else (ref.min(), ref.max())
    return np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)


# ----------------------------------------------------------------------------- figure
def figure(cases, out, arm, alpha=0.55, blocks_per_row=1):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    cmap = ListedColormap(LABEL_COL)
    cols = ["input", "reconstruction", "SIAM(input)", "SIAM(reconstruction)"]
    n = len(cases)
    bpr = min(blocks_per_row, n)                                         # scan blocks per figure row
    nrow = int(np.ceil(n / bpr))
    widths = []
    for c in range(bpr):
        widths += [1, 1, 1, 1] + ([0.12] if c < bpr - 1 else [])         # thin spacer column between scans
    heights = []
    for rr in range(nrow):
        heights += [1, 1, 1] + ([0.55] if rr < nrow - 1 else [])         # room for the next block's header
    fig = plt.figure(figsize=(1.32 * 4 * bpr + 0.15 * (bpr - 1) + 0.3, 4.6 * nrow))
    gs = fig.add_gridspec(len(heights), len(widths), width_ratios=widths, height_ratios=heights,
                          wspace=0.03, hspace=0.04)
    axes = {}                                                            # (block, view, panel) -> ax
    for b in range(n):
        rr, cc = divmod(b, bpr)
        for v in range(3):
            for k in range(4):
                axes[b, v, k] = fig.add_subplot(gs[4 * rr + v, 5 * cc + k])
    for c, r in cases.iterrows():
        x, y = load_vol(r.input_path), load_vol(r.recon_path)
        sx, sy = load_vol(r.input_seg).round().astype(int), load_vol(r.recon_seg).round().astype(int)
        for sg in (sx, sy):                                               # keep the 12 brain labels only:
            sg[(sg < 1) | (sg > max(LABEL_ID.values()))] = 0             # drop dura, vessels, skull, head (13-16)
        ctr = centre_of(sx)
        bb = bbox(sx)
        x, y, sx, sy = x[bb], y[bb], sx[bb], sy[bb]                       # crop to the brain
        ctr = tuple(int(np.clip(cc - b.start if b.start else cc, 0, n - 1))
                    for cc, b, n in zip(ctr, bb, sx.shape))
        size = max(sx.shape)
        sq = lambda vs: [pad_square(v, size) for v in vs]
        xs = sq([window(v, x) for v in views(x, ctr)])                    # same window for input and recon
        ys = sq([window(v, x) for v in views(y, ctr)])
        sxs, sys_ = sq(views(sx, ctr)), sq(views(sy, ctr))
        for v in range(3):
            panels = [(xs[v], None), (ys[v], None), (xs[v], sxs[v]), (ys[v], sys_[v])]
            for k, (im, lab) in enumerate(panels):
                ax = axes[c, v, k]
                ax.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                if lab is not None:
                    ax.imshow(np.ma.masked_equal(lab, 0), cmap=cmap, vmin=0, vmax=len(LABEL_COL) - 1,
                              alpha=alpha, interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if v == 0:
                    ax.set_title(cols[k], fontsize=6.3, pad=2)
        # metrics above the block
        age = f"{r.age_bef_norm:.0f} mo" if "age_bef_norm" in r and pd.notna(r.age_bef_norm) else ""
        head = f"{r.pick.capitalize()} mean Dice" + ("" if r.pool == "all held-out" else f" ({r.pool})")
        m = [f"Dice {r.mean_dice:.3f}"]
        if pd.notna(r.get("mean_hd95", np.nan)):
            m.append(f"HD95 {r.mean_hd95:.2f} mm")
        for key, lab, fmt in (("ssim", "SSIM", "{:.3f}"), ("psnr", "PSNR", "{:.1f} dB"), ("l1", "L1", "{:.4f}")):
            if key in r and pd.notna(r[key]):
                m.append(f"{lab} {fmt.format(r[key])}")
        info = " · ".join(x for x in (r.group, age) if x)
        ax0 = axes[c, 0, 0]
        ax0.text(0, 1.42, head, transform=ax0.transAxes, fontsize=7.2, fontweight="bold", va="bottom")
        ax0.text(0, 1.22, f"{info}   |   " + "  ".join(m), transform=ax0.transAxes, fontsize=6.0,
                 va="bottom", color="#333333")
    for b in range(n):
        if b % bpr == 0:
            for v, name in enumerate(["axial", "coronal", "sagittal"]):
                axes[b, v, 0].set_ylabel(name, fontsize=6.5)
    handles = [Patch(facecolor=LABEL_COL[LABEL_ID[r]], edgecolor="#777777", lw=0.3, label=REGION_NAME[r])
               for r in REGIONS]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=5.8,
               bbox_to_anchor=(0.5, -0.04), handlelength=1.0, columnspacing=1.0)
    # fig.suptitle(f"{ARM_NAME.get(arm, arm)}: reconstructions with the highest and lowest mean Dice (12 regions)",
    #              fontsize=7.5, x=0.01, ha="left", y=1 + 0.06 / nrow)
    fig.subplots_adjust(left=0.02, right=0.995, top=1 - 0.14 / nrow, bottom=0.08 / nrow)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="eval_all8_oldsplit")
    ap.add_argument("--arm", default="baseline_pre")
    ap.add_argument("--roles", nargs="+", default=["test", "external_tbi", "external_hc"])
    ap.add_argument("--pick", nargs="+", default=["best", "worst"], choices=["best", "median", "worst"])
    ap.add_argument("--per_group", action="store_true", help="best/worst within each group, not overall")
    ap.add_argument("--seg_suffix", default=SEG_SUFFIX)
    ap.add_argument("--blocks_per_row", type=int, default=1, help="scans side by side (1 = vertical: best above worst)")
    ap.add_argument("--out", default="fig_recon_examples")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t = load_tables(a.eval_dir, a.arm, a.roles, a.seg_suffix)
    cases = select(t, a.pick, a.per_group)
    for p in ("input_path", "recon_path", "input_seg", "recon_seg"):
        miss = [x for x in cases[p] if not Path(x).exists()]
        if miss:
            raise SystemExit(f"[error] missing {p}: {miss[:3]}")
    keep = ["pick", "pool", "image_uid", "dataset", "role", "group"] + \
           [c for c in ("age_bef_norm", "mean_dice", "mean_hd95", "ssim", "psnr", "l1") if c in cases] + \
           [f"dice_{r}" for r in REGIONS if f"dice_{r}" in cases]
    cases[keep].round(4).to_csv(f"{a.out}_cases.csv", index=False)
    pd.set_option("display.width", 220)
    print(cases[keep[:12]].round(3).to_string(index=False))
    figure(cases, a.out, a.arm, blocks_per_row=a.blocks_per_row)


if __name__ == "__main__":
    main()