"""Could the cohort adversary have beaten the prior-only classifier at all?

Trains the adversary head ALONE (no gradient reversal, no encoder update) on the frozen latents z_mu that the
evaluation already saved, and compares its cross-entropy with that of the prior-only classifier, i.e. the
entropy of the cohort distribution under the training sampler (1/sqrt(n scans) per child), the 1.416-nat line
of fig_invariance(a).

Heads = the SiteHead class of train_autoencoder.py itself (read from --train_py), with age as input and
running standardisation, exactly as during training:
  head "conv"   : conv + global average pooling (the v1 head of the paper's adversarial runs)
  head "mlp"    : flatten -> 256 -> classes (v2 default, at least a linear probe's capacity)
  head "linear" : flatten -> classes

Read the result as follows
  * a head trained alone on a FROZEN encoder ends well below the prior line
      -> the cohort is readable by this architecture; the adversary's failure during training was an
         optimisation problem (too weak / too slow / the encoder kept moving), not a capacity problem
  * even the mlp / linear head stays at the prior line
      -> this kind of head cannot read the cohort from z (unlike the PCA + logistic probe): capacity/inductive
         bias, not the reversal weight
Run it on frozen_pretrained (the adult encoder, never trained against an adversary) and on baseline_pre /
adv_pre (fine-tuned without / with the adversary).

Outputs (--out_dir): adv_head_curves.csv (CE per epoch, train-sampled and validation), adv_head_summary.csv,
fig_adv_head.png/.pdf

Usage
  python probe_adversary_head.py --eval_dir $EVAL --arms frozen_pretrained baseline_pre adv_pre \
      --heads conv mlp linear --epochs 60 \
      --train_py train_autoencoder.py --out_dir $EVAL/adv_head_probe
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

COHORTS = ["hc-bcp", "hc-calgary-preschool", "hc-new-england", "hc-ping", "pixar_dataset"]
NAMES = {"conv": "paper's head (v1: conv + global pooling, raw z)", "mlp": "MLP (v2)", "linear": "linear on flattened z"}
ARM_NAME = {"frozen_pretrained": "adult model as is", "baseline_pre": "fine-tuned", "adv_pre": "fine-tuned + adversary",
            "baseline_scratch": "from scratch", "adv_scratch": "from scratch + adversary"}


# ----------------------------------------------------------------------------- heads
SiteHead = None


def load_sitehead(train_py):
    """the adversary class itself, read from train_autoencoder.py (no bgp/MONAI import needed)."""
    global SiteHead
    import math
    src = open(train_py).read()
    ns = {"torch": torch, "nn": nn, "F": F, "math": math}
    exec(src[src.index("class _GradReverse"):src.index("def grl_lambda_at")], ns)
    SiteHead = ns["SiteHead"]


def v1_conv(kind, args):
    """the paper's (v1) adversary: conv head, no age input, no standardisation, raw z_mu."""
    return kind == "conv" and not args.conv_v2


def make_head(kind, shape, n_cls, args):
    if v1_conv(kind, args):
        return SiteHead(tuple(shape), n_cls, lam=0.0, kind="conv", use_age=False, standardize=False)
    return SiteHead(tuple(shape), n_cls, lam=0.0, kind=kind, hidden=args.site_hidden, use_age=not args.no_age)


# ----------------------------------------------------------------------------- data
ZSHAPE = (3, 15, 18, 15)
def load(eval_dir, arm):
    d = Path(eval_dir)
    idx = pd.read_csv(d / "latent_index.csv")
    z = np.load(d / f"latents_{arm}.npy", mmap_mode="r")
    assert len(z) == len(idx), f"{arm}: {len(z)} latents vs {len(idx)} index rows"
    if z.ndim == 2:                                   # stored flattened: back to (N, C, D, H, W)
        assert z.shape[1] == int(np.prod(ZSHAPE)), f"latent size {z.shape[1]} != prod{ZSHAPE} (set --zshape)"
        z = z.reshape(len(z), *ZSHAPE)
    if "subject_id" not in idx:
        uid = idx[next(c for c in ("image_uid", "scan_id") if c in idx)].astype(str)
        idx["subject_id"] = uid.str.split("__").str[-1].str.split("_ses").str[0]
    idx["child"] = idx.dataset.astype(str) + "|" + idx.subject_id.astype(str)
    return idx, z


def sampler_weights(t):
    """1/sqrt(n scans of the child) per scan, as in training."""
    n = t.groupby("child").child.transform("size").to_numpy(float)
    return 1.0 / np.sqrt(n)


# ----------------------------------------------------------------------------- training
def run(idx, z, kind, args, dev, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = idx[idx.role == "train"].reset_index()
    va = idx[idx.role == "val"].reset_index()
    if va.empty:
        raise SystemExit("no validation scans (role == 'val') in latent_index.csv")
    lab = {c: i for i, c in enumerate(COHORTS)}
    ytr = torch.tensor(tr.dataset.map(lab).to_numpy(), dtype=torch.long)
    yva = torch.tensor(va.dataset.map(lab).to_numpy(), dtype=torch.long)
    Ztr = torch.tensor(np.asarray(z[tr["index"].to_numpy()]), dtype=torch.float32)
    Zva = torch.tensor(np.asarray(z[va["index"].to_numpy()]), dtype=torch.float32)
    if not v1_conv(kind, args):                                                # v1 saw raw z_mu
        mu, sd = Ztr.mean(0, keepdim=True), Ztr.std(0, keepdim=True) + 1e-6   # train-set standardisation
        Ztr, Zva = (Ztr - mu) / sd, (Zva - mu) / sd
    wtr, wva = sampler_weights(tr), sampler_weights(va)

    # prior-only classifier: cohort frequencies under the sampler; its CE = entropy of that distribution
    p = np.array([wtr[(tr.dataset == c).to_numpy()].sum() for c in COHORTS]); p /= p.sum()
    prior_ce = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    logp = torch.tensor(np.log(np.clip(p, 1e-12, None)), dtype=torch.float32)
    prior_val = float((F.nll_loss(logp.expand(len(yva), -1), yva, reduction="none").numpy() * wva).sum() / wva.sum())

    head = make_head(kind, Ztr.shape[1:], len(COHORTS), args).to(dev)
    atr = torch.tensor(tr.age_bef_norm.to_numpy(float), dtype=torch.float32)
    ava = torch.tensor(va.age_bef_norm.to_numpy(float), dtype=torch.float32)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr, weight_decay=args.wd)
    samp = torch.utils.data.WeightedRandomSampler(torch.tensor(wtr), num_samples=args.steps * args.batch,
                                                  replacement=True)
    curves = []
    for ep in range(1, args.epochs + 1):
        head.train()
        it = iter(torch.utils.data.DataLoader(torch.arange(len(ytr)), batch_size=args.batch, sampler=samp))
        tot = 0.0
        for b in it:
            loss = F.cross_entropy(head(Ztr[b].to(dev), atr[b].to(dev) if head.use_age else None, reverse=False),
                                   ytr[b].to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        head.eval()
        with torch.no_grad():
            lv = head(Zva.to(dev), ava.to(dev) if head.use_age else None, reverse=False, update_stats=False).cpu()
        ce_v = (F.cross_entropy(lv, yva, reduction="none").numpy() * wva).sum() / wva.sum()
        pred = lv.argmax(1).numpy()
        bacc = np.mean([np.mean(pred[yva.numpy() == k] == k) for k in range(len(COHORTS)) if (yva.numpy() == k).any()])
        curves.append({"epoch": ep, "ce_train_sampled": tot / (args.steps * args.batch), "ce_val": float(ce_v),
                       "bacc_val": float(bacc), "prior_ce": prior_ce, "prior_ce_val": prior_val})
    return pd.DataFrame(curves)


def figure(cur, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    arms = list(dict.fromkeys(cur.arm))
    col = {"conv": "#E0703A", "mlp": "#7B3294", "linear": "#2F6FD0"}
    fig, axes = plt.subplots(1, len(arms), figsize=(3.2 * len(arms), 2.8), sharey=True, squeeze=False)
    for ax, arm in zip(axes[0], arms):
        c = cur[cur.arm == arm]
        for kind, g in c.groupby("head", sort=False):
            m = g.groupby("epoch")[["ce_train_sampled", "ce_val"]].mean()
            ax.plot(m.index, m.ce_train_sampled, color=col[kind], lw=1.4, label=f"{NAMES[kind]}, train")
            ax.plot(m.index, m.ce_val, color=col[kind], lw=1.0, ls="--", label="validation")
        ax.axhline(c.prior_ce.iloc[0], color="#222222", lw=0.9, ls=(0, (4, 2)))
        ax.text(1, c.prior_ce.iloc[0], " prior only", va="bottom", fontsize=7, color="#222222",
                transform=ax.get_yaxis_transform())
        ax.axhline(np.log(len(COHORTS)), color="#888888", lw=0.7, ls=":")
        ax.set_title(ARM_NAME.get(arm, arm), loc="left", fontsize=8.5, fontweight="bold")
        ax.set_xlabel("epoch (head only, encoder frozen)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0, 0].set_ylabel("cohort cross-entropy (nats)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(f"{out}.{e}", dpi=300, bbox_inches="tight")
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True, help="folder with latent_index.csv and latents_<arm>.npy")
    ap.add_argument("--arms", nargs="+", default=["frozen_pretrained", "baseline_pre", "adv_pre"])
    ap.add_argument("--train_py", required=True, help="train_autoencoder.py: its SiteHead class is used as is")
    ap.add_argument("--heads", nargs="+", default=["conv", "mlp", "linear"], choices=list(NAMES))
    ap.add_argument("--site_hidden", type=int, default=256)
    ap.add_argument("--zshape", nargs=4, type=int, default=[3, 15, 18, 15], help="latent shape if stored flattened")
    ap.add_argument("--no_age", action="store_true", help="mlp/linear heads: no age input (the v2 default gives age)")
    ap.add_argument("--conv_v2", action="store_true",
                    help="conv head as in v2 (age + standardisation); default = exactly the paper's v1 head")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--steps", type=int, default=50, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=16, help="as the training batch")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    load_sitehead(a.train_py)
    global ZSHAPE
    ZSHAPE = tuple(a.zshape)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for arm in a.arms:
        idx, z = load(a.eval_dir, arm)
        for kind in a.heads:
            for s in range(a.seeds):
                c = run(idx, z, kind, a, dev, s).assign(arm=arm, head=kind, seed=s)
                rows.append(c)
                last = c.iloc[-5:].mean(numeric_only=True)
                print(f"[{arm} | {kind} | seed {s}] CE train {last.ce_train_sampled:.3f}  val {last.ce_val:.3f}  "
                      f"(prior {last.prior_ce:.3f})  bacc val {last.bacc_val:.2f}")
    cur = pd.concat(rows, ignore_index=True)
    cur.round(4).to_csv(out / "adv_head_curves.csv", index=False)
    summ = (cur[cur.epoch > a.epochs - 5].groupby(["arm", "head"])
            .agg(ce_train=("ce_train_sampled", "mean"), ce_val=("ce_val", "mean"), bacc_val=("bacc_val", "mean"),
                 prior_ce=("prior_ce", "first"), prior_ce_val=("prior_ce_val", "first"))
            .reset_index())
    summ["beats_prior_val"] = summ.ce_val < summ.prior_ce_val - 0.02
    summ.round(4).to_csv(out / "adv_head_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + summ.round(3).to_string(index=False))
    figure(cur, str(out / "fig_adv_head"))


if __name__ == "__main__":
    main()
