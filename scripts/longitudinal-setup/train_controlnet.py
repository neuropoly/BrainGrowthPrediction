#!/usr/bin/env python
"""
Stage 2: ControlNet on longitudinal pairs, on top of the FROZEN stage-1 UNet.

condition (9 channels):  [z_start, age_start, z_prev, age_prev, has_prev]
context (cross-attn):    covariates of the follow-up scan (age, volumes) + child-level (cohort, sex),
                         same order as stage 1 (conditioning_variables.txt)
- all forward pairs from pairs.csv, children weighted so that each counts once (pair_weight)
- history (the scan before the start) hidden with probability --p_hist (always hidden if none)
- covariate dropout as in stage 1; --no_history trains the 1-scan ablation
- the ControlNet is initialised from the stage-1 UNet weights (as in BrLP)
- same scale factor as stage 1 (read from <ldm_dir>/scale_factor.json)

python train_controlnet.py --pairs_csv $L/pairs.csv --covariates $L/conditioning_variables.txt \
    --ldm_dir $L/ldm --out_dir $L/cnet
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import longit_common as lc


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs_csv", required=True)
    p.add_argument("--covariates", required=True)
    p.add_argument("--ldm_dir", required=True, help="stage-1 output: best.pt + scale_factor.json")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_roles", nargs="+", default=["train"])
    p.add_argument("--val_roles", nargs="+", default=["val"])
    p.add_argument("--same_scanner_only", action="store_true", help="drop pairs whose scanner changed")
    p.add_argument("--no_history", action="store_true", help="ablation: never give the previous scan")
    p.add_argument("--p_hist", type=float, default=0.5)
    p.add_argument("--p_drop_cohort", type=float, default=0.2)
    p.add_argument("--p_drop_vol", type=float, default=0.2)
    p.add_argument("--n_epochs", type=int, default=1000)
    p.add_argument("--min_epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_hours", type=float, default=0)
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="longit-controlnet")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cov = lc.read_covariates(a.covariates)
    ldm = torch.load(os.path.join(a.ldm_dir, "best.pt"), map_location=dev, weights_only=False)
    if ldm["covariates"] != cov:
        raise ValueError(f"stage-1 covariates {ldm['covariates']} != {cov}")
    scale, small = ldm["scale_factor"], ldm.get("small", False)

    df = pd.read_csv(a.pairs_csv)
    if a.same_scanner_only and "same_scanner" in df:
        df = df[df.same_scanner == 1]
    tr = df[df.role.isin(a.train_roles)].reset_index(drop=True)
    va = df[df.role.isin(a.val_roles)].reset_index(drop=True)
    print(f"[data] train {len(tr)} pairs / {tr.subject_key.nunique()} children "
          f"({int(tr.has_prev.sum())} with history); val {len(va)} pairs / {va.subject_key.nunique()}")
    print(f"[data] context columns: {lc.pair_context_columns(tr, cov)}")
    lc.save_json({"scale_factor": scale, "covariates": cov, "no_history": a.no_history,
                  "ldm_dir": a.ldm_dir}, os.path.join(a.out_dir, "config.json"))

    cache = lc.LatentCache()
    drop = lc.CovariateDropout(cov, a.p_drop_cohort, a.p_drop_vol)
    ds_tr = lc.PairDataset(tr, cov, train=True, dropout=drop, p_hist=a.p_hist,
                           use_history=not a.no_history, seed=a.seed, cache=cache)
    ds_va = lc.PairDataset(va, cov, train=False, use_history=not a.no_history, cache=cache)
    dl_tr = DataLoader(ds_tr, batch_size=a.batch_size, sampler=lc.child_sampler(tr.pair_weight, seed=a.seed),
                       num_workers=a.num_workers, drop_last=len(tr) > a.batch_size)
    dl_va = DataLoader(ds_va, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    unet = lc.build_unet(len(cov), small=small).to(dev)
    unet.load_state_dict(ldm["model"])
    unet.eval()
    for q in unet.parameters():
        q.requires_grad = False
    cnet = lc.build_controlnet(len(cov), cond_channels=9, small=small).to(dev)

    opt = torch.optim.AdamW(cnet.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    sched = lc.ddpm_scheduler()
    stop = lc.EarlyStopper(a.patience, a.min_epochs)
    start_epoch, log = 0, []

    last = os.path.join(a.out_dir, "last.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=False)
        cnet.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        stop.load(s["stopper"]); start_epoch, log = s["epoch"] + 1, s["log"]
        print(f"[resume] from epoch {start_epoch}")
    else:
        missing = cnet.load_state_dict(unet.state_dict(), strict=False)
        print(f"[init] ControlNet from stage-1 UNet ({len(missing.missing_keys)} new tensors)")

    if a.wandb:
        import wandb
        rid = os.path.basename(a.out_dir.rstrip("/"))
        wandb.init(project=a.wandb_project, name=rid, id=rid, resume="allow", config=vars(a), dir=a.out_dir)

    def step(b, noise=None, t=None):
        z = b["followup_latent"].to(dev) * scale
        cond = lc.scale_cond(b["cond"].to(dev), scale)
        ctx = b["context"].to(dev)
        if noise is None:
            noise = torch.randn_like(z)
            t = torch.randint(0, 1000, (z.shape[0],), device=dev)
        x = sched.add_noise(z, noise, t)
        with torch.autocast("cuda", enabled=dev == "cuda"):
            down, mid = cnet(x=x, timesteps=t, controlnet_cond=cond, context=ctx)
            eps = unet(x=x, timesteps=t, context=ctx,
                       down_block_additional_residuals=down, mid_block_additional_residual=mid)
            return F.mse_loss(eps.float(), noise)

    finished = True
    for epoch in range(start_epoch, a.n_epochs):
        cnet.train()
        tl = []
        for b in dl_tr:
            opt.zero_grad(set_to_none=True)
            loss = step(b)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl.append(loss.item())

        cnet.eval()
        vl, seen = [], 0
        with torch.no_grad():
            for b in dl_va:
                noise, t = lc.val_noise(b["followup_latent"].shape, seen, dev)
                seen += 1
                vl.append(step(b, noise, t).item())
        tr_loss, va_loss = float(np.mean(tl)), float(np.mean(vl))
        improved, done = stop.step(epoch, va_loss)
        log.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": va_loss, "best_val": stop.best})
        pd.DataFrame(log).to_csv(os.path.join(a.out_dir, "epoch_losses.csv"), index=False)
        print(f"[epoch {epoch}] train {tr_loss:.5f} | val {va_loss:.5f}{' *' if improved else ''}", flush=True)
        if a.wandb:
            wandb.log({"epoch": epoch, "train/mse": tr_loss, "val/mse": va_loss})
        if improved:
            lc.save_ckpt(os.path.join(a.out_dir, "best.pt"), model=cnet.state_dict(), epoch=epoch,
                         covariates=cov, scale_factor=scale, no_history=a.no_history, small=small)
        lc.save_ckpt(last, model=cnet.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                     stopper=stop.state(), epoch=epoch, log=log)
        if done:
            print(f"[stop] early stopping at epoch {epoch}, best val {stop.best:.5f}")
            break
        if a.max_hours and (time.time() - t_start) / 3600 > a.max_hours:
            print("[time] max_hours reached; resubmit to continue from last.pt")
            finished = False
            break

    if finished:   # early stop or n_epochs reached: the .sh does not resubmit
        open(os.path.join(a.out_dir, "DONE"), "w").write(f"best val {stop.best}\n")

    if a.wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
