#!/usr/bin/env python
"""
Stage 1: latent diffusion UNet on SINGLE scans (all internal train scans, cross-sectional cohorts
included), conditioned on the covariates of conditioning_variables.txt via cross-attention.

- split by role: train / val (the autoencoder's split; test and external never used)
- children weighted 1/sqrt(n scans), as for the autoencoder
- scale factor computed once from training latents, saved to <out_dir>/scale_factor.json (stage 2 reads it)
- covariate dropout: cohort and volumes hidden at random (flags cohort_missing / volumes_missing)
- fixed noise for the validation loss; resumes from <out_dir>/last.pt if it exists
- --init_ckpt: start from another stage-1 model (e.g. fine-tune once train volumes exist)

python train_ldm.py --scans_csv $L/scans.csv --covariates $L/conditioning_variables.txt --out_dir $L/ldm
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
    p.add_argument("--scans_csv", required=True)
    p.add_argument("--covariates", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--train_roles", nargs="+", default=["train"])
    p.add_argument("--val_roles", nargs="+", default=["val"])
    p.add_argument("--init_ckpt", default=None, help="stage-1 checkpoint to start from (fine-tuning)")
    p.add_argument("--n_epochs", type=int, default=1000)
    p.add_argument("--min_epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--p_drop_cohort", type=float, default=0.2)
    p.add_argument("--p_drop_vol", type=float, default=0.2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--max_hours", type=float, default=0, help="stop cleanly after this (0 = no limit)")
    p.add_argument("--small", action="store_true", help="tiny network, smoke test only")
    p.add_argument("--wandb", action="store_true")
    p.add_argument("--wandb_project", default="longit-ldm")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    a = parse_args()
    t_start = time.time()
    torch.manual_seed(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    cov = lc.read_covariates(a.covariates)
    df = pd.read_csv(a.scans_csv)
    tr = df[df.role.isin(a.train_roles)].reset_index(drop=True)
    va = df[df.role.isin(a.val_roles)].reset_index(drop=True)
    print(f"[data] train {len(tr)} scans / {tr.subject_key.nunique()} children; "
          f"val {len(va)} / {va.subject_key.nunique()}; covariates ({len(cov)}): {cov}")
    if "volumes_missing" in cov:
        print(f"[data] train scans with volumes: {(tr.volumes_missing == 0).mean():.0%}")

    sf_path = os.path.join(a.out_dir, "scale_factor.json")
    if os.path.exists(sf_path):
        scale = lc.load_json(sf_path)["scale_factor"]
    else:
        scale = lc.compute_scale_factor(tr.latent_path.tolist())
        lc.save_json({"scale_factor": scale, "covariates": cov}, sf_path)
    print(f"[scale] {scale:.5f}")

    cache = lc.LatentCache()
    drop = lc.CovariateDropout(cov, a.p_drop_cohort, a.p_drop_vol)
    ds_tr = lc.ScanDataset(tr, cov, train=True, dropout=drop, seed=a.seed, cache=cache)
    ds_va = lc.ScanDataset(va, cov, train=False, cache=cache)
    w = 1.0 / np.sqrt(tr.groupby("subject_key").subject_key.transform("size").to_numpy())
    dl_tr = DataLoader(ds_tr, batch_size=a.batch_size, sampler=lc.child_sampler(w, seed=a.seed),
                       num_workers=a.num_workers, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=a.batch_size, shuffle=False, num_workers=a.num_workers)

    unet = lc.build_unet(len(cov), small=a.small).to(dev)
    opt = torch.optim.AdamW(unet.parameters(), lr=a.lr)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    sched = lc.ddpm_scheduler()
    stop = lc.EarlyStopper(a.patience, a.min_epochs)
    start_epoch, log = 0, []

    last = os.path.join(a.out_dir, "last.pt")
    if os.path.exists(last):
        s = torch.load(last, map_location=dev, weights_only=False)
        unet.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        stop.load(s["stopper"]); start_epoch, log = s["epoch"] + 1, s["log"]
        print(f"[resume] from epoch {start_epoch}")
    elif a.init_ckpt:
        s = torch.load(a.init_ckpt, map_location=dev, weights_only=False)
        unet.load_state_dict(s["model"] if "model" in s else s)
        print(f"[init] {a.init_ckpt}")

    if a.wandb:
        import wandb
        wandb.init(project=a.wandb_project, name=os.path.basename(a.out_dir.rstrip("/")),
                   config=vars(a), dir=a.out_dir, resume="allow", id=os.path.basename(a.out_dir.rstrip("/")))

    finished = True
    for epoch in range(start_epoch, a.n_epochs):
        unet.train()
        tl = []
        for b in dl_tr:
            z = b["latent"].to(dev) * scale
            ctx = b["context"].to(dev)
            noise = torch.randn_like(z)
            t = torch.randint(0, 1000, (z.shape[0],), device=dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=dev == "cuda"):
                eps = unet(x=sched.add_noise(z, noise, t), timesteps=t, context=ctx)
                loss = F.mse_loss(eps.float(), noise)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tl.append(loss.item())

        unet.eval()
        vl, seen = [], 0
        with torch.no_grad():
            for b in dl_va:
                z = b["latent"].to(dev) * scale
                ctx = b["context"].to(dev)
                noise, t = lc.val_noise(z.shape, seen, dev)
                seen += 1
                with torch.autocast("cuda", enabled=dev == "cuda"):
                    eps = unet(x=sched.add_noise(z, noise, t), timesteps=t, context=ctx)
                vl.append(F.mse_loss(eps.float(), noise).item())
        tr_loss, va_loss = float(np.mean(tl)), float(np.mean(vl))
        improved, done = stop.step(epoch, va_loss)
        log.append({"epoch": epoch, "train_mse": tr_loss, "val_mse": va_loss, "best_val": stop.best})
        pd.DataFrame(log).to_csv(os.path.join(a.out_dir, "epoch_losses.csv"), index=False)
        print(f"[epoch {epoch}] train {tr_loss:.5f} | val {va_loss:.5f}{' *' if improved else ''}", flush=True)
        if a.wandb:
            wandb.log({"epoch": epoch, "train/mse": tr_loss, "val/mse": va_loss})
        if improved:
            lc.save_ckpt(os.path.join(a.out_dir, "best.pt"), model=unet.state_dict(), epoch=epoch,
                         covariates=cov, scale_factor=scale, small=a.small)
        lc.save_ckpt(last, model=unet.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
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
