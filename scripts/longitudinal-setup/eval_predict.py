#!/usr/bin/env python
"""
Generate follow-up predictions for held-out pairs under several conditions, decode them, and write
  - latent_metrics.csv : per pair x condition x sample, MSE to the true follow-up latent
                         (+ copy baseline: starting latent), available immediately, no segmentation
  - pred_nifti/<cond>/<pair_id>_s<k>.nii.gz and recon_manifest.csv / latent_index.csv in the format
    of eval_autoencoder.py, so dice_oldsplit.sh + dice_recon.py segment and measure them unchanged
    (input = true follow-up scan, "recon" = prediction)

Conditions (volumes masked, so true follow-up volumes never leak in, except *_oracle):
  pop              stage 1 only: covariates of the follow-up, no scan of the child
  edit             stage 1 only, started from the noised STARTING latent (needs --start_strength < 1):
                   age-conditioned editing of the child's scan without the ControlNet
  nohist           ControlNet trained without history, starting scan
  nohist_nocohort  same, cohort masked (cohort_missing=1)
  hist             ControlNet trained with history, previous scan given when the child has one
  hist_masked      same model, history hidden
  *_self           same model and noise, but the target age set to the STARTING age (no time
                   elapsed): its volumes are the model's own rendering of the start, so
                   change = V(prediction) - V(self) cancels the generation bias (see analyze_predictions.py)
  nohist_oracle    nohist with the TRUE follow-up volumes (upper bound for volume conditioning)
  hist_oracle      hist with the TRUE follow-up volumes
  nohist_chain     two steps through the intermediate visit (pairs two visits apart only):
                   start -> predicted intermediate -> predicted follow-up (temporal consistency)
Samples use the same noise across conditions (same seed per pair and sample), so differences between
conditions are paired.

python eval_predict.py --pairs_csv $L/pairs.csv --covariates $L/conditioning_variables.txt \
   --ldm_dir $L/ldm --cnet_dir $L/cnet --cnet_nohist_dir $L/cnet_nohist \
   --aekl_ckpt $AE_RUN/autoencoder-best-loss.pth --input_manifests $E/recon_manifest.csv \
   --roles test external_hc --n_samples 3 --out_dir $L/eval_test
"""
import argparse
import os
import zlib

import numpy as np
import pandas as pd
import torch

import longit_common as lc

ALL_CONDITIONS = ["pop", "edit", "edit_self", "nohist_self", "hist_self", "nohist", "nohist_nocohort", "hist", "hist_masked", "nohist_chain",
                  "nohist_oracle", "hist_oracle"]
DEFAULT_CONDITIONS = ["pop", "nohist", "nohist_nocohort", "hist", "hist_masked", "nohist_chain"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs_csv", required=True)
    p.add_argument("--covariates", required=True)
    p.add_argument("--ldm_dir", required=True)
    p.add_argument("--cnet_dir", default=None)
    p.add_argument("--cnet_nohist_dir", default=None)
    p.add_argument("--ldm_ckpt", default="best.pt", help="best.pt or last.pt")
    p.add_argument("--cnet_ckpt", default="best.pt")
    p.add_argument("--aekl_ckpt", default=None, help="needed to decode; omit for latent metrics only")
    p.add_argument("--input_manifests", nargs="*", default=[],
                   help="recon_manifest.csv files giving the preprocessed input NIfTI of each scan_id")
    p.add_argument("--roles", nargs="+", default=["test", "external_hc"])
    p.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS, choices=ALL_CONDITIONS,
                   help="*_oracle = TRUE follow-up volumes given (upper bound; only for models trained with volumes)")
    p.add_argument("--n_samples", type=int, default=3)
    p.add_argument("--start_strength", type=float, default=1.0,
                   help="1 = sample from pure noise; <1 = start from the starting latent noised to this "
                        "level (SDEdit), for every condition that has a starting scan")
    p.add_argument("--steps", type=int, default=50, help="DDIM steps")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_pairs", type=int, default=0, help="quick test: first N pairs per role")
    p.add_argument("--no_decode", action="store_true", help="latent metrics only (fast)")
    p.add_argument("--decode_mean", action="store_true",
                   help="average the n_samples latents of each pair x condition and decode only that "
                        "(the posterior-mean prediction; one image per pair, k=0)")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--decode_stub", action="store_true", help=argparse.SUPPRESS)  # tests without bgp
    return p.parse_args()


def seed_of(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def load_model(kind, path, n_cov, dev):
    s = torch.load(path, map_location=dev, weights_only=False)
    small = s.get("small", False)
    net = (lc.build_unet(n_cov, small=small) if kind == "unet"
           else lc.build_controlnet(n_cov, cond_channels=9, small=small))
    net.load_state_dict(s["model"])
    return net.to(dev).eval(), s


def main():
    a = parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out_dir, exist_ok=True)
    cov = lc.read_covariates(a.covariates)

    unet, s_ldm = load_model("unet", os.path.join(a.ldm_dir, a.ldm_ckpt), len(cov), dev)
    scale = s_ldm.get("scale_factor") or lc.load_json(os.path.join(a.ldm_dir, "scale_factor.json"))["scale_factor"]
    print(f"[ldm] {a.ldm_ckpt} epoch {s_ldm.get('epoch')} scale {scale:.5f}")
    nets = {}
    for name, d in [("hist", a.cnet_dir), ("nohist", a.cnet_nohist_dir)]:
        if d:
            nets[name], s = load_model("cnet", os.path.join(d, a.cnet_ckpt), len(cov), dev)
            if "scale_factor" in s and abs(s["scale_factor"] - scale) > 1e-6:
                raise ValueError(f"{d}: scale factor differs from stage 1")
            print(f"[cnet {name}] {a.cnet_ckpt} epoch {s.get('epoch')}")

    df = pd.read_csv(a.pairs_csv)
    df = df[df.role.isin(a.roles)].reset_index(drop=True)
    if a.max_pairs:
        df = df.groupby("role", group_keys=False).head(a.max_pairs).reset_index(drop=True)
    df["pair_id"] = df.followup_scan_id.astype(str) + "__from__" + df.starting_scan_id.astype(str)
    print(f"[pairs] {len(df)}: {df.role.value_counts().to_dict()}")
    ds = lc.PairDataset(df, cov, train=False)
    ctx_all = torch.from_numpy(ds.C)[:, None]                       # (N, 1, n_cov)
    ctx_true = ctx_all.clone()                                       # true follow-up volumes (oracle only)
    ctx_all = lc.mask_covariates(ctx_all, cov, volumes=True)        # never use true follow-up volumes

    # pairs two visits apart and their two one-visit halves (for the chained condition)
    key = {(r.subject_key, r.start_visit, r.followup_visit): i for i, r in df.iterrows()}
    chain = {}
    for i, r in df.iterrows():
        if r.followup_visit - r.start_visit == 2:
            mid = r.start_visit + 1
            i1, i2 = key.get((r.subject_key, r.start_visit, mid)), key.get((r.subject_key, mid, r.followup_visit))
            if i1 is not None and i2 is not None:
                chain[i] = (i1, i2)

    plan = {
        "pop": dict(net=None, prev=False, cohort=False),
        "edit": dict(net=None, prev=False, cohort=False, init=True),
        "nohist": dict(net="nohist", prev=False, cohort=False),
        "nohist_nocohort": dict(net="nohist", prev=False, cohort=True),
        "hist": dict(net="hist", prev=True, cohort=False),
        "hist_masked": dict(net="hist", prev=False, cohort=False),
        "nohist_oracle": dict(net="nohist", prev=False, cohort=False, oracle=True),
        "hist_oracle": dict(net="hist", prev=True, cohort=False, oracle=True),
        "nohist_self": dict(net="nohist", prev=False, cohort=False, self_age=True),
        "hist_self": dict(net="hist", prev=True, cohort=False, self_age=True),
        "edit_self": dict(net=None, prev=False, cohort=False, init=True, self_age=True),
    }
    conds = [c for c in a.conditions if c in ("pop", "edit", "edit_self", "nohist_chain") or plan[c]["net"] in nets]
    for c in ("edit", "edit_self"):
        if c in conds and a.start_strength >= 1.0:
            conds.remove(c)
            print(f"[note] '{c}' needs --start_strength < 1; skipped")
    if "nohist_chain" in conds and ("nohist" not in nets or not chain):
        conds.remove("nohist_chain")
    print(f"[conditions] {conds}; chained pairs: {len(chain)}")

    def run(idx, cond, k, start_override=None, start_age_override=None):
        """Sample one batch of pairs; returns unscaled latents (B, 3, 15, 18, 15) on CPU."""
        p = plan[cond]
        ctx = (ctx_true if p.get("oracle") else ctx_all)[idx].clone()
        if p.get("self_age"):     # target age = starting age: the model's rendering of the start itself
            ctx[..., cov.index("age")] = torch.as_tensor(df.starting_age.to_numpy()[idx], dtype=ctx.dtype)[:, None]
        if p["cohort"]:
            ctx = lc.mask_covariates(ctx, cov, cohort=True)
        net = nets.get(p["net"]) if p["net"] else None
        cond_t = None
        if net is not None:
            rows = []
            for j, i in enumerate(idx):
                use_prev = p["prev"] and bool(ds.has_prev[i])
                c = ds.condition(i, use_prev)
                if start_override is not None:
                    c[0:3] = lc.pad_latent(start_override[j])
                    c[3] = float(start_age_override[j])
                rows.append(c)
            cond_t = lc.scale_cond(torch.stack(rows).to(dev), scale)
        x_init = None
        if a.start_strength < 1.0 and (net is not None or p.get("init")):
            starts = [start_override[j] if start_override is not None
                      else lc.load_latent(df.starting_latent_path[i]) for j, i in enumerate(idx)]
            x_init = torch.stack([lc.pad_latent(z0) for z0 in starts]) * scale
        g = torch.Generator().manual_seed(seed_of(df.pair_id[idx[0]], k, len(idx)))
        z = lc.sample_latent(unet, ctx.to(dev), controlnet=net, cond=cond_t, steps=a.steps,
                             generator=g, device=dev, x_init=x_init, strength=a.start_strength)
        return (z.float() / scale).cpu()

    preds = {}          # (cond, pair index, k) -> unscaled latent
    batches = [list(range(i, min(i + a.batch_size, len(df)))) for i in range(0, len(df), a.batch_size)]
    for cond in [c for c in conds if c != "nohist_chain"]:
        for k in range(a.n_samples):
            for idx in batches:
                z = run(idx, cond, k)
                for j, i in enumerate(idx):
                    preds[(cond, i, k)] = z[j]
        print(f"[sampled] {cond}", flush=True)
    if "nohist_chain" in conds:
        ids = sorted(chain)
        for k in range(a.n_samples):
            for b in range(0, len(ids), a.batch_size):
                idx = ids[b:b + a.batch_size]
                first = [preds[("nohist", chain[i][0], k)] if ("nohist", chain[i][0], k) in preds
                         else run([chain[i][0]], "nohist", k)[0] for i in idx]
                mid_age = [df.followup_age[chain[i][0]] for i in idx]
                z = run(idx, "nohist", k, start_override=first, start_age_override=mid_age)
                for j, i in enumerate(idx):
                    preds[("nohist_chain", i, k)] = z[j]
        print("[sampled] nohist_chain", flush=True)

    # latent metrics (unscaled latent space), with the copy baseline
    zf = {i: lc.load_latent(df.followup_latent_path[i]) for i in range(len(df))}
    zs = {i: lc.load_latent(df.starting_latent_path[i]) for i in range(len(df))}
    rows = []
    for (cond, i, k), z in preds.items():
        rows.append({"cond": cond, "pair_id": df.pair_id[i], "k": k,
                     "mse": float(((z.numpy() - zf[i]) ** 2).mean())})
    for i in range(len(df)):
        rows.append({"cond": "copy", "pair_id": df.pair_id[i], "k": 0,
                     "mse": float(((zs[i] - zf[i]) ** 2).mean())})
    lm = pd.DataFrame(rows)
    # mean over samples of the latent itself (posterior-mean prediction)
    mean_rows = []
    for cond in conds:
        for i in range(len(df)):
            zz = [preds[(cond, i, k)] for k in range(a.n_samples) if (cond, i, k) in preds]
            if zz:
                zm = torch.stack(zz).mean(0).numpy()
                mean_rows.append({"cond": cond + "_mean", "pair_id": df.pair_id[i], "k": 0,
                                  "mse": float(((zm - zf[i]) ** 2).mean())})
    lm = pd.concat([lm, pd.DataFrame(mean_rows)], ignore_index=True)
    info = df[["pair_id", "role", "dataset", "subject_key", "delta_age", "starting_age_bef_norm",
               "has_prev", "start_visit", "followup_visit"]]
    lm = lm.merge(info, on="pair_id", how="left")
    lm.to_csv(os.path.join(a.out_dir, "latent_metrics.csv"), index=False)
    # child-weighted summary: mean over a child's pairs, then over children
    per_child = (lm.groupby(["cond", "role", "subject_key"]).mse.mean().groupby(["cond", "role"])
                 .agg(["mean", "count"]).rename(columns={"mean": "mse_child_mean", "count": "children"}))
    per_child.to_csv(os.path.join(a.out_dir, "latent_summary.csv"))
    print(per_child.round(5).to_string())

    if a.no_decode:
        return

    # decode and write NIfTIs + manifest in the eval_autoencoder.py format
    import nibabel as nib
    inputs = {}
    for f in a.input_manifests:
        m = pd.read_csv(f)
        inputs.update(dict(zip(m.image_uid, m.input_path)))
    if a.decode_stub:
        decode = lambda z: torch.nn.functional.interpolate(z[None, :1], scale_factor=8)[0, 0].numpy()
    else:
        from bgp import init_autoencoder
        ae = init_autoencoder(a.aekl_ckpt).to(dev).eval()

        def decode(z):
            with torch.no_grad(), torch.autocast("cuda", enabled=dev == "cuda"):
                return ae.decode(z[None].to(dev)).float().clamp(0, 1).squeeze().cpu().numpy()
    to_decode = preds
    if a.decode_mean:
        groups = {}
        for (cond, i, k), z in preds.items():
            groups.setdefault((cond, i), []).append(z)
        to_decode = {(cond, i, 0): torch.stack(zs).mean(0) for (cond, i), zs in groups.items()}
        print(f"[decode] mean of {a.n_samples} samples per pair x condition: {len(to_decode)} images")
    man, idx_rows, missing = [], [], 0
    for (cond, i, k), z in to_decode.items():
        r = df.iloc[i]
        in_path = inputs.get(r.followup_scan_id)
        if in_path is None or not os.path.exists(in_path):
            missing += 1
            continue
        uid = f"{r.pair_id}_s{k}"
        out = os.path.join(a.out_dir, "pred_nifti", cond, f"{uid}.nii.gz")
        if not os.path.exists(out):
            os.makedirs(os.path.dirname(out), exist_ok=True)
            img = nib.load(in_path)
            tmp = out[:-7] + ".tmp.nii.gz"
            nib.save(nib.Nifti1Image(decode(z).astype(np.float32), img.affine), tmp)
            os.replace(tmp, out)
        man.append({"image_uid": uid, "orig_image_uid": r.followup_scan_id, "dataset": r.dataset,
                    "subject_id": r.subject_key, "role": r.role, "arm": cond,
                    "input_path": in_path, "recon_path": out, "pair_id": r.pair_id, "k": k})
        idx_rows.append({"image_uid": uid, "scan_id": uid, "age_bef_norm": r.followup_age_bef_norm,
                         "sex": r.sex, "scanner_key": r.get("scanner_key", "")})
    if missing:
        print(f"[warn] {missing} predictions skipped: no preprocessed input NIfTI for the follow-up scan "
              f"(pass the manifest that has it with --input_manifests)")
    pd.DataFrame(man).to_csv(os.path.join(a.out_dir, "recon_manifest.csv"), index=False)
    pd.DataFrame(idx_rows).to_csv(os.path.join(a.out_dir, "latent_index.csv"), index=False)
    df.to_csv(os.path.join(a.out_dir, "pairs_evaluated.csv"), index=False)
    print(f"[decode] {len(man)} predictions -> {a.out_dir}/recon_manifest.csv")


if __name__ == "__main__":
    main()