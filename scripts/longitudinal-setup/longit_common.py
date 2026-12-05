"""
Shared pieces for the two-stage latent model (BrLP-style):
  stage 1  latent diffusion UNet on single scans, conditioned on covariates (cross-attention)
  stage 2  ControlNet on longitudinal pairs, conditioned on the starting (and optional previous) latent

Covariates are read from conditioning_variables.txt written by export_latents.py, e.g.
  cohort_BCP ... cohort_Pixar, cohort_missing, age, sex, vol_GM, vol_WM, vol_CSFv, volumes_missing
The layout is fixed from the start, so a model trained while volumes are missing (volumes_missing=1)
can be fine-tuned later once volumes exist, without changing the network.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

LATENT_SHAPE = (3, 15, 18, 15)       # z_mu of the BrLP autoencoder on the 120x144x120 grid
PADDED_SHAPE = (3, 16, 20, 16)       # divisible by 4 for the UNet (padding at the END of each axis)


# ---------------------------------------------------------------------------
# covariates
# ---------------------------------------------------------------------------
def read_covariates(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


class CovariateDropout:
    """Randomly hides groups of covariates during training (classifier-free-guidance style):
    cohort one-hot -> zeros + cohort_missing=1 ; volumes -> zeros + volumes_missing=1.
    One model then gives every covariate ablation at test time by setting the same flags."""

    def __init__(self, names, p_cohort=0.2, p_vol=0.2):
        self.p_cohort, self.p_vol = p_cohort, p_vol
        self.coh = [i for i, n in enumerate(names) if n.startswith("cohort_") and n != "cohort_missing"]
        self.coh_flag = names.index("cohort_missing") if "cohort_missing" in names else None
        self.vol = [i for i, n in enumerate(names) if n.startswith("vol_")]
        self.vol_flag = names.index("volumes_missing") if "volumes_missing" in names else None

    def __call__(self, c, rng):
        c = c.copy()
        if self.coh_flag is not None and rng.random() < self.p_cohort:
            c[self.coh] = 0.0
            c[self.coh_flag] = 1.0
        if self.vol_flag is not None and rng.random() < self.p_vol:
            c[self.vol] = 0.0
            c[self.vol_flag] = 1.0
        return c


def mask_covariates(c, names, cohort=False, volumes=False):
    """Test-time ablation: hide cohort and/or volumes exactly as CovariateDropout does."""
    c = c.clone()
    if cohort and "cohort_missing" in names:
        for i, n in enumerate(names):
            if n.startswith("cohort_"):
                c[..., i] = 0.0
        c[..., names.index("cohort_missing")] = 1.0
    if volumes and "volumes_missing" in names:
        for i, n in enumerate(names):
            if n.startswith("vol_"):
                c[..., i] = 0.0
        c[..., names.index("volumes_missing")] = 1.0
    return c


# ---------------------------------------------------------------------------
# latents
# ---------------------------------------------------------------------------
def load_latent(path):
    z = np.load(path)["data"].astype(np.float32)
    assert z.shape == LATENT_SHAPE, (path, z.shape)
    return z


def pad_latent(z):
    """(..., 3, 15, 18, 15) -> (..., 3, 16, 20, 16), zeros at the end of each axis."""
    t = torch.as_tensor(z)
    dz = [PADDED_SHAPE[i] - LATENT_SHAPE[i] for i in (3, 2, 1)]   # F.pad order: last axis first
    return F.pad(t, (0, dz[0], 0, dz[1], 0, dz[2]))


def crop_latent(z):
    return z[..., : LATENT_SHAPE[1], : LATENT_SHAPE[2], : LATENT_SHAPE[3]]


class LatentCache:
    """All latents are small (~60 kB): load each file once and keep it in memory."""

    def __init__(self):
        self.d = {}

    def __call__(self, path):
        if path not in self.d:
            self.d[path] = pad_latent(load_latent(path))
        return self.d[path]


def compute_scale_factor(paths, n=500, seed=0):
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(paths), min(n, len(paths)), replace=False)
    z = np.stack([load_latent(paths[i]) for i in pick])
    return float(1.0 / z.std())


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# datasets
# ---------------------------------------------------------------------------
class ScanDataset(Dataset):
    """Stage 1: one item per scan -> latent + covariate context (1, n_cov)."""

    def __init__(self, df, covariates, train, dropout=None, seed=0, cache=None):
        self.df = df.reset_index(drop=True)
        self.cov = covariates
        self.train, self.dropout = train, dropout
        self.rng = np.random.default_rng(seed)
        self.cache = cache or LatentCache()
        self.C = self.df[covariates].to_numpy(np.float32)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        c = self.C[i]
        if self.train and self.dropout is not None:
            c = self.dropout(c, self.rng)
        return {"latent": self.cache(self.df.latent_path[i]),
                "context": torch.from_numpy(np.asarray(c, np.float32))[None]}


def pair_context_columns(df, covariates):
    """Context of a pair = covariates of the FOLLOW-UP scan: followup_<c> if it exists
    (per-scan values: age, volumes), else <c> (constant within a child: cohort, sex)."""
    cols = []
    for c in covariates:
        if f"followup_{c}" in df.columns:
            cols.append(f"followup_{c}")
        elif c in df.columns:
            cols.append(c)
        else:
            raise KeyError(f"covariate {c}: neither followup_{c} nor {c} in pairs.csv")
    return cols


class PairDataset(Dataset):
    """Stage 2: one item per (start -> follow-up) pair, with the scan before the start as optional
    history. ControlNet condition = [z_start, age_start, z_prev, age_prev, has_prev] (9 channels);
    history is hidden with probability p_hist during training (and always when there is none)."""

    def __init__(self, df, covariates, train, dropout=None, p_hist=0.5, use_history=True,
                 seed=0, cache=None):
        self.df = df.reset_index(drop=True)
        self.train, self.dropout = train, dropout
        self.p_hist, self.use_history = p_hist, use_history
        self.rng = np.random.default_rng(seed)
        self.cache = cache or LatentCache()
        self.C = self.df[pair_context_columns(self.df, covariates)].to_numpy(np.float32)
        self.has_prev = (self.df["has_prev"].to_numpy() if "has_prev" in self.df else
                         np.zeros(len(self.df), int))

    def __len__(self):
        return len(self.df)

    def condition(self, i, use_prev):
        r = self.df.iloc[i]
        z0 = self.cache(r.starting_latent_path)
        shp = (1, *PADDED_SHAPE[1:])
        a0 = torch.full(shp, float(r.starting_age))
        if use_prev:
            zp, ap, hp = self.cache(r.prev_latent_path), torch.full(shp, float(r.prev_age)), torch.ones(shp)
        else:
            zp, ap, hp = torch.zeros_like(z0), torch.zeros(shp), torch.zeros(shp)
        return torch.cat([z0, a0, zp, ap, hp], 0)

    def __getitem__(self, i):
        c = self.C[i]
        if self.train and self.dropout is not None:
            c = self.dropout(c, self.rng)
        use_prev = bool(self.use_history and self.has_prev[i])
        if use_prev and self.train and self.rng.random() < self.p_hist:
            use_prev = False
        r = self.df.iloc[i]
        return {"followup_latent": self.cache(r.followup_latent_path),
                "cond": self.condition(i, use_prev),
                "context": torch.from_numpy(np.asarray(c, np.float32))[None]}


def child_sampler(weights, n=None, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.as_tensor(np.asarray(weights, np.float64))
    return WeightedRandomSampler(w, num_samples=n or len(w), replacement=True, generator=g)


# ---------------------------------------------------------------------------
# networks (BrLP sizes; change here if your bgp/networks.py differs)
# ---------------------------------------------------------------------------
UNET_KW = dict(spatial_dims=3, in_channels=3, num_res_blocks=2, num_channels=(256, 512, 768),
               attention_levels=(False, True, True), norm_num_groups=32, norm_eps=1e-6,
               resblock_updown=True, num_head_channels=(0, 512, 768), with_conditioning=True,
               transformer_num_layers=1, upcast_attention=True, use_flash_attention=False)


def build_unet(n_cov, small=False):
    from generative.networks.nets import DiffusionModelUNet
    kw = dict(UNET_KW, cross_attention_dim=n_cov, out_channels=3)
    if small:   # smoke tests only
        kw.update(num_channels=(32, 64, 64), num_head_channels=(0, 32, 32), norm_num_groups=16)
    return DiffusionModelUNet(**kw)


def build_controlnet(n_cov, cond_channels=9, small=False):
    from generative.networks.nets import ControlNet
    kw = dict(UNET_KW, cross_attention_dim=n_cov, conditioning_embedding_in_channels=cond_channels,
              conditioning_embedding_num_channels=(256,))
    if small:
        kw.update(num_channels=(32, 64, 64), num_head_channels=(0, 32, 32), norm_num_groups=16,
                  conditioning_embedding_num_channels=(32,))
    return ControlNet(**kw)


def ddpm_scheduler():
    from generative.networks.schedulers import DDPMScheduler
    return DDPMScheduler(num_train_timesteps=1000, schedule="scaled_linear_beta",
                         beta_start=0.0015, beta_end=0.0205)


def ddim_scheduler(steps=50):
    from generative.networks.schedulers import DDIMScheduler
    s = DDIMScheduler(num_train_timesteps=1000, schedule="scaled_linear_beta",
                      beta_start=0.0015, beta_end=0.0205, clip_sample=False)
    s.set_timesteps(steps)
    return s


# ---------------------------------------------------------------------------
# sampling (scaled latent space; divide by scale_factor before decoding)
# ---------------------------------------------------------------------------
def scale_cond(cond, scale):
    """Scale the latent channels of the ControlNet condition like the target latent
    (channels 0-2: starting latent, 4-6: previous latent; ages and flag are left as they are)."""
    cond = cond.clone()
    cond[:, 0:3] *= scale
    cond[:, 4:7] *= scale
    return cond


@torch.no_grad()
def sample_latent(unet, context, controlnet=None, cond=None, steps=50, generator=None, device="cuda",
                  x_init=None, strength=1.0):
    """Returns the generated latent (B, 3, 15, 18, 15) in the SCALED space.
    cond must already be scaled with scale_cond(); divide the output by scale_factor before decoding.
    x_init / strength < 1: start from x_init (scaled, padded; e.g. the starting latent) noised to
    t = strength * 1000 instead of pure noise, and denoise from there (SDEdit). Lower strength keeps
    more of the child's scan and gives less sample-to-sample variance."""
    sched = ddim_scheduler(steps)
    n = context.shape[0]
    x = torch.randn((n, *PADDED_SHAPE), generator=generator, device="cpu").to(device)
    timesteps = sched.timesteps
    if x_init is not None and strength < 1.0:
        timesteps = [t for t in sched.timesteps if int(t) <= int(strength * 1000)]
        t0 = torch.full((n,), int(timesteps[0]), dtype=torch.long)
        x = sched.add_noise(original_samples=x_init.float().cpu(), noise=x.cpu(), timesteps=t0).to(device)
    for t in timesteps:
        tt = torch.full((n,), int(t), device=device, dtype=torch.long)
        with torch.autocast("cuda", enabled=device == "cuda"):
            if controlnet is not None:
                down, mid = controlnet(x=x, timesteps=tt, controlnet_cond=cond, context=context)
                eps = unet(x=x, timesteps=tt, context=context,
                           down_block_additional_residuals=down, mid_block_additional_residual=mid)
            else:
                eps = unet(x=x, timesteps=tt, context=context)
        x, _ = sched.step(eps.float(), int(t), x)
    return crop_latent(x)


# ---------------------------------------------------------------------------
# training loop helpers
# ---------------------------------------------------------------------------
class EarlyStopper:
    def __init__(self, patience, min_epochs):
        self.patience, self.min_epochs = patience, min_epochs
        self.best, self.bad = float("inf"), 0

    def step(self, epoch, val):
        improved = val < self.best
        if improved:
            self.best, self.bad = val, 0
        elif epoch >= self.min_epochs:
            self.bad += 1
        return improved, (epoch >= self.min_epochs and self.bad >= self.patience)

    def state(self):
        return {"best": self.best, "bad": self.bad}

    def load(self, s):
        self.best, self.bad = s["best"], s["bad"]


def val_noise(shape, n_batches_seen, device):
    """Fixed noise/timesteps for validation so the val loss is comparable across epochs."""
    g = torch.Generator().manual_seed(1000 + n_batches_seen)
    noise = torch.randn(shape, generator=g)
    t = torch.randint(0, 1000, (shape[0],), generator=g)
    return noise.to(device), t.to(device)


def save_ckpt(path, **state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)