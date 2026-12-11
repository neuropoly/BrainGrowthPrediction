"""Find (and with --delete, remove) unreadable MONAI PersistentDataset cache files.

A removed file is simply recomputed by the next training run that needs it.
Run while NO training job is using the cache.

  python check_cache.py --cache_dir $HOME/scratch/bgp/ae_cache            # report only
  python check_cache.py --cache_dir $HOME/scratch/bgp/ae_cache --delete   # remove bad files
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch


def check(path):
    try:
        torch.load(path, map_location="cpu", weights_only=False)
        return None
    except Exception as e:                                   # noqa: BLE001 - any failure means unreadable
        return f"{type(e).__name__}: {str(e).splitlines()[0][:100] if str(e) else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", required=True)
    ap.add_argument("--delete", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    files = sorted(Path(a.cache_dir).glob("*.pt"))
    print(f"{len(files)} cache files in {a.cache_dir}", flush=True)
    bad = []
    with ProcessPoolExecutor(a.workers) as ex:
        for f, err in zip(files, ex.map(check, files, chunksize=8)):
            if err:
                bad.append(f)
                print(f"BAD  {f.name}  {err}", flush=True)
    print(f"\n{len(bad)} unreadable file(s)")
    if a.delete:
        for f in bad:
            f.unlink(missing_ok=True)
        print(f"deleted {len(bad)}; they will be recomputed on the next run")


if __name__ == "__main__":
    main()
