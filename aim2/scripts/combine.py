"""
combine_prevfb_betas.py
=======================
Stack the per-subject outputs of antic_prevfb_concat.py into two files that
can be synced back and read by prevfb_summary.R:

    prevfb_betas_<scheme>_<date>.csv        subject x roi x contrast
    prevfb_cell_counts_<scheme>_<date>.csv  subject x anticipation cell

Also reports which subjects have fMRIPrep data but no betas (not run yet, or
failed), so the N that comes back is accounted for.

Usage (on Quest)
----------------
    python combine_prevfb_betas.py
    python combine_prevfb_betas.py --scheme performance
"""
from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

BASE = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters")
FMRIPREP = Path("/projects/b1108/projects/adversity_networks/data/processed/"
                "neuroimaging/fmriprep_25.2.4")


def stack(files: list[Path]) -> pd.DataFrame:
    frames = []
    for f in files:
        try:
            frames.append(pd.read_csv(f))
        except pd.errors.EmptyDataError:
            print(f"  empty: {f}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scheme", choices=["incentive", "performance", "stake_split"],
                    default="incentive")
    ap.add_argument("--gap-check", action="store_true",
                    help="combine the --gap-check run instead of the main run")
    ap.add_argument("--rt-modulator", action="store_true",
                    help="combine the --rt-modulator run instead of the main run")
    ap.add_argument("--out-dir", type=Path, default=Path.cwd())
    args = ap.parse_args()

    # antic_prevfb_concat.py writes the default scheme to concat_prevfb/,
    # --prev-scheme runs to concat_prevfb_<scheme>/, and --gap-check appends _gap
    name = "concat_prevfb_dec26"
    if args.scheme != "incentive" and (BASE / f"{name}_{args.scheme}").exists():
        name = f"{name}_{args.scheme}"
    if args.rt_modulator:
        name = f"{name}"
    if args.gap_check:
        name = f"{name}_gap"
    src = BASE / name
    print(f"reading from {src}")

    betas = stack(sorted(src.glob("sub-*/sub-*_prevfb_striatum_betas.csv")))
    counts = stack(sorted(src.glob("sub-*/sub-*_prevfb_cell_counts.csv")))
    if betas.empty:
        raise SystemExit("no beta files found")

    if "prev_scheme" in betas and (betas["prev_scheme"] != args.scheme).any():
        print(f"  WARNING: found schemes {sorted(betas['prev_scheme'].unique())}, "
              f"expected {args.scheme}")

    stamp = date.today().strftime("%b%d")
    tag = args.scheme + ("_rt" if args.rt_modulator else "") + ("_gap" if args.gap_check else "")
    f_betas = args.out_dir / f"prevfb_betas_{tag}_{stamp}.csv"
    f_counts = args.out_dir / f"prevfb_cell_counts_{tag}_{stamp}.csv"
    betas.to_csv(f_betas, index=False)
    counts.to_csv(f_counts, index=False)

    have = set(betas["subject"])
    all_subs = {p.name for p in FMRIPREP.iterdir() if p.is_dir() and p.name.startswith("sub-")}
    started = {p.name for p in src.iterdir() if p.is_dir() and p.name.startswith("sub-")}
    no_output = sorted(all_subs - started)
    started_no_betas = sorted(started - have)

    print(f"\n{len(have)} subjects with betas  "
          f"({betas['contrast'].nunique()} contrasts x {betas['roi'].nunique()} ROIs)")
    print(f"{len(all_subs)} subjects in fMRIPrep")
    print(f"{len(started_no_betas)} started but no betas (failed or --check only): "
          f"{', '.join(started_no_betas[:20])}{' ...' if len(started_no_betas) > 20 else ''}")
    print(f"{len(no_output)} never run: "
          f"{', '.join(no_output[:20])}{' ...' if len(no_output) > 20 else ''}")

    per_sub = betas.groupby("subject")["contrast"].nunique()
    short = per_sub[per_sub < per_sub.max()]
    if len(short):
        print(f"{len(short)} subjects are missing some contrasts (an empty cell): "
              f"{', '.join(short.index[:20])}")

    print(f"\nwrote {f_betas}\nwrote {f_counts}")


if __name__ == "__main__":
    main()
