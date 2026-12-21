"""
thesis_status_check.py  --  run on Quest to see where the MID thesis analyses stand.

    python thesis_status_check.py            # writes thesis_status/ in the current folder

It changes nothing. It reports:
  1. which antic_prevfb_concat.py output folders exist (main, stake_split, gap),
     how many subjects each has, and when they were last written;
  2. a per-subject QC table (mean FD, % volumes with FD > 0.5, fMRIPrep outlier
     count, hit rate per run) with the exclusion rule from the draft applied,
     so the 213 -> 184 drop can be reproduced and written up;
  3. which subjects lose spike regression in the first-level script
     (more than 15 outliers in a run) but still pass the exclusion rule.
"""
from pathlib import Path
from datetime import datetime
import pandas as pd

FMRIPREP = Path("/projects/b1108/projects/adversity_networks/data/processed/"
                "neuroimaging/fmriprep_25.2.4")
EVENTS = Path("/projects/b1108/projects/kat_seitz/masters/aim2/events_v2")
OUT_ROOT = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters")

FD_THRESH = 0.5          # mm, per volume
MEAN_FD_MAX = 0.5        # exclude if either run's mean FD is above this
PCT_HIGH_FD_MAX = 20.0   # exclude if either run has more than this % of volumes > FD_THRESH
MAX_SPIKES = 15          # antic_prevfb_concat.py drops spike regressors above this
MIN_HIT_RATE = None      # set e.g. 0.30 once the behavioural rule is decided

out = Path("thesis_status")
out.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. outputs
print("\n=== first-level output folders ===")
rows = []
for d in sorted(OUT_ROOT.glob("concat_prevfb*")):
    subs = sorted(d.glob("sub-*/*_prevfb_striatum_betas.csv"))
    newest = max((f.stat().st_mtime for f in subs), default=None)
    rows.append({"folder": d.name, "n_subjects_with_betas": len(subs),
                 "last_written": datetime.fromtimestamp(newest).strftime("%Y-%m-%d %H:%M")
                 if newest else "-"})
print(pd.DataFrame(rows).to_string(index=False) if rows else "  none found")
pd.DataFrame(rows).to_csv(out / "output_folders.csv", index=False)

# ---------------------------------------------------------------- 2. QC
print("\n=== per-subject QC ===")
qc = []
for sdir in sorted(p for p in FMRIPREP.iterdir() if p.is_dir() and p.name.startswith("sub-")):
    s = sdir.name
    rec = {"subject": s}
    for run in (1, 2):
        stem = f"{s}_ses-1_task-mid_run-{run:02d}"
        conf = sdir / "ses-1" / "func" / f"{stem}_desc-confounds_timeseries.tsv"
        ev = EVENTS / f"{stem}_events.tsv"
        if not conf.exists():
            rec[f"run{run}_missing"] = True
            continue
        c = pd.read_csv(conf, sep="\t")
        fd = c["framewise_displacement"].fillna(0)
        rec[f"run{run}_mean_fd"] = round(fd.mean(), 3)
        rec[f"run{run}_pct_fd_gt"] = round(100 * (fd > FD_THRESH).mean(), 1)
        rec[f"run{run}_n_outliers"] = sum(col.startswith("motion_outlier") for col in c.columns)
        if ev.exists():
            e = pd.read_csv(ev, sep="\t")
            fb = e.loc[e["trial_type"].str.startswith("rew_")
                       & ~e["trial_type"].str.startswith("rew_fix"), "trial_type"]
            out_lbl = fb.str.split("_").str[3].str.lower()
            rec[f"run{run}_hit_rate"] = round((out_lbl == "hit").mean(), 3) if len(fb) else None
    qc.append(rec)
qc = pd.DataFrame(qc)

def flag(r):
    why = []
    for run in (1, 2):
        if r.get(f"run{run}_missing") is True or pd.isna(r.get(f"run{run}_mean_fd")):
            why.append(f"run{run} missing")
            continue
        if r[f"run{run}_mean_fd"] > MEAN_FD_MAX:
            why.append(f"run{run} mean FD")
        if r[f"run{run}_pct_fd_gt"] > PCT_HIGH_FD_MAX:
            why.append(f"run{run} >{PCT_HIGH_FD_MAX:g}% high-FD")
        if MIN_HIT_RATE is not None and (r.get(f"run{run}_hit_rate") or 0) < MIN_HIT_RATE:
            why.append(f"run{run} hit rate")
    return "; ".join(why)

qc["exclude_reason"] = qc.apply(flag, axis=1)
qc["excluded"] = qc["exclude_reason"] != ""
spk = [f"run{r}_n_outliers" for r in (1, 2) if f"run{r}_n_outliers" in qc]
qc["no_spike_regression_but_kept"] = (~qc["excluded"]) & (qc[spk].max(axis=1) > MAX_SPIKES)
qc.to_csv(out / "subject_qc.csv", index=False)

n = len(qc)
print(f"  subjects with fMRIPrep folders : {n}")
print(f"  excluded by the draft's rule   : {qc['excluded'].sum()}")
print(f"  remaining                      : {n - qc['excluded'].sum()}   (draft says 184)")
print(f"  kept but with >{MAX_SPIKES} outliers in a run (spike regressors dropped): "
      f"{qc['no_spike_regression_but_kept'].sum()}")
print("\n  exclusion reasons:")
print("   " + qc.loc[qc["excluded"], "exclude_reason"].value_counts().to_string().replace("\n", "\n   "))
print(f"\nwrote {out}/output_folders.csv and {out}/subject_qc.csv")
