"""
exclusion_audit.py  --  run on Quest from aim2/scripts/, AFTER thesis_status_check.py.

    python exclusion_audit.py

Read-only. It limits the QC table to this study's 244 subjects (the fMRIPrep
folder also holds other studies) and checks whether the draft's motion rule
reproduces the group list used for the results:

    244 in subjects.txt
  -> 227 with first-level output   (15 had no fMRIPrep BOLD, 2 had no events file)
  -> 188 after motion exclusion     (39 removed in the R pipeline -- rule unknown)
  ->  184 after >= 3 trials in every post-miss cell (4 removed)

It also counts how many of the 184 had a run with more than 15 outlier volumes,
which antic_prevfb_concat_v2.py analyses with NO spike regressors.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
qc = pd.read_csv("thesis_status/subject_qc.csv")
study = set((HERE / "subjects.txt").read_text().split())
group = set((HERE / "parametric_regressors/group_maps/prev_fbk_group_subject.txt").read_text().split())
LOW_TRIALS = {"sub-100087", "sub-100189", "sub-100190", "sub-100253"}   # < 3 in a post-miss cell
MAX_SPIKES = 15

qc = qc[qc["subject"].isin(study)].copy()
ran = qc[~qc["exclude_reason"].fillna("").str.contains("missing")]
print(f"study subjects with QC rows : {len(qc)}")
print(f"  with both runs present    : {len(ran)}")

ran["in_group"] = ran["subject"].isin(group)
ran["low_trials"] = ran["subject"].isin(LOW_TRIALS)
cand = ran[~ran["low_trials"]]          # the 39 motion exclusions should be in here

tab = pd.crosstab(cand["excluded"].rename("draft rule says exclude"),
                  cand["in_group"].rename("in the 184"))
print("\nDoes the draft's motion rule reproduce the 184?\n")
print(tab.to_string())

wrongly_kept = cand[cand["excluded"] & cand["in_group"]]
wrongly_dropped = cand[~cand["excluded"] & ~cand["in_group"]]
print(f"\n  rule says exclude, but in the 184 : {len(wrongly_kept)}")
print(f"  rule says keep, but not in the 184: {len(wrongly_dropped)}")
if len(wrongly_dropped):
    cols = [c for c in cand.columns if c.startswith("run")]
    print(wrongly_dropped[["subject"] + cols].to_string(index=False))

spk = [c for c in ran.columns if c.endswith("_n_outliers")]
g = ran[ran["in_group"]]
n_nospike = int((g[spk].max(axis=1) > MAX_SPIKES).sum())
print(f"\nOf the {len(g)} in the group list, {n_nospike} have a run with > {MAX_SPIKES} "
      f"outlier volumes (spike regressors dropped in that run).")
print(f"Max outliers in any kept run: {int(g[spk].max().max())} of 289 volumes")

ran.to_csv("thesis_status/exclusion_audit.csv", index=False)
print("\nwrote thesis_status/exclusion_audit.csv")