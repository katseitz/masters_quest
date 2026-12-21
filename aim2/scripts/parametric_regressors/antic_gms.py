"""
group_level_test.py
====================
Group-level (one-sample t) tests on per-subject combined effect maps from
the long-anticipation pipeline.

Tests run:
  - motor                         (sanity check — should light up M1/SMA)
  - feedback                      (sanity check — feedback response)
  - anticipation_any vs baseline  (mean of win/lose/neutral per subject)
  - win - neutral
  - win - lose

Saves group z-maps under <root>/GROUP_*.nii.gz.

Usage
-----
    python group_level_test.py
"""

from pathlib import Path

import pandas as pd
from nilearn.glm.second_level import SecondLevelModel
from nilearn.image import math_img


ROOT = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/antic_habit_smoothed")
MOTION_CSV = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/masters_mid_motion.csv")
CONTRASTS = [
    "win_anticipation",
    "lose_anticipation",
    "neutral_anticipation",
    "win_anticipation_trial_num",
    "lose_anticipation_trial_num",
    "neutral_anticipation_trial_num",
    "feedback",
    "win_vs_lose",
    "win_vs_neutral",
    "lose_vs_neutral",
    "win_vs_lose_trial_num",
    "win_vs_neutral_trial_num"
]


def per_subject_image(subject: str, contrast: str) -> Path:
    return ROOT / subject / f"{subject}_combined_{contrast}_effect.nii.gz"

def load_excluded_subjects(motion_csv: Path) -> set[str]:
    """Return the set of subject IDs where any run is flagged=True."""
    df = pd.read_csv(motion_csv)
 
    # Drop malformed rows (subject ID missing or not starting with 'sub-')
    df = df[df["subject"].str.startswith("sub-", na=False)].copy()
 
    # Normalise the flagged column — CSV may store it as string "True"/"False"
    df["flagged"] = df["flagged"].astype(str).str.strip().str.lower() == "true"
 
    flagged_subjects = set(df.loc[df["flagged"], "subject"])
 
    print(f"Motion exclusion report (source: {motion_csv.name})")
    print(f"  Total subjects in CSV : {df['subject'].nunique()}")
    print(f"  Flagged (any run)     : {len(flagged_subjects)}")
    if flagged_subjects:
        for s in sorted(flagged_subjects):
            runs = df.loc[df["subject"] == s, ["run", "mean_fd", "pct_highmotion"]]
            for _, row in runs.iterrows():
                print(f"    {s}  run={int(row['run'])}  mean_fd={row['mean_fd']:.3f}  pct_highmotion={row['pct_highmotion']:.1f}%")
    print()
    return flagged_subjects

def collect_subjects() -> list[str]:
    return sorted([p.name for p in ROOT.iterdir() if p.is_dir()])

def collect_direct(contrast: str, subjects: list[str]) -> list:
    """Per-subject effect maps for a single saved contrast."""
    return [
        per_subject_image(s, contrast)
        for s in subjects
        if per_subject_image(s, contrast).exists()
    ]

def group_zmap(per_subject_imgs: list, name: str) -> None:
    print(f"  {name}: n={len(per_subject_imgs)}")
    if not per_subject_imgs:
        print("    skipping — no images found")
        return
    design = pd.DataFrame({"intercept": [1] * len(per_subject_imgs)})
    slm    = SecondLevelModel().fit(per_subject_imgs, design_matrix=design)
    z_map  = slm.compute_contrast("intercept", output_type="z_score")
    out    = ROOT / f"GROUP_{name}_zmap_motion_outliers_removed_smoothed.nii.gz"
    z_map.to_filename(out)
    print(f"    → {out}")


def main():
    excluded = load_excluded_subjects(MOTION_CSV)
 
    all_subjects = collect_subjects()
    included = [s for s in all_subjects if s not in excluded]
    
    print(f"Subjects found : {len(all_subjects)}")
    print(f"After motion exclusion : {len(included)}")
    
    if excluded & set(all_subjects):
        print(f"Excluded               : {sorted(excluded & set(all_subjects))}")
    print()
 
    for contrast in CONTRASTS:
        print(f"Running contrast: {contrast}")
        imgs = collect_direct(contrast, included)
        group_zmap(imgs, contrast)



if __name__ == "__main__":
    main()
