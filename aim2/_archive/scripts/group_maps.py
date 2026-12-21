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


ROOT = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/no_motor")


def per_subject_image(subject: str, contrast: str) -> Path:
    return ROOT / subject / f"{subject}_combined_{contrast}_effect.nii.gz"


def collect_subjects() -> list[str]:
    return sorted([p.name for p in ROOT.iterdir() if p.is_dir()])


def collect_direct(contrast: str, subjects: list[str]) -> list:
    """Per-subject effect maps for a single saved contrast."""
    return [
        per_subject_image(s, contrast)
        for s in subjects
        if per_subject_image(s, contrast).exists()
    ]


def collect_pair_diff(contrast_a: str, contrast_b: str, subjects: list[str]) -> list:
    """Per-subject A - B difference effect maps."""
    imgs = []
    for s in subjects:
        a = per_subject_image(s, contrast_a)
        b = per_subject_image(s, contrast_b)
        if a.exists() and b.exists():
            imgs.append(math_img("a - b", a=str(a), b=str(b)))
    return imgs


def collect_anticipation_mean(subjects: list[str]) -> list:
    """Per-subject mean of win/lose/neutral anticipation effect maps."""
    imgs = []
    for s in subjects:
        w = per_subject_image(s, "win_anticipation")
        l = per_subject_image(s, "lose_anticipation")
        n = per_subject_image(s, "neutral_anticipation")
        if w.exists() and l.exists() and n.exists():
            imgs.append(math_img("(w + l + n) / 3.0",
                                 w=str(w), l=str(l), n=str(n)))
    return imgs


def group_zmap(per_subject_imgs: list, name: str) -> None:
    print(f"  {name}: n={len(per_subject_imgs)}")
    if not per_subject_imgs:
        print("    skipping — no images found")
        return
    design = pd.DataFrame({"intercept": [1] * len(per_subject_imgs)})
    slm    = SecondLevelModel().fit(per_subject_imgs, design_matrix=design)
    z_map  = slm.compute_contrast("intercept", output_type="z_score")
    out    = ROOT / f"GROUP_no_motor_{name}_zmap.nii.gz"
    z_map.to_filename(out)
    print(f"    → {out}")


def main():
    subjects = collect_subjects()
    print(f"Found {len(subjects)} subject directories\n")

    print("Running group t-tests:")
    #group_zmap(collect_direct("motor", subjects),                     "motor")
    group_zmap(collect_direct("feedback", subjects),                  "feedback")
    group_zmap(collect_anticipation_mean(subjects),                   "anticipation_any_vs_baseline")
    group_zmap(collect_pair_diff("win_anticipation",
                                 "neutral_anticipation", subjects),   "win_minus_neutral")
    group_zmap(collect_pair_diff("win_anticipation",
                                 "lose_anticipation",    subjects),   "win_minus_lose")


if __name__ == "__main__":
    main()
