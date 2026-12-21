"""
group_anticipation_vs_fixation.py
==================================
Simple sanity check script: computes anticipation > fixation contrast
at the group level to diagnose why anticipation betas are negative.

Logic:
  - Collects subject-level combined effect images for each anticipation
    condition from the output of vs_habituation_local.py
  - Runs a one-sample t-test at the group level (is the mean beta > 0?)
  - Saves z-stat maps and a glass brain plot for each contrast
  - Also runs win > neutral and lose > neutral as secondary checks

This script reads from the same output directory as vs_habituation_local.py
and requires no re-running of the first-level GLM.

Usage:
    python group_anticipation_vs_fixation.py
"""

from pathlib import Path
import warnings

import nibabel as nib
import glob
import numpy as np
import pandas as pd
from nilearn import image, plotting
from nilearn.glm.second_level import SecondLevelModel
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# ── CONFIGURATION — match these to vs_habituation_local.py ─────────────────
# ---------------------------------------------------------------------------

OUTPUT_DIR   = Path("/Users/katharinaseitz/Documents/projects/masters_thesis/data/output")
MOTION_CSV   = Path("/Users/katharinaseitz/Documents/projects/masters_thesis/data/output/masters_mid_motion.csv")
GROUP_OUT    = OUTPUT_DIR / "group_versions"
GROUP_OUT.mkdir(exist_ok=True)

# Contrasts to test at group level — these must match filenames saved by
# vs_habituation_local.py, i.e. {subject}_combined_{contrast_name}_effect.nii.gz
GROUP_CONTRASTS = [
    "win_anticipation",
    "lose_anticipation",
    "neutral_anticipation",
    "win_anticipation_trial_num",
    "lose_anticipation_trial_num",
    "neutral_anticipation_trial_num",
    "motor",
    "visual_vs_baseline",
]

# Motion exclusion — skip flagged runs
# Subjects are excluded if BOTH runs are flagged
EXCLUDE_FLAGGED = True

# ---------------------------------------------------------------------------
# ── HELPERS ─────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_included_subjects() -> list:
    """
    Read the motion CSV and return subjects to include.
    Excludes subjects where both runs are flagged for high motion.
    """
    if not MOTION_CSV.exists():
        raise FileNotFoundError(f"Motion CSV not found: {MOTION_CSV}")

    motion_df = pd.read_csv(MOTION_CSV)
    print(f"Motion CSV loaded: {len(motion_df)} run entries")

    if not EXCLUDE_FLAGGED:
        return sorted(motion_df["subject"].unique().tolist())

    # Exclude subject only if ALL their runs are flagged
    flagged_per_subject = motion_df.groupby("subject")["flagged"].all()
    excluded = flagged_per_subject[flagged_per_subject].index.tolist()

    if excluded:
        print(f"  Excluded (all runs flagged): {excluded}")

    included = sorted(flagged_per_subject[~flagged_per_subject].index.tolist())
    print(f"  Included subjects: {included}")
    return included


def collect_effect_images(subjects: list, contrast_name: str, dir_path: str) -> list:
    """
    For a given contrast, collect the combined effect images across subjects.
    Returns a list of NIfTI images, one per subject.
    Skips subjects where the file doesn't exist.
    """
    imgs = []
    for subject in subjects:
        path = Path(dir_path) / subject / f"{subject}_combined_{contrast_name}_effect.nii.gz"
        if path.exists():
            imgs.append(image.load_img(str(path)))
        else:
            warnings.warn(f"Missing effect image for {subject} — {contrast_name}: {path}")
    return imgs


# ---------------------------------------------------------------------------
# ── GROUP GLM ───────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def run_group_onesample_ttest(
    effect_imgs: list,
    contrast_name: str,
    n_subjects: int,
) -> tuple:
    """
    Run a one-sample t-test across subject effect images.
    Tests whether the mean beta is significantly different from zero.

    Returns (z_map, effect_map) as NIfTI images.
    """
    # Design matrix for one-sample t-test is just a column of ones
    design_matrix = pd.DataFrame(
        {"intercept": np.ones(n_subjects)}
    )

    glm = SecondLevelModel(smoothing_fwhm=0)  # already smoothed at first level
    glm.fit(effect_imgs, design_matrix=design_matrix)

    z_map      = glm.compute_contrast("intercept", output_type="z_score")
    effect_map = glm.compute_contrast("intercept", output_type="effect_size")

    return z_map, effect_map


def save_and_plot(
    z_map:         nib.Nifti1Image,
    effect_map:    nib.Nifti1Image,
    contrast_name: str,
    n_subjects:    int,
    version: str, 
) -> None:
    """
    Save z-stat and effect images, and generate a glass brain plot.
    """
    # Save images
    
    nib.save(z_map,      GROUP_OUT / version / f"{version}_group_{contrast_name}_zstat.nii.gz")
    nib.save(effect_map, GROUP_OUT / version / f"{version}_group_{contrast_name}_effect.nii.gz")

    # Glass brain plot — unthresholded to see direction of effects
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    plotting.plot_glass_brain(
        z_map,
        display_mode="lyrz",
        colorbar=True,
        title=f"{contrast_name} > fixation (z-map, n={n_subjects})",
        axes=axes[0],
        plot_abs=False,       # show signed values so we can see deactivations
        vmax=4,
    )

    # Also plot thresholded at z > 2.3 (roughly p < .05 uncorrected)
    plotting.plot_glass_brain(
        z_map,
        display_mode="lyrz",
        colorbar=True,
        threshold=2.3,
        title=f"{contrast_name} > fixation (z > 2.3, n={n_subjects})",
        axes=axes[1],
        plot_abs=False,
    )

    plt.tight_layout()
    fname = GROUP_OUT / f"group_{contrast_name}_glass_brain.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  [plot] Saved → {fname}")

    # Print mean z-stat in striatum region as a quick numeric summary
    z_data = z_map.get_fdata()
    print(f"  [stat] Mean z across brain: {z_data.mean():.3f}, "
          f"max z: {z_data.max():.3f}, min z: {z_data.min():.3f}")


# ---------------------------------------------------------------------------
# ── MAIN ────────────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def main():
    
    subjects = get_included_subjects()
    if len(subjects) < 3:
            raise ValueError(f"Only {len(subjects)} subjects — need at least 3 for group stats.")
    #print(str(OUTPUT_DIR) + "/ant*")
    versions = glob.glob(str(OUTPUT_DIR) + "/visual*") + glob.glob(str(OUTPUT_DIR) + "/ant*") 
    
    
    for version_path in versions:
        short_vers = version_path.split("/")[-1]
        print("=== Group-level anticipation > fixation sanity check for "  + short_vers + " ===\n")


        if len(subjects) < 3:
            raise ValueError(f"Only {len(subjects)} subjects — need at least 3 for group stats.")

        for contrast_name in GROUP_CONTRASTS:
            print(f"\nContrast: {contrast_name}")

            effect_imgs = collect_effect_images(subjects, contrast_name, version_path)

            if len(effect_imgs) < 3:
                warnings.warn(f"Only {len(effect_imgs)} images found for {contrast_name} — skipping.")
                continue

            print(f"  Running one-sample t-test across {len(effect_imgs)} subjects...")
            z_map, effect_map = run_group_onesample_ttest(
                effect_imgs, contrast_name, len(effect_imgs)
            )
            group_vers_out = GROUP_OUT / short_vers
            group_vers_out.mkdir(exist_ok=True)
            save_and_plot(z_map, effect_map, contrast_name, len(effect_imgs), short_vers)

        print(f"\nDone. Outputs in {GROUP_OUT}")


if __name__ == "__main__":
    main()