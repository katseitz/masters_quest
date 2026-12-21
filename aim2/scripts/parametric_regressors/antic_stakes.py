"""
mid_fmri_analysis.py
====================
Skeleton pipeline for analyzing the Monetary Incentive Delay (MID) task
from fMRIPrep-preprocessed data.

Goal: Isolate ventral striatum (VS) signal and test whether a parametric
regressor tracking trial number (i.e. habituation) explains variance in
the anticipation period, separately for each cue type (win / lose / neutral).

Pipeline overview
-----------------
1. Locate fMRIPrep outputs and events files for a given subject
2. Compute and log motion metrics to a shared exclusion CSV
3. Load and prepare confound regressors (6 HMP + WM + CSF)
4. Build the GLM design matrix:
      - Cue onset regressors  (win, lose, neutral)
      - Anticipation regressors (win, lose, neutral)
          └─ with parametric modulator: z-scored trial number
      - Feedback regressors   (win, lose, neutral)
5. Fit a first-level GLM (nilearn) per run, then combine runs via
   fixed-effects model
6. Extract VS ROI signal using the Harvard-Oxford subcortical atlas
7. Save outputs:
      - Run-level + combined contrast/beta images (.nii.gz)
      - Mean VS timeseries per run (.csv)
      - VS ROI beta values from contrasts of interest (.csv)

Usage
-----
Run a single subject:
    python mid_fmri_analysis.py --subject sub-01

Run all subjects found in the fMRIPrep directory:
    python mid_fmri_analysis.py --all

Dependencies: nilearn, nibabel, numpy, pandas, scipy
"""
from __future__ import annotations
import os
import argparse
import warnings
from pathlib import Path
import json, time


import numpy as np
from numpy.polynomial import polynomial as P
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from nilearn import image, masking, plotting
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix, compute_regressor
from nilearn.glm.second_level import make_second_level_design_matrix
from nilearn.glm.contrasts import compute_fixed_effects
from nilearn.datasets import fetch_atlas_harvard_oxford
from nilearn.maskers import NiftiLabelsMasker, NiftiMasker
from statsmodels.stats.outliers_influence import variance_inflation_factor
from nilearn.signal import clean
from nilearn.image import clean_img


# ---------------------------------------------------------------------------
# ── CONFIGURATION ──────────────────────────────────────────────────────────
# All paths and analysis parameters live here. Edit before running.
# ---------------------------------------------------------------------------

CONFIG = {
    # --- Directories ---
    "bids_dir":       Path("/projects/b1108/projects/kat_seitz/masters/aim2/events"),          # raw BIDS root
    "fmriprep_dir":   Path("/projects/b1108/projects/adversity_networks/data/processed/neuroimaging/fmriprep_25.2.4"),      # fMRIPrep derivatives root
    "output_dir":     Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/striatum_stake"),         # where results will be saved

    # --- fMRIPrep filename identifiers ---
    "space":          "space-MNI152NLin6Asym",
    "resolution":     "res-2",                         # adjust if needed (e.g. "res-2")
    "task":           "mid",
    "n_runs":         2,

    # --- GLM parameters ---
    "t_r":            2.05,          # repetition time in seconds
    "hrf_model":      "spm",        # HRF model passed to nilearn
    "drift_model":    "cosine",
    "high_pass":      0.01,         # Hz — applied via drift model
    #"low_pass":       0.08, 
    "smoothing_fwhm": 6,            # mm; set None to skip smoothing in GLM

    # --- MID trial structure ---
    # Column names expected in events.tsv — adjust to match your file
    "trial_type_col": "trial_type",   # column that encodes condition labels
    "cue_types":      ["win", "lose", "neutral"],   # values in trial_type_col
    # Expected trial_type labels — the script will look for strings containing
    # these keywords, so "win_cue", "win_anticipation", "win_feedback" all work
    "cue_label":          "cue",
    "anticipation_label": "anticipation",
    "feedback_label":     "feedback",

    # --- Confound regressor column names (from fMRIPrep confounds TSV) ---
    "confound_cols": [
        "trans_x", "trans_y", "trans_z",
        "rot_x",   "rot_y",   "rot_z",
        "white_matter", "csf",
    ],

    # --- Motion exclusion thresholds ---
    "fd_threshold":          0.5,    # mm — volumes above this are "high motion"
    "fd_col":                "framewise_displacement",
    "pct_highmotion_thresh": 20.0,   # % of volumes; flag run if exceeded

    # --- Striatal ROIs (Harvard-Oxford subcortical atlas) ---
    # Bilateral label indices for each striatal region (whole striatum =
    # ventral striatum + caudate + putamen). Betas are extracted per
    # hemisphere and averaged across hemispheres (bilateral mean).
    # Run `fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")` and inspect
    # .labels to confirm the correct indices for your version of the atlas.
    "roi_labels": {
        "vs":      {"left": 11, "right": 21},   # nucleus accumbens / ventral striatum
        "caudate": {"left": 5,  "right": 16},
        "putamen": {"left": 6,  "right": 17},
    },

    # --- Output CSV for motion tracking ---
    "motion_csv": Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/masters_mid_motion.csv"),
    
    "debug_glm": False,   # set False for full runs
}

# Contrasts of interest (name: contrast vector will be built automatically)
# These names correspond to regressors that will exist in the design matrix.
CONTRASTS = {
    "win_anticipation":              "win_anticipation",
    "lose_anticipation":             "lose_anticipation",
    "win_anticipation_stake":    "win_anticipation_by_stake",
    "lose_anticipation_stake":   "lose_anticipation_by_stake",
    "feedback":                      "feedback",
    
    # Pairwise contrasts
    "win_vs_lose":                   "win_anticipation - lose_anticipation",
}
# ---------------------------------------------------------------------------
# ── PATH HELPERS ───────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_bold_path(subject: str, run: int) -> Path:
    """
    Return the path to a subject's preprocessed BOLD image for a given run.
    Constructs the standard fMRIPrep output filename.
    """
    fname = (
        f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}"
        f"_{CONFIG['space']}_{CONFIG['resolution']}_desc-preproc_bold.nii.gz"
    )
    return CONFIG["fmriprep_dir"] / subject / "ses-1/func" / fname

def get_mask_path(subject: str, run: int) -> Path:
    """
    Return the path to a subject's mask image for a given run.
    Constructs the standard fMRIPrep output filename.
    """
    fname = (
        f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}"
        f"_{CONFIG['space']}_{CONFIG['resolution']}_desc-brain_mask.nii.gz"
    )
    return CONFIG["fmriprep_dir"] / subject / "ses-1/func" / fname

def get_confounds_path(subject: str, run: int) -> Path:
    """Return path to fMRIPrep confounds TSV for a given subject and run."""
    fname = (
        f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}"
        f"_desc-confounds_timeseries.tsv"
    )
    return CONFIG["fmriprep_dir"] / subject / "ses-1/func" / fname

def get_events_path(subject: str, run: int) -> Path:
    """Return path to BIDS events TSV for a given subject and run."""
    fname = f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}_events.tsv"
    return CONFIG["bids_dir"] / fname

def get_output_dir(subject: str) -> Path:
    """Create and return the subject-level output directory."""
    out = CONFIG["output_dir"] / subject
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# ── MOTION QC ──────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def compute_motion_metrics(confounds_df: pd.DataFrame) -> dict:
    """
    Compute mean framewise displacement and % of high-motion volumes
    from a fMRIPrep confounds dataframe.

    Returns a dict with keys: mean_fd, pct_highmotion, n_volumes_total,
    n_highmotion_volumes.
    """
    fd = confounds_df[CONFIG["fd_col"]].fillna(0)   # first vol is NaN in fMRIPrep
    n_total        = len(fd)
    n_highmotion   = int((fd > CONFIG["fd_threshold"]).sum())
    pct_highmotion = 100 * n_highmotion / n_total

    return {
        "mean_fd":             round(fd.mean(), 4),
        "pct_highmotion":      round(pct_highmotion, 2),
        "n_volumes_total":     n_total,
        "n_highmotion_volumes": n_highmotion,
    }


def update_motion_csv(subject: str, run: int, metrics: dict) -> None:
    """
    Update the shared motion summary CSV with QC metrics for one run.

    Reads the existing CSV if it exists (so previously processed subjects
    are preserved), inserts/updates the row for this subject+run, then
    writes back. This means re-running a single subject safely overwrites
    only their rows.
    """
    csv_path = CONFIG["motion_csv"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing data or start fresh
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = pd.DataFrame()

    # Build the new row
    row = {
        "subject": subject,
        "run":     run,
        **metrics,
        "flagged": (
            metrics["mean_fd"]        > CONFIG["fd_threshold"] or
            metrics["pct_highmotion"] > CONFIG["pct_highmotion_thresh"]
        ),
    }

    # Drop any existing entry for this subject+run, then append
    if not df.empty and {"subject", "run"}.issubset(df.columns):
        df = df[~((df["subject"] == subject) & (df["run"] == run))]

    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df = df.sort_values(["subject", "run"]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    print(f"  [motion] Updated {csv_path} for {subject} run-{run:02d}")


# ---------------------------------------------------------------------------
# ── CONFOUND PREPARATION ───────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def load_confounds(confounds_path: Path, max_spike_regressors: int = 15) -> pd.DataFrame:
    """
    Load fMRIPrep confounds TSV and build nuisance regressor matrix.

    Includes:
      - 6 motion parameters + WM + CSF
      - fMRIPrep cosine drift regressors (replaces nilearn's internal drift)
      - Linear trend (protects trial_num regressor from scanner drift)
      - Spike regressors only if n_outliers <= max_spike_regressors;
        if exceeded, a warning is printed and the run should be
        considered for exclusion rather than corrected.

    Returns a DataFrame ready to pass directly to FirstLevelModel.
    """
    confounds_df = pd.read_csv(confounds_path, sep="\t")

    # --- Fixed confounds ---
    missing = [c for c in CONFIG["confound_cols"] if c not in confounds_df.columns]
    if missing:
        raise ValueError(f"Confound columns not found: {missing}")
    selected = confounds_df[CONFIG["confound_cols"]].copy()

    # --- Spike regressors (only for isolated motion, not pervasive) ---
    outlier_cols = [c for c in confounds_df.columns if c.startswith("motion_outlier")]
    if len(outlier_cols) == 0:
        pass  # clean run, nothing to do
    elif len(outlier_cols) <= max_spike_regressors:
        selected = pd.concat([selected, confounds_df[outlier_cols]], axis=1)
        print(f"  [confounds] Added {len(outlier_cols)} spike regressors")
    else:
        print(f"  [confounds] WARNING: {len(outlier_cols)} high-motion volumes — "
              f"spike regressors skipped. Flag this run for potential exclusion.")

    selected = selected.fillna(selected.mean())
    return selected


# ---------------------------------------------------------------------------
# ── EVENTS / DESIGN MATRIX ─────────────────────────────────────────────────
# ---------------------------------------------------------------------------
def load_and_label_events(events_path: Path) -> pd.DataFrame:
    events = pd.read_csv(events_path, sep="\t")
    events = events.sort_values("onset").reset_index(drop=True)

    # Drop nuisance fixations (including ant_fix — anticipation modeled without fixation)
    nuisance_pattern = r"^(?:rew_fix|probe_fix|ant_fix|motor_response)"
    events = events[~events["trial_type"].str.contains(nuisance_pattern, regex=True)].copy()

    # --- Separate motor_period before split ---
    motor_mask = events["trial_type"] == "motor_period"
    motor_rows = events[motor_mask].copy()
    events     = events[~motor_mask].copy()

    # --- Vectorised split ---
    split = events["trial_type"].str.split("_", expand=True)
    is_ant = split[0] == "ant"
    is_rew = split[0] == "rew"

    events["phase"]   = np.where(is_ant, "anticipation",
                        np.where(is_rew,  "feedback", None))
    
    events["cue"]     = split[1]
    events["stake"]   = split[2].astype(float).abs()
    events["outcome"] = np.where(is_rew, split[3], None)

    events["condition"] =  events["cue"]
    
    def center(s: pd.Series) -> pd.Series:
        return s - s.mean()

    events["stake_centered"] = (
        events.groupby(["condition", "phase"])["stake"].transform(center)
    )

    # --- Reattach motor rows ---
    motor_rows["phase"]        = "motor"
    motor_rows["condition"]    = "motor"
    motor_rows["cue"]          = None
    motor_rows["stake"]        = np.nan
    motor_rows["outcome"]      = None
    motor_rows["stake_centered"] = 0.0

    events = pd.concat([events, motor_rows], ignore_index=True).sort_values("onset").reset_index(drop=True)
    print(events)
    return events

def build_events_for_glm(events: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the tidy events DataFrame into the format nilearn expects:
    columns onset, duration, trial_type, modulation.

    Each anticipation event gets two rows:
        1. Base regressor          (trial_type = "win_anticipation",     modulation = 1)
        2. Parametric modulator    (trial_type = "win_anticipation_x_trial_num", modulation = z-scored trial number)

    Feedback events get one row each (no parametric modulator).
    Z-scoring of trial number is done within each condition to keep
    the modulator orthogonal to the mean anticipation regressor.
    """
    # Pre-compute z-scored trial numbers within each condition x phase
    def zscore_within_group(series: pd.Series) -> pd.Series:
        if series.std() > 0:
            return (series - series.mean()) / series.std()
        warnings.warn(f"Trial number SD=0 in a condition — modulator will be zeros.")
        return pd.Series(np.zeros(len(series)), index=series.index)

    events = events.copy()


    rows = []

    for _, event in events.iterrows():
        if event['phase'] == 'anticipation':
            regressor_name = f"{event['condition']}_{event['phase']}"
        else:
            regressor_name = event['phase']

        # Base regressor (every event)
        rows.append({
            "onset":      event["onset"],
            "duration":   event["duration"],
            "trial_type": regressor_name,
            "modulation": 1.0,
        })
        
        if event["phase"] == "anticipation":
            rows.append({
                "onset":      event["onset"],
                "duration":   event["duration"],
                "trial_type": f"{regressor_name}_by_stake",
                "modulation": event["stake_centered"],
            })


    print(pd.DataFrame(rows).head)
    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# ── VS ROI MASK ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_roi_masks() -> dict:
    """
    Fetch the Harvard-Oxford subcortical atlas and build one binary mask per
    hemisphere for each striatal region defined in CONFIG['roi_labels'].

    Returns a nested dict {roi_name: {"left": mask_img, "right": mask_img}}
    of binary NIfTI masks in MNI space. Keeping hemispheres separate lets
    downstream extraction average betas bilaterally.
    """
    print("  [ROI] Fetching Harvard-Oxford subcortical atlas...")
    atlas = fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    atlas_img  = atlas.maps
    atlas_data = atlas_img.get_fdata()

    roi_masks = {}
    for roi, sides in CONFIG["roi_labels"].items():
        side_masks = {}
        for side, idx in sides.items():
            m = np.zeros_like(atlas_data, dtype=np.int8)
            m[atlas_data == idx] = 1
            side_masks[side] = nib.Nifti1Image(m, atlas_img.affine, atlas_img.header)
            print(f"  [ROI] {roi} {side}: {int(m.sum())} voxels (label {idx})")
        roi_masks[roi] = side_masks
    return roi_masks


def combine_masks(mask_imgs: list[nib.Nifti1Image]) -> nib.Nifti1Image:
    """OR-combine a list of binary mask images into a single bilateral mask."""
    data = np.zeros(mask_imgs[0].shape, dtype=np.int8)
    for m in mask_imgs:
        data[m.get_fdata() > 0] = 1
    return nib.Nifti1Image(data, mask_imgs[0].affine, mask_imgs[0].header)


def plot_vs_timeseries_with_events(
    vs_timeseries: pd.DataFrame,
    events: pd.DataFrame,
    subject: str,
    run: int,
    out_dir: Path,
) -> None:
    """
    Plot mean VS signal over time with anticipation event onsets overlaid.
    Useful for sanity checking whether VS activates or deactivates at trial onset.
    """
    fig, ax = plt.subplots(figsize=(16, 4))

    # Plot VS signal
    tr = CONFIG["t_r"]
    times = vs_timeseries["volume_index"] * tr
    ax.plot(times, vs_timeseries["mean_vs_signal"], color="steelblue",
            linewidth=0.8, label="Mean VS signal")
    
    # Add a trend line to make drift visible
    coeffs = P.polyfit(times, vs_timeseries["mean_vs_signal"], 3)
    trend  = P.polyval(times, coeffs)
    ax.plot(times, trend, color="orange", linewidth=2,
            linestyle="--", label="Signal trend")

    # Overlay anticipation onsets by condition
    colors = {"win": "green", "lose": "red", "neutral": "gray"}
    ant_events = events[events["phase"] == "anticipation"]
    for condition, color in colors.items():
        onsets = ant_events[ant_events["condition"] == condition]["onset"]
        for onset in onsets:
            ax.axvline(onset, color=color, alpha=0.4, linewidth=0.8)

    # Legend
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=c, label=f"{cond} anticipation")
               for cond, c in colors.items()]
    handles.append(Line2D([0], [0], color="steelblue", label="VS signal"))
    ax.legend(handles=handles, fontsize=8)

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mean VS BOLD")
    ax.set_title(f"{subject} run-{run:02d} — VS signal with anticipation onsets")
    plt.tight_layout()

    fname = out_dir / f"{subject}_run-{run:02d}_VS_timeseries_plot.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  [diag] VS timeseries plot saved → {fname}")

def scale_to_psc(bold_img: nib.Nifti1Image) -> nib.Nifti1Image:
    """
    Remove linear (and optionally higher-order) trends from the BOLD
    timeseries voxel-wise before GLM fitting.
    
    Scale BOLD image to percent signal change.
    Each voxel's timeseries is divided by its mean and multiplied by 100.
    This puts betas in units of % signal change, which are interpretable
    and comparable across subjects and scanners.
    """
    
    
    data = bold_img.get_fdata()
    
    
    mean = data.mean(axis=-1, keepdims=True)
    
    # Avoid division by zero for background voxels
    mean = np.where(mean == 0, 1, mean)
    
    psc_data = (data / mean) * 100
    return nib.Nifti1Image(psc_data, bold_img.affine, bold_img.header)

# ---------------------------------------------------------------------------
# ── GLM DIAGNOSTICS ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def compute_vif(glm: FirstLevelModel) -> pd.DataFrame:
    dm = glm.design_matrices_[0]

    # Keep only task regressors — exclude confounds, drift, constant
    exclude_patterns = ("cosine", "drift", "trans_", "rot_", "white_matter",
                        "csf", "motion_outlier", "linear_trend", "constant")
    task_cols = [c for c in dm.columns
                 if not any(c.startswith(p) for p in exclude_patterns)]

    if not task_cols:
        print("  [diag] No task columns found for VIF computation")
        return pd.DataFrame()

    dm_task = dm[task_cols].values
    vif_data = pd.DataFrame({
        "regressor": task_cols,
        "VIF": [variance_inflation_factor(dm_task, i)
                for i in range(dm_task.shape[1])]
    }).sort_values("VIF", ascending=False).reset_index(drop=True)

    return vif_data

def diagnose_glm(
    glm:     FirstLevelModel,
    vs_mask: nib.Nifti1Image,
    subject: str,
    run:     int,
    out_dir: Path,
) -> None:
    from nilearn.plotting import plot_design_matrix
    import matplotlib.pyplot as plt

    dm = glm.design_matrices_[0]

    # Design matrix plot
    fig, ax = plt.subplots(figsize=(12, 10))
    plot_design_matrix(dm, ax=ax)
    plt.tight_layout()
    fname = out_dir / f"{subject}_run-{run:02d}_design_matrix.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"  [diag] Design matrix saved → {fname}")

    # Regressor value ranges — show cue and delay columns
    task_cols = [c for c in dm.columns if any(
        phase in c for phase in ("cue", "delay", "feedback")
    )]
    if task_cols:
        print(dm[task_cols].describe().round(6))
    else:
        print("  [diag] WARNING: no task columns found — check regressor naming")
        print("  Available columns:", list(dm.columns))

    # VS beta distribution — use first available contrast as sanity check
    first_contrast = list(CONTRASTS.keys())[0]
    try:
        effect_img   = glm.compute_contrast(CONTRASTS[first_contrast], output_type="effect_size")
        masked_betas = masking.apply_mask(effect_img, vs_mask)
        print(f"  [diag] VS {first_contrast} betas — "
              f"mean: {masked_betas.mean():.3f}, SD: {masked_betas.std():.3f}, "
              f"min: {masked_betas.min():.3f}, max: {masked_betas.max():.3f}")
    except Exception as e:
        print(f"  [diag] Could not compute contrast {first_contrast}: {e}")

    # VIF
    vif_df = compute_vif(glm)
    print(vif_df.to_string())
    
# ---------------------------------------------------------------------------
# ── GLM FITTING ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------


def fit_run_glm(
    bold_img:     nib.Nifti1Image,
    bold_mask_img:     nib.Nifti1Image,
    events_df:    pd.DataFrame,
    confounds_df: pd.DataFrame,
    subject:      str,
    run:          int,
) -> FirstLevelModel:
    """
    Fit a first-level GLM for a single run.
    BOLD is scaled to percent signal change via standardize='psc',
    so returned betas are in units of % signal change.
    """
    print(f"  [GLM] Fitting run-{run:02d} for {subject}...")

    glm = FirstLevelModel(
        t_r=CONFIG["t_r"],
        hrf_model=CONFIG["hrf_model"],
        drift_model=CONFIG["drift_model"],
        high_pass=CONFIG["high_pass"],
        smoothing_fwhm=CONFIG["smoothing_fwhm"],
        standardize=False,
        mask_img = bold_mask_img,
        noise_model="ar1",
        verbose=0,
    )

    glm.fit(bold_img, events=events_df, confounds=confounds_df)
    return glm


def compute_run_contrasts(
    glm:     FirstLevelModel,
    subject: str,
    run:     int,
    out_dir: Path,
) -> dict:
    """
    Compute and save contrast images for a single fitted run GLM.

    Saves z-stat and effect-size maps for each contrast in CONTRASTS.
    Returns a dict mapping contrast name -> effect size NIfTI (for fixed-fx).
    """
    effect_imgs = {}

    for contrast_name, contrast_def in CONTRASTS.items():
        try:
            maps = glm.compute_contrast(contrast_def, output_type="all")
            z_map, effect_map, var_map = maps["z_score"], maps["effect_size"], maps["effect_variance"]

            # Save images
            stem = f"{subject}_run-{run:02d}_{contrast_name}"
            nib.save(z_map,      out_dir / f"{stem}_zstat.nii.gz")
            #nib.save(effect_map, out_dir / f"{stem}_effect.nii.gz")

            effect_imgs[contrast_name] = (effect_map, var_map)

        except Exception as e:
            warnings.warn(f"Contrast '{contrast_name}' failed for {subject} run-{run}: {e}")

    return effect_imgs


# ---------------------------------------------------------------------------
# ── FIXED-EFFECTS COMBINATION ──────────────────────────────────────────────
# ---------------------------------------------------------------------------

def combine_runs_fixed_effects(
    run_contrast_imgs: list[dict],
    subject:           str,
    out_dir:           Path,
) -> None:
    """
    Combine run-level contrast images using a fixed-effects model (nilearn).

    run_contrast_imgs : list (one per run) of dicts {contrast_name: (effect_img, var_img)}
    Saves combined z-stat and effect images per contrast.
    """
    print(f"  [fixed-fx] Combining runs for {subject}...")

    # Collect all contrast names (intersection across runs to be safe)
    contrast_names = set(run_contrast_imgs[0].keys())
    for run_imgs in run_contrast_imgs[1:]:
        contrast_names &= set(run_imgs.keys())

    for contrast_name in contrast_names:
        effect_imgs = [run_imgs[contrast_name][0] for run_imgs in run_contrast_imgs]
        var_imgs    = [run_imgs[contrast_name][1] for run_imgs in run_contrast_imgs]

        result = compute_fixed_effects(
            effect_imgs, var_imgs, precision_weighted=True
        )
        combined_effect, combined_var, combined_stat = result[0], result[1], result[2]
        combined_z = result[3] if len(result) > 3 else Nonea

        stem = f"{subject}_combined_{contrast_name}"
        nib.save(combined_z,      out_dir / f"{stem}_zstat.nii.gz")
        nib.save(combined_effect, out_dir / f"{stem}_effect.nii.gz")


# ---------------------------------------------------------------------------
# ── VS ROI SIGNAL EXTRACTION ───────────────────────────────────────────────
# ---------------------------------------------------------------------------

def extract_vs_timeseries(
    bold_img:   nib.Nifti1Image,
    vs_mask:    nib.Nifti1Image,
    subject:    str,
    run:        int,
    out_dir:    Path,
) -> pd.DataFrame:
    """
    Extract mean BOLD signal within the VS mask for each volume.

    Saves a CSV with columns: volume_index, mean_vs_signal.
    Returns the DataFrame.
    """
    masker = NiftiMasker(
        mask_img=vs_mask,
        standardize=False,
        detrend=False,      # detrending handled in GLM
        verbose=0,
    )
    vs_signals = masker.fit_transform(bold_img)   # shape: (n_volumes, n_voxels)
    mean_signal = vs_signals.mean(axis=1)

    df = pd.DataFrame({
        "volume_index":    np.arange(len(mean_signal)),
        "mean_vs_signal":  mean_signal,
    })

    fname = out_dir / f"{subject}_run-{run:02d}_VS_timeseries.csv"
    df.to_csv(fname, index=False)
    print(f"  [ROI] Saved VS timeseries → {fname}")
    return df


def extract_roi_betas(
    contrast_imgs: dict,
    roi_masks:     dict,
    subject:       str,
    run_label:     str,
    out_dir:       Path,
) -> None:
    """
    Extract mean striatal ROI beta/effect values from contrast images and save
    to CSV. For each region the mean beta is computed within each hemisphere
    and then averaged across hemispheres (bilateral mean), so left/right
    contribute equally regardless of voxel count.

    contrast_imgs : dict {contrast_name: (effect_img, var_img)}
    roi_masks     : dict {roi_name: {"left": mask_img, "right": mask_img}}
    run_label     : e.g. "run-01" or "combined"
    """
    rows = []
    for contrast_name, (effect_img, _) in contrast_imgs.items():
        for roi, sides in roi_masks.items():
            hemi_means = [float(masking.apply_mask(effect_img, m).mean())
                          for m in sides.values()]
            mean_beta = float(np.mean(hemi_means))
            rows.append({"subject": subject, "run": run_label, "roi": roi,
                         "contrast": contrast_name,
                         "mean_beta": round(mean_beta, 6)})

    df = pd.DataFrame(rows)
    fname = out_dir / f"{subject}_{run_label}_striatum_betas.csv"
    df.to_csv(fname, index=False)
    print(f"  [ROI] Saved striatal betas → {fname}")


# ---------------------------------------------------------------------------
# ── SUBJECT-LEVEL PIPELINE ─────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def process_subject(subject: str, roi_masks: dict) -> None:
    """
    Run the full pipeline for one subject:
        1. Loop over runs: load data, QC motion, fit GLM, extract ROI signal
        2. Combine runs via fixed-effects model
        3. Extract striatal betas (VS, caudate, putamen) from combined map
    """
    start = time.time()
    run_motion_metrics = []

    # Combined bilateral VS mask, used only for the (debug) timeseries/diagnostics
    vs_mask = combine_masks(list(roi_masks["vs"].values()))

    print(f"\n{'='*60}")
    print(f"Processing {subject}")
    print(f"{'='*60}")

    out_dir = get_output_dir(subject)
    run_contrast_imgs   = []   # accumulate per-run contrast images for fixed-fx
    run_glms            = []   # store fitted GLMs if needed for inspection

    for run in range(1, CONFIG["n_runs"] + 1):

        # --- Locate files ---
        bold_path      = get_bold_path(subject, run)
        mask_path      = get_mask_path(subject, run)
        confounds_path = get_confounds_path(subject, run)
        events_path    = get_events_path(subject, run)

        for p in [bold_path, mask_path, confounds_path, events_path]:
            if not p.exists():
                raise FileNotFoundError(f"Expected file not found: {p}")

        print(f"\n  Run {run}")

        # --- Load data ---
        bold_img = scale_to_psc(image.load_img(str(bold_path)))
        mask_img = image.load_img(str(mask_path))
        confounds_df = load_confounds(confounds_path)
        events_raw   = load_and_label_events(events_path)

        # --- Motion QC (update shared CSV) ---
        #motion_confounds_df = pd.read_csv(confounds_path, sep="\t")
        #motion_metrics      = compute_motion_metrics(motion_confounds_df)
        #update_motion_csv(subject, run, motion_metrics)
        #run_motion_metrics.append(motion_metrics)
        #print(f"  [motion] mean FD={motion_metrics['mean_fd']} mm | "
        #      f"{motion_metrics['pct_highmotion']}% high-motion volumes")

        # --- Build design matrix events ---
        events_for_glm = build_events_for_glm(events_raw)
        print("__________EVENTS______________")
        print(events_for_glm)

        # --- Fit GLM ---
        glm = fit_run_glm(bold_img, mask_img, events_for_glm, confounds_df, subject, run)
        run_glms.append(glm)
        
        if CONFIG["debug_glm"]:
            diagnose_glm(glm, vs_mask, subject, run, out_dir)

        # --- Compute and save run-level contrasts ---
        contrast_imgs = compute_run_contrasts(glm, subject, run, out_dir)
        run_contrast_imgs.append(contrast_imgs)

        # --- Extract VS timeseries ---
        #vs_ts = extract_vs_timeseries(bold_img, vs_mask, subject, run, out_dir)
        #if CONFIG["debug_glm"]:
        #    plot_vs_timeseries_with_events(vs_ts, events_raw, subject, run, out_dir)

        # --- Extract striatal betas for this run ---
        extract_roi_betas(contrast_imgs, roi_masks, subject, f"run-{run:02d}", out_dir)

    # --- Fixed-effects combination across runs ---
    if len(run_contrast_imgs) == CONFIG["n_runs"]:
        combine_runs_fixed_effects(run_contrast_imgs, subject, out_dir)

        # Load combined effect images back to extract VS betas
        # (build a minimal dict from saved files for reuse of extract_roi_betas)
        combined_contrast_imgs = {}
        for contrast_name in CONTRASTS:
            stem        = out_dir / f"{subject}_combined_{contrast_name}"
            effect_path = stem.with_name(stem.name + "_effect.nii.gz")
            var_path    = stem.with_name(stem.name + "_zstat.nii.gz")   # used as placeholder
            if effect_path.exists():
                combined_contrast_imgs[contrast_name] = (
                    image.load_img(str(effect_path)),
                    image.load_img(str(effect_path)),   # var not needed here
                )
        extract_roi_betas(combined_contrast_imgs, roi_masks, subject, "combined", out_dir)
        
        # inside process_subject, at the end of the try block:
        status = {
            "subject": subject,
            "status": "success",
            "runtime_sec": round(time.time() - start, 1),
            "n_runs_processed": len(run_contrast_imgs),
            "mean_fd": [m["mean_fd"] for m in run_motion_metrics],
            "pct_highmotion": [m["pct_highmotion"] for m in run_motion_metrics],
            "n_combined_outputs": len(list(out_dir.glob(f"{subject}_combined_*.nii.gz"))),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    else:
        warnings.warn(f"Expected {CONFIG['n_runs']} runs but only got "
                      f"{len(run_contrast_imgs)} for {subject}. Skipping fixed-fx.")
 
    print(f"\n  ✓ {subject} complete. Outputs in {out_dir}")


# ---------------------------------------------------------------------------
# ── ENTRY POINT ────────────────────────────────────────────────────────────
# ---------------------------------------------------------------------------

def get_all_subjects() -> list[str]:
    """Return sorted list of subject IDs found in the fMRIPrep directory."""
    fmriprep_dir = CONFIG["fmriprep_dir"]
    subjects = sorted([
        d.name for d in fmriprep_dir.iterdir()
        if d.is_dir() and d.name.startswith("sub-1")
    ])
    return subjects


def main():
    parser = argparse.ArgumentParser(
        description="MID fMRI pipeline: VS signal extraction and habituation analysis."
    )
    parser.add_argument("--subject",  type=str, help="Single subject ID, e.g. sub-01")
    parser.add_argument("--all",      action="store_true", help="Process all subjects")
    args = parser.parse_args()

    if not args.subject and not args.all:
        parser.error("Provide --subject <id> or --all")

    # Build striatal ROI masks once (shared across all subjects)
    roi_masks = get_roi_masks()

    if args.all:
        subjects = get_all_subjects()
        print(f"Found {len(subjects)} subjects: {subjects}")
    else:
        subjects = [args.subject]

    for subject in subjects:
        try:
            process_subject(subject, roi_masks)
        except Exception as e:
            out_dir = get_output_dir(subject)
            (out_dir / "status.json").write_text(json.dumps({
                "subject": subject,
                "status": "failed",
                "error": str(e),
                "error_type": type(e).__name__,
                "traceback": traceback.format_exc(),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }, indent=2))
            raise   # re-raise so SLURM marks the task as failed
            warnings.warn(f"Subject {subject} failed: {e}")
            continue

    print("\nAll done.")


if __name__ == "__main__":
    main()