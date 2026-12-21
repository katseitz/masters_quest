"""
antic_habit_concat.py
=====================
Habituation GLM fit on runs 1 and 2 CONCATENATED into a single timeseries,
rather than fit per-run and combined with fixed effects.

Why
---
Trial number currently restarts at 1 in run 2, so the habituation regressor
asks "does the response decline within a run", twice, and averages the answer.
If habituation carries across the session, the right regressor is a single
trial index running 1..16 per condition across both runs.

READ THIS BEFORE INTERPRETING ANYTHING
--------------------------------------
Concatenating does not by itself buy you across-session habituation. The
between-run step and the across-session ramp are partially confounded by
design, and what you do about that determines what you are estimating:

  include_run_intercept = True   (default, conservative)
      A run-2 dummy absorbs any mean offset between runs. After projecting it
      out, the trial-number regressor carries only WITHIN-run variation, so the
      slope is essentially the precision-weighted pooling of the two within-run
      slopes -- close to what the fixed-effects pipeline already gives you.
      What you gain is one model, one error term, and a session-continuous
      coding that constrains both runs to lie on a single line.

  include_run_intercept = False  (permissive)
      The between-run drop now counts as habituation, which is the effect you
      actually care about -- but it is confounded with scanner drift, arousal,
      head-position change and anything else that differs between runs.

The script therefore does BOTH: it fits with the run intercept as the primary
model, and additionally estimates a direct `run2_vs_run1` contrast, which is the
honest and interpretable way to ask "did the response drop from run 1 to run 2".
Set CONFIG["include_run_intercept"] = False for the sensitivity analysis.

The design diagnostic printed for every subject reports
corr(trial_num regressor, run dummy). When that is high, the two cannot be
separated and you should say so rather than trusting the slope.

Other modelling choices
-----------------------
* Anticipation window is cue onset -> next motor_period onset (the corrected
  long window), not the 2 s cue alone.
* Each run is converted to percent signal change BEFORE concatenation, so the
  two runs are on a common scale and there is no step at the boundary.
* Motion regressors, spike regressors and cosine drift are built BLOCK
  DIAGONALLY (per run, zero-padded elsewhere). Motion parameters are estimated
  relative to each run's own reference and are not comparable across runs, and
  a session-wide drift basis would straddle the boundary.

Usage
-----
    python antic_habit_concat.py --subject sub-100019
    python antic_habit_concat.py --subject sub-100019 --check   # diagnostics only
    python antic_habit_concat.py --all
"""
from __future__ import annotations

import argparse
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import image
from nilearn.glm.first_level import FirstLevelModel
from nilearn.datasets import fetch_atlas_harvard_oxford

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
CONFIG = {
    "bids_dir":     Path("/projects/b1108/projects/kat_seitz/masters/aim2/events"),
    "fmriprep_dir": Path("/projects/b1108/projects/adversity_networks/data/processed/"
                         "neuroimaging/fmriprep_25.2.4"),
    "output_dir":   Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/striatum_habit_mega_run"),

    "space":      "space-MNI152NLin6Asym",
    "resolution": "res-2",
    "task":       "mid",
    "runs":       [1, 2],

    "t_r":            2.05,
    "hrf_model":      "spm",
    "high_pass":      0.008,   # 1/125 s. Relaxed from 0.01 because the session is
                               # now ~20 min and a session-length habituation ramp
                               # sits at very low frequency.
    "smoothing_fwhm": 6,

    "confound_cols": ["trans_x", "trans_y", "trans_z",
                      "rot_x", "rot_y", "rot_z",
                      "white_matter", "csf"],
    "max_spike_regressors": 15,   # per run

    "fd_threshold": 0.5,

    # --- the decision described in the docstring ---
    "include_run_intercept": True,

    "roi_labels": {
        "vs":      {"left": 11, "right": 21},
        "caudate": {"left": 5,  "right": 16},
        "putamen": {"left": 6,  "right": 17},
    },
    "atlas": "sub-maxprob-thr25-2mm",
}

CONTRASTS = {
    "win_anticipation":               "win_anticipation",
    "lose_anticipation":              "lose_anticipation",
    "neutral_anticipation":           "neutral_anticipation",
    "win_anticipation_trial_num":     "win_anticipation_by_trial_num",
    "lose_anticipation_trial_num":    "lose_anticipation_by_trial_num",
    "neutral_anticipation_trial_num": "neutral_anticipation_by_trial_num",
    "win_vs_neutral":                 "win_anticipation - neutral_anticipation",
    "win_vs_lose":                    "win_anticipation - lose_anticipation",
    "win_vs_neutral_trial_num":       "win_anticipation_by_trial_num "
                                      "- neutral_anticipation_by_trial_num",
    "win_vs_lose_trial_num":          "win_anticipation_by_trial_num "
                                      "- lose_anticipation_by_trial_num",
}


# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------
def _fp(subject: str, run: int, suffix: str) -> Path:
    stem = (f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}")
    return (CONFIG["fmriprep_dir"] / subject / "ses-1" / "func" /
            f"{stem}_{suffix}")


def get_bold_path(subject, run):
    return _fp(subject, run,
               f"{CONFIG['space']}_{CONFIG['resolution']}_desc-preproc_bold.nii.gz")


def get_mask_path(subject, run):
    return _fp(subject, run,
               f"{CONFIG['space']}_{CONFIG['resolution']}_desc-brain_mask.nii.gz")


def get_confounds_path(subject, run):
    return _fp(subject, run, "desc-confounds_timeseries.tsv")


def get_events_path(subject, run):
    fname = f"{subject}_ses-1_task-{CONFIG['task']}_run-{run:02d}_events.tsv"
    return CONFIG["bids_dir"] / fname


def get_output_dir(subject: str) -> Path:
    out = CONFIG["output_dir"] / subject
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# STEP 1 — BOLD: scale each run, then concatenate
# ---------------------------------------------------------------------------
def scale_to_psc(img: nib.Nifti1Image) -> nib.Nifti1Image:
    """Percent signal change, voxel-wise, within this run only."""
    data = img.get_fdata()
    mean = data.mean(axis=-1, keepdims=True)
    mean = np.where(mean == 0, 1, mean)
    return nib.Nifti1Image((data / mean) * 100, img.affine, img.header)


def concat_bold(subject: str) -> tuple[nib.Nifti1Image, list[int]]:
    """
    Scale each run to PSC independently, then concatenate along time.

    Scaling BEFORE concatenation is what removes the step at the run boundary.
    Concatenating raw preprocessed data leaves a mean-intensity discontinuity
    that the GLM would partly absorb into the trial-number regressor -- i.e.
    straight into the effect of interest.
    """
    imgs, n_vols = [], []
    for run in CONFIG["runs"]:
        p = get_bold_path(subject, run)
        if not p.exists():
            raise FileNotFoundError(f"missing BOLD: {p}")
        img = nib.load(p)
        n_vols.append(img.shape[-1])
        imgs.append(scale_to_psc(img))
        print(f"  [bold] run-{run:02d}: {img.shape[-1]} volumes")

    concat = image.concat_imgs(imgs)
    print(f"  [bold] concatenated -> {concat.shape[-1]} volumes "
          f"({concat.shape[-1] * CONFIG['t_r'] / 60:.1f} min)")
    return concat, n_vols


def concat_masks(subject: str) -> nib.Nifti1Image:
    """Intersection of the two run masks - only voxels valid in BOTH runs."""
    masks = [nib.load(get_mask_path(subject, r)) for r in CONFIG["runs"]]
    return image.math_img("(a > 0) & (b > 0)", a=masks[0], b=masks[1])


# ---------------------------------------------------------------------------
# STEP 2 — EVENTS: shift run 2, renumber trials across the session
# ---------------------------------------------------------------------------
def load_and_label_events_concat(subject: str, n_vols: list[int]) -> pd.DataFrame:
    """
    Merge the two events files into one session-level table.

    Run 2 onsets are shifted by the ACQUIRED duration of run 1
    (n_volumes_run1 * TR), not by the last event time -- the run does not end
    when the last event ends, and using the last event would compress the gap.

    Trial number is then recomputed as a running index within condition across
    the whole session, so win trials are numbered 1..16 rather than 1..8 twice.
    """
    frames = []
    offset = 0.0

    for i, run in enumerate(CONFIG["runs"]):
        ev = pd.read_csv(get_events_path(subject, run), sep="\t")
        ev = ev.sort_values("onset").reset_index(drop=True)

        # --- anticipation window: cue onset -> next motor_period onset ---
        ev = ev[~ev["trial_type"].str.match(r"^(rew_fix|probe_fix|motor_response)")].copy()
        motor_onsets = ev.loc[ev["trial_type"] == "motor_period", "onset"].values
        ant_mask = (ev["trial_type"].str.startswith("ant_")
                    & ~ev["trial_type"].str.startswith("ant_fix"))
        for idx in ev.index[ant_mask]:
            nxt = motor_onsets[motor_onsets > ev.at[idx, "onset"]]
            if len(nxt):
                ev.at[idx, "duration"] = nxt[0] - ev.at[idx, "onset"]
        ev = ev[~ev["trial_type"].str.startswith("ant_fix")].copy()

        # --- shift onto the session clock ---
        ev["onset"] = ev["onset"] + offset
        ev["run"] = run
        frames.append(ev)

        run_seconds = n_vols[i] * CONFIG["t_r"]
        # sanity: nothing may extend past the end of its own run
        overrun = (ev["onset"] + ev["duration"]) - (offset + run_seconds)
        if (overrun > 0).any():
            print(f"  [events] WARNING run-{run:02d}: {int((overrun > 0).sum())} "
                  f"event(s) end after the run does (max {overrun.max():.2f}s)")
        offset += run_seconds

    events = pd.concat(frames, ignore_index=True).sort_values("onset").reset_index(drop=True)

    # --- split motor out, label the rest ---
    motor = events[events["trial_type"] == "motor_period"].copy()
    events = events[events["trial_type"] != "motor_period"].copy()

    split = events["trial_type"].str.split("_", expand=True)
    is_ant = split[0] == "ant"
    events["phase"] = np.where(is_ant, "anticipation", "feedback")
    events["cue"] = split[1]
    events["stake"] = split[2].astype(float).abs()
    events["condition"] = np.where(events["phase"] == "feedback", "feedback",
                          np.where(events["stake"] == 0.0, "neutral", events["cue"]))

    # --- THE POINT OF ALL THIS: session-continuous trial index ---
    events["trial_number"] = events.groupby(["condition", "phase"]).cumcount() + 1

    def zscore(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std() if s.std() > 0 else pd.Series(0.0, index=s.index)

    events["trial_num_z"] = (events.groupby(["condition", "phase"])["trial_number"]
                             .transform(zscore))

    motor["phase"] = "motor"
    motor["condition"] = "motor"
    motor["cue"] = None
    motor["stake"] = np.nan
    motor["trial_number"] = 0
    motor["trial_num_z"] = 0.0

    events = (pd.concat([events, motor], ignore_index=True)
              .sort_values("onset").reset_index(drop=True))

    counts = (events[events["phase"] == "anticipation"]
              .groupby(["condition", "run"])["trial_number"]
              .agg(["min", "max", "count"]))
    print("  [events] trial index per condition x run:")
    print(counts.to_string().replace("\n", "\n    "))
    return events


def build_events_for_glm(events: pd.DataFrame) -> pd.DataFrame:
    """nilearn format: base regressor + parametric modulator per anticipation event."""
    rows = []
    for _, e in events.iterrows():
        name = f"{e['condition']}_{e['phase']}"
        rows.append({"onset": e["onset"], "duration": e["duration"],
                     "trial_type": name, "modulation": 1.0})
        if e["phase"] == "anticipation":
            rows.append({"onset": e["onset"], "duration": e["duration"],
                         "trial_type": f"{name}_by_trial_num",
                         "modulation": e["trial_num_z"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# STEP 3 — CONFOUNDS: block diagonal, plus a run dummy
# ---------------------------------------------------------------------------
def cosine_drift_basis(n_scans: int, t_r: float, high_pass: float) -> np.ndarray:
    """DCT high-pass basis for ONE run (no constant column)."""
    n_times = np.arange(n_scans)
    order = max(int(np.floor(2 * n_scans * high_pass * t_r)), 1)
    basis = np.zeros((n_scans, order))
    nrm = np.sqrt(2.0 / n_scans)
    for k in range(1, order + 1):
        basis[:, k - 1] = nrm * np.cos((np.pi / n_scans) * (n_times + 0.5) * k)
    return basis


def build_concat_confounds(subject: str, n_vols: list[int]) -> pd.DataFrame:
    """
    Motion, spikes and drift are run-specific and are zero-padded outside their
    own run (block diagonal). Motion parameters are estimated against each run's
    own reference volume, so pooling them into a single column would treat two
    different coordinate frames as one regressor.
    """
    total = sum(n_vols)
    blocks, start = [], 0

    for i, run in enumerate(CONFIG["runs"]):
        n = n_vols[i]
        cdf = pd.read_csv(get_confounds_path(subject, run), sep="\t")
        if len(cdf) != n:
            raise ValueError(f"run-{run:02d}: confounds has {len(cdf)} rows, "
                             f"BOLD has {n} volumes")

        missing = [c for c in CONFIG["confound_cols"] if c not in cdf.columns]
        if missing:
            raise ValueError(f"run-{run:02d}: missing confound columns {missing}")
        sel = cdf[CONFIG["confound_cols"]].copy()
        sel = sel - sel.mean()          # demean within run

        spikes = [c for c in cdf.columns if c.startswith("motion_outlier")]
        if len(spikes) > CONFIG["max_spike_regressors"]:
            print(f"  [confounds] WARNING run-{run:02d}: {len(spikes)} outlier "
                  f"volumes, spike regressors SKIPPED - consider excluding")
            spikes = []
        if spikes:
            sel = pd.concat([sel, cdf[spikes]], axis=1)

        drift = pd.DataFrame(
            cosine_drift_basis(n, CONFIG["t_r"], CONFIG["high_pass"]),
            columns=[f"drift{k:02d}" for k in
                     range(cosine_drift_basis(n, CONFIG["t_r"],
                                              CONFIG["high_pass"]).shape[1])])
        sel = pd.concat([sel.reset_index(drop=True), drift], axis=1)
        sel.columns = [f"run{run}_{c}" for c in sel.columns]

        padded = pd.DataFrame(0.0, index=range(total), columns=sel.columns)
        padded.iloc[start:start + n, :] = sel.values
        blocks.append(padded)
        start += n
        print(f"  [confounds] run-{run:02d}: {sel.shape[1]} regressors "
              f"({len(spikes)} spikes, {drift.shape[1]} drift)")

    conf = pd.concat(blocks, axis=1)

    # run dummy: 0 for run 1, 1 for run 2 (see the docstring)
    run2 = np.zeros(total)
    run2[n_vols[0]:] = 1.0
    if CONFIG["include_run_intercept"]:
        conf["run2"] = run2
        print("  [confounds] run-2 intercept INCLUDED (conservative)")
    else:
        print("  [confounds] run-2 intercept OMITTED (between-run step counts "
              "as habituation)")

    conf["_run2_for_contrast"] = run2   # kept for the run2_vs_run1 contrast
    return conf.fillna(0.0)


# ---------------------------------------------------------------------------
# STEP 4 — FIT
# ---------------------------------------------------------------------------
def fit_concat_glm(bold, mask, events_glm, confounds):
    frame_times = np.arange(bold.shape[-1]) * CONFIG["t_r"]
    conf = confounds.drop(columns=["_run2_for_contrast"])

    glm = FirstLevelModel(
        t_r=CONFIG["t_r"],
        hrf_model=CONFIG["hrf_model"],
        drift_model=None,              # we supply per-run cosines ourselves
        smoothing_fwhm=CONFIG["smoothing_fwhm"],
        mask_img=mask,
        signal_scaling=False,          # already PSC-scaled per run
        minimize_memory=False,
        n_jobs=1,
    )
    glm.fit(bold, events=events_glm, confounds=conf)
    return glm, frame_times


def design_diagnostics(glm, confounds, out_dir: Path) -> pd.DataFrame:
    """
    The number that matters: how confounded is the habituation regressor with
    the run boundary? If this is high the two effects are not separable and the
    slope should be reported with that caveat.
    """
    dm = glm.design_matrices_[0]
    run2 = confounds["_run2_for_contrast"].values
    rows = []
    for col in dm.columns:
        if col.endswith("_by_trial_num"):
            r = np.corrcoef(dm[col].values, run2)[0, 1]
            rows.append({"regressor": col, "r_with_run_boundary": r})

    # variance inflation across task regressors
    task = [c for c in dm.columns
            if not c.startswith(("run1_", "run2_", "drift")) and c != "constant"
            and c != "run2"]
    X = dm[task].values
    vifs = []
    for j, c in enumerate(task):
        others = np.delete(X, j, axis=1)
        beta, *_ = np.linalg.lstsq(others, X[:, j], rcond=None)
        resid = X[:, j] - others @ beta
        ss = np.sum((X[:, j] - X[:, j].mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / ss if ss > 0 else 0.0
        vifs.append({"regressor": c, "vif": 1 / (1 - r2) if r2 < 1 else np.inf})

    diag = pd.DataFrame(rows)
    vif_df = pd.DataFrame(vifs)
    diag.to_csv(out_dir / "design_trialnum_vs_runboundary.csv", index=False)
    vif_df.to_csv(out_dir / "design_vif.csv", index=False)

    print("  [design] corr(trial-number regressor, run boundary):")
    for _, r in diag.iterrows():
        flag = "  <-- CONFOUNDED" if abs(r["r_with_run_boundary"]) > 0.5 else ""
        print(f"    {r['regressor']:<38} r = {r['r_with_run_boundary']:+.3f}{flag}")
    print(f"  [design] max task VIF = {vif_df['vif'].max():.2f}")
    return diag


# ---------------------------------------------------------------------------
# STEP 5 — CONTRASTS AND ROI BETAS
# ---------------------------------------------------------------------------
def get_roi_masks(reference: nib.Nifti1Image) -> dict:
    atlas = fetch_atlas_harvard_oxford(CONFIG["atlas"])
    resamp = image.resample_to_img(atlas.maps, reference,
                                   interpolation="nearest",
                                   force_resample=True, copy_header=True)
    data = resamp.get_fdata()
    masks = {}
    for roi, sides in CONFIG["roi_labels"].items():
        m = np.isin(data, list(sides.values()))
        masks[roi] = nib.Nifti1Image(m.astype(np.int8), resamp.affine)
        print(f"  [roi] {roi}: {int(m.sum())} voxels")
    return masks


def compute_and_save(glm, confounds, subject: str, out_dir: Path) -> pd.DataFrame:
    dm_cols = glm.design_matrices_[0].columns
    records = []

    contrasts = dict(CONTRASTS)
    # direct, interpretable test of "did the response drop from run 1 to run 2"
    if "run2" in dm_cols:
        contrasts["run2_vs_run1"] = "run2"

    roi_masks = None
    for name, expr in contrasts.items():
        missing = [t for t in expr.replace("-", " ").split()
                   if t and t not in dm_cols]
        if missing:
            print(f"  [contrast] skipping {name}: missing {missing}")
            continue
        eff = glm.compute_contrast(expr, output_type="effect_size")
        nib.save(eff, out_dir / f"{subject}_concat_{name}_effect.nii.gz")
        z = glm.compute_contrast(expr, output_type="z_score")
        nib.save(z, out_dir / f"{subject}_concat_{name}_zmap.nii.gz")

        if roi_masks is None:
            roi_masks = get_roi_masks(eff)
        edata = eff.get_fdata()
        for roi, m in roi_masks.items():
            sel = m.get_fdata() > 0
            vals = edata[sel]
            vals = vals[np.isfinite(vals)]
            records.append({"subject": subject, "run": "concat", "roi": roi,
                            "contrast": name,
                            "mean_beta": float(np.mean(vals)) if vals.size else np.nan})

    df = pd.DataFrame(records)
    df.to_csv(out_dir / f"{subject}_concat_striatum_betas.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# DRIVER
# ---------------------------------------------------------------------------
def process_subject(subject: str, check_only: bool = False) -> None:
    print(f"\n{'=' * 70}\n{subject}\n{'=' * 70}")
    out_dir = get_output_dir(subject)

    bold, n_vols = concat_bold(subject)
    events = load_and_label_events_concat(subject, n_vols)
    confounds = build_concat_confounds(subject, n_vols)
    events_glm = build_events_for_glm(events)

    events.to_csv(out_dir / f"{subject}_concat_events.tsv", sep="\t", index=False)

    if check_only:
        print("  [check] --check set: stopping before the GLM")
        return

    mask = concat_masks(subject)
    glm, _ = fit_concat_glm(bold, mask, events_glm, confounds)
    design_diagnostics(glm, confounds, out_dir)
    betas = compute_and_save(glm, confounds, subject, out_dir)
    print(f"  [done] {len(betas)} ROI beta rows -> {out_dir}")


def get_all_subjects() -> list[str]:
    return sorted(p.name for p in CONFIG["fmriprep_dir"].iterdir()
                  if p.is_dir() and p.name.startswith("sub-"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="build and report the design without fitting the GLM")
    ap.add_argument("--no-run-intercept", action="store_true",
                    help="sensitivity analysis: let the between-run step count "
                         "as habituation")
    args = ap.parse_args()

    if args.no_run_intercept:
        CONFIG["include_run_intercept"] = False

    subjects = get_all_subjects() if args.all else [args.subject]
    if not subjects or subjects == [None]:
        ap.error("pass --subject SUB or --all")

    failed = []
    for s in subjects:
        try:
            process_subject(s, check_only=args.check)
        except Exception as e:
            print(f"  [FAIL] {s}: {e}")
            traceback.print_exc()
            failed.append(s)

    print(f"\n{len(subjects) - len(failed)}/{len(subjects)} succeeded")
    if failed:
        print("failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
