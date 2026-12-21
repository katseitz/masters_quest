"""
antic_prevfb_concat.py
======================
Anticipation GLM on runs 1 and 2 CONCATENATED (the "mega run"), with every
anticipation event labelled by the feedback the participant received on the
PREVIOUS trial.

Question
--------
Does the striatal anticipation response on trial t depend on whether trial
t-1 ended in positive (Hit) or negative (Miss) feedback?

Unlike the trial-number slope, this is a difference between two means. Each
subject contributes ~41 post-hit and ~22 post-miss anticipations (hit rate is
~65%), so the key contrast is estimated from all ~63 incentive-preceded trials
rather than from a within-condition slope.

Labelling
---------
Each anticipation event is split by current cue (win / lose / neutral) and by
previous-trial outcome:

  prev_scheme = "incentive"  (default)
      after_hit      previous trial was win/lose with a Hit
      after_miss     previous trial was win/lose with a Miss
      after_neutral  previous trial was a $0 trial (no money at stake,
                     so its feedback carries no gain/loss)

  prev_scheme = "performance"
      after_hit / after_miss from the previous trial's Hit/Miss regardless of
      stake. More trials per cell; treats $0 feedback as equally informative.

  prev_scheme = "stake_split"
      Incentive-preceded cells exactly as in "incentive", but trials after a
      $0 trial are split by that trial's outcome: after_zerohit and
      after_zeromiss. These two are POOLED over the current cue (~12 post-$0-
      miss trials per person; split by cue they would be ~4 per cell, which
      is what produced unstable cell estimates before). Key test:

          money_x_miss_vs_hit = (after_miss - after_hit)
                                - (after_zeromiss - after_zerohit)

      Behaviour shows the post-miss accuracy drop only after misses that cost
      money. If the neural dip is also specific to monetary misses this is
      negative; if it follows any miss (performance/arousal), it is ~0.
      Outputs go to concat_prevfb_stake_split/.

The first trial of EACH run is labelled "first" and modelled as a nuisance
regressor: the gap between runs means the last trial of run 1 is not a
meaningful "previous trial" for the first trial of run 2.

Why feedback is split by outcome
--------------------------------
Feedback on trial t-1 lands 2-6 s before the cue on trial t, so its HRF
overlaps the next anticipation. If hit and miss feedback were modelled with
one regressor, any hit/miss difference in the feedback response would leak
into the next anticipation, which is exactly the regressor labelled by that
outcome. Feedback is therefore modelled as cue x outcome (6 regressors), so
the post-miss vs post-hit contrast is not just residual feedback response.

Everything else (PSC per run before concatenation, block-diagonal motion /
spike / drift confounds, run-2 intercept, long anticipation window
cue -> motor_period) follows antic_habit_concat.py.

Gap check (--gap-check)
-----------------------
The gap between the previous trial's feedback offset and the current cue is
2, 4 or 6 s, balanced across hit and miss. If the post-miss dip in VS is miss
feedback response spilling into the next cue (a response that outlasts the
canonical HRF), it must shrink as that gap grows. --gap-check adds one
parametric modulator per previous-outcome level (pooled over current cue):
anticipation amplitude x z-scored gap. The test is

    gap_x_after_miss_vs_after_hit = after_miss_by_gap - after_hit_by_gap

Spillover predicts this is POSITIVE (the post-miss response recovers toward
the post-hit response at longer gaps). A genuine effect on anticipation
predicts ~0. The unmodulated cell regressors, and so all the ordinary
contrasts, are unchanged apart from the extra regressors in the design.
Outputs go to concat_prevfb_gap/ so they never overwrite the main run.

RT modulator (--rt-modulator)
------------------------------
Does anticipatory activity track how fast the participant will respond on
that same trial (within person)? Misses have no RT, so:

    win/lose/neutral_anticipation  hit trials, split by CURRENT cue only (no
                                   previous-outcome or stake split; the first
                                   trial of a run is included)
    upcoming_miss_anticipation     trials that END in a miss (pooled over cue)
    anticipation_by_rt             parametric modulator on hit-trial anticipation:
                                   that trial's RT, z-scored within run x cue x
                                   previous outcome, so neither the cue's effect
                                   on speed nor the post-miss speed-up loads
                                   onto the RT term
    press / press_by_rt            the button press itself on hit trials
                                   (instantaneous) and its RT modulator, so motor
                                   execution is not absorbed by anticipation
    late_press                     late presses on misses (v2 events only)

Test: anticipation_by_rt. Negative = more anticipatory activity before faster
responses. Also: upcoming_miss_vs_hit_anticipation, cue effects, feedback.
--prev-scheme is ignored in this mode. Outputs go to concat_prevfb_rt/.

Feedback contrasts
------------------
Responses time-locked to the outcome screen (the classic error/negative-
feedback effect): miss_vs_hit_feedback (money trials), win_/lose_ versions,
zero_miss_vs_hit_feedback ($0 trials), money_x_miss_vs_hit_feedback, and
feedback_all. Positive = larger response to a miss. These test whether the
dACC/VS respond to failure as the literature predicts, separately from the
next trial's anticipation.

Per-subject cell counts are written to *_prevfb_cell_counts.csv. Cells with
zero trials are dropped from the design and pooled contrasts average over the
cells that are present, so check the counts before interpreting a subject.

Usage
-----
    python antic_prevfb_concat.py --subject sub-100019
    python antic_prevfb_concat.py --subject sub-100019 --check   # events/design only
    python antic_prevfb_concat.py --all
    python antic_prevfb_concat.py --all --prev-scheme performance
    python antic_prevfb_concat.py --all --gap-check
    python antic_prevfb_concat.py --all --rt-modulator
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
    "output_dir":   Path("/projects/b1108/studies/crest/data/processed/"
                         "neuroimaging/kat_masters/concat_prevfb"),

    "space":      "space-MNI152NLin6Asym",
    "resolution": "res-2",
    "task":       "mid",
    "runs":       [1, 2],

    "t_r":            2.05,
    "hrf_model":      "spm",
    "high_pass":      0.008,
    "smoothing_fwhm": 6,

    "confound_cols": ["trans_x", "trans_y", "trans_z",
                      "rot_x", "rot_y", "rot_z",
                      "white_matter", "csf"],
    "max_spike_regressors": 15,   # per run

    "include_run_intercept": True,

    # "incentive" or "performance" -- see the docstring
    "prev_scheme": "incentive",

    # add feedback->cue gap modulators (see "Gap check" in the docstring)
    "gap_check": False,

    # add trial-wise RT modulators on anticipation (see "RT modulator")
    "rt_modulator": False,

    "roi_labels": {
        "vs":      {"left": 11, "right": 21},
        "caudate": {"left": 5,  "right": 16},
        "putamen": {"left": 6,  "right": 17},
    },
    "atlas": "sub-maxprob-thr25-2mm",

    # spherical ROIs in MNI mm. dACC: 8 mm sphere at (2, 28, 30), as in
    # Chase, Nusslock et al. (their ref 15)
    "sphere_rois": {
        "dacc": {"center": (2.0, 28.0, 30.0), "radius": 8.0},
    },

    # global reference: every Harvard-Oxford cortical voxel inside the
    # subject's analysis mask. Used to ask whether an ROI effect is larger
    # than the brain-wide effect.
    "global_roi": "cortex_all",
    "cortical_atlas": "cort-maxprob-thr25-2mm",
}

CUES = ["win", "lose", "neutral"]


def prev_levels() -> list[str]:
    if CONFIG["prev_scheme"] == "incentive":
        return ["hit", "miss", "neutral"]
    if CONFIG["prev_scheme"] == "stake_split":
        return ["hit", "miss", "zerohit", "zeromiss"]
    return ["hit", "miss"]


# previous-outcome levels modelled as cue-pooled cells (no current-cue split)
POOLED_LEVELS = {"zerohit", "zeromiss"}


def ant_reg(cue: str, prev: str) -> str:
    return f"{cue}_after_{prev}_anticipation"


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


def get_n_vols(subject: str) -> list[int]:
    """Volume count per run from the header only (no data load)."""
    return [nib.load(get_bold_path(subject, r)).shape[-1] for r in CONFIG["runs"]]


def concat_bold(subject: str) -> nib.Nifti1Image:
    imgs = []
    for run in CONFIG["runs"]:
        p = get_bold_path(subject, run)
        if not p.exists():
            raise FileNotFoundError(f"missing BOLD: {p}")
        img = nib.load(p)
        imgs.append(scale_to_psc(img))
        print(f"  [bold] run-{run:02d}: {img.shape[-1]} volumes")
    concat = image.concat_imgs(imgs)
    print(f"  [bold] concatenated -> {concat.shape[-1]} volumes "
          f"({concat.shape[-1] * CONFIG['t_r'] / 60:.1f} min)")
    return concat


def concat_masks(subject: str) -> nib.Nifti1Image:
    """Intersection of the two run masks - only voxels valid in BOTH runs."""
    masks = [nib.load(get_mask_path(subject, r)) for r in CONFIG["runs"]]
    return image.math_img("(a > 0) & (b > 0)", a=masks[0], b=masks[1])


# ---------------------------------------------------------------------------
# STEP 2 — EVENTS: label each anticipation by the previous trial's feedback
# ---------------------------------------------------------------------------
def label_run(ev: pd.DataFrame) -> pd.DataFrame:
    """
    One run's events -> anticipation, feedback and motor rows with labels.

    Anticipation and feedback events are paired by order: the k-th ant_ event
    and the k-th rew_ event belong to trial k.
    """
    ev = ev.sort_values("onset").reset_index(drop=True)

    # RT per trial (ms): first button press between this target and the next.
    # Only hits have a motor_response row in these event files.
    targets = ev.loc[ev["trial_type"] == "motor_period", "onset"].values
    presses = ev.loc[ev["trial_type"] == "motor_response", "onset"].values
    nxt_t = np.append(targets[1:], np.inf)
    late_presses = ev.loc[ev["trial_type"] == "motor_response_late", "onset"].values  # v2 events
    trial_rt = np.full(len(targets), np.nan)
    press_time = np.full(len(targets), np.nan)        # absolute press time, hit trials
    late_time = np.full(len(targets), np.nan)         # absolute press time, late presses on misses
    for k, (t, n) in enumerate(zip(targets, nxt_t)):
        hit_press = presses[(presses >= t) & (presses < n)]
        if len(hit_press):
            trial_rt[k] = (hit_press[0] - t) * 1000
            press_time[k] = hit_press[0]
        late = late_presses[(late_presses >= t) & (late_presses < n)]
        if len(late):
            late_time[k] = late[0]

    ev = ev[~ev["trial_type"].str.match(r"^(rew_fix|probe_fix|motor_response)")].copy()

    # --- long anticipation window: cue onset -> next motor_period onset ---
    motor_onsets = ev.loc[ev["trial_type"] == "motor_period", "onset"].values
    ant_mask = (ev["trial_type"].str.startswith("ant_")
                & ~ev["trial_type"].str.startswith("ant_fix"))
    for idx in ev.index[ant_mask]:
        nxt = motor_onsets[motor_onsets > ev.at[idx, "onset"]]
        if len(nxt):
            ev.at[idx, "duration"] = nxt[0] - ev.at[idx, "onset"]
    ev = ev[~ev["trial_type"].str.startswith("ant_fix")].copy()

    ant = ev[ev["trial_type"].str.startswith("ant_")].copy().reset_index(drop=True)
    fb = ev[ev["trial_type"].str.startswith("rew_")].copy().reset_index(drop=True)
    motor = ev[ev["trial_type"] == "motor_period"].copy()

    if len(ant) != len(fb):
        raise ValueError(f"{len(ant)} anticipation vs {len(fb)} feedback events; "
                         f"cannot pair trials")

    def cue_of(tt: pd.Series) -> pd.Series:
        parts = tt.str.split("_", expand=True)
        stake = parts[2].astype(float).abs()
        return pd.Series(np.where(stake == 0.0, "neutral", parts[1]), index=tt.index)

    ant["cue"] = cue_of(ant["trial_type"])
    fb["cue"] = cue_of(fb["trial_type"])
    fb["outcome"] = fb["trial_type"].str.split("_").str[3].str.lower()   # hit / miss
    if not fb["outcome"].isin(["hit", "miss"]).all():
        raise ValueError(f"unexpected feedback labels: "
                         f"{sorted(fb['trial_type'].unique())}")
    if not (ant["cue"].values == fb["cue"].values).all():
        raise ValueError("cue of anticipation and feedback disagree after pairing")

    # --- previous-trial outcome ---
    prev_cue = fb["cue"].shift(1)
    prev_out = fb["outcome"].shift(1)
    if CONFIG["prev_scheme"] == "incentive":
        prev = np.where(prev_cue == "neutral", "neutral", prev_out)
    elif CONFIG["prev_scheme"] == "stake_split":
        prev = np.where(prev_cue == "neutral", "zero" + prev_out.fillna(""), prev_out)
    else:
        prev = prev_out.values
    prev = pd.Series(prev, index=ant.index).where(prev_cue.notna(), "first")
    ant["prev"] = prev

    # seconds from the end of the previous trial's feedback to this cue
    ant["gap"] = ant["onset"] - (fb["onset"] + fb["duration"]).shift(1)

    # this trial's own outcome and RT (for --rt-modulator)
    ant["will_miss"] = (fb["outcome"] == "miss").astype(float).values
    if len(trial_rt) == len(ant):
        is_hit = fb["outcome"].values == "hit"
        ant["rt"] = np.where(is_hit, trial_rt, np.nan)
        # press times stored relative to this trial's cue, so they survive the
        # run-2 onset shift (press onset = cue onset + delay)
        ant["press_delay"] = np.where(is_hit, press_time - ant["onset"].values, np.nan)
        ant["late_delay"] = np.where(~is_hit, late_time - ant["onset"].values, np.nan)
    else:
        print(f"  [events] WARNING: {len(trial_rt)} targets vs {len(ant)} trials; RT not paired")
        ant["rt"] = ant["press_delay"] = ant["late_delay"] = np.nan

    ant["glm_type"] = np.select(
        [ant["prev"] == "first", ant["prev"].isin(POOLED_LEVELS)],
        ["first_anticipation", "after_" + ant["prev"] + "_anticipation"],
        default=ant["cue"] + "_after_" + ant["prev"] + "_anticipation")
    fb["glm_type"] = fb["cue"] + "_" + fb["outcome"] + "_feedback"
    motor["glm_type"] = "motor"
    return pd.concat([ant, fb, motor], ignore_index=True)


def load_and_label_events_concat(subject: str, n_vols: list[int]) -> pd.DataFrame:
    """
    Label each run separately (so "previous trial" never crosses the run
    boundary), then shift run 2 by the ACQUIRED duration of run 1.
    """
    frames, offset = [], 0.0
    for i, run in enumerate(CONFIG["runs"]):
        ev = label_run(pd.read_csv(get_events_path(subject, run), sep="\t"))
        ev["onset"] = ev["onset"] + offset
        ev["run"] = run

        run_seconds = n_vols[i] * CONFIG["t_r"]
        overrun = (ev["onset"] + ev["duration"]) - (offset + run_seconds)
        if (overrun > 0).any():
            print(f"  [events] WARNING run-{run:02d}: {int((overrun > 0).sum())} "
                  f"event(s) end after the run does (max {overrun.max():.2f}s)")
        frames.append(ev)
        offset += run_seconds

    events = pd.concat(frames, ignore_index=True).sort_values("onset").reset_index(drop=True)

    # gap z-scored within each previous-outcome level, across the session
    def zscore(s: pd.Series) -> pd.Series:
        return (s - s.mean()) / s.std() if s.std() > 0 else pd.Series(0.0, index=s.index)

    has_prev = events["prev"].isin(prev_levels())
    events["gap_z"] = np.nan
    events.loc[has_prev, "gap_z"] = (events[has_prev].groupby("prev")["gap"]
                                     .transform(zscore))

    is_ant = events["glm_type"].str.endswith("anticipation")
    events["rt_z"] = np.nan
    has_rt = is_ant & events["rt"].notna()
    events.loc[has_rt, "rt_z"] = events[has_rt].groupby("run")["rt"].transform(zscore)
    if CONFIG["rt_modulator"]:
        # RT on its own: hit-trial anticipation by CURRENT cue only; misses separate
        hits = is_ant & (events["will_miss"] == 0)
        events.loc[hits, "glm_type"] = events.loc[hits, "cue"] + "_anticipation"
        events.loc[is_ant & (events["will_miss"] == 1), "glm_type"] = "upcoming_miss_anticipation"
        # z-score RT within run x cue x previous outcome: speed differs by cue,
        # and people speed up after a miss; neither may load onto the RT term
        events.loc[has_rt, "rt_z"] = (events[has_rt].groupby(["run", "cue", "prev"])["rt"]
                                      .transform(zscore))
        print(f"  [events] RT: {int(has_rt.sum())} of {int(hits.sum())} hit trials have an RT "
              f"(median {events.loc[has_rt, 'rt'].median():.0f} ms); late presses on misses: "
              f"{int(events['late_delay'].notna().sum())}")

    counts = (events[events["glm_type"].str.endswith("anticipation")]
              .groupby("glm_type").size())
    print("  [events] anticipation cells (both runs):")
    print("    " + counts.to_string().replace("\n", "\n    "))
    return events


def build_events_for_glm(events: pd.DataFrame) -> pd.DataFrame:
    glm_ev = (events[["onset", "duration", "glm_type"]]
              .rename(columns={"glm_type": "trial_type"}))
    glm_ev["modulation"] = 1.0
    mods = [glm_ev]

    if CONFIG["gap_check"]:
        # one gap modulator per previous-outcome level, pooled over current cue
        g = events[events["prev"].isin(prev_levels())]
        mods.append(pd.DataFrame({"onset": g["onset"], "duration": g["duration"],
                                  "trial_type": "after_" + g["prev"] + "_by_gap",
                                  "modulation": g["gap_z"]}))

    if CONFIG["rt_modulator"]:
        # RT modulator on hit-trial anticipation (pooled over cue and previous
        # outcome); miss trials are a separate regressor and carry no RT
        a = events[events["glm_type"].str.endswith("anticipation")
                   & (events["glm_type"] != "upcoming_miss_anticipation")
                   & events["rt_z"].notna()]
        mods.append(pd.DataFrame({"onset": a["onset"], "duration": a["duration"],
                                  "trial_type": "anticipation_by_rt",
                                  "modulation": a["rt_z"]}))

        # the button press itself (instantaneous), so motor execution and its
        # speed are not absorbed by the anticipation regressors
        h = a[a["press_delay"].notna()]
        mods.append(pd.DataFrame({"onset": h["onset"] + h["press_delay"], "duration": 0.0,
                                  "trial_type": "press", "modulation": 1.0}))
        mods.append(pd.DataFrame({"onset": h["onset"] + h["press_delay"], "duration": 0.0,
                                  "trial_type": "press_by_rt", "modulation": h["rt_z"]}))
        lt = events[events["late_delay"].notna()]
        mods.append(pd.DataFrame({"onset": lt["onset"] + lt["late_delay"], "duration": 0.0,
                                  "trial_type": "late_press", "modulation": 1.0}))

    return pd.concat(mods, ignore_index=True).sort_values("onset")


def cell_counts(events: pd.DataFrame, subject: str) -> pd.DataFrame:
    ant = events[events["glm_type"].str.endswith("anticipation")]
    c = ant.groupby("glm_type").size().rename("n_trials").reset_index()
    c.insert(0, "subject", subject)
    return c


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
        sel = sel - sel.mean()

        spikes = [c for c in cdf.columns if c.startswith("motion_outlier")]
        if len(spikes) > CONFIG["max_spike_regressors"]:
            print(f"  [confounds] WARNING run-{run:02d}: {len(spikes)} outlier "
                  f"volumes, spike regressors SKIPPED - consider excluding")
            spikes = []
        if spikes:
            sel = pd.concat([sel, cdf[spikes]], axis=1)

        basis = cosine_drift_basis(n, CONFIG["t_r"], CONFIG["high_pass"])
        drift = pd.DataFrame(basis, columns=[f"drift{k:02d}" for k in range(basis.shape[1])])
        sel = pd.concat([sel.reset_index(drop=True), drift], axis=1)
        sel.columns = [f"run{run}_{c}" for c in sel.columns]

        padded = pd.DataFrame(0.0, index=range(total), columns=sel.columns)
        padded.iloc[start:start + n, :] = sel.values
        blocks.append(padded)
        start += n
        print(f"  [confounds] run-{run:02d}: {sel.shape[1]} regressors "
              f"({len(spikes)} spikes, {drift.shape[1]} drift)")

    conf = pd.concat(blocks, axis=1)
    if CONFIG["include_run_intercept"]:
        run2 = np.zeros(total)
        run2[n_vols[0]:] = 1.0
        conf["run2"] = run2
    return conf.fillna(0.0)


# ---------------------------------------------------------------------------
# STEP 4 — FIT
# ---------------------------------------------------------------------------
def fit_concat_glm(bold, mask, events_glm, confounds):
    glm = FirstLevelModel(
        t_r=CONFIG["t_r"],
        hrf_model=CONFIG["hrf_model"],
        drift_model=None,              # per-run cosines supplied in confounds
        smoothing_fwhm=CONFIG["smoothing_fwhm"],
        mask_img=mask,
        signal_scaling=False,          # already PSC-scaled per run
        minimize_memory=False,
        n_jobs=1,
    )
    glm.fit(bold, events=events_glm, confounds=confounds)
    return glm


def design_diagnostics(dm: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """VIF across task regressors. Post-miss cells are the smallest, so watch those."""
    task = [c for c in dm.columns
            if c.endswith(("_anticipation", "_feedback", "_by_gap", "_by_rt")) or c in ("motor", "press", "late_press")]
    X = dm[task].values
    vifs = []
    for j, c in enumerate(task):
        others = np.delete(X, j, axis=1)
        others = np.column_stack([others, np.ones(len(X))])
        beta, *_ = np.linalg.lstsq(others, X[:, j], rcond=None)
        resid = X[:, j] - others @ beta
        ss = np.sum((X[:, j] - X[:, j].mean()) ** 2)
        r2 = 1 - np.sum(resid ** 2) / ss if ss > 0 else 0.0
        vifs.append({"regressor": c, "vif": 1 / (1 - r2) if r2 < 1 else np.inf})
    vif_df = pd.DataFrame(vifs)
    vif_df.to_csv(out_dir / "design_vif.csv", index=False)
    worst = vif_df.sort_values("vif", ascending=False).head(3)
    print("  [design] highest task VIFs:")
    for _, r in worst.iterrows():
        print(f"    {r['regressor']:<38} VIF = {r['vif']:.2f}")
    return vif_df


# ---------------------------------------------------------------------------
# STEP 5 — CONTRASTS AND ROI BETAS
# ---------------------------------------------------------------------------
def _avg(names: list[str], present: set[str]) -> str | None:
    """Equal-weight average over the cells this subject actually has."""
    names = [n for n in names if n in present]
    if not names:
        return None
    return f"({' + '.join(names)}) / {len(names)}"


def _diff(a: str | None, b: str | None) -> str | None:
    return None if a is None or b is None else f"{a} - {b}"


def build_rt_contrasts(present: set) -> dict[str, str]:
    """Contrasts for --rt-modulator: anticipation by current cue + RT + misses."""
    c: dict[str, str | None] = {}
    cue_cells = [f"{cue}_anticipation" for cue in CUES]
    for cell in cue_cells:
        c[cell] = _avg([cell], present)
    c["win_vs_neutral"] = _diff(c["win_anticipation"], c["neutral_anticipation"])
    c["anticipation_by_rt"] = _avg(["anticipation_by_rt"], present)
    c["press"] = _avg(["press"], present)
    c["press_by_rt"] = _avg(["press_by_rt"], present)
    c["upcoming_miss_vs_hit_anticipation"] = _diff(
        _avg(["upcoming_miss_anticipation"], present), _avg(cue_cells, present))
    fb_miss = _avg([f"{cue}_miss_feedback" for cue in ("win", "lose")], present)
    fb_hit = _avg([f"{cue}_hit_feedback" for cue in ("win", "lose")], present)
    c["miss_vs_hit_feedback"] = _diff(fb_miss, fb_hit)
    return {k: v for k, v in c.items() if v is not None}


def build_contrasts(dm_cols) -> dict[str, str]:
    present = set(dm_cols)
    if CONFIG["rt_modulator"]:
        return build_rt_contrasts(present)
    levels = prev_levels()
    cue_levels = [p for p in levels if p not in POOLED_LEVELS]
    c: dict[str, str | None] = {}

    # cue main effects, pooled over previous outcome (sanity check vs. earlier models)
    for cue in CUES:
        c[f"{cue}_anticipation"] = _avg([ant_reg(cue, p) for p in cue_levels], present)
    c["win_vs_neutral"] = _diff(c["win_anticipation"], c["neutral_anticipation"])

    # previous-outcome main effects, pooled over current cue
    after = {p: (_avg([f"after_{p}_anticipation"], present) if p in POOLED_LEVELS
                 else _avg([ant_reg(cue, p) for cue in CUES], present))
             for p in levels}
    for p in levels:
        c[f"after_{p}"] = after[p]

    # THE KEY CONTRAST: anticipation after negative vs positive feedback
    c["after_miss_vs_after_hit"] = _diff(after["miss"], after["hit"])
    for cue in CUES:
        c[f"{cue}_after_miss_vs_after_hit"] = _diff(
            _avg([ant_reg(cue, "miss")], present), _avg([ant_reg(cue, "hit")], present))

    # is the post-miss effect specific to reward cues? (interaction with neutral)
    wm, wh = c["win_after_miss_vs_after_hit"], c["neutral_after_miss_vs_after_hit"]
    c["win_vs_neutral_x_after_miss_vs_hit"] = (
        None if wm is None or wh is None else f"({wm}) - ({wh})")

    if CONFIG["prev_scheme"] == "incentive":
        c["after_hit_vs_after_neutral"] = _diff(after["hit"], after["neutral"])
        c["after_miss_vs_after_neutral"] = _diff(after["miss"], after["neutral"])

    # $0 split: is the post-miss dip specific to misses that cost money?
    if CONFIG["prev_scheme"] == "stake_split":
        zero = _diff(after["zeromiss"], after["zerohit"])
        c["after_zeromiss_vs_after_zerohit"] = zero
        c["after_miss_vs_after_zeromiss"] = _diff(after["miss"], after["zeromiss"])
        money = c["after_miss_vs_after_hit"]
        c["money_x_miss_vs_hit"] = (None if money is None or zero is None
                                    else f"({money}) - ({zero})")

    # FEEDBACK itself (time-locked to the outcome screen), the classic
    # error/negative-feedback contrast. Regressors are <cue>_<hit|miss>_feedback;
    # "neutral" is the $0 cue. Positive = larger response to a miss.
    def fb(cue, out):
        return _avg([f"{cue}_{out}_feedback"], present)
    fb_miss = _avg([f"{cue}_miss_feedback" for cue in ("win", "lose")], present)
    fb_hit = _avg([f"{cue}_hit_feedback" for cue in ("win", "lose")], present)
    c["miss_vs_hit_feedback"] = _diff(fb_miss, fb_hit)                 # money trials
    c["win_miss_vs_hit_feedback"] = _diff(fb("win", "miss"), fb("win", "hit"))
    c["lose_miss_vs_hit_feedback"] = _diff(fb("lose", "miss"), fb("lose", "hit"))
    c["zero_miss_vs_hit_feedback"] = _diff(fb("neutral", "miss"), fb("neutral", "hit"))
    money_fb, zero_fb = c["miss_vs_hit_feedback"], c["zero_miss_vs_hit_feedback"]
    c["money_x_miss_vs_hit_feedback"] = (None if money_fb is None or zero_fb is None
                                         else f"({money_fb}) - ({zero_fb})")
    c["feedback_all"] = _avg([f"{cue}_{out}_feedback" for cue in CUES
                              for out in ("hit", "miss")], present)


    # gap check: spillover predicts gap_x_after_miss_vs_after_hit > 0
    gap = {p: _avg([f"after_{p}_by_gap"], present) for p in levels}
    for p in levels:
        c[f"after_{p}_by_gap"] = gap[p]
    c["gap_x_after_miss_vs_after_hit"] = _diff(gap["miss"], gap["hit"])
    if CONFIG["prev_scheme"] == "incentive":
        c["gap_x_after_miss_vs_after_neutral"] = _diff(gap["miss"], gap["neutral"])

    return {k: v for k, v in c.items() if v is not None}


def get_roi_masks(reference: nib.Nifti1Image,
                  analysis_mask: nib.Nifti1Image | None = None) -> dict:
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

    ijk = np.indices(reference.shape[:3]).reshape(3, -1).T
    xyz = ijk @ reference.affine[:3, :3].T + reference.affine[:3, 3]
    for roi, s in CONFIG["sphere_rois"].items():
        m = (np.linalg.norm(xyz - np.asarray(s["center"]), axis=1) <= s["radius"])
        m = m.reshape(reference.shape[:3])
        masks[roi] = nib.Nifti1Image(m.astype(np.int8), reference.affine)
        print(f"  [roi] {roi}: {int(m.sum())} voxels "
              f"({s['radius']:g} mm sphere at {s['center']})")

    if CONFIG.get("global_roi") and analysis_mask is not None:
        cort = fetch_atlas_harvard_oxford(CONFIG["cortical_atlas"])
        cort_r = image.resample_to_img(cort.maps, reference, interpolation="nearest",
                                       force_resample=True, copy_header=True)
        am = image.resample_to_img(analysis_mask, reference, interpolation="nearest",
                                   force_resample=True, copy_header=True)
        m = (cort_r.get_fdata() > 0) & (am.get_fdata() > 0)
        masks[CONFIG["global_roi"]] = nib.Nifti1Image(m.astype(np.int8), reference.affine)
        print(f"  [roi] {CONFIG['global_roi']}: {int(m.sum())} voxels "
              f"(all cortex inside the analysis mask)")
    return masks


def as_float32(img: nib.Nifti1Image) -> nib.Nifti1Image:
    """
    Fresh float32 image for saving. nilearn's output images can inherit an
    integer dtype from the mask header, and nib.save then quantises the
    estimates into a few hundred levels (the saved maps become useless).
    """
    return nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine)


def compute_and_save(glm, subject: str, out_dir: Path) -> pd.DataFrame:
    contrasts = build_contrasts(glm.design_matrices_[0].columns)
    records, roi_masks = [], None

    for name, expr in contrasts.items():
        eff = glm.compute_contrast(expr, output_type="effect_size")
        nib.save(as_float32(eff), out_dir / f"{subject}_prevfb_{name}_effect.nii.gz")
        z = glm.compute_contrast(expr, output_type="z_score")
        nib.save(as_float32(z), out_dir / f"{subject}_prevfb_{name}_zmap.nii.gz")

        if roi_masks is None:
            roi_masks = get_roi_masks(eff, glm.masker_.mask_img_)
        edata, zdata = eff.get_fdata(), z.get_fdata()
        for roi, m in roi_masks.items():
            sel = m.get_fdata() > 0
            e, zz = edata[sel], zdata[sel]
            ok = np.isfinite(e) & np.isfinite(zz)
            records.append({"subject": subject, "run": "concat",
                            "prev_scheme": CONFIG["prev_scheme"],
                            "roi": roi, "contrast": name,
                            "mean_beta": float(e[ok].mean()) if ok.any() else np.nan,
                            "mean_z": float(zz[ok].mean()) if ok.any() else np.nan})

    df = pd.DataFrame(records)
    df.to_csv(out_dir / f"{subject}_prevfb_striatum_betas.csv", index=False)
    return df


# ---------------------------------------------------------------------------
# DRIVER
# ---------------------------------------------------------------------------
def process_subject(subject: str, check_only: bool = False) -> None:
    print(f"\n{'=' * 70}\n{subject}  (prev_scheme = {CONFIG['prev_scheme']})\n{'=' * 70}")
    out_dir = get_output_dir(subject)

    n_vols = get_n_vols(subject)
    events = load_and_label_events_concat(subject, n_vols)
    events.to_csv(out_dir / f"{subject}_prevfb_events.tsv", sep="\t", index=False)
    cell_counts(events, subject).to_csv(
        out_dir / f"{subject}_prevfb_cell_counts.csv", index=False)
    confounds = build_concat_confounds(subject, n_vols)
    events_glm = build_events_for_glm(events)

    if check_only:
        print("  [check] --check set: stopping before the GLM")
        return

    bold = concat_bold(subject)
    mask = concat_masks(subject)
    glm = fit_concat_glm(bold, mask, events_glm, confounds)
    design_diagnostics(glm.design_matrices_[0], out_dir)
    betas = compute_and_save(glm, subject, out_dir)
    print(f"  [done] {len(betas)} ROI beta rows -> {out_dir}")


def get_all_subjects() -> list[str]:
    return sorted(p.name for p in CONFIG["fmriprep_dir"].iterdir()
                  if p.is_dir() and p.name.startswith("sub-"))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subject")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="build events and confounds without fitting the GLM")
    ap.add_argument("--prev-scheme", choices=["incentive", "performance", "stake_split"])
    ap.add_argument("--rt-modulator", action="store_true",
                    help="add trial-wise RT modulators on anticipation; "
                         "writes to a separate *_rt output directory")
    ap.add_argument("--gap-check", action="store_true",
                    help="add feedback->cue gap modulators (spillover test); "
                         "writes to a separate *_gap output directory")
    args = ap.parse_args()

    if args.prev_scheme:
        CONFIG["prev_scheme"] = args.prev_scheme
        CONFIG["output_dir"] = CONFIG["output_dir"].with_name(
            f"{CONFIG['output_dir'].name}_{args.prev_scheme}")
    if args.rt_modulator:
        CONFIG["rt_modulator"] = True
        CONFIG["output_dir"] = CONFIG["output_dir"].with_name(
            f"{CONFIG['output_dir'].name}")
    if args.gap_check:
        CONFIG["gap_check"] = True
        CONFIG["output_dir"] = CONFIG["output_dir"].with_name(
            f"{CONFIG['output_dir'].name}_gap")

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
