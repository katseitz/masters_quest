"""
paper_numbers.py  --  regenerate every fMRI number in the thesis draft.

Run on Quest from aim2/scripts/ (where combine.py writes its CSVs):

    python paper_numbers.py                      # uses the Dec21 files
    python paper_numbers.py --tag Jan04          # after a later rerun + combine

Writes, next to this script:
    paper_numbers.md    every value formatted as it appears in the paper, by section
    paper_numbers.csv   the same values, one row each, unrounded

Reads (all read-only):
    prevfb_betas_incentive_<tag>.csv        main model        (combine.py)
    prevfb_betas_stake_split_<tag>.csv      $0-miss split     (combine.py --scheme stake_split)
    prevfb_betas_incentive_gap_<tag>.csv    gap check         (combine.py --gap-check)
    parametric_regressors/group_maps/prev_fbk_group_subject.txt   the N = 184 list
    subjects.txt, thesis_status/exclusion_audit.csv               sample flow
    <group-dir>/<contrast>/...                                    whole-brain maps

Sign convention. The first-level contrasts are coded miss - hit. The paper
reports anticipation as hit > miss, so those values are sign-flipped here and
marked "flipped" in the CSV. Feedback contrasts are reported as miss vs hit, as
coded. Behavioral numbers are not produced here (they come from the R pipeline).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
KM = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters")

ROIS = ["vs", "dacc", "ai", "acc", "caudate", "putamen"]
SALIENCE = ["dacc", "ai", "acc"]

rows: list[dict] = []          # one dict per reported value
md: list[str] = []             # the human-readable report


# ---------------------------------------------------------------- formatting
def fmt_p(p: float) -> str:
    if not np.isfinite(p):
        return "p = NA"
    return "p < .001" if p < .001 else f"p = {p:.3f}".replace("0.", ".", 1)


def fmt_t(t: float, n: int) -> str:
    return f"t({n - 1}) = {t:.2f}".replace("-", "−")


def fmt_d(d: float) -> str:
    return f"d = {d:.2f}".replace("-", "−")


def onesample(x: pd.Series) -> tuple[int, float, float, float]:
    x = x.dropna()
    if len(x) < 3:
        return len(x), np.nan, np.nan, np.nan
    r = stats.ttest_1samp(x, 0)
    return len(x), float(r.statistic), float(x.mean() / x.std()), float(r.pvalue)


def report(section: str, label: str, x: pd.Series, flip: bool = False, note: str = ""):
    if flip:
        x = -x
    n, t, d, p = onesample(x)
    rows.append({"section": section, "label": label, "n": n, "t": t, "d": d, "p": p,
                 "flipped": flip, "note": note})
    shown = "NA (contrast or ROI not in file)" if not np.isfinite(t) else \
        f"{fmt_t(t, n)}, {fmt_d(d)}, {fmt_p(p)}"
    md.append(f"- **{label}**: {shown}" + (f"  _{note}_" if note else ""))


def heading(s: str):
    md.append(f"\n## {s}\n")


# ---------------------------------------------------------------- data
def load(path: Path, group: set[str]) -> pd.DataFrame | None:
    if not path.exists():
        md.append(f"\n> MISSING: {path.name} — section skipped\n")
        return None
    b = pd.read_csv(path)
    b = b[b["subject"].isin(group)]
    return b.pivot_table(index="subject", columns=["contrast", "roi"], values="mean_beta")


def col(w: pd.DataFrame | None, contrast: str, roi: str) -> pd.Series:
    if w is None or (contrast, roi) not in w.columns:
        return pd.Series(dtype=float)
    return w[(contrast, roi)]


# ---------------------------------------------------------------- sections
def sample_flow(group: set[str]):
    heading("Participants (sample flow)")
    study = (HERE / "subjects.txt").read_text().split()
    md.append(f"- Study list (subjects.txt): **{len(study)}**")
    audit = HERE / "thesis_status" / "exclusion_audit.csv"
    if audit.exists():
        a = pd.read_csv(audit)
        md.append(f"- Both BOLD runs in fMRIPrep: **{len(a)}**")
        passed = int((~a["excluded"].astype(bool)).sum())
        md.append(f"- Pass motion rule (mean FD ≤ 0.5 mm and ≤ 20% of volumes > 0.5 mm in both runs): **{passed}**")
        md.append(f"- ≥ 3 trials in every post-miss cell (final N): **{len(group)}**")
    else:
        md.append(f"- Final N (group list): **{len(group)}**  _(run exclusion_audit.py for the middle steps)_")


def cell_counts(tag: str, group: set[str]):
    f = HERE / f"prevfb_cell_counts_incentive_{tag}.csv"
    if not f.exists():
        return
    c = pd.read_csv(f)
    c = c[c["subject"].isin(group)]
    heading("Trials per anticipation cell (final sample)")
    s = c.groupby("glm_type")["n_trials"].agg(["median", "min", "max"])
    md.append("| cell | median | min | max |\n|---|---|---|---|")
    for k, r in s.iterrows():
        md.append(f"| {k} | {r['median']:.0f} | {r['min']:.0f} | {r['max']:.0f} |")


def roi_sections(main, stake, gap):
    heading("Results — Cue effects (win vs. neutral anticipation)")
    for r in ROIS:
        report("cue", f"{r} win vs neutral", col(main, "win_vs_neutral", r))

    heading("Results — Feedback response (miss vs. hit, outcome screen)")
    for r in ROIS:
        report("feedback", f"{r} miss vs hit (money trials)", col(main, "miss_vs_hit_feedback", r))
    for r in ["dacc", "vs"]:
        report("feedback", f"{r} miss vs hit ($0 trials)", col(main, "zero_miss_vs_hit_feedback", r))
    for r in ["vs", "dacc"]:
        report("feedback", f"{r} money × outcome", col(main, "money_x_miss_vs_hit_feedback", r))

    heading("Results — Anticipation after a hit vs. after a miss (reported as hit > miss)")
    for r in ROIS:
        report("anticipation", f"{r} hit > miss", col(main, "after_miss_vs_after_hit", r), flip=True)
    report("anticipation", "vs cue × previous outcome (win vs neutral)",
           col(main, "win_vs_neutral_x_after_miss_vs_hit", "vs"), flip=True)

    heading("Results — Comparison with anticipation after a $0 trial")
    for r in ["vs", "acc", "ai", "dacc", "caudate", "putamen", "cortex_all"]:
        report("baseline", f"{r} after miss vs after $0", col(main, "after_miss_vs_after_neutral", r))
    for r in ["vs", "dacc", "ai", "acc", "caudate", "putamen", "cortex_all"]:
        report("baseline", f"{r} after hit vs after $0", col(main, "after_hit_vs_after_neutral", r))
    for r in SALIENCE:
        report("baseline", f"VS minus {r}: after miss vs after $0",
               col(main, "after_miss_vs_after_neutral", "vs") - col(main, "after_miss_vs_after_neutral", r),
               note="negative = larger post-miss drop in VS (not yet in the paper)")

    heading("Results — Follow-up 1: specificity (cortex-wide reference)")
    report("cortex", "cortex_all hit > miss", col(main, "after_miss_vs_after_hit", "cortex_all"), flip=True)
    for r in ["vs", "dacc", "ai", "acc"]:
        report("cortex", f"{r} minus cortex (hit > miss)",
               col(main, "after_miss_vs_after_hit", r) - col(main, "after_miss_vs_after_hit", "cortex_all"),
               flip=True, note="paper reports the largest |t| and smallest p")

    heading("Results — Follow-up 2: money (stake-split model)")
    for r in ["vs", "dacc", "ai", "acc"]:
        report("stake_split", f"{r} hit > miss after $0 trials",
               col(stake, "after_zeromiss_vs_after_zerohit", r), flip=True)
    for r in ["vs", "dacc", "ai", "acc", "cortex_all"]:
        report("stake_split", f"{r} money × previous outcome", col(stake, "money_x_miss_vs_hit", r),
               note="paper reports the largest |t| and smallest p")

    heading("Results — Follow-up 3: feedback-to-cue interval (gap model)")
    for r in ["vs", "dacc", "ai", "acc", "cortex_all"]:
        report("gap", f"{r} interval × previous outcome", col(gap, "gap_x_after_miss_vs_after_hit", r),
               note="carry-over predicts a positive value")

    # summary lines the paper quotes as ranges
    heading("Ranges quoted in the paper")
    def rng(section, contains):
        s = [r for r in rows if r["section"] == section and contains in r["label"] and np.isfinite(r["t"])]
        if not s:
            return
        tmax = max(abs(r["t"]) for r in s)
        pmin = min(r["p"] for r in s)
        md.append(f"- {section} ({contains}): all |t| ≤ {tmax:.2f}, p ≥ {pmin:.2f}")
    rng("cortex", "minus cortex")
    rng("stake_split", "money ×")
    rng("gap", "interval")
    s = [r for r in rows if r["section"] == "baseline" and "after hit vs after $0" in r["label"]
         and r["label"].split()[0] in ("dacc", "ai", "acc", "caudate", "putamen") and np.isfinite(r["t"])]
    if s:
        md.append(f"- post-hit vs post-$0 (non-VS ROIs): all t ≤ {max(r['t'] for r in s):.2f}, "
                  f"p ≥ {min(r['p'] for r in s):.2f}")


def whole_brain(group_dir: Path):
    heading("Results — Whole brain")
    try:
        import nibabel as nib
        from nilearn import image
        from nilearn.datasets import fetch_atlas_harvard_oxford
    except ImportError as e:
        md.append(f"> skipped: {e}")
        return

    # median z per map, in the direction the paper reports
    paper_sign = {"after_miss_vs_after_hit": -1, "miss_vs_hit_feedback": -1, "win_vs_neutral": 1}
    paper_name = {"after_miss_vs_after_hit": "hit > miss anticipation",
                  "miss_vs_hit_feedback": "hit vs miss feedback",
                  "win_vs_neutral": "win vs neutral anticipation"}
    for con, sgn in paper_sign.items():
        zf = group_dir / con / f"{con}_group_z.nii.gz"
        mf = group_dir / con / f"{con}_group_mask.nii.gz"
        if not zf.exists():
            md.append(f"- {con}: map not found")
            continue
        z = nib.load(zf).get_fdata()
        m = nib.load(mf).get_fdata() > 0
        med = sgn * float(np.median(z[m]))
        md.append(f"- median z across mask, {paper_name[con]}: **{med:.2f}**  ({int(m.sum())} voxels)")
        rows.append({"section": "whole_brain", "label": f"median z {paper_name[con]}", "n": int(m.sum()),
                     "t": med, "d": np.nan, "p": np.nan, "flipped": sgn < 0, "note": "median z"})

    con = "after_miss_vs_after_hit"
    zf = group_dir / con / f"{con}_group_z.nii.gz"
    if not zf.exists():
        return
    zimg = nib.load(zf)
    Z = -zimg.get_fdata()                       # paper direction: hit > miss

    # regional means within the opercular/auditory clusters (Harvard-Oxford, bilateral)
    cort = fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    C = image.resample_to_img(cort.maps, zimg, interpolation="nearest",
                              force_resample=True, copy_header=True).get_fdata().astype(int)
    md.append("\n| region (hit > miss) | mean z | % voxels z > 3.29 |\n|---|---|---|")
    for name in ["Central Opercular Cortex", "Heschl's Gyrus (includes H1 and H2)",
                 "Planum Polare", "Insular Cortex"]:
        v = Z[C == list(cort.labels).index(name)]
        md.append(f"| {name} | {v.mean():.2f} | {100 * (v > 3.29).mean():.0f}% |")
        rows.append({"section": "whole_brain", "label": f"mean z {name}", "n": int(v.size),
                     "t": float(v.mean()), "d": np.nan, "p": float((v > 3.29).mean()),
                     "flipped": True, "note": "t = mean z; p = share of voxels beyond 3.29"})

    # left accumbens peak
    ijk = np.round(np.linalg.inv(zimg.affine) @ [-10, 10, -8, 1]).astype(int)[:3]
    md.append(f"\n- left accumbens (−10, 10, −8): z = {Z[tuple(ijk)]:.2f} (hit > miss)")
    vf = group_dir / con / f"{con}_perm_logp_voxel_fwe.nii.gz"
    if vf.exists():
        lp = nib.load(vf).get_fdata()[tuple(ijk)]
        md.append(f"  - voxel-level FWE: −log10 p = {lp:.2f} → "
                  f"{'survives' if lp > -np.log10(0.05) else 'does not survive'} p < .05")

    # Table 2
    cf = group_dir / con / f"{con}_clusters_clusterFWE05.csv"
    if cf.exists():
        t = pd.read_csv(cf)
        t = t[t["Cluster ID"].astype(str).str.isdigit()].copy()
        t["direction"] = np.where(t["Peak Stat"] < 0, "after hit > after miss", "after miss > after hit")
        t["peak z"] = t["Peak Stat"].abs().round(2)
        t = t.sort_values(["direction", "Cluster Size (mm3)"], ascending=[True, False])
        heading("Table 2 — clusters (cluster-mass FWE p < .05), main peaks only")
        md.append("| direction | label (atlas, at peak) | x | y | z | peak z | size mm³ |\n|---|---|---|---|---|---|---|")
        for _, r in t.iterrows():
            md.append(f"| {r['direction']} | {r['ho_label']} | {r['X']:.0f} | {r['Y']:.0f} | {r['Z']:.0f} "
                      f"| {r['peak z']:.2f} | {r['Cluster Size (mm3)']:,.0f} |")
        md.append("\n_Region names in the paper's Table 2 were edited by hand from these atlas labels "
                  "(white-matter / unlabeled peaks named from sub-peaks)._")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="Dec21", help="date stamp combine.py put on the CSVs")
    ap.add_argument("--group-dir", type=Path, default=KM / "group_prevfb_dec")
    ap.add_argument("--group-list", type=Path,
                    default=HERE / "parametric_regressors/group_maps/prev_fbk_group_subject.txt")
    args = ap.parse_args()

    group = set(args.group_list.read_text().split())
    md.append(f"# Paper numbers (fMRI)\n\nBetas tag: `{args.tag}` · group list: "
              f"`{args.group_list.name}` (N = {len(group)}) · whole-brain: `{args.group_dir}`")

    sample_flow(group)
    cell_counts(args.tag, group)
    main_w = load(HERE / f"prevfb_betas_incentive_{args.tag}.csv", group)
    stake_w = load(HERE / f"prevfb_betas_stake_split_{args.tag}.csv", group)
    gap_w = load(HERE / f"prevfb_betas_incentive_gap_{args.tag}.csv", group)
    roi_sections(main_w, stake_w, gap_w)
    whole_brain(args.group_dir)

    (HERE / "paper_numbers.md").write_text("\n".join(md) + "\n")
    pd.DataFrame(rows).to_csv(HERE / "paper_numbers.csv", index=False)
    print("\n".join(md))
    print(f"\nwrote {HERE / 'paper_numbers.md'} and {HERE / 'paper_numbers.csv'}")


if __name__ == "__main__":
    main()