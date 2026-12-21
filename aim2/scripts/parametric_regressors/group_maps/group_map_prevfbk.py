"""
group_map_prevfb.py
===================
Whole-brain group map for one previous-feedback contrast (default:
after_miss_vs_after_hit), from the first-level effect maps written by
antic_prevfb_concat.py.

Sample: the subjects listed in prevfb_group_subjects.txt (motion exclusion,
then >= 3 trials in every post-miss cell -- the same N = 177 as the ROI
analyses). Written locally by the R pipeline; copy it next to this script.

Model: one-sample t-test (intercept only), two-sided. Positive z means a
LARGER anticipation response after a miss than after a hit.

Thresholding
------------
  default      voxelwise FDR q < .05, plus an uncorrected p < .001 map with a
               cluster-extent cut-off (descriptive only: not FWE-corrected)
  --permute    nonparametric FWE: sign-flipping permutations giving
               voxel-level FWE and cluster-mass FWE (cluster-forming
               p < .001). This is the one to report in a paper. Slow:
               ~5000 permutations on 177 maps; use --n-jobs on Quest.

The script refuses to run on effect maps that are not float32/float64: maps
saved before the 2026-09-26 fix are uint8-quantised and meaningless.

Outputs (in --out-dir, default group_prevfb/<contrast>/)
    <contrast>_group_z.nii.gz              unthresholded z
    <contrast>_group_z_fdr05.nii.gz        FDR-thresholded z
    <contrast>_group_z_p001_k<k>.nii.gz    p < .001, cluster >= k voxels
    <contrast>_clusters_*.csv              peak tables with Harvard-Oxford labels
    <contrast>_*.png                       glass-brain and slice figures
    with --permute:
    <contrast>_perm_logp_voxel_fwe.nii.gz  -log10 p, voxel FWE
    <contrast>_perm_logp_cluster_mass_fwe.nii.gz

Usage (on Quest)
----------------
    python group_map_prevfb.py
    python group_map_prevfb.py --permute --n-perm 5000 --n-jobs 8
    python group_map_prevfb.py --contrast after_miss_vs_after_neutral
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib

from nilearn import image, masking
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel, non_parametric_inference
from nilearn.reporting import get_clusters_table
from nilearn.datasets import fetch_atlas_harvard_oxford

BASE = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters")
CLUSTER_P = 0.001       # cluster-forming threshold (two-sided)
CLUSTER_K = 20          # minimum extent for the descriptive p < .001 map (voxels)
MASK_COVERAGE = 0.9     # voxel kept if inside >= 90% of subjects' first-level masks


def save_f32(img, path) -> None:
    """
    Save as float32 with a fresh header. nilearn outputs inherit the integer
    dtype of the (uint8) mask, and nib.save would then quantise the map --
    thresholded maps lose their zeros entirely.
    """
    nib.save(nib.Nifti1Image(img.get_fdata(dtype=np.float32), img.affine), path)


# ---------------------------------------------------------------------------
def load_maps(src: Path, subjects: list[str], contrast: str) -> tuple[list, list]:
    paths, missing = [], []
    for s in subjects:
        p = src / s / f"{s}_prevfb_{contrast}_effect.nii.gz"
        (paths if p.exists() else missing).append(p if p.exists() else s)

    bad = [p for p in paths[:10] if not np.issubdtype(nib.load(p).get_data_dtype(), np.floating)]
    if bad:
        raise SystemExit(
            f"{len(bad)}/10 checked maps are stored as "
            f"{nib.load(bad[0]).get_data_dtype()}, not float. These are the "
            f"quantised maps from before the save fix -- rerun "
            f"antic_prevfb_concat.py first.")
    return paths, missing


def group_mask(paths: list[Path]) -> nib.Nifti1Image:
    """Voxels covered (non-zero, finite) in >= MASK_COVERAGE of subjects."""
    covered = [image.math_img("(np.abs(img) > 0) & np.isfinite(img)", img=p) for p in paths]
    return masking.intersect_masks(covered, threshold=MASK_COVERAGE, connected=False)


def label_peaks(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table
    cort = fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
    sub = fetch_atlas_harvard_oxford("sub-maxprob-thr25-2mm")
    C = np.asarray(cort.maps.dataobj).astype(int)
    S = np.asarray(sub.maps.dataobj).astype(int)
    inv = np.linalg.inv(cort.maps.affine)

    def lab(row):
        i, j, k = np.round(inv @ [row["X"], row["Y"], row["Z"], 1])[:3].astype(int)
        if not all(0 <= a < n for a, n in zip((i, j, k), C.shape)):
            return "outside atlas"
        if C[i, j, k]:
            return cort.labels[C[i, j, k]]
        s = sub.labels[S[i, j, k]] if S[i, j, k] else ""
        return s if s and "Cortex" not in s and "White" not in s else (s or "unlabelled")

    table = table.copy()
    table["ho_label"] = table.apply(lab, axis=1)
    return table


def save_figures(z_img, thr, title, stem: Path):
    try:
        from nilearn import plotting
    except ImportError:
        print("  [fig] nilearn.plotting unavailable (matplotlib?) - skipping figures")
        return
    plotting.plot_glass_brain(z_img, threshold=thr, colorbar=True, plot_abs=False,
                              title=title, output_file=f"{stem}_glass.png")
    plotting.plot_stat_map(z_img, threshold=thr, display_mode="z",
                           cut_coords=[-12, -4, 4, 12, 20, 30, 40], title=title,
                           output_file=f"{stem}_axial.png")
    plotting.plot_stat_map(z_img, threshold=thr, display_mode="x",
                           cut_coords=[-10, -2, 2, 10], title=title,
                           output_file=f"{stem}_sagittal.png")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--contrast", default="after_miss_vs_after_hit")
    ap.add_argument("--subjects", type=Path,
                    default=Path(__file__).with_name("prev_fbk_group_subject.txt"))
    ap.add_argument("--src", type=Path, default=BASE / "concat_prevfb_rt")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--permute", action="store_true", help="nonparametric FWE inference")
    ap.add_argument("--n-perm", type=int, default=5000)
    ap.add_argument("--n-jobs", type=int, default=1)
    args = ap.parse_args()

    out = args.out_dir or BASE / "group_prevfb" / args.contrast
    out.mkdir(parents=True, exist_ok=True)
    stem = out / args.contrast

    subjects = [s.strip() for s in args.subjects.read_text().split() if s.strip()]
    paths, missing = load_maps(args.src, subjects, args.contrast)
    print(f"{args.contrast}: {len(paths)} maps ({len(missing)} of {len(subjects)} listed "
          f"subjects missing{': ' + ', '.join(missing[:10]) if missing else ''})")
    if len(paths) < 20:
        raise SystemExit("fewer than 20 maps - stopping")

    mask = group_mask(paths)
    nib.save(mask, f"{stem}_group_mask.nii.gz")
    print(f"group mask: {int(mask.get_fdata().sum())} voxels "
          f"(covered in >= {MASK_COVERAGE:.0%} of subjects)")

    design = pd.DataFrame({"intercept": np.ones(len(paths))})

    # --- parametric one-sample t ---
    slm = SecondLevelModel(mask_img=mask, smoothing_fwhm=None).fit(
        [str(p) for p in paths], design_matrix=design)
    z = slm.compute_contrast("intercept", output_type="z_score")
    save_f32(z, f"{stem}_group_z.nii.gz")
    zd = z.get_fdata()[mask.get_fdata() > 0]
    print(f"z range in mask: {zd.min():.2f} to {zd.max():.2f}")

    # FDR, two-sided
    z_fdr, thr_fdr = threshold_stats_img(z, mask_img=mask, alpha=0.05,
                                         height_control="fdr", two_sided=True)
    save_f32(z_fdr, f"{stem}_group_z_fdr05.nii.gz")
    n_fdr = int((np.abs(z_fdr.get_fdata()) > 0).sum())
    print(f"FDR q<.05 (two-sided): |z| > {thr_fdr:.2f}, {n_fdr} voxels")

    # uncorrected p < .001 with extent cut-off (descriptive)
    z_unc, thr_unc = threshold_stats_img(z, mask_img=mask, alpha=CLUSTER_P,
                                         height_control="fpr", cluster_threshold=CLUSTER_K,
                                         two_sided=True)
    save_f32(z_unc, f"{stem}_group_z_p001_k{CLUSTER_K}.nii.gz")
    print(f"p<.001 unc, k>={CLUSTER_K}: |z| > {thr_unc:.2f}, "
          f"{int((np.abs(z_unc.get_fdata()) > 0).sum())} voxels")

    for tag, img, thr in [("fdr05", z_fdr, thr_fdr), (f"p001_k{CLUSTER_K}", z_unc, thr_unc)]:
        if thr is None or not np.isfinite(thr) or not (np.abs(img.get_fdata()) > 0).any():
            print(f"  [clusters] {tag}: nothing survives")
            continue
        tab = get_clusters_table(z, stat_threshold=thr, cluster_threshold=CLUSTER_K if "k" in tag else 0,
                                 two_sided=True)
        tab = label_peaks(tab)
        tab.to_csv(f"{stem}_clusters_{tag}.csv", index=False)
        print(f"\n  [clusters] {tag}:")
        print("   " + tab.head(20).to_string(index=False).replace("\n", "\n   "))

    save_figures(z, thr_unc, f"{args.contrast}  (p<.001 unc., k>={CLUSTER_K})",
                 Path(f"{stem}_p001"))

    # --- nonparametric FWE ---
    if args.permute:
        print(f"\npermutation inference: {args.n_perm} sign flips, "
              f"cluster-forming p<{CLUSTER_P}, n_jobs={args.n_jobs}")
        res = non_parametric_inference(
            [str(p) for p in paths], design_matrix=design, mask=mask,
            second_level_contrast="intercept", two_sided_test=True,
            n_perm=args.n_perm, n_jobs=args.n_jobs, threshold=CLUSTER_P,
            smoothing_fwhm=None, random_state=0, verbose=1)
        save_f32(res["logp_max_t"], f"{stem}_perm_logp_voxel_fwe.nii.gz")
        save_f32(res["logp_max_mass"], f"{stem}_perm_logp_cluster_mass_fwe.nii.gz")
        crit = -np.log10(0.05)
        for key, lab in [("logp_max_t", "voxel FWE"), ("logp_max_mass", "cluster-mass FWE")]:
            n = int((res[key].get_fdata() > crit).sum())
            print(f"  {lab} p<.05: {n} voxels")
        # z restricted to cluster-mass FWE survivors, for figures/tables
        surv = image.math_img(f"z * (p > {crit})", z=z, p=res["logp_max_mass"])
        save_f32(surv, f"{stem}_group_z_clusterFWE05.nii.gz")
        if (np.abs(surv.get_fdata()) > 0).any():
            tab = label_peaks(get_clusters_table(surv, stat_threshold=1e-6, two_sided=True))
            tab.to_csv(f"{stem}_clusters_clusterFWE05.csv", index=False)
            print("   " + tab.head(20).to_string(index=False).replace("\n", "\n   "))
            save_figures(surv, 1e-6, f"{args.contrast}  (cluster-mass FWE p<.05)",
                         Path(f"{stem}_clusterFWE"))

    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
