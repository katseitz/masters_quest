# Paper numbers (fMRI)

Betas tag: `Dec21` · group list: `prev_fbk_group_subject.txt` (N = 184) · whole-brain: `/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/group_prevfb_dec`

## Participants (sample flow)

- Study list (subjects.txt): **244**
- Both BOLD runs in fMRIPrep: **229**
- Pass motion rule (mean FD ≤ 0.5 mm and ≤ 20% of volumes > 0.5 mm in both runs): **188**
- ≥ 3 trials in every post-miss cell (final N): **184**

## Trials per anticipation cell (final sample)

| cell | median | min | max |
|---|---|---|---|
| first_anticipation | 2 | 2 | 2 |
| lose_after_hit_anticipation | 13 | 3 | 19 |
| lose_after_miss_anticipation | 8 | 3 | 14 |
| lose_after_neutral_anticipation | 10 | 5 | 19 |
| neutral_after_hit_anticipation | 13 | 6 | 20 |
| neutral_after_miss_anticipation | 8 | 3 | 15 |
| neutral_after_neutral_anticipation | 10 | 5 | 17 |
| win_after_hit_anticipation | 12 | 6 | 18 |
| win_after_miss_anticipation | 8 | 3 | 15 |
| win_after_neutral_anticipation | 11 | 4 | 16 |

## Results — Cue effects (win vs. neutral anticipation)

- **vs win vs neutral**: t(183) = 9.00, d = 0.66, p < .001
- **dacc win vs neutral**: t(183) = 7.83, d = 0.58, p < .001
- **ai win vs neutral**: t(183) = 3.62, d = 0.27, p < .001
- **acc win vs neutral**: t(183) = 5.36, d = 0.39, p < .001
- **caudate win vs neutral**: t(183) = 10.12, d = 0.75, p < .001
- **putamen win vs neutral**: t(183) = 0.19, d = 0.01, p = .848

## Results — Feedback response (miss vs. hit, outcome screen)

- **vs miss vs hit (money trials)**: t(183) = −9.40, d = −0.69, p < .001
- **dacc miss vs hit (money trials)**: t(183) = 10.06, d = 0.74, p < .001
- **ai miss vs hit (money trials)**: t(183) = 8.99, d = 0.66, p < .001
- **acc miss vs hit (money trials)**: t(183) = 8.03, d = 0.59, p < .001
- **caudate miss vs hit (money trials)**: t(183) = −1.87, d = −0.14, p = .063
- **putamen miss vs hit (money trials)**: t(183) = −7.33, d = −0.54, p < .001
- **dacc miss vs hit ($0 trials)**: t(183) = 8.11, d = 0.60, p < .001
- **vs miss vs hit ($0 trials)**: t(183) = −4.86, d = −0.36, p < .001
- **vs money × outcome**: t(183) = −3.63, d = −0.27, p < .001
- **dacc money × outcome**: t(183) = 1.88, d = 0.14, p = .061

## Results — Anticipation after a hit vs. after a miss (reported as hit > miss)

- **vs hit > miss**: t(183) = 4.04, d = 0.30, p < .001
- **dacc hit > miss**: t(183) = 2.69, d = 0.20, p = .008
- **ai hit > miss**: t(183) = 2.62, d = 0.19, p = .009
- **acc hit > miss**: t(183) = 3.83, d = 0.28, p < .001
- **caudate hit > miss**: t(183) = −0.66, d = −0.05, p = .507
- **putamen hit > miss**: t(183) = −1.05, d = −0.08, p = .293
- **vs cue × previous outcome (win vs neutral)**: t(183) = −0.34, d = −0.03, p = .734

## Results — Comparison with anticipation after a $0 trial

- **vs after miss vs after $0**: t(183) = −5.99, d = −0.44, p < .001
- **acc after miss vs after $0**: t(183) = −3.06, d = −0.23, p = .003
- **ai after miss vs after $0**: t(183) = −2.72, d = −0.20, p = .007
- **dacc after miss vs after $0**: t(183) = −1.85, d = −0.14, p = .066
- **caudate after miss vs after $0**: t(183) = 0.84, d = 0.06, p = .401
- **putamen after miss vs after $0**: t(183) = 0.71, d = 0.05, p = .476
- **cortex_all after miss vs after $0**: t(183) = −1.67, d = −0.12, p = .097
- **vs after hit vs after $0**: t(183) = −2.25, d = −0.17, p = .025
- **dacc after hit vs after $0**: t(183) = 1.08, d = 0.08, p = .280
- **ai after hit vs after $0**: t(183) = 0.21, d = 0.02, p = .836
- **acc after hit vs after $0**: t(183) = 1.10, d = 0.08, p = .273
- **caudate after hit vs after $0**: t(183) = 0.14, d = 0.01, p = .893
- **putamen after hit vs after $0**: t(183) = −0.59, d = −0.04, p = .557
- **cortex_all after hit vs after $0**: t(183) = 0.39, d = 0.03, p = .701
- **VS minus dacc: after miss vs after $0**: t(183) = −1.75, d = −0.13, p = .081  _negative = larger post-miss drop in VS (not yet in the paper)_
- **VS minus ai: after miss vs after $0**: t(183) = −2.79, d = −0.21, p = .006  _negative = larger post-miss drop in VS (not yet in the paper)_
- **VS minus acc: after miss vs after $0**: t(183) = −2.48, d = −0.18, p = .014  _negative = larger post-miss drop in VS (not yet in the paper)_

## Results — Follow-up 1: specificity (cortex-wide reference)

- **cortex_all hit > miss**: t(183) = 0.99, d = 0.07, p = .325
- **vs minus cortex (hit > miss)**: t(183) = −0.51, d = −0.04, p = .607  _paper reports the largest |t| and smallest p_
- **dacc minus cortex (hit > miss)**: t(183) = −0.47, d = −0.03, p = .642  _paper reports the largest |t| and smallest p_
- **ai minus cortex (hit > miss)**: t(183) = −0.65, d = −0.05, p = .518  _paper reports the largest |t| and smallest p_
- **acc minus cortex (hit > miss)**: t(183) = −0.51, d = −0.04, p = .609  _paper reports the largest |t| and smallest p_

## Results — Follow-up 2: money (stake-split model)

- **vs hit > miss after $0 trials**: t(183) = 2.64, d = 0.19, p = .009
- **dacc hit > miss after $0 trials**: t(183) = 3.86, d = 0.28, p < .001
- **ai hit > miss after $0 trials**: t(183) = 3.93, d = 0.29, p < .001
- **acc hit > miss after $0 trials**: t(183) = 4.23, d = 0.31, p < .001
- **vs money × previous outcome**: t(183) = −0.50, d = −0.04, p = .617  _paper reports the largest |t| and smallest p_
- **dacc money × previous outcome**: t(183) = 1.30, d = 0.10, p = .196  _paper reports the largest |t| and smallest p_
- **ai money × previous outcome**: t(183) = 1.00, d = 0.07, p = .319  _paper reports the largest |t| and smallest p_
- **acc money × previous outcome**: t(183) = 0.53, d = 0.04, p = .598  _paper reports the largest |t| and smallest p_
- **cortex_all money × previous outcome**: t(183) = −0.64, d = −0.05, p = .521  _paper reports the largest |t| and smallest p_

## Results — Follow-up 3: feedback-to-cue interval (gap model)

- **vs interval × previous outcome**: t(183) = −1.44, d = −0.11, p = .152  _carry-over predicts a positive value_
- **dacc interval × previous outcome**: t(183) = 0.15, d = 0.01, p = .881  _carry-over predicts a positive value_
- **ai interval × previous outcome**: t(183) = 0.12, d = 0.01, p = .907  _carry-over predicts a positive value_
- **acc interval × previous outcome**: t(183) = −0.02, d = −0.00, p = .988  _carry-over predicts a positive value_
- **cortex_all interval × previous outcome**: t(183) = 1.47, d = 0.11, p = .144  _carry-over predicts a positive value_

## Ranges quoted in the paper

- cortex (minus cortex): all |t| ≤ 0.65, p ≥ 0.52
- stake_split (money ×): all |t| ≤ 1.30, p ≥ 0.20
- gap (interval): all |t| ≤ 1.47, p ≥ 0.14
- post-hit vs post-$0 (non-VS ROIs): all t ≤ 1.10, p ≥ 0.27

## Results — Whole brain

- median z across mask, hit > miss anticipation: **0.48**  (231366 voxels)
- median z across mask, hit vs miss feedback: **-0.16**  (231366 voxels)
- median z across mask, win vs neutral anticipation: **-0.05**  (231366 voxels)

| region (hit > miss) | mean z | % voxels z > 3.29 |
|---|---|---|
| Central Opercular Cortex | 3.48 | 61% |
| Heschl's Gyrus (includes H1 and H2) | 2.94 | 37% |
| Planum Polare | 2.72 | 36% |
| Insular Cortex | 1.85 | 19% |

- left accumbens (−10, 10, −8): z = 5.95 (hit > miss)
  - voxel-level FWE: −log10 p = 3.40 → survives p < .05

## Table 2 — clusters (cluster-mass FWE p < .05), main peaks only

| direction | label (atlas, at peak) | x | y | z | peak z | size mm³ |
|---|---|---|---|---|---|---|
| after hit > after miss | Insular Cortex | -40 | -12 | 10 | 6.33 | 15,464 |
| after hit > after miss | Right Cerebral Cortex | 40 | -18 | 14 | 6.29 | 13,160 |
| after hit > after miss | Cingulate Gyrus, anterior division | 0 | 38 | 4 | 5.36 | 5,896 |
| after hit > after miss | Right Cerebral Cortex | 14 | -68 | 20 | 5.04 | 5,712 |
| after hit > after miss | Cuneal Cortex | -10 | -76 | 24 | 5.15 | 2,952 |
| after hit > after miss | Right Hippocampus | 36 | -32 | -10 | 5.10 | 2,256 |
| after hit > after miss | Juxtapositional Lobule Cortex (formerly Supplementary Motor Cortex) | 2 | -2 | 64 | 4.66 | 1,752 |
| after hit > after miss | Postcentral Gyrus | 50 | -14 | 40 | 4.70 | 1,352 |
| after hit > after miss | Lingual Gyrus | -32 | -46 | -6 | 5.22 | 1,264 |
| after hit > after miss | Precentral Gyrus | -52 | -12 | 48 | 4.40 | 1,144 |
| after hit > after miss | Left Hippocampus | -32 | -18 | -16 | 4.92 | 936 |
| after hit > after miss | Left Hippocampus | -10 | -38 | 4 | 4.81 | 928 |
| after hit > after miss | Right Amygdala | 16 | 0 | -18 | 4.76 | 792 |
| after hit > after miss | Left Cerebral White Matter | -42 | 26 | 6 | 5.08 | 784 |
| after hit > after miss | Left Lateral Ventricle | -10 | -20 | 24 | 5.27 | 632 |
| after miss > after hit | unlabelled | -22 | -84 | -36 | 7.85 | 7,136 |
| after miss > after hit | unlabelled | 30 | -80 | -34 | 5.82 | 2,560 |
| after miss > after hit | Frontal Pole | 24 | 62 | 0 | 4.82 | 1,896 |

_Region names in the paper's Table 2 were edited by hand from these atlas labels (white-matter / unlabeled peaks named from sub-peaks)._
