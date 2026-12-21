"""
compare_rerun.py  --  run in aim2/scripts/ after combine.py has stacked the Dec rerun.

    python compare_rerun.py prevfb_betas_incentive_Dec21.csv

Puts the Oct 25 results (the numbers in the draft) next to the rerun, for the
184 subjects in the group list, so you can see what the spike-regressor fix
changed before you update Results.
"""
import sys
import pandas as pd
from scipy import stats

NEW = sys.argv[1] if len(sys.argv) > 1 else "prevfb_betas_incentive_Dec21.csv"
OLD = "parametric_regressors/prevfb_betas_incentive_Oct25.csv"
GROUP = "parametric_regressors/group_maps/prev_fbk_group_subject.txt"

TESTS = [  # (roi, contrast) pairs reported in the draft
    ("vs", "win_vs_neutral"), ("dacc", "win_vs_neutral"),
    ("caudate", "win_vs_neutral"), ("putamen", "win_vs_neutral"),
    ("dacc", "miss_vs_hit_feedback"), ("vs", "miss_vs_hit_feedback"),
    ("dacc", "zero_miss_vs_hit_feedback"), ("vs", "zero_miss_vs_hit_feedback"),
    ("vs", "money_x_miss_vs_hit_feedback"), ("dacc", "money_x_miss_vs_hit_feedback"),
    ("putamen", "miss_vs_hit_feedback"), ("caudate", "miss_vs_hit_feedback"),
    ("vs", "after_miss_vs_after_hit"), ("vs", "after_miss_vs_after_neutral"),
    ("vs", "win_vs_neutral_x_after_miss_vs_hit"),
    ("dacc", "after_miss_vs_after_hit"), ("caudate", "after_miss_vs_after_hit"),
    ("putamen", "after_miss_vs_after_hit"),
    # new ROIs: no Oct 25 values, so the t_oct25 column is blank for these
    ("ai", "win_vs_neutral"), ("acc", "win_vs_neutral"),
    ("ai", "miss_vs_hit_feedback"), ("acc", "miss_vs_hit_feedback"),
    ("ai", "after_miss_vs_after_hit"), ("acc", "after_miss_vs_after_hit"),
]

group = set(open(GROUP).read().split())


def summarise(path):
    b = pd.read_csv(path)
    b = b[b["subject"].isin(group)]
    out = {}
    for roi, con in TESTS:
        x = b.loc[(b["roi"] == roi) & (b["contrast"] == con), "mean_beta"].dropna()
        if len(x) < 2:
            out[(roi, con)] = (len(x), float("nan"), float("nan"), float("nan"))
            continue
        t, p = stats.ttest_1samp(x, 0)
        out[(roi, con)] = (len(x), t, x.mean() / x.std(), p)
    return out


old, new = summarise(OLD), summarise(NEW)
rows = []
for k in TESTS:
    n0, t0, d0, p0 = old[k]
    n1, t1, d1, p1 = new[k]
    rows.append({"roi": k[0], "contrast": k[1], "n": n1,
                 "t_oct25": round(t0, 2), "t_rerun": round(t1, 2),
                 "d_oct25": round(d0, 2), "d_rerun": round(d1, 2),
                 "p_rerun": round(p1, 4),
                 "sig_changed": (p0 == p0) and ((p0 < .05) != (p1 < .05))})
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(f"\n{int(df['sig_changed'].sum())} tests crossed p = .05 in either direction")
df.to_csv("thesis_status/rerun_comparison.csv", index=False)
print("wrote thesis_status/rerun_comparison.csv")