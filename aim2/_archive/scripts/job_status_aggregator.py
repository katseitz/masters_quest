# aggregator.py
import json
from pathlib import Path
import pandas as pd

OUTPUT_ROOT = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters")

rows = []
for status_file in sorted(OUTPUT_ROOT.glob("sub-*/status.json")):
    rows.append(json.loads(status_file.read_text()))

# Subjects with output dirs but no status.json
all_subjects = {p.name for p in OUTPUT_ROOT.glob("sub-*") if p.is_dir()}
seen_subjects = {r["subject"] for r in rows}
missing = all_subjects - seen_subjects
for s in missing:
    rows.append({"subject": s, "status": "no_status_file"})

df = pd.DataFrame(rows).sort_values("subject").reset_index(drop=True)
df.to_csv(OUTPUT_ROOT / "pipeline_status.csv", index=False)

print(f"Total: {len(df)}")
print(df["status"].value_counts())

# Pick whichever columns actually exist
fail_df = df[df["status"] != "success"]
if len(fail_df):
    cols = [c for c in ["subject", "status", "error_type", "error"] if c in fail_df.columns]
    print("\nFailures:")
    print(fail_df[cols].to_string(index=False))
else:
    print("\nNo failures.")