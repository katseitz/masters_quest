import pandas as pd
import numpy as np
import glob
from pathlib import Path
import os 
import traceback

DIR = '/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/antic_habit_smoothed/sub-*/*betas.csv'

def aggregate_betas(directory):
    files = glob.glob(DIR)
    
  
    print(f"Found {len(files)} files")
    for f in files:
        print(f)

    dfs = []

    for f in files:
        try:
            df = pd.read_csv(f)
            print(f"SUCCESS: {f}")
            print(df.head())
            dfs.append(df)
        except Exception as e:
            print(f"FAILED: {f}")
            print(type(e).__name__, e)

    if not dfs:
        raise ValueError("No readable CSV files found")

    return pd.concat(dfs, ignore_index=True)

def main():
    betas = aggregate_betas(DIR)

  
    betas.to_csv("/projects/b1108/projects/kat_seitz/masters/aim2/data/MID_antic_habit_betas.csv")
    
if __name__ == "__main__":
    main()
    
    

    
    