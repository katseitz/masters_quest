import pandas as pd
import numpy as np
import glob
import os 
import traceback

DIR = '/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/striatum_habit_mega_run/sub-*/*betas.csv'

def aggregate_betas(DIR):
    files = glob.glob(DIR)
    # Read and concatenate all at once
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)    
    return df



def main():
    betas = aggregate_betas(DIR)
    betas.to_csv("/projects/b1108/projects/kat_seitz/masters/aim2/data/mega_run_habit_betas_Sep21.csv")
    
if __name__ == "__main__":
    main()
    
    

    
    