import pandas as pd                                                                                                             
from pathlib import Path                                  
from scipy import stats                                                                                                         

root = Path("/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/feedback_simple/")   
                                    
df = pd.concat([pd.read_csv(p) for p in root.glob("*/sub-*_combined_VS_betas.csv")],
                ignore_index=True)                                                                                               
wide = df.pivot(index="subject", columns=["contrast","roi"], values="mean_vs_beta")
                                                                                                                                
key_contrasts = [                                                                                                               
    "win_hit_vs_loss_miss",          # main effect — should be positive (canonical)                                                                                
]                                                                                                                               
for c in key_contrasts:                                                                                                         
    v = wide[c].dropna()                                                                                                        
    t, p = stats.ttest_1samp(v, 0)                        
    print(f"{c:30s}  n={len(v):3d}  mean={v.mean():+.4f}  t={t:+.2f}  p={p:.4f}")                                               