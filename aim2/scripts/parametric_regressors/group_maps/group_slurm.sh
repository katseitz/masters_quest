#!/bin/bash
#SBATCH --account=b1243
#SBATCH --partition=b1243
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --job-name=group_map_perm
#SBATCH --output=logs/group_map_%j.out
#SBATCH --error=logs/group_map_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=katharinaseitz2029@u.northwestern.edu

export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
module purge
unset PYTHONPATH PYTHONHOME
KM=/projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters
cd /projects/b1108/projects/kat_seitz/masters/aim2/scripts/parametric_regressors/group_maps

CON=${1:-after_miss_vs_after_hit}
/home/sir8526/.conda/envs/mid_fmri/bin/python -u group_map_prevfbk.py \
    --src $KM/concat_prevfb_dec26 \
    --contrast $CON \
    --out-dir $KM/group_prevfb_dec/$CON \
    --permute --n-perm 5000 --n-jobs 8