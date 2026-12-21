#!/bin/bash
#SBATCH --account=b1243
#SBATCH --partition=b1243
#SBATCH --time=00:00:15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=10G
#SBATCH --job-name="fbk_2"
#SBATCH --array=0-243%100        # 244 subjects
#SBATCH --output=logs/fbk_%A_%a.out
#SBATCH --error=logs/fbk_%A_%a.err
#SBATCH --mail-type=FAIL,ARRAY_TASKS
#SBATCH --mail-user=katharinaseitz2029@u.northwestern.edu

set -eo pipefail
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1

module purge
unset PYTHONPATH
unset PYTHONHOME

PYBIN=/home/sir8526/.conda/envs/mid_fmri/bin/python
SUBJECT_LIST=/projects/b1108/projects/kat_seitz/masters/aim2/scripts/subjects.txt

cd /projects/b1108/projects/kat_seitz/masters/aim2/scripts/parametric_regressors

# Pull this task's subject from the list
SUBJECT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $SUBJECT_LIST)

echo "=== array task $SLURM_ARRAY_TASK_ID | subject $SUBJECT | $(date) ==="

$PYBIN -u /projects/b1108/projects/kat_seitz/masters/aim2/scripts/parametric_regressors/antic_prevfb_concat_v2.py \
       --subject "$SUBJECT"  --prev-scheme stake_split #--rt-modulator
RC=$?

echo "=== exit code $RC | $(date) ==="
exit $RC