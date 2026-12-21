#!/bin/bash
#SBATCH --account=p31833
#SBATCH --partition=short
#SBATCH --time=00:6:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem=10G
#SBATCH --job-name="habit"
#SBATCH --array=0-243%30        # 244 subjects, max 30 concurrent — be a good citizen
#SBATCH --output=logs/habit_%A_%a.out
#SBATCH --error=logs/habit_%A_%a.err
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

cd /projects/b1108/projects/kat_seitz/masters/aim2/scripts/troubleshooting

# Pull this task's subject from the list
SUBJECT=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $SUBJECT_LIST)

echo "=== array task $SLURM_ARRAY_TASK_ID | subject $SUBJECT | $(date) ==="

$PYBIN -u antic_simple.py --subject "$SUBJECT"
RC=$?

echo "=== exit code $RC | $(date) ==="
exit $RC