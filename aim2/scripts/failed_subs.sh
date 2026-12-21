# Get list of failed subjects
awk -F, 'NR>1 && $2!="success" {print $1}' /projects/b1108/studies/crest/data/processed/neuroimaging/kat_masters/pipeline_status.csv > failed_subjects.txt
cat failed_subjects.txt

# For each failed subject, find its array task index in subjects.txt
while read sub; do
    idx=$(grep -n "^${sub}$" subjects.txt | cut -d: -f1)
    idx=$((idx - 1))   # 0-indexed for SLURM array
    echo "$sub  task_id=$idx"
done < failed_subjects.txt