#!/bin/bash -l
#SBATCH --job-name=tiles
#SBATCH --partition=rome
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 1, σάρωση του μεγέθους του tile: 128 διεργασίες x 1 πυρήνα, χωρίς thread.
# Κάθε tile τρέχει δύο φορές, με τη σειρά 128 256 512 1024 και ανάποδα,
# ώστε ένα φαινόμενο σειράς (π.χ. ο κόμβος ζεσταίνεται ή αλλάζει φορτίο)
# να μη φαίνεται σαν διαφορά του tile.
#   make && sbatch tiles.sh              (default: personal)
#   sbatch tiles.sh mnist
# Μετά:  grep -h '^[0-9]*,[0-9]*,' tiles-<job>.out >> ../times.csv
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
DATA=${1:-personal}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x ${SLURM_CPUS_PER_TASK:-1} cpus on $SLURM_JOB_NODELIST, $DATA"
for bin in knn128 knn knn512 knn1024 knn1024 knn512 knn knn128; do
  srun ./$bin $DATA                     # normal: ένα run ανά job step
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
