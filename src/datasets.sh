#!/bin/bash -l
#SBATCH --job-name=datasets
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 1 στα σύνολα δεδομένων της εκφώνησης: 64 διεργασίες x 2 πυρήνες, thread ON,
# tile 256 (το ./knn), μόνο normal. Ένα run ανά job step.
#   sbatch datasets.sh                       mnist και sift1m (default)
#   sbatch datasets.sh sift1m                μόνο sift1m
#   sbatch --ntasks=128 --cpus-per-task=1 datasets.sh sift1m
#                                            128 x 1 χωρίς thread: όσες διεργασίες και το FAISS
# Μετά:  grep -h '^[0-9]*,[0-9]*,' datasets-<job>.out >> ../times.csv
# Το sift1m: n = 10^6, d = 128, ~2.6e14 flops. Με 64 x 2 υπολόγιζε λίγα λεπτά.
# Γράφει $SCRATCH/knn-sift1m.mat (~160 MB): ΜΗΝ το κάνεις commit.
source /mnt/apps/share/pds-data/sw/env.sh
CPT=${SLURM_CPUS_PER_TASK:-1}
if [ "$CPT" -ge 2 ]; then TH=1; else TH=0; fi       # thread μόνο αν έχει δικό του πυρήνα
export MPIR_CVAR_ASYNC_PROGRESS=$TH
DATASETS=${1:-"mnist sift1m"}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x $CPT cpus on $SLURM_JOB_NODELIST, thread $TH, $DATASETS"
for data in $DATASETS; do
  srun ./knn $data
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
