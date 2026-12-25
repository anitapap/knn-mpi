#!/bin/bash -l
#SBATCH --job-name=p3
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 3: 64 διεργασίες x 2 πυρήνες, thread ON, tile 256.
#   sbatch p3.sh                                   personal, mnist, sift1m (default)
#   for p in 8 16 32; do sbatch --ntasks=$p p3.sh personal; done     κλιμάκωση
#   sbatch p3.sh personal 5                        personal 5 φορές (διακύμανση)
#   sbatch --time=00:40:00 p3.sh gist1m            gist1m, ΜΙΑ φορά, στο τέλος
# Μετά:  grep -h '^[0-9]*,[0-9]*,' p3-<job>.out >> ../times.csv
#        grep -h "memory\|checksum" p3-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
CPT=${SLURM_CPUS_PER_TASK:-1}
if [ "$CPT" -ge 2 ]; then TH=1; else TH=0; fi
export MPIR_CVAR_ASYNC_PROGRESS=$TH
DATASETS=${1:-"personal mnist sift1m"}
REPS=${2:-1}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x $CPT cpus on $SLURM_JOB_NODELIST, thread $TH, $DATASETS x $REPS"
for data in $DATASETS; do
  for r in $(seq $REPS); do
    srun ./knn3 $data                   # ένα run ανά job step
  done
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,Elapsed,MaxRSS,AveRSS,State
