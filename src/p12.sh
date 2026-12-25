#!/bin/bash -l
#SBATCH --job-name=p12
#SBATCH --partition=rome
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 1 και Part 2 στο ΙΔΙΟ job (ίδιοι κόμβοι, ίδια ώρα), personal, thread ON.
# Σειρά knn, knn2, knn2, knn: κάθε part δύο φορές, και ένα φαινόμενο σειράς
# (π.χ. αλλάζει το φορτίο του κόμβου) επηρεάζει και τα δύο το ίδιο.
#   sbatch --ntasks=16 p12.sh
#   sbatch --ntasks=64 p12.sh
# Μετά:  grep -h '^[0-9]*,[0-9]*,' p12-<job>.out >> ../times.csv
#        grep "# memory" p12-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x ${SLURM_CPUS_PER_TASK:-1} cpus on $SLURM_JOB_NODELIST"
for bin in knn knn2 knn2 knn; do
  srun ./$bin personal
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,Elapsed,MaxRSS,AveRSS,State
