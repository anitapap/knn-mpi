#!/bin/bash -l
#SBATCH --job-name=scaling
#SBATCH --partition=rome
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
# Part 1, κλιμάκωση στο personal: p διεργασίες x 2 πυρήνες, thread ON, tile 256.
# Ένα job ανά p, ώστε να κρατάμε μόνο τους πυρήνες που χρησιμοποιούμε:
#   for p in 8 16 32; do sbatch --ntasks=$p scaling.sh; done
# Το p = 64 υπάρχει ήδη (jobs 2823837, 2823844, step 0: tile 256, thread 1).
# Προαιρετικά και comm (κοστίζει ~1 s): sbatch --ntasks=8 scaling.sh "normal comm"
# Μετά:  grep -h '^[0-9]*,[0-9]*,' scaling-*.out >> ../times.csv
# Χρόνος: ~3.5e13 flops / p διεργασίες: p = 8 περίπου 3-4 λεπτά, p = 32 κάτω από 1.
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=1
MODES=${1:-normal}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x ${SLURM_CPUS_PER_TASK:-1} cpus on $SLURM_JOB_NODELIST, modes: $MODES"
for mode in $MODES; do
  srun ./knn personal -m $mode
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
